"""CPU-only provenance contracts for the explicit-profile batch runner."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_surface_esp_batch.py"
SPEC = importlib.util.spec_from_file_location("strict_unbound_runner", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def _complete_metadata() -> dict[str, object]:
    """Return the smallest artifact metadata that satisfies every strict gate."""

    return {
        "deployment": {"name": "r2scan3c_qmmm_ecp", "nuclear_treatment": "ecp_consistent"},
        "state": {
            "specification": {"name": "protein_only_holo_anchored"},
            "audit": {
                "result": "pass",
                "qm_ligand_real_atoms": 0,
                "max_abs_mm_charge_within_ligand_exclusion_radius_e": 0.0,
            },
        },
        "surface": {
            "receptor_selection": "protein_only",
            "ligand_reference_source": "cif_holo_reference_ligand",
            "regular_samples": 2,
        },
        "reference": {
            "surface_reference_points": 2,
            "surface_total_points": 2,
            "surface_reference_selection": {
                "mode": "deterministic_core_context_rate",
                "core_rate": 1.0,
                "context_rate": 1.0,
            },
            "backend": "gpu4pyscf_int1e_grids",
            "gpu_visible_device_count": 1,
            "gpu_device": "cuda:0",
        },
        "validation": {"n": 2},
        "density_quadrature": {
            "grid_backend": "gpu4pyscf",
            "grid_device": "cuda:0",
            "grid_visible_device_count": 1,
            "grid_alignment": 1,
            "grid_sort_grids": False,
            "grid_equivalence_rationale": "test contract",
            "grid_build_seconds": 1.0,
            "grid_total_points": 3,
            "grid_kept_points": 2,
        },
        "neural_coulomb": {
            "backend": "torch_cuda",
            "device": "cuda:0",
            "precision": "float64",
            "nuclear_compute_seconds": 0.01,
            "electron_compute_seconds": 0.02,
        },
        "embedding_sources": {
            "potential_backend": "torch_cuda",
            "potential_device": "cuda:0",
            "potential_compute_seconds": 0.03,
        },
        # This is intentionally a neutral-QM-style far-field record: the
        # backend/device provenance remains mandatory even when Q/r is omitted.
        "far_field_audit": {
            "net_qm_charge_e": 0.0,
            "test": "Q/r monopole test omitted for a neutral QM subsystem",
            "coulomb_backend": "torch_cuda",
            "coulomb_device": "cuda:0",
        },
    }


def _write_artifacts(root: Path, metadata: dict[str, object]) -> None:
    (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (root / "receptor_ses_patch.npz").write_bytes(b"test mesh placeholder")
    np.savez_compressed(
        root / "surface_esp_samples.npz",
        esp_qm_polarized_au=np.zeros(2, dtype=np.float64),
        reference_esp_qm_polarized_au=np.zeros(2, dtype=np.float64),
    )


def _audit(root: Path, metadata: dict[str, object]) -> dict[str, object]:
    return RUNNER._audit_artifacts(
        metadata=metadata,
        output_dir=root,
        require_full_surface=True,
        expected_core_rate=1.0,
        expected_ctx_rate=1.0,
    )


def test_profile_runner_accepts_complete_single_gpu_coulomb_provenance(tmp_path: Path) -> None:
    metadata = _complete_metadata()
    _write_artifacts(tmp_path, metadata)

    coverage = _audit(tmp_path, metadata)

    assert coverage["technical_artifact_passed"] is True
    assert coverage["neural_coulomb_backend"] == "torch_cuda"
    assert coverage["neural_coulomb_precision"] == "float64"
    assert coverage["embedding_coulomb_device"] == "cuda:0"
    assert coverage["far_field_coulomb_backend"] == "torch_cuda"


@pytest.mark.parametrize(
    ("section", "field", "bad_value"),
    (
        ("neural_coulomb", "backend", "cpu"),
        ("neural_coulomb", "device", "cuda:1"),
        ("neural_coulomb", "precision", "float32"),
        ("neural_coulomb", "electron_compute_seconds", -1.0),
        ("embedding_sources", "potential_backend", "cpu"),
        ("embedding_sources", "potential_device", "cuda:1"),
        ("embedding_sources", "potential_compute_seconds", float("nan")),
        ("far_field_audit", "coulomb_backend", "cpu"),
        ("far_field_audit", "coulomb_device", "cuda:1"),
    ),
)
def test_profile_runner_rejects_missing_or_non_gpu_coulomb_provenance(
    tmp_path: Path,
    section: str,
    field: str,
    bad_value: object,
) -> None:
    metadata = copy.deepcopy(_complete_metadata())
    section_data = metadata[section]
    assert isinstance(section_data, dict)
    section_data[field] = bad_value
    _write_artifacts(tmp_path, metadata)

    coverage = _audit(tmp_path, metadata)

    assert coverage["technical_artifact_passed"] is False
    assert coverage["failures"]


def test_dead_worker_detection_ignores_normally_stopped_idle_workers() -> None:
    """An exited sentinel worker must not abort peers' in-flight exact tasks."""

    class _Process:
        def __init__(self, alive: bool) -> None:
            self._alive = alive

        def is_alive(self) -> bool:
            return self._alive

    processes = [_Process(False), _Process(True), _Process(False), _Process(False)]
    # rank 0 was stopped after it released its target-reservation slot; rank
    # 2 died while it still owned a task and is the only true failure.
    inflight = {1: {"system_id": "active"}, 2: {"system_id": "crashed"}}
    assert RUNNER._dead_inflight_ranks(processes, inflight) == [2]
