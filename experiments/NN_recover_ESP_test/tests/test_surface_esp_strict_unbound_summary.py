"""Synthetic contracts for strict unbound surface-ESP aggregation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "summarize_surface_esp.py"
SPEC = importlib.util.spec_from_file_location("surface_esp_summary", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _write_surface(
    root: Path,
    system_id: str,
    *,
    predicted: np.ndarray,
    reference: np.ndarray,
    selected: int = 4,
) -> tuple[Path, Path]:
    out = root / system_id
    out.mkdir()
    metadata = {
        "reference": {
            "surface_reference_points": selected,
            "surface_total_points": 4,
            "surface_reference_selection": {
                "mode": "deterministic_core_context_rate",
                "core_rate": 1.0,
                "context_rate": 1.0,
            },
            "backend": "gpu4pyscf_int1e_grids",
            "gpu_visible_device_count": 1,
            "gpu_device": "cuda:0",
        },
        "validation": {"n": 4},
    }
    metadata_path = out / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    np.savez_compressed(
        out / "surface_esp_samples.npz",
        esp_qm_polarized_au=predicted,
        reference_esp_qm_polarized_au=reference,
        is_core_5A=np.asarray([1, 1, 0, 0], dtype=np.uint8),
        is_context_8A=np.ones(4, dtype=np.uint8),
    )
    return out, metadata_path


def test_strict_summary_keeps_large_model_error_and_excludes_partial_reference(
    tmp_path: Path,
) -> None:
    full_out, full_metadata = _write_surface(
        tmp_path,
        "full",
        # Deliberately very inaccurate: numerical model error must still be
        # aggregated because the artifact is technically complete.
        predicted=np.asarray([10.0, -10.0, 8.0, -8.0]),
        reference=np.zeros(4),
    )
    partial_out, partial_metadata = _write_surface(
        tmp_path,
        "partial",
        predicted=np.arange(4, dtype=np.float64),
        reference=np.arange(4, dtype=np.float64),
        selected=2,
    )
    manifest = {
        "schema": "synthetic-strict-manifest",
        "systems": [
            {"system_id": "full", "pdb_id": "aaaa", "selection_tier": "primary"},
            {"system_id": "partial", "pdb_id": "bbbb", "selection_tier": "primary"},
            {"system_id": "execution_failure", "pdb_id": "cccc", "selection_tier": "reserve"},
        ],
    }
    ledger = {
        "schema": "plsurface-strict-unbound-batch-summary-v1",
        "target_technical_successes": 1,
        "results": [
            {
                "ok": True,
                "technical_success": True,
                "system_id": "full",
                "task_index": 0,
                "output_dir": str(full_out),
                "metadata_path": str(full_metadata),
            },
            {
                "ok": True,
                "technical_success": True,
                "system_id": "partial",
                "task_index": 1,
                "output_dir": str(partial_out),
                "metadata_path": str(partial_metadata),
            },
            {
                "ok": False,
                "technical_success": False,
                "system_id": "execution_failure",
                "task_index": 2,
                "error": "intentional execution failure",
            },
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    ledger_path = tmp_path / "ledger.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")

    summary, systems = MODULE.summarize(
        manifest_path, ledger_path, bootstrap_replicates=100, seed=7
    )

    assert summary["counts"]["aggregated_technical_successes"] == 1
    assert summary["counts"]["reference_coverage_failures"] == 1
    assert summary["counts"]["execution_failures"] == 1
    assert [system["system_id"] for system in systems] == ["full"]
    # No accuracy threshold converts the intentionally bad prediction into a
    # technical failure.
    assert systems[0]["metrics"]["all_samples"]["mae_au"] == 9.0
    assert summary["target_reached_by_aggregated_successes"] is True
    ci = summary["metric_summary"]["partitions"]["all_samples"]["per_system_metrics"][
        "mae_au"
    ]["bootstrap_95_ci"]
    assert ci["mean_95_ci"] == [9.0, 9.0]
    assert ci["median_95_ci"] == [9.0, 9.0]
