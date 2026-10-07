"""CPU contracts for the isolated post-training recalibration workflow."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "experiments" / "element_routed_safety_valve"
TOOLS = EXPERIMENT / "tools"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TOOLS))

from audit_router_boundaries import validate_audit_access  # noqa: E402
from bootstrap_router_checkpoint import (  # noqa: E402
    strip_router_state,
    verify_nonrouter_values,
)
from fit_calibrated_promol import fit_eligibility_mask  # noqa: E402
from recalibration_common import (  # noqa: E402
    assert_disjoint_partitions,
    validate_feature_partition,
)
from select_element_trust_routes import select_outer  # noqa: E402


def manifest() -> dict:
    return {
        "partitions": {
            "prior_fit": {
                "source_partition": "train",
                "pdb_groups": ["1abc"],
                "centers": [],
            },
            "prior_degree_select": {
                "source_partition": "train",
                "pdb_groups": ["2def"],
                "centers": [],
            },
            "route_selection": {
                "source_partition": "validation",
                "pdb_groups": ["3ghi"],
                "centers": [],
            },
            "test_audit": {
                "source_partition": "test",
                "pdb_groups": ["4jkl"],
                "centers": [],
            },
        },
        "route_manifest_frozen": False,
    }


def test_pdb_group_partitions_are_strictly_disjoint():
    payload = manifest()
    assert_disjoint_partitions(payload)
    payload["partitions"]["test_audit"]["pdb_groups"] = ["1abc"]
    with pytest.raises(ValueError, match="both"):
        assert_disjoint_partitions(payload)


def test_test_partition_cannot_be_used_for_fit_or_selection():
    arrays = {"pdb_group": np.asarray(["4jkl"])}
    with pytest.raises(ValueError, match="test data"):
        validate_feature_partition(
            arrays, manifest(), "test_audit", purpose="physical-prior fitting"
        )
    with pytest.raises(ValueError, match="test data"):
        validate_feature_partition(
            arrays, manifest(), "test", purpose="route selection"
        )


def test_sub_0p01_points_never_enter_calibrated_fit():
    values = {
        "center_is_nearest": np.asarray([True, True, False, True]),
        "r_norm": np.asarray([0.005, 0.010, 0.015, 0.201]),
        "target": np.ones(4),
        "matched_promol_rho": np.ones(4),
    }
    mask = fit_eligibility_mask(values, 0.01, 0.20, "matched_promol")
    assert mask.tolist() == [False, True, False, False]


def synthetic_selection_values() -> dict[str, np.ndarray]:
    radii = np.asarray([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08])
    return {
        "r_norm": radii.copy(),
        "r_norm_nominal": radii.copy(),
        "raw_log": np.zeros(len(radii)),
        "raw_log_grad_angs": np.zeros((len(radii), 3)),
        "raw_rho_stable": np.ones(len(radii)),
        "raw_grad_stable": np.tile(np.asarray([[1.0, 0.0, 0.0]]), (len(radii), 1)),
        "target": np.ones(len(radii)),
        "target_grad": np.tile(np.asarray([[1.0, 0.0, 0.0]]), (len(radii), 1)),
        "radial_unit": np.tile(np.asarray([[1.0, 0.0, 0.0]]), (len(radii), 1)),
    }


def test_no_passing_outer_candidate_returns_none_not_failed_route():
    values = synthetic_selection_values()
    # Deliberately poor physical candidate: every outer connector must fail.
    outer, selected, candidates = select_outer(
        values,
        np.full(len(values["target"]), 100.0),
        np.zeros_like(values["target_grad"]),
        1.7,
        0.02,
    )
    assert candidates
    assert outer is None
    assert selected is None


def test_runtime_template_is_not_overwritten(tmp_path: Path):
    run_dir = tmp_path / "runs" / "case"
    run_dir.mkdir(parents=True)
    template = tmp_path / "template.yaml"
    template_text = """model:\n  backbone: painn\n  painn:\n    probe_decoder: {}\n"""
    template.write_text(template_text, encoding="utf-8")
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "elements": {
                    "6": {
                        "choice": "C2_physics_data_trust_route",
                        "prior": "method_matched_promolecular",
                        "inner_radius_norm": 0.05,
                        "outer_radius_norm": 0.08,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    calibrated = tmp_path / "calibrated.json"
    calibrated.write_text('{"elements": {}}', encoding="utf-8")
    radial = tmp_path / "radial.json"
    radial.write_text('{"elements": {}}', encoding="utf-8")
    proatoms = tmp_path / "proatoms.json"
    proatoms.write_text("{}", encoding="utf-8")
    command = [
        sys.executable,
        str(TOOLS / "build_router_config.py"),
        "--selection", str(selection),
        "--calibrated-matched", str(calibrated),
        "--radial-reference", str(radial),
        "--proatom-reference", str(proatoms),
        "--template-runtime-config", str(template),
        "--output-router-json", str(run_dir / "artifacts/router.json"),
        "--output-runtime-config", str(run_dir / "configs/runtime.yaml"),
        "--run-dir", str(run_dir),
    ]
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    assert template.read_text(encoding="utf-8") == template_text
    assert (run_dir / "artifacts/router.json").is_file()
    assert (run_dir / "configs/runtime.yaml").is_file()


def test_bootstrap_strips_all_source_router_buffers():
    state = {
        "encoder.weight": torch.ones(1),
        "probe_readout.element_physics_trust_router.outer_radii_norm": torch.tensor([0.22]),
        "module.element_physics_trust_router.route_coefficients": torch.tensor([[1.0]]),
    }
    filtered, removed = strip_router_state(state)
    assert set(filtered) == {"encoder.weight"}
    assert len(removed) == 2
    assert all("element_physics_trust_router" in key for key in removed)


def test_bootstrap_requires_bitwise_equal_nonrouter_tensors():
    source = {
        "encoder.weight": torch.tensor([1.0, 2.0]),
        "decoder.bias": torch.tensor([3.0]),
    }
    saved = {key: value.clone() for key, value in source.items()}
    saved["probe_readout.element_physics_trust_router.route_mode_codes"] = torch.ones(1)
    assert verify_nonrouter_values(source, saved) == 2
    saved["encoder.weight"][0] = torch.nextafter(
        saved["encoder.weight"][0], torch.tensor(float("inf"))
    )
    with pytest.raises(RuntimeError, match="changed=.*encoder.weight"):
        verify_nonrouter_values(source, saved)


def test_test_audit_requires_a_frozen_validation_lock(tmp_path: Path):
    run_dir = tmp_path / "run"
    manifests = run_dir / "manifests"
    manifests.mkdir(parents=True)
    center_path = manifests / "centers.json"
    selection_path = manifests / "selection.json"
    lock_path = manifests / "route_selection.lock.json"
    payload = manifest()
    center_path.write_text(json.dumps(payload), encoding="utf-8")
    selection_path.write_text(
        json.dumps({"selection_partition": "route_selection"}), encoding="utf-8"
    )
    lock_path.write_text(
        json.dumps(
            {
                "allows_test_audit": True,
                "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden"):
        validate_audit_access(run_dir, center_path, selection_path, lock_path)
    payload["route_manifest_frozen"] = True
    payload["route_selection_lock"] = str(lock_path)
    center_path.write_text(json.dumps(payload), encoding="utf-8")
    verified = validate_audit_access(run_dir, center_path, selection_path, lock_path)
    assert verified["lock"] == lock_path
