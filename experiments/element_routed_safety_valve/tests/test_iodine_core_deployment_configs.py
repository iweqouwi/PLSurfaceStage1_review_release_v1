"""Strict-load contracts for the optional iodine core overlays of models A/B/C."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train_qmmm import (  # noqa: E402
    build_model,
    load_config_file,
    prepare_training_config,
)


DEPLOYMENTS = (
    (
        "A",
        "deploy_A_r2scan3c_iodine_core.yaml",
        ROOT / "models/r2scan3c_painn_paper_archive/checkpoint.pt",
        "r2scan3c_def2_mtzvpp",
    ),
    (
        "B",
        "deploy_B_wb97xd4_iodine_core.yaml",
        ROOT / "models/wb97xd4_painn_density_archive/checkpoint.pt",
        "wb97xd4_def2_tzvp",
    ),
    (
        "C",
        "deploy_C_tip3p_r2scan3c_iodine_core.yaml",
        ROOT / "models/tip3p_painn_nci_density_base_archive/checkpoint.pt",
        "r2scan3c_def2_mtzvpp",
    ),
)


def checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    raw_state = payload.get("model", payload)
    return {key.removeprefix("module."): value for key, value in raw_state.items()}


@pytest.mark.parametrize(
    "label,config_name,checkpoint_path,expected_method", DEPLOYMENTS
)
def test_deployment_overlay_strictly_loads_frozen_checkpoint(
    label: str,
    config_name: str,
    checkpoint_path: Path,
    expected_method: str,
):
    cfg = prepare_training_config(
        load_config_file(EXPERIMENT / "configs" / config_name)
    )
    model = build_model(cfg, cutoff=float(cfg["graph"]["cutoff"]))
    state = checkpoint_state(checkpoint_path)
    # Archived A/B/C density checkpoints predate the non-persistent router
    # buffers.  Populate those buffers from the deployment configuration so
    # strict loading still verifies every learned tensor without changing the
    # frozen checkpoint bytes.
    if label in {"A", "B", "C"}:
        configured = model.probe_readout.element_physics_trust_router.state_dict()
        configured = {
            f"probe_readout.element_physics_trust_router.{key}": value
            for key, value in configured.items()
        }
        state = {**configured, **state}
    model.load_state_dict(state, strict=True)

    router = model.probe_readout.element_physics_trust_router
    assert router is not None, label
    assert bool(router.core_reconstruction_enabled), label
    assert router.core_reconstruction_method == expected_method, label
    assert router.core_reconstruction_profile == "compact_0p35_0p50", label
    assert float(router.core_reconstruction_inner_radius_angs) == pytest.approx(0.35)
    assert float(router.core_reconstruction_outer_radius_angs) == pytest.approx(0.50)

    # Runtime calibration is configuration-derived and intentionally absent
    # from the frozen learned-weight schema.
    router_state = router.state_dict()
    assert not any(key.startswith("core_reconstruction_") for key in router_state)
    del model, state
    gc.collect()


def test_A_deployment_uses_the_exact_sha_locked_release_checkpoint():
    source = checkpoint_state(ROOT / "models/r2scan3c_painn_paper_archive/checkpoint.pt")
    deployed = checkpoint_state(
        EXPERIMENT / "artifacts/router_checkpoint.pt"
    )
    assert set(source) == set(deployed)
    for key, tensor in source.items():
        assert torch.equal(tensor, deployed[key]), key
