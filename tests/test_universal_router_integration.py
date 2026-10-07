"""Cross-backbone contracts for the shared method-matched safety router."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import yaml

from src.models.e3_probe_decoder import TensorAwareProbeDecoder
from src.models.physics_trust_router import ElementPhysicsTrustRouter
from src.train_qmmm import build_model, load_config_file, prepare_training_config


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PLSURFACE_DATA_ROOT", str(ROOT))
ORDINARY = {6, 7, 8, 9, 15, 16, 17, 35, 53}
ACTIVE_DEPLOYMENTS = (
    (
        "configs/release/r2scan3c/painn_density.yaml",
        "painn",
        "configs/release/policies/r2scan3c.json",
        False,
    ),
    (
        "configs/release/r2scan3c/charge3net_density.yaml",
        "charge3net",
        "configs/release/policies/r2scan3c.json",
        True,
    ),
    (
        "configs/release/wb97xd4/painn_density.yaml",
        "painn",
        "configs/release/policies/wb97xd4.json",
        False,
    ),
    (
        "configs/release/wb97xd4/charge3net_density.yaml",
        "charge3net",
        "configs/release/policies/wb97xd4.json",
        True,
    ),
    (
        "configs/release/tip3p_r2scan3c/painn_density.yaml",
        "painn",
        "configs/release/policies/r2scan3c.json",
        False,
    ),
    (
        "configs/release/tip3p_r2scan3c/charge3net_density.yaml",
        "charge3net",
        "configs/release/policies/r2scan3c.json",
        True,
    ),
)
ACTIVE_BENCHMARKS = (
    "experiments/r2scan3c_base_train_eval/benchmark.yaml",
    "experiments/wb97xd4_tzvp_finetune_final/benchmark.yaml",
    "experiments/tip3p_r2scan3c_explicit_water_finetune/benchmark.yaml",
)


def enabled_elements(router) -> set[int]:
    return {
        z
        for index, z in enumerate(router.route_atomic_numbers.tolist())
        if bool(router.pointwise_safety_enabled[index])
    }


def load(relative: str) -> dict:
    # Model-construction contracts do not need the external HDF5 corpus, but
    # Release configs intentionally require this variable for real evaluation.
    os.environ.setdefault("PLSURFACE_DATA_ROOT", str(ROOT))
    return prepare_training_config(load_config_file(ROOT / relative))


@pytest.mark.parametrize(
    "relative,backbone,router_path,has_core_overlay", ACTIVE_DEPLOYMENTS
)
def test_active_deployments_reference_one_method_router(
    relative: str,
    backbone: str,
    router_path: str,
    has_core_overlay: bool,
) -> None:
    # Keeping the element table out of deployment YAML makes the method JSON
    # the only editable source shared by both neural backbones.
    raw = load_config_file(ROOT / relative)
    router = raw["model"][backbone]["probe_decoder"][
        "element_physics_trust_router"
    ]
    allowed = {"enabled", "config_path", "core_reconstruction"}
    assert set(router) <= allowed
    assert router["enabled"] is True
    assert router["config_path"] == router_path
    assert ("core_reconstruction" in router) is has_core_overlay


def test_active_benchmarks_leave_proatom_ownership_to_router_json() -> None:
    # A benchmark selects a deployment; it should not silently replace the
    # method resource already locked by that deployment's shared router.
    for relative in ACTIVE_BENCHMARKS:
        payload = yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))
        assert all("proatom_override" not in model for model in payload["models"])


def test_wb97xd4_release_router_is_the_single_method_source() -> None:
    cfg = load_config_file(ROOT / "configs/release/wb97xd4/painn_density.yaml")
    router_cfg = cfg["model"]["painn"]["probe_decoder"]["element_physics_trust_router"]
    assert set(router_cfg) == {"enabled", "config_path"}
    assert router_cfg["enabled"] is True
    assert router_cfg["config_path"] == "configs/release/policies/wb97xd4.json"
    router = ElementPhysicsTrustRouter(router_cfg)
    assert router.proatom_reference == "models/shared/wb97xd4_element_physics_proatoms.json"


def test_native_painn_uses_shared_r2scan3c_router():
    cfg = load("configs/release/r2scan3c/painn_density.yaml")
    model = build_model(cfg, cutoff=float(cfg["graph"]["cutoff"]))
    router = model.probe_readout.element_physics_trust_router
    assert router is not None
    assert enabled_elements(router) == ORDINARY
    assert router.shared_config_path == "configs/release/policies/r2scan3c.json"


def test_charge3net_e3_decoder_uses_the_same_shared_router():
    cfg = load("configs/release/r2scan3c/charge3net_density.yaml")
    decoder_cfg = cfg["model"]["deepdft_charge3net"]["probe_decoder"]
    decoder = TensorAwareProbeDecoder(
        atom_irreps_sequence=["1x0e"],
        num_interactions=1,
        num_neighbors=2,
        mul=4,
        lmax=1,
        cutoff=4.0,
        num_basis=4,
        radial_hidden=8,
        element_physics_trust_router=decoder_cfg[
            "element_physics_trust_router"
        ],
    )
    router = decoder.element_physics_trust_router
    assert router is not None
    assert enabled_elements(router) == ORDINARY


def test_tip3p_and_wb97xd4_use_method_appropriate_tables():
    tip_cfg = load("configs/release/tip3p_r2scan3c/painn_density.yaml")
    tip_model = build_model(tip_cfg, cutoff=float(tip_cfg["graph"]["cutoff"]))
    tip_router = tip_model.probe_readout.element_physics_trust_router
    assert enabled_elements(tip_router) == ORDINARY
    assert tip_router.proatom_reference == "models/shared/method_matched_proatoms.json"

    wb_cfg = load("configs/release/wb97xd4/painn_density.yaml")
    wb_model = build_model(wb_cfg, cutoff=float(wb_cfg["graph"]["cutoff"]))
    wb_router = wb_model.probe_readout.element_physics_trust_router
    assert enabled_elements(wb_router) == ORDINARY
    iodine = wb_router.route_atomic_numbers.tolist().index(53)
    assert abs(float(wb_router.inner_radii_norm[iodine]) - 0.34) < 1e-7
    assert abs(float(wb_router.outer_radii_norm[iodine]) - 0.44) < 1e-7
    assert wb_router.proatom_reference == "models/shared/wb97xd4_element_physics_proatoms.json"
