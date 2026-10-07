from __future__ import annotations

import os
from pathlib import Path

import torch

from src.train_qmmm import (
    apply_trainable_policy,
    build_model,
    load_config_file,
    prepare_training_config,
)


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PLSURFACE_DATA_ROOT", str(ROOT))
CONFIG = (
    ROOT
    / "experiments/tip3p_r2scan3c_explicit_water_finetune/configs"
    / "charge3net_tip3p_r2scan3c_finetune.yaml"
)


def test_production_config_is_unrouted_density_only_training() -> None:
    cfg = prepare_training_config(load_config_file(CONFIG))
    assert cfg["gpu_ids"] == [0, 1, 2, 3]
    assert cfg["nprocs"] == 4
    assert cfg["loss"]["compute_probe_grad"] is False
    assert cfg["loss"]["w_grad"] == 0.0
    assert cfg["loss"]["w_sign"] == 0.0
    assert cfg["loss"].get("density_exclusion_radii_angs") is None
    assert cfg["model"]["deepdft_charge3net"]["probe_decoder"].get(
        "element_physics_trust_router"
    ) is None


def test_production_model_loads_non_router_checkpoint_state_and_freezes() -> None:
    cfg = prepare_training_config(load_config_file(CONFIG))
    model = build_model(cfg, cutoff=float(cfg["graph"]["cutoff"]))
    checkpoint = torch.load(
        ROOT / cfg["checkpoint_path"],
        map_location="cpu",
        weights_only=False,
    )
    source = {
        key.removeprefix("module."): value
        for key, value in checkpoint["model"].items()
    }
    target = model.state_dict()
    state = {key: value for key, value in source.items() if key in target}
    skipped = sorted(set(source) - set(state))
    assert set(state) == set(target)
    assert all("element_physics_trust_router" in key for key in skipped)
    model.load_state_dict(state, strict=True)
    apply_trainable_policy(model, cfg, rank=1)

    trainable = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    assert len(trainable) == 20
    assert all(name.startswith("probe_decoder.") for name in trainable)
    assert not any("color_classifier" in name for name in trainable)

    assert model.probe_decoder.element_physics_trust_router is None
