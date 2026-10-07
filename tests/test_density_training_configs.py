"""Contracts shared by the density-training entry points in the transfer suite."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.train_qmmm import load_config_file, prepare_training_config


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    (
        "experiments/r2scan3c_base_train_eval/configs/painn_r2scan3c_base_train.yaml",
        "painn",
        None,
    ),
    (
        "experiments/r2scan3c_base_train_eval/configs/charge3net_r2scan3c_base_train.yaml",
        "charge3net",
        None,
    ),
    (
        "experiments/wb97xd4_tzvp_finetune_final/configs/painn_wb97xd4_def2_tzvp_finetune.yaml",
        "painn",
        "models/r2scan3c_painn_paper_archive/checkpoint.pt",
    ),
    (
        "experiments/wb97xd4_tzvp_finetune_final/configs/charge3net_wb97xd4_def2_tzvp_finetune.yaml",
        "charge3net",
        "models/r2scan3c_charge3net_paper_archive/checkpoint.pt",
    ),
    (
        "experiments/tip3p_r2scan3c_explicit_water_finetune/configs/painn_tip3p_r2scan3c_finetune.yaml",
        "painn",
        "models/r2scan3c_painn_paper_archive/checkpoint.pt",
    ),
    (
        "experiments/tip3p_r2scan3c_explicit_water_finetune/configs/charge3net_tip3p_r2scan3c_finetune.yaml",
        "charge3net",
        "models/r2scan3c_charge3net_paper_archive/checkpoint.pt",
    ),
)

EXPERIMENT_ROOTS = (
    ROOT / "experiments/r2scan3c_base_train_eval",
    ROOT / "experiments/wb97xd4_tzvp_finetune_final",
    ROOT / "experiments/tip3p_r2scan3c_explicit_water_finetune",
)
RETIRED_TRAINING_NAMES = (
    "painn_train.yaml",
    "charge3net_train.yaml",
    "painn_density_finetune.yaml",
    "charge3net_density_finetune.yaml",
    "charge3net_density_only_4gpu.yaml",
)


@pytest.mark.parametrize("relative_path,backbone,checkpoint", CASES)
def test_training_config_has_clean_unrouted_density_contract(
    relative_path: str,
    backbone: str,
    checkpoint: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PLSURFACE_DATA_ROOT", str(tmp_path))
    path = ROOT / relative_path
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "extends" not in raw
    cfg = prepare_training_config(load_config_file(path))

    assert cfg["checkpoint_path"] == checkpoint
    assert cfg["resume"]["reset_step"] is True
    assert cfg["resume"]["load_optimizer"] is False
    assert cfg["resume"]["load_scheduler"] is False
    assert cfg["resume"]["load_criterion"] is False
    assert cfg["model"][backbone]["probe_decoder"].get(
        "element_physics_trust_router"
    ) is None
    assert cfg["loss"].get("density_exclusion_radii_angs") is None
    if float(cfg["loss"].get("w_sign", 0.0)) == 0.0:
        assert cfg["validation"].get("color_metrics", False) is False


def test_retired_training_config_names_are_not_referenced() -> None:
    text_suffixes = {".json", ".md", ".py", ".sh", ".yaml", ".yml"}
    references: list[str] = []
    for root in EXPERIMENT_ROOTS:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in text_suffixes:
                continue
            text = path.read_text(encoding="utf-8")
            for retired_name in RETIRED_TRAINING_NAMES:
                if retired_name in text:
                    references.append(f"{path.relative_to(ROOT)}: {retired_name}")
    assert references == []
