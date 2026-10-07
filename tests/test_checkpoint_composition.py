"""Tests for the audited PaiNN density plus color-head checkpoint contract."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.checkpoint_composition import (
    CheckpointCompositionError,
    PAINN_COLOR_HEAD_KEYS,
    compose_painn_checkpoint_state,
    state_dict_sha256,
    write_painn_color_head_artifact,
)


def _states() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    base = {
        "backbone.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
    }
    for index, key in enumerate(PAINN_COLOR_HEAD_KEYS):
        base[key] = torch.tensor([float(index)], dtype=torch.float32)
    color = {key: value.clone() for key, value in base.items()}
    for index, key in enumerate(PAINN_COLOR_HEAD_KEYS):
        color[key] = torch.tensor([float(index + 100)], dtype=torch.float32)
    return base, color


def _save(path: Path, state: dict[str, torch.Tensor]) -> None:
    torch.save({"model": state}, path)


def test_full_checkpoint_composition_changes_only_color_head(tmp_path: Path) -> None:
    base, color = _states()
    base_path = tmp_path / "density.pt"
    color_path = tmp_path / "color.pt"
    _save(base_path, base)
    _save(color_path, color)

    composed, audit = compose_painn_checkpoint_state(base_path, color_path)

    assert audit.color_head_kind == "full_checkpoint"
    assert state_dict_sha256(composed) == state_dict_sha256(color)
    assert all(torch.equal(composed[key], color[key]) for key in color)


def test_head_only_artifact_reconstructs_full_color_state(tmp_path: Path) -> None:
    base, color = _states()
    base_path = tmp_path / "density.pt"
    color_path = tmp_path / "color.pt"
    head_path = tmp_path / "color_head_only.pt"
    _save(base_path, base)
    _save(color_path, color)

    write_painn_color_head_artifact(base_path, color_path, head_path)
    composed, audit = compose_painn_checkpoint_state(base_path, head_path)

    assert audit.color_head_kind == "head_only"
    assert state_dict_sha256(composed) == state_dict_sha256(color)


def test_full_checkpoint_rejects_non_color_change(tmp_path: Path) -> None:
    base, color = _states()
    color["backbone.weight"] = color["backbone.weight"] + 1.0
    base_path = tmp_path / "density.pt"
    color_path = tmp_path / "color.pt"
    _save(base_path, base)
    _save(color_path, color)

    with pytest.raises(CheckpointCompositionError, match="outside the color head"):
        compose_painn_checkpoint_state(base_path, color_path)


def test_head_only_artifact_rejects_another_density_base(tmp_path: Path) -> None:
    base, color = _states()
    base_path = tmp_path / "density.pt"
    other_base_path = tmp_path / "other_density.pt"
    color_path = tmp_path / "color.pt"
    head_path = tmp_path / "color_head_only.pt"
    _save(base_path, base)
    _save(color_path, color)
    write_painn_color_head_artifact(base_path, color_path, head_path)
    other = {key: value.clone() for key, value in base.items()}
    other["backbone.weight"] += 1.0
    _save(other_base_path, other)

    with pytest.raises(CheckpointCompositionError, match="different density checkpoint"):
        compose_painn_checkpoint_state(other_base_path, head_path)
