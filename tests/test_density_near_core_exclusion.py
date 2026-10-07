from __future__ import annotations

import pytest
import torch

from src.models.loss import QMFieldMultiTaskLoss


def _iodine_batch() -> dict[str, torch.Tensor]:
    return {
        "nodes": torch.tensor([[53, 6]]),
        "num_nodes": torch.tensor([2]),
        "atom_xyz": torch.tensor([[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]),
        # The outer endpoint is deliberately included: the production
        # reconstruction is exact identity at and beyond 0.50 Angstrom.
        "probe_xyz": torch.tensor(
            [[[0.20, 0.0, 0.0], [0.499, 0.0, 0.0], [0.50, 0.0, 0.0], [0.60, 0.0, 0.0]]]
        ),
        "probe_region_id": torch.zeros((1, 4), dtype=torch.long),
        "probe_supervision_weight": torch.ones((1, 4)),
    }


def test_iodine_ecp_core_is_excluded_with_exact_outer_identity() -> None:
    criterion = QMFieldMultiTaskLoss(
        w_rho=1.0,
        w_grad=0.0,
        w_sign=0.0,
        density_exclusion_radii_angs={53: 0.50},
    )
    batch = _iodine_batch()
    target = torch.ones((1, 4))
    mask = criterion.density_valid_mask(target, batch)
    assert mask.tolist() == [[False, False, True, True]]


def test_excluded_bad_labels_do_not_contribute_to_density_loss() -> None:
    criterion = QMFieldMultiTaskLoss(
        w_rho=1.0,
        w_grad=0.0,
        w_sign=0.0,
        phase1_end=0,
        phase2_end=0,
        density_exclusion_radii_angs={"53": 0.50},
    )
    batch = _iodine_batch()
    target = torch.ones((1, 4))
    pred = torch.tensor([[100.0, -100.0, 0.0, 0.0]], requires_grad=True)
    result = criterion(
        pred_log_rho=pred,
        pred_color=None,
        target_rho=target,
        input_dict=batch,
        epoch=0,
        as_dict=True,
    )
    assert result["loss_rho"].item() == pytest.approx(0.0)
    assert result["n_density"].item() == 2
    assert result["n_density_excluded"].item() == 2
    result["loss"].backward()
    assert torch.equal(pred.grad[:, :2], torch.zeros_like(pred.grad[:, :2]))


def test_exclusion_configuration_is_validated() -> None:
    with pytest.raises(ValueError, match="positive"):
        QMFieldMultiTaskLoss(density_exclusion_radii_angs={53: 0.0})
