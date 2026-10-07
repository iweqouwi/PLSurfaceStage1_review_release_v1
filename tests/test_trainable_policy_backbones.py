from __future__ import annotations

import torch
from torch import nn

from src.train_qmmm import apply_trainable_policy


class _PaiNNLike(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.atom_encoder = nn.Linear(2, 2)
        self.probe_readout = nn.Module()
        self.probe_readout.message = nn.Linear(2, 2)
        self.probe_readout.head_density = nn.Linear(2, 1)
        self.probe_readout.head_color = nn.Linear(2, 1)


class _Charge3NetLike(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.official_atom_model = nn.Linear(2, 2)
        self.probe_decoder = nn.Module()
        self.probe_decoder.convolutions = nn.ModuleList([nn.Linear(2, 2)])
        self.probe_decoder.density_readout = nn.Linear(2, 1, bias=False)
        self.probe_decoder.log_rho_bias = nn.Parameter(torch.zeros(()))
        self.probe_decoder.color_classifier = nn.Linear(2, 1)


def _trainable_names(model: nn.Module, policy: str) -> set[str]:
    cfg = {
        "loss": {"w_rho": 1.0, "w_grad": 1.0, "compute_probe_grad": True},
        "trainable": {"policy": policy},
    }
    apply_trainable_policy(model, cfg, rank=1)
    return {name for name, param in model.named_parameters() if param.requires_grad}


def test_probe_density_policy_is_backbone_neutral() -> None:
    painn_names = _trainable_names(_PaiNNLike(), "probe_density")
    assert painn_names
    assert all(name.startswith("probe_readout.") for name in painn_names)
    assert not any("head_color" in name for name in painn_names)

    charge_names = _trainable_names(_Charge3NetLike(), "probe_density")
    assert charge_names
    assert all(name.startswith("probe_decoder.") for name in charge_names)
    assert "probe_decoder.log_rho_bias" in charge_names
    assert not any("color_classifier" in name for name in charge_names)


def test_density_head_policy_selects_charge3net_bias_and_readout_only() -> None:
    names = _trainable_names(_Charge3NetLike(), "density_head")
    assert names == {
        "probe_decoder.density_readout.weight",
        "probe_decoder.log_rho_bias",
    }


def test_color_policy_still_disables_density_and_gradient_losses() -> None:
    model = _Charge3NetLike()
    cfg = {
        "loss": {
            "w_rho": 50.0,
            "w_grad": 0.3,
            "compute_probe_grad": True,
            "phase1_end": 10,
            "phase2_end": 40,
        },
        "trainable": {"policy": "color_head"},
    }
    apply_trainable_policy(model, cfg, rank=1)
    names = {name for name, param in model.named_parameters() if param.requires_grad}
    assert names == {
        "probe_decoder.color_classifier.weight",
        "probe_decoder.color_classifier.bias",
    }
    assert cfg["loss"]["w_rho"] == 0.0
    assert cfg["loss"]["w_grad"] == 0.0
    assert cfg["loss"]["compute_probe_grad"] is False
