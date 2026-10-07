from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from src.models.loss import QMFieldMultiTaskLoss
from src.models.qmmm_field import PhysicalFieldEmbedding, QMMMFieldFeatures
from src.models.scheduler import PowerDecayScheduler
from src.train_qmmm import (
    build_model,
    load_config_file,
    model_state_sha256,
    prepare_training_config,
    strict_load_initialization_checkpoint,
)
from src.trainer import Trainer


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ROOT = PROJECT_ROOT / "experiments/painn_physical_embedding_ablation"


def field_input(mm_position=(2.0, 0.0, 0.0), charge=1.0):
    return {
        "atom_xyz": torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]),
        "num_nodes": torch.tensor([2]),
        "mm_positions": torch.tensor([[mm_position]], dtype=torch.float32),
        "mm_charges": torch.tensor([[charge]], dtype=torch.float32),
        "num_mm_atoms": torch.tensor([1]),
    }


def make_features(input_mode="full", transform_mode="asinh_rescaled"):
    return QMMMFieldFeatures(
        field_input_mode=input_mode,
        field_transform_mode=transform_mode,
        field_center_mode="qm_mean",
        field_v_scale=10.0,
        field_e_scale=1.0,
        field_feature_clip=6.0,
        use_potential_gauge_residual=True,
    )


def test_full_asinh_regression_matches_preexisting_formula():
    module = make_features("full", "asinh_rescaled")
    inputs = field_input()
    raw_v, raw_e = module._compute_mm_physics(inputs)
    ref_system = module._qm_potential_reference(raw_v, inputs["num_nodes"])
    ref_flat = module._repeat_reference(ref_system, inputs["num_nodes"])
    expected_v = 10.0 * torch.clamp(torch.asinh((raw_v - ref_flat) / 10.0), -6.0, 6.0)
    raw_norm = torch.linalg.norm(raw_e, dim=-1, keepdim=True)
    expected_norm = torch.clamp(torch.asinh(raw_norm), -6.0, 6.0)
    expected_e = raw_e * (expected_norm / raw_norm.clamp_min(1.0e-12))
    expected_gauge = 10.0 * torch.clamp(torch.asinh(ref_flat / 10.0), -6.0, 6.0)
    actual_v, actual_e, actual_gauge = module(inputs)
    torch.testing.assert_close(actual_v, expected_v, rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual_e, expected_e, rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual_gauge, expected_gauge, rtol=0.0, atol=0.0)


def test_field_modes_preserve_state_dict_structure_and_init_hash():
    config_path = EXPERIMENT_ROOT / "configs/runs/full_seed42.yaml"
    base = prepare_training_config(load_config_file(config_path))
    models = {}
    for input_mode in ("full", "qm_only", "potential_only"):
        cfg = copy.deepcopy(base)
        cfg["model"]["qmmm_field"]["field_input_mode"] = input_mode
        cfg["model"]["deepdft_painn"]["field_input_mode"] = input_mode
        torch.manual_seed(918)
        model = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
        models[input_mode] = model
    reference = next(iter(models.values()))
    reference_keys = tuple(reference.state_dict())
    reference_count = sum(parameter.numel() for parameter in reference.parameters())
    reference_hash = model_state_sha256(reference.state_dict())
    for model in models.values():
        assert tuple(model.state_dict()) == reference_keys
        assert sum(parameter.numel() for parameter in model.parameters()) == reference_count
        assert model_state_sha256(model.state_dict()) == reference_hash


def test_qm_only_is_invariant_to_mm_environment_and_full_responds():
    first = field_input((2.0, 0.0, 0.0), 1.0)
    second = field_input((4.0, 1.0, 0.0), -0.7)
    qm_only = make_features("qm_only")
    full = make_features("full")
    q_a = qm_only(first)
    q_b = qm_only(second)
    for left, right in zip(q_a, q_b):
        torch.testing.assert_close(left, right, rtol=0.0, atol=0.0)
        assert torch.count_nonzero(left) == 0
    f_a = full(first)
    f_b = full(second)
    assert not torch.allclose(f_a[0], f_b[0])
    embedding = PhysicalFieldEmbedding(hidden_size=8, use_potential_gauge_residual=True)
    _, vector_a = embedding(torch.tensor([6, 8]), f_a[0], f_a[1], f_a[2])
    _, vector_b = embedding(torch.tensor([6, 8]), f_b[0], f_b[1], f_b[2])
    assert not torch.allclose(vector_a, vector_b)


def test_potential_only_strictly_zeroes_e_but_keeps_v_and_gauge():
    value, field, gauge = make_features("potential_only")(field_input())
    assert torch.count_nonzero(field) == 0
    assert torch.count_nonzero(value) > 0
    assert torch.count_nonzero(gauge) > 0


def test_router_is_enabled_and_lock_hash_matches():
    import hashlib
    import json

    router = PROJECT_ROOT / "experiments/element_routed_safety_valve/manifests/router_config.json"
    proatoms = PROJECT_ROOT / "experiments/element_routed_safety_valve/artifacts/method_matched_proatoms.json"
    assert json.loads(router.read_text(encoding="utf-8"))["enabled"] is True
    assert hashlib.sha256(router.read_bytes()).hexdigest() == "d7dcb38035753187cacbd6619bb992b3186752f8bf61c01cdd5bf6e4013e9a7d"
    assert hashlib.sha256(proatoms.read_bytes()).hexdigest() == "88db66c0b9997d70f915aa69f588b3863f1841aac42b453cb97d6363a69c7a9a"


def test_strict_initial_checkpoint_reload(tmp_path):
    cfg = prepare_training_config(
        load_config_file(EXPERIMENT_ROOT / "configs/runs/full_seed42.yaml")
    )
    torch.manual_seed(77)
    source = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
    state = {key: value.detach().cpu().clone() for key, value in source.state_dict().items()}
    state_hash = model_state_sha256(state)
    path = tmp_path / "init.pt"
    torch.save({"model": state, "state_dict_sha256": state_hash}, path)
    torch.manual_seed(99)
    target = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
    assert strict_load_initialization_checkpoint(target, path) == state_hash
    assert model_state_sha256(target.state_dict()) == state_hash


def test_density_only_loss_has_no_auxiliary_keys_or_coordinate_derivatives(monkeypatch):
    criterion = QMFieldMultiTaskLoss(
        w_rho=1.0,
        w_sign=0.0,
        w_grad=0.0,
        density_only=True,
    )
    probe_xyz = torch.randn(1, 4, 3, requires_grad=False)
    scale = torch.nn.Parameter(torch.tensor(1.0))
    prediction = scale * probe_xyz[..., 0]
    target = torch.exp(torch.zeros_like(prediction))

    def forbidden(*args, **kwargs):
        raise AssertionError("spatial autograd is forbidden in density-only mode")

    monkeypatch.setattr(torch.autograd, "grad", forbidden)
    result = criterion(
        prediction,
        None,
        target,
        input_dict={"probe_xyz": probe_xyz},
        as_dict=True,
    )
    result["loss"].backward()
    assert probe_xyz.requires_grad is False
    joined = " ".join(result).lower() + " " + repr(criterion).lower()
    assert "sign" not in joined
    assert "grad" not in joined
    assert "color" not in joined
    assert "phase" not in joined


class _TinyDensityModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.1))

    def forward(self, batch, compute_color=False):
        assert compute_color is False
        assert batch["probe_xyz"].requires_grad is False
        return {"log_rho": self.scale * batch["probe_xyz"][..., 0]}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA smoke")
def test_density_only_trainer_step_forbids_spatial_autograd(monkeypatch, tmp_path):
    model = _TinyDensityModel()
    criterion = QMFieldMultiTaskLoss(
        w_rho=1.0,
        w_sign=0.0,
        w_grad=0.0,
        density_only=True,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    scheduler = PowerDecayScheduler(optimizer, alpha=0.0, beta=1.0)
    batch = {
        "probe_xyz": torch.randn(1, 4, 3),
        "probe_target": torch.ones(1, 4),
        "num_nodes": torch.tensor([1]),
        "num_mm_atoms": torch.tensor([0]),
        "num_probes": torch.tensor([4]),
        "num_probe_edges": torch.tensor([0]),
    }

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected torch.autograd.grad")

    monkeypatch.setattr(torch.autograd, "grad", forbidden)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        log_dir=str(tmp_path),
        gpu_id=0,
        global_rank=0,
        compute_probe_grad=False,
        use_ddp=False,
        density_only=True,
        require_zero_skips=True,
        max_steps=1,
        validation_interval_epochs=1,
    )
    trainer.fit([batch, batch], [], epochs=1)
    assert trainer.step == 1
    assert trainer._attempted_batches == 1
    assert trainer._successful_optimizer_steps == 1
    assert (tmp_path / "checkpoint_latest.pt").exists()
    assert (tmp_path / "checkpoint_final.pt").exists()
