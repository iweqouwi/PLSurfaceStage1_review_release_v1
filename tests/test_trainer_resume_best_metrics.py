from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from src.trainer import Trainer


class _DisabledScaler:
    @staticmethod
    def is_enabled() -> bool:
        return False


def _trainer(resume_config: dict) -> Trainer:
    trainer = Trainer.__new__(Trainer)
    trainer.local_rank = 0
    trainer.global_rank = 0
    trainer.model = nn.Linear(2, 1)
    trainer.optimizer = torch.optim.Adam(trainer.model.parameters(), lr=1.0e-3)
    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(
        trainer.optimizer,
        lambda _: 1.0,
    )
    trainer.criterion = nn.MSELoss()
    trainer.amp_grad_scaler = _DisabledScaler()
    trainer.resume_config = resume_config
    trainer.model_select_metric = Trainer.DEFAULT_MODEL_SELECT_METRIC
    trainer.model_select_mode = Trainer.DEFAULT_MODEL_SELECT_MODE
    trainer.model_select_min_delta = 0.0
    trainer.best_nmape = float("inf")
    trainer.best_model_select_score = float("inf")
    trainer.start_epoch = 0
    trainer.step = 0
    return trainer


def _checkpoint(trainer: Trainer) -> dict:
    return {
        "epoch": 4,
        "epochs_completed": 5,
        "next_epoch": 5,
        "step": 123,
        "model": copy.deepcopy(trainer.model.state_dict()),
        "best_nmape": 0.25,
        "best_model_select_score": 0.5,
        "model_select_version": Trainer.MODEL_SELECT_VERSION,
        "model_select_metric": Trainer.DEFAULT_MODEL_SELECT_METRIC,
        "model_select_mode": Trainer.DEFAULT_MODEL_SELECT_MODE,
    }


def _load(monkeypatch: pytest.MonkeyPatch, trainer: Trainer) -> None:
    checkpoint = _checkpoint(trainer)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: checkpoint)
    trainer._load_checkpoint("unused.pt")


def test_reset_step_defaults_to_fresh_best_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = _trainer(
        {
            "load_optimizer": False,
            "load_scheduler": False,
            "load_criterion": False,
            "inherit_optimizer_lr": False,
            "reset_step": True,
        }
    )
    _load(monkeypatch, trainer)
    assert trainer.start_epoch == 0
    assert trainer.step == 0
    assert trainer.best_nmape == float("inf")
    assert trainer.best_model_select_score == float("inf")


def test_continuation_defaults_to_inheriting_best_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer = _trainer(
        {
            "load_optimizer": False,
            "load_scheduler": False,
            "load_criterion": False,
            "inherit_optimizer_lr": False,
            "reset_step": False,
        }
    )
    _load(monkeypatch, trainer)
    assert trainer.start_epoch == 5
    assert trainer.step == 123
    assert trainer.best_nmape == pytest.approx(0.25)
    assert trainer.best_model_select_score == pytest.approx(0.5)


def test_explicit_flag_can_reset_best_without_resetting_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer = _trainer(
        {
            "load_optimizer": False,
            "load_scheduler": False,
            "load_criterion": False,
            "inherit_optimizer_lr": False,
            "reset_step": False,
            "inherit_best_metrics": False,
        }
    )
    _load(monkeypatch, trainer)
    assert trainer.start_epoch == 5
    assert trainer.step == 123
    assert trainer.best_nmape == float("inf")
    assert trainer.best_model_select_score == float("inf")
