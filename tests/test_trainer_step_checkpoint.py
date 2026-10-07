from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from src.trainer import Trainer


class _DisabledScaler:
    @staticmethod
    def is_enabled() -> bool:
        return False


def _trainer(tmp_path: Path, *, step: int, interval: int) -> Trainer:
    trainer = Trainer.__new__(Trainer)
    module = nn.Linear(2, 1)
    trainer.model = SimpleNamespace(module=module)
    trainer.optimizer = torch.optim.Adam(module.parameters(), lr=1.0e-3)
    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(
        trainer.optimizer, lambda _: 1.0
    )
    trainer.criterion = nn.MSELoss()
    trainer.amp_grad_scaler = _DisabledScaler()
    trainer.local_rank = 0
    trainer.global_rank = 0
    trainer.current_epoch = 3
    trainer.step = step
    trainer.checkpoint_steps = interval
    trainer.latest_checkpoint_path = tmp_path / "checkpoint_latest.pt"
    trainer.checkpoint_path = tmp_path / "checkpoint.pt"
    trainer.best_nmape = 0.25
    trainer.best_model_select_score = 0.5
    trainer.model_select_metric = Trainer.DEFAULT_MODEL_SELECT_METRIC
    trainer.model_select_mode = Trainer.DEFAULT_MODEL_SELECT_MODE
    return trainer


def test_step_checkpoint_marks_current_epoch_incomplete(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path, step=1500, interval=300)

    assert trainer._save_step_checkpoint_if_due() is True
    checkpoint = torch.load(
        trainer.latest_checkpoint_path, map_location="cpu", weights_only=False
    )
    assert checkpoint["step"] == 1500
    assert checkpoint["epoch"] == 3
    assert checkpoint["epochs_completed"] == 3
    assert checkpoint["next_epoch"] == 3
    assert Trainer._checkpoint_next_epoch(checkpoint) == 3


def test_step_checkpoint_only_saves_on_interval(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path, step=1499, interval=300)

    assert trainer._save_step_checkpoint_if_due() is False
    assert not trainer.latest_checkpoint_path.exists()


def test_zero_step_checkpoint_interval_disables_rolling_save(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path, step=1500, interval=0)

    assert trainer._save_step_checkpoint_if_due() is False
    assert not trainer.latest_checkpoint_path.exists()
