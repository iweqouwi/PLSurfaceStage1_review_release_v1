"""
DDP 训练循环与验证逻辑实现。

具体功能：
  1. 管理模型、优化器、学习率调度器和 QMFieldMultiTaskLoss 的训练步执行。
  2. 支持单机多卡 DistributedDataParallel，按 local_rank 把模型和 loss 放到对应 GPU。
  3. 在需要 L_grad 时，对探针坐标 probe_xyz 计算 autograd 空间梯度。
  4. 提供显存保护逻辑，包括 activation checkpointing、OOM 清理、梯度裁剪和异常 batch 跳过。
  5. 在验证阶段统计 rho、grad、RDG 和 color 分类指标。

重要约定：
  - 本文件不是命令行入口；训练入口在 src/train_qmmm.py。
  - soft_sl2rho = color * rho 只用于推理/可视化，不在 Trainer 中作为独立 loss。
"""

import os
from pathlib import Path
import contextlib
import logging
import time
import shutil
import gc
import sys
import types
import uuid

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP

if not hasattr(np, "bool8"):
    np.bool8 = np.bool_
sys.modules.setdefault("tensorboard.compat.notf", types.ModuleType("tensorboard.compat.notf"))

from torch.utils.tensorboard import SummaryWriter

from .models.deepdft_painn import DeepDFTPainnModel
from .models.loss import QMFieldMultiTaskLoss
from .data.layer import pad_and_stack

class Trainer:
    # v2 uses the numerically stable two-sided soft log-rho bound.  Bump the
    # version so a checkpoint selected with the former FP32-cancellation-prone
    # metric cannot carry its incomparable best score into a resumed run.
    MODEL_SELECT_VERSION = "density_nmape_split_v2_stable_bound"
    DEFAULT_MODEL_SELECT_METRIC = "val/ModelSelectScore"
    DEFAULT_MODEL_SELECT_MODE = "min"

    def __init__(
        self,
        model,
        optimizer,
        scheduler,
        criterion,
        log_dir: str,
        gpu_id: int,
        global_rank: int,
        load_checkpoint_path=None,
        log_steps=50,
        checkpoint_steps: int = 0,
        compute_probe_grad: bool = False,
        checkpoint_atom_threshold: int = 120,
        checkpoint_mm_threshold:   int = 600,
        activation_checkpoint: bool = True,
        max_train_mm_atoms: int = None,
        max_train_probe_edges: int = None,
        max_train_probes: int = None,
        val_probe_micro_batch: int = 0,
        cuda_sync_debug: bool = False,
        grad_clip_norm: float = 10.0,
        gnorm_spike_skip_threshold: float = 1000.0,
        gnorm_debug_threshold: float = None,
        checkpoint_probe_edge_threshold: int = None,
        debug_spike_stats: bool = False,
        debug_max_events: int = 20,
        resume_config: dict = None,
        validation_config: dict = None,
        use_ddp: bool = True,
        amp_precision: str = "fp32",
        amp_loss_policy: str = "fp32_loss",
        amp_grad_scaler_config: dict = None,
        density_only: bool = False,
        require_zero_skips: bool = False,
        validation_interval_epochs: int = 1,
        initialization_state_hash: str = None,
        max_steps: int = None,
    ):
        """
        Args:
            model               : 待训练的模型。
            optimizer           : 优化器。
            scheduler           : 学习率调度器。
            criterion           : 损失函数（QMFieldMultiTaskLoss）。
            log_dir             : TensorBoard / checkpoint 保存目录。
            gpu_id              : 本进程对应的逻辑 GPU 编号（0 到 nprocs-1）。
            global_rank         : 跨节点全局 rank。
            load_checkpoint_path: 断点续训路径，None 表示从头开始。
            log_steps           : 每隔多少步打印一次 train/loss。
            checkpoint_steps    : 每隔多少个成功的 optimizer step 原子保存一次
                                  checkpoint_latest.pt；0 表示只按 epoch 保存。
            compute_probe_grad  : 是否在前向传播后通过 autograd 计算探针坐标梯度
                                  并传入联合损失函数（QMFieldMultiTaskLoss 的 L_∇ρ 分项）。
                                  注意：启用会增加约 30~50% 的显存占用（保留前向计算图）。
            checkpoint_atom_threshold : QM 原子数（单个样本）超过该阈值时启用
                                        atom_encoder activation checkpointing。
            checkpoint_mm_threshold   : 仅在线计算 V/E 时作为额外保护；若 batch
                                        已含预计算 V/E，则 MM 原子数不再触发
                                        checkpoint。
        """
        self.local_rank  = gpu_id
        self.global_rank = global_rank
        self.model       = model.to(self.local_rank)
        self.optimizer   = optimizer
        self.scheduler   = scheduler
        self.amp_precision = self._normalize_amp_precision(amp_precision)
        self.amp_loss_policy = str(amp_loss_policy or "fp32_loss").lower()
        if self.amp_loss_policy not in {"fp32_loss", "autocast_loss"}:
            raise ValueError("amp_loss_policy must be 'fp32_loss' or 'autocast_loss'")
        self.amp_dtype = self._amp_dtype_from_precision(self.amp_precision)
        self.amp_enabled = self.amp_dtype is not None
        self.amp_loss_fp32 = self.amp_enabled and self.amp_loss_policy == "fp32_loss"
        scaler_cfg = amp_grad_scaler_config or {}
        self.amp_grad_scaler = self._build_amp_grad_scaler(scaler_cfg)

        # 将损失函数移至 GPU。
        self.criterion = criterion.to(self.local_rank)

        self.density_only = bool(density_only)
        self.require_zero_skips = bool(require_zero_skips)
        self.validation_interval_epochs = max(
            1, int(validation_interval_epochs or 1)
        )
        self.initialization_state_hash = (
            None if initialization_state_hash is None
            else str(initialization_state_hash)
        )
        self.max_steps = None if max_steps is None else int(max_steps)
        if self.max_steps is not None and self.max_steps <= 0:
            raise ValueError("max_steps must be positive when provided")
        if self.density_only and bool(compute_probe_grad):
            raise ValueError(
                "density_only Trainer cannot enable probe-coordinate derivatives"
            )
        if self.density_only and not bool(getattr(criterion, "density_only", False)):
            raise ValueError(
                "density_only Trainer requires a density_only criterion"
            )

        # 是否需要对探针坐标求导（用于梯度联合监督损失）
        self.compute_probe_grad = False if self.density_only else bool(compute_probe_grad)
        validation_config = validation_config or {}
        if self.density_only:
            if bool(validation_config.get("grad_metrics", False)):
                raise ValueError("density_only validation cannot enable derivative metrics")
            if bool(
                validation_config.get(
                    "color_metrics",
                    validation_config.get("sign_metrics", False),
                )
            ):
                raise ValueError("density_only validation cannot enable auxiliary metrics")
            self.validate_grad_metrics = False
            self.validate_color_metrics = False
        else:
            validate_grad_metrics_cfg = validation_config.get("grad_metrics", None)
            default_validate_grad_metrics = bool(
                compute_probe_grad
                or getattr(criterion, "w_grad", 0.0) > 0.0
            )
            self.validate_grad_metrics = (
                default_validate_grad_metrics
                if validate_grad_metrics_cfg is None
                else bool(validate_grad_metrics_cfg)
            )
            # 只在显式配置时验证 sign/color head。主干选模默认跳过该分支，
            # 避免随机初始化或可重训的 color head 影响验证耗时和 checkpoint 选择。
            self.validate_color_metrics = bool(
                validation_config.get(
                    "color_metrics",
                    validation_config.get("sign_metrics", False),
                )
            )
        self.model_select_metric = str(
            validation_config.get(
                "model_select_metric",
                self.DEFAULT_MODEL_SELECT_METRIC,
            )
        ).strip()
        if not self.model_select_metric:
            raise ValueError("validation.model_select_metric 不能为空")
        self.model_select_mode = str(
            validation_config.get(
                "model_select_mode",
                self.DEFAULT_MODEL_SELECT_MODE,
            )
        ).strip().lower()
        if self.model_select_mode not in {"min", "max"}:
            raise ValueError("validation.model_select_mode 只能是 min 或 max")
        # Fixed validation probes remove sampling drift, but GPU reductions can
        # still differ at roughly the last printed decimal.  Require a real
        # improvement before replacing the best checkpoint.
        self.model_select_min_delta = max(
            0.0,
            float(validation_config.get("model_select_min_delta", 0.0)),
        )
        # A bounded inference metric can look healthy even when the raw model
        # output has started to diverge. These gates keep an unsafe checkpoint
        # as ``latest`` for diagnosis but prevent it from replacing safe best.
        self.model_select_max_raw_gt7 = validation_config.get(
            "model_select_max_raw_gt7"
        )
        self.model_select_max_raw_nonfinite = validation_config.get(
            "model_select_max_raw_nonfinite"
        )

        # 课程调度阶段边界（用于日志输出，从 criterion 中提取）
        if self.density_only:
            self._phase1_end = 0
            self._phase2_end = 0
            self._phase_notified = {}
        elif isinstance(criterion, QMFieldMultiTaskLoss):
            self._phase1_end = criterion.phase1_end
            self._phase2_end = criterion.phase2_end
            self._phase_notified = {2: False, 3: False}
        else:
            self._phase1_end = 0
            self._phase2_end = 0
            self._phase_notified = {2: False, 3: False}

        # 动态 activation checkpointing 阈值：
        # 当 batch 中任意样本的 QM 或 MM 原子数超过对应阈值时，
        # 同时开启 DeepDFTAtomEncoder 和 DeepDFTProbeReadout 的 checkpoint。
        # 对本项目而言 probe readout 往往是显存大头，只保护 atom encoder 不够。
        self.checkpoint_atom_threshold = (
            120 if checkpoint_atom_threshold is None else int(checkpoint_atom_threshold)
        )
        self.checkpoint_mm_threshold = (
            600 if checkpoint_mm_threshold is None else int(checkpoint_mm_threshold)
        )
        self.activation_checkpoint = bool(activation_checkpoint)
        self.max_train_mm_atoms = None if max_train_mm_atoms is None else int(max_train_mm_atoms)
        self.max_train_probe_edges = None if max_train_probe_edges is None else int(max_train_probe_edges)
        self.max_train_probes = None if max_train_probes is None else int(max_train_probes)
        self.val_probe_micro_batch = max(0, int(val_probe_micro_batch or 0))
        self.cuda_sync_debug = bool(cuda_sync_debug)
        self.grad_clip_norm = None if grad_clip_norm is None else float(grad_clip_norm)
        self.gnorm_spike_skip_threshold = (
            None
            if gnorm_spike_skip_threshold is None
            else float(gnorm_spike_skip_threshold)
        )
        self.gnorm_debug_threshold = (
            None if gnorm_debug_threshold is None else float(gnorm_debug_threshold)
        )
        self.checkpoint_probe_edge_threshold = (
            None
            if checkpoint_probe_edge_threshold is None
            else int(checkpoint_probe_edge_threshold)
        )
        self.debug_spike_stats = bool(debug_spike_stats)
        self.debug_max_events = int(debug_max_events or 0)
        self._debug_events_logged = 0
        self.resume_config = resume_config or {}

        # OOM 跳过计数（用于 TensorBoard 监控数据质量）
        self._oom_skip_count = 0
        self._size_skip_count = 0
        self._nonfinite_skip_count = 0
        self._attempted_batches = 0
        self._successful_optimizer_steps = 0
        self._seen_systems = 0
        self._seen_probes = 0

        self.start_epoch = 0
        self.step = 0
        self.best_nmape = float("inf")
        self.best_model_select_score = self._initial_model_select_score()
        self._target_epochs = None

        if load_checkpoint_path is not None:
            assert Path(load_checkpoint_path).exists(), f"file {load_checkpoint_path} does not exist"
            print(f"Loading checkpoint {load_checkpoint_path}")
            self._load_checkpoint(load_checkpoint_path)
        self.current_epoch = int(self.start_epoch)

        self.log_dir = Path(log_dir)
        
        # 若在 SLURM 作业中运行，将作业号拼到日志目录，避免多任务覆盖。
        if "SLURM_JOB_ID" in os.environ:
            job_id = os.environ["SLURM_JOB_ID"]
            if "SLURM_ARRAY_TASK_ID" in os.environ:
                job_id += '_' + os.environ['SLURM_ARRAY_TASK_ID']
            self.log_dir = self.log_dir / job_id

        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_steps = log_steps
        self.checkpoint_steps = max(0, int(checkpoint_steps or 0))
        self.checkpoint_path = self.log_dir / "checkpoint.pt"
        self.latest_checkpoint_path = self.log_dir / "checkpoint_latest.pt"
        self.final_checkpoint_path = self.log_dir / "checkpoint_final.pt"

        if self.local_rank == 0 and self.global_rank == 0:
            # 只有 rank-0 负责 TensorBoard 和文本日志，避免多进程重复写入。
            self.tensorboard = SummaryWriter(self.log_dir)
            logging.basicConfig(
                level=logging.DEBUG,
                format="%(asctime)s [%(levelname)-5.5s]  %(message)s",
                handlers=[logging.FileHandler(self.log_dir / "log.txt"), logging.StreamHandler()],
            )

        self.use_ddp = bool(use_ddp)
        if self.use_ddp:
            # 关闭 DDP unused-parameter 图遍历；模型 forward 负责给暂未激活的分支
            # 挂零梯度依赖，避免课程阶段切换触发 unused-parameter 错误。
            self.model = DDP(self.model, device_ids=[self.local_rank], find_unused_parameters=False)

    def _resume_flag(self, name: str, default: bool) -> bool:
        return bool(self.resume_config.get(name, default))

    def _initial_model_select_score(self) -> float:
        return float("inf") if self.model_select_mode == "min" else -float("inf")

    def _model_select_improved(self, score: float) -> bool:
        if not np.isfinite(score):
            return False
        if self.model_select_mode == "min":
            return score < self.best_model_select_score - self.model_select_min_delta
        return score > self.best_model_select_score + self.model_select_min_delta

    def _inherit_optimizer_lrs(self, checkpoint) -> None:
        param_groups = checkpoint.get("optimizer", {}).get("param_groups", [])
        if not param_groups:
            return
        checkpoint_lrs = [group["lr"] for group in param_groups if "lr" in group]
        if not checkpoint_lrs:
            return
        if len(checkpoint_lrs) == len(self.optimizer.param_groups):
            for group, lr in zip(self.optimizer.param_groups, checkpoint_lrs):
                group["lr"] = lr
        else:
            for group in self.optimizer.param_groups:
                group["lr"] = checkpoint_lrs[0]

    def _patch_checkpoint_state_for_current_model(self, state_dict: dict) -> dict:
        target = self.model.module if hasattr(self.model, "module") else self.model
        current_state = target.state_dict()
        skip_tokens = tuple(
            str(token)
            for token in self.resume_config.get("skip_model_key_tokens", [])
            if str(token)
        )
        patched = {}
        skipped = []
        for key, value in state_dict.items():
            clean_key = key.replace("module.", "", 1) if key.startswith("module.") else key
            if skip_tokens and any(token in clean_key for token in skip_tokens):
                skipped.append(key)
                continue
            if clean_key not in current_state:
                skipped.append(key)
                continue
            if tuple(current_state[clean_key].shape) != tuple(value.shape):
                skipped.append(key)
                continue
            patched[clean_key] = value
        for key, value in current_state.items():
            if key.endswith("probe_decoder.log_rho_bias") and key not in patched:
                # Older TensorAwareProbeDecoder checkpoints had no effective
                # readout bias. Preserve their outputs when resuming.
                patched[key] = torch.zeros_like(value)
        self._checkpoint_shape_skipped = skipped
        return patched

    @staticmethod
    def _checkpoint_next_epoch(checkpoint: dict) -> int:
        if checkpoint.get("next_epoch") is not None:
            return int(checkpoint["next_epoch"])
        if checkpoint.get("epochs_completed") is not None:
            return int(checkpoint["epochs_completed"])
        # Older checkpoints stored the epoch index that had just been validated.
        return int(checkpoint.get("epoch", 0)) + 1

    def _load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=f"cuda:{self.local_rank}")
        if "pytorch-lightning_version" in checkpoint: return self._load_checkpoint_legacy(checkpoint)
        load_model = self._resume_flag("load_model", True)
        load_optimizer = self._resume_flag("load_optimizer", True)
        load_scheduler = self._resume_flag("load_scheduler", True)
        load_criterion = self._resume_flag("load_criterion", True)
        reset_step = self._resume_flag("reset_step", False)
        inherit_optimizer_lr = self._resume_flag("inherit_optimizer_lr", True)
        # A reset run is a transfer/warm start by default, so the source
        # dataset's validation optimum is not comparable with the new run.
        # Ordinary continuation (reset_step=false) keeps the historical best.
        # The explicit flag is available for unusual workflows that need to
        # override either default.
        inherit_best_metrics = self._resume_flag(
            "inherit_best_metrics",
            not reset_step,
        )

        # 新版 QMMM field adapter 在旧 checkpoint 中不存在；strict=False 允许
        # 主干/读出头权重正常 warm start，新增 adapter 保持其零输出初始化。
        # missing/unexpected keys 会打印出来，避免真正的结构错配被静默吞掉。
        if load_model:
            model_state = self._patch_checkpoint_state_for_current_model(checkpoint["model"])
            target = self.model.module if hasattr(self.model, "module") else self.model
            missing, unexpected = target.load_state_dict(model_state, strict=False)
            if missing or unexpected:
                print(
                    "[checkpoint] partial model load: "
                    f"missing={len(missing)} unexpected={len(unexpected)}"
                )
                if missing:
                    print("[checkpoint] missing keys:", missing)
                if unexpected:
                    print("[checkpoint] unexpected keys:", unexpected)
            skipped = getattr(self, "_checkpoint_shape_skipped", [])
            if skipped:
                print(f"[checkpoint] skipped incompatible model keys: {skipped}")
            if self.local_rank == 0 and self.global_rank == 0:
                print(
                    "[checkpoint] model load audit: "
                    f"matched={len(model_state)}/{len(target.state_dict())} "
                    f"missing={len(missing)} unexpected={len(unexpected)} "
                    f"skipped={len(skipped)}"
                )
        optimizer_loaded = False
        if load_optimizer and "optimizer" in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
                optimizer_loaded = True
            except ValueError as exc:
                if self.local_rank == 0 and self.global_rank == 0:
                    print(
                        "[checkpoint] optimizer state is incompatible with the "
                        "current parameter set; keeping model weights and "
                        f"reinitializing optimizer state. reason: {exc}"
                    )
                if inherit_optimizer_lr:
                    self._inherit_optimizer_lrs(checkpoint)
        elif not load_optimizer and inherit_optimizer_lr:
            self._inherit_optimizer_lrs(checkpoint)
        if load_scheduler and "scheduler" in checkpoint and optimizer_loaded:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        elif load_scheduler and "scheduler" in checkpoint and not optimizer_loaded:
            self.scheduler.last_epoch = int(checkpoint.get("step", 0))
        elif load_scheduler and "scheduler" not in checkpoint:
            # 早期 checkpoint 可能没有 scheduler 状态。这里不改动 checkpoint 中
            # 已恢复的 optimizer 学习率，只同步后续 scheduler 的步数。
            self.scheduler.last_epoch = int(checkpoint.get("step", 0))
        if load_criterion and "criterion" in checkpoint:
            self.criterion.load_state_dict(checkpoint["criterion"], strict=False)
        if (
            self.amp_grad_scaler.is_enabled()
            and checkpoint.get("amp_grad_scaler") is not None
        ):
            self.amp_grad_scaler.load_state_dict(checkpoint["amp_grad_scaler"])
        if reset_step:
            self.start_epoch = 0
            self.step = 0
        else:
            self.start_epoch = self._checkpoint_next_epoch(checkpoint)
            self.step = checkpoint["step"]
        counters = checkpoint.get("training_counters", {})
        if isinstance(counters, dict) and not reset_step:
            self._attempted_batches = int(
                counters.get("attempted_batches", getattr(self, "_attempted_batches", 0))
            )
            self._successful_optimizer_steps = int(
                counters.get(
                    "successful_optimizer_steps",
                    getattr(self, "_successful_optimizer_steps", 0),
                )
            )
            self._seen_systems = int(
                counters.get("seen_systems", getattr(self, "_seen_systems", 0))
            )
            self._seen_probes = int(
                counters.get("seen_probes", getattr(self, "_seen_probes", 0))
            )
            self._oom_skip_count = int(
                counters.get("oom_skips", getattr(self, "_oom_skip_count", 0))
            )
            self._size_skip_count = int(
                counters.get("size_skips", getattr(self, "_size_skip_count", 0))
            )
            self._nonfinite_skip_count = int(
                counters.get(
                    "nonfinite_skips", getattr(self, "_nonfinite_skip_count", 0)
                )
            )
        if inherit_best_metrics:
            self.best_nmape = checkpoint.get("best_nmape", self.best_nmape)
        else:
            self.best_nmape = float("inf")
        checkpoint_select_version = checkpoint.get("model_select_version")
        # Checkpoints written before configurable selection implicitly used the
        # density metric in minimization mode.  Treat that legacy metadata as
        # the default so ordinary density resumes remain backward compatible,
        # while a color-head warm start cannot inherit the incomparable density
        # best score.
        checkpoint_select_metric = checkpoint.get(
            "model_select_metric",
            self.DEFAULT_MODEL_SELECT_METRIC,
        )
        checkpoint_select_mode = checkpoint.get(
            "model_select_mode",
            self.DEFAULT_MODEL_SELECT_MODE,
        )
        checkpoint_selection_matches = (
            checkpoint_select_version == self.MODEL_SELECT_VERSION
            and checkpoint_select_metric == self.model_select_metric
            and checkpoint_select_mode == self.model_select_mode
        )
        inherit_model_select_best = (
            inherit_best_metrics and checkpoint_selection_matches
        )
        if inherit_model_select_best:
            self.best_model_select_score = checkpoint.get(
                "best_model_select_score",
                self.best_model_select_score,
            )
        else:
            # Selection formulas, metrics, and directions are not comparable.
            # Rebuild the best checkpoint under the current selection policy.
            self.best_model_select_score = self._initial_model_select_score()

        if self.local_rank == 0 and self.global_rank == 0:
            lrs = [group["lr"] for group in self.optimizer.param_groups]
            print(
                "[checkpoint] resume policy: "
                f"model={load_model} criterion={load_criterion} "
                f"optimizer={load_optimizer} scheduler={load_scheduler} "
                f"inherit_optimizer_lr={inherit_optimizer_lr} "
                f"reset_step={reset_step} "
                f"inherit_best_metrics={inherit_best_metrics} "
                f"start_epoch={self.start_epoch} step={self.step} lr={lrs} "
                f"model_select_version={checkpoint_select_version!r}->{self.MODEL_SELECT_VERSION!r} "
                f"model_select={checkpoint_select_metric!r}/{checkpoint_select_mode!r}"
                f"->{self.model_select_metric!r}/{self.model_select_mode!r} "
                f"inherit_best={inherit_model_select_best}"
            )

    def _load_checkpoint_legacy(self, checkpoint):
        # 兼容旧版 PyTorch Lightning checkpoint 格式。
        self.model.load_state_dict({k.replace("network.", ""): v for k, v in checkpoint["state_dict"].items()})
        self.optimizer.load_state_dict(checkpoint["optimizer_states"][0])
        self.scheduler.load_state_dict(checkpoint["lr_schedulers"][0])
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.step = checkpoint["global_step"]

    def _save_checkpoint(self, epoch, path=None, epochs_completed=None):
        path = self.checkpoint_path if path is None else Path(path)
        epoch = int(epoch)
        if epochs_completed is None:
            epochs_completed = epoch + 1
        epochs_completed = int(epochs_completed)
        model_for_save = self.model.module if hasattr(self.model, "module") else self.model
        checkpoint = {
            "epoch": epoch,
            "epochs_completed": epochs_completed,
            "next_epoch": epochs_completed,
            "step": self.step,
            "model": model_for_save.state_dict(),
            "criterion": self.criterion.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "amp_grad_scaler": (
                self.amp_grad_scaler.state_dict()
                if self.amp_grad_scaler.is_enabled()
                else None
            ),
            "best_nmape": self.best_nmape,
            "best_model_select_score": self.best_model_select_score,
            "model_select_version": self.MODEL_SELECT_VERSION,
            "model_select_metric": self.model_select_metric,
            "model_select_mode": self.model_select_mode,
            "density_only": bool(getattr(self, "density_only", False)),
            "initialization_state_hash": getattr(
                self, "initialization_state_hash", None
            ),
            "training_counters": {
                "attempted_batches": getattr(self, "_attempted_batches", 0),
                "successful_optimizer_steps": getattr(
                    self, "_successful_optimizer_steps", 0
                ),
                "seen_systems": getattr(self, "_seen_systems", 0),
                "seen_probes": getattr(self, "_seen_probes", 0),
                "oom_skips": getattr(self, "_oom_skip_count", 0),
                "size_skips": getattr(self, "_size_skip_count", 0),
                "nonfinite_skips": getattr(self, "_nonfinite_skip_count", 0),
            },
        }
        # The long-run monitor reads checkpoint_latest.pt while training is
        # active. Write to a sibling and rename atomically so it never observes
        # a half-written zip archive after a normal save or process failure.
        temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def _save_step_checkpoint_if_due(self):
        """Save a restartable snapshot at the configured optimizer-step interval.

        A step snapshot is taken before the current epoch has completed, so its
        ``next_epoch``/``epochs_completed`` fields deliberately point to the
        *current* epoch.  On recovery the epoch is replayed from its beginning;
        marking it as complete would silently omit the unprocessed batches.
        All ranks wait after rank 0 finishes the atomic rename so no worker can
        run ahead while the writer serializes optimizer state.
        """
        interval = int(getattr(self, "checkpoint_steps", 0) or 0)
        if interval <= 0 or self.step <= 0 or self.step % interval != 0:
            return False

        if self.local_rank == 0 and self.global_rank == 0:
            self._save_checkpoint(
                self.current_epoch,
                self.latest_checkpoint_path,
                epochs_completed=self.current_epoch,
            )
            logging.info(
                f"epoch: {self.current_epoch} step: {self.step} "
                f"已按 {interval}-step 间隔自动保存 checkpoint_latest.pt "
                "(当前 epoch 尚未完成，恢复时将重放本 epoch)"
            )
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        return True

    @staticmethod
    def _normalize_amp_precision(precision: str) -> str:
        value = str(precision or "fp32").strip().lower()
        aliases = {
            "false": "fp32",
            "off": "fp32",
            "none": "fp32",
            "float32": "fp32",
            "32": "fp32",
            "bfloat16": "bf16",
            "float16": "fp16",
            "half": "fp16",
            "16": "fp16",
        }
        value = aliases.get(value, value)
        if value not in {"fp32", "bf16", "fp16"}:
            raise ValueError("amp_precision must be one of: fp32, bf16, fp16")
        return value

    def _amp_dtype_from_precision(self, precision: str):
        if precision == "fp32":
            return None
        if precision == "bf16":
            if torch.cuda.is_available() and hasattr(torch.cuda, "is_bf16_supported"):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError("amp_precision=bf16 requested, but CUDA device reports no BF16 support")
            return torch.bfloat16
        if precision == "fp16":
            return torch.float16
        raise ValueError(f"unknown amp precision: {precision}")

    def _build_amp_grad_scaler(self, scaler_cfg: dict):
        enabled = self.amp_precision == "fp16"
        kwargs = {
            "enabled": enabled,
            "init_scale": float(scaler_cfg.get("init_scale", 65536.0)),
            "growth_factor": float(scaler_cfg.get("growth_factor", 2.0)),
            "backoff_factor": float(scaler_cfg.get("backoff_factor", 0.5)),
            "growth_interval": int(scaler_cfg.get("growth_interval", 2000)),
        }
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            return torch.amp.GradScaler("cuda", **kwargs)
        return torch.cuda.amp.GradScaler(**kwargs)

    def _amp_autocast(self, enabled: bool = True):
        if not (enabled and self.amp_enabled):
            return contextlib.nullcontext()
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=True)
        return torch.cuda.amp.autocast(dtype=self.amp_dtype, enabled=True)

    def _loss_autocast(self):
        return self._amp_autocast(enabled=(self.amp_enabled and not self.amp_loss_fp32))

    @staticmethod
    def _float_tensor_tree(value):
        if isinstance(value, torch.Tensor) and torch.is_floating_point(value):
            return value.float()
        if isinstance(value, dict):
            return {k: Trainer._float_tensor_tree(v) for k, v in value.items()}
        if isinstance(value, list):
            return [Trainer._float_tensor_tree(v) for v in value]
        if isinstance(value, tuple):
            return tuple(Trainer._float_tensor_tree(v) for v in value)
        return value

    def _prepare_amp_loss_inputs(self, pred_log_rho, pred_color, output):
        if not self.amp_loss_fp32:
            return pred_log_rho, pred_color, output
        pred_log_rho = pred_log_rho.float()
        pred_color = pred_color.float() if isinstance(pred_color, torch.Tensor) else pred_color
        output = self._float_tensor_tree(output) if isinstance(output, dict) else output
        return pred_log_rho, pred_color, output

    def _set_model_checkpoint(
        self,
        use_atom_ckpt: bool,
        use_probe_ckpt: bool = None,
    ) -> tuple[bool, bool]:
        """
        通过 DDP wrapper 设置 DeepDFT-PaiNN/Charge3Net 的 activation checkpointing 开关。

        Trainer 在每个 batch 前根据图规模动态切换此标志，无需重建模型。
        预计算 V/E 后，MM 原子数不再决定前向图规模，因此 atom/probe checkpoint
        分开控制：Phase 1 默认只按 QM/probe 图大小开启，避免无谓重计算改变
        与基准模型的训练路径。
        """
        if use_probe_ckpt is None:
            use_probe_ckpt = use_atom_ckpt
        underlying = self.model.module if hasattr(self.model, "module") else self.model
        atom_applied = False
        probe_applied = False
        for name in ("atom_encoder", "official_atom_model"):
            module = getattr(underlying, name, None)
            if module is not None and hasattr(module, "use_checkpoint"):
                module.use_checkpoint = bool(use_atom_ckpt)
                atom_applied = atom_applied or bool(use_atom_ckpt)
        for name in ("probe_readout", "probe_decoder"):
            module = getattr(underlying, name, None)
            if module is not None and hasattr(module, "use_checkpoint"):
                module.use_checkpoint = bool(use_probe_ckpt)
                probe_applied = probe_applied or bool(use_probe_ckpt)
        return atom_applied, probe_applied

    def _set_model_debug_stats(self, enabled: bool) -> None:
        underlying = self.model.module if hasattr(self.model, "module") else self.model
        if hasattr(underlying, "collect_debug_stats"):
            underlying.collect_debug_stats = bool(enabled)

    @staticmethod
    def _batch_uses_precomputed_field(batch) -> bool:
        field_valid = batch.get("qm_mm_field_valid")
        if isinstance(field_valid, torch.Tensor):
            return bool(field_valid.all().item())
        return False

    def _bound_log_rho_for_losses(self, pred_log_rho: torch.Tensor) -> torch.Tensor:
        bound_fn = getattr(self.criterion, "bound_log_rho", None)
        if callable(bound_fn):
            return bound_fn(pred_log_rho)
        return pred_log_rho

    def _needs_color_this_epoch(self) -> bool:
        """
        Phase 1 中 L_sign 权重为 0，sign head 不应参与前向和有限值检查。
        这样既节省显存，也避免一个未激活任务分支把密度训练误判为失败。
        """
        if self.density_only:
            return False
        if getattr(self.criterion, "w_sign", getattr(self.criterion, "w_color", 0.0)) <= 0.0:
            return False
        if isinstance(self.criterion, QMFieldMultiTaskLoss):
            return self.current_epoch >= self._phase1_end
        return True

    def _needs_color_probe_grad_this_epoch(self) -> bool:
        if not self._needs_color_this_epoch():
            return False
        underlying = self.model.module if hasattr(self.model, "module") else self.model
        return bool(getattr(underlying, "needs_probe_grad_for_color", False))

    @staticmethod
    def _brief_tensor_stats(name: str, value) -> dict:
        if not isinstance(value, torch.Tensor):
            return {}
        with torch.no_grad():
            x = value.detach()
            if x.numel() == 0:
                return {f"{name}.finite": 1.0, f"{name}.rms": 0.0}
            finite = torch.isfinite(x)
            stats = {f"{name}.finite": finite.float().mean().item()}
            if bool(finite.any().item()):
                vals = x[finite].float()
                stats.update({
                    f"{name}.min": vals.min().item(),
                    f"{name}.max": vals.max().item(),
                    f"{name}.mean": vals.mean().item(),
                    f"{name}.rms": torch.sqrt(torch.mean(vals * vals)).item(),
                })
            return stats

    def _log_debug_snapshot(self, reason: str, batch, output=None, loss_dict=None, total_norm=None) -> None:
        if (
            not self.debug_spike_stats
            or self.local_rank != 0
            or self.global_rank != 0
            or self._debug_events_logged >= self.debug_max_events
        ):
            return

        underlying = self.model.module if hasattr(self.model, "module") else self.model
        stats = {}
        stats.update({
            "step": float(self.step + 1),
            "max_qm": float(batch["num_nodes"].max().item()) if batch is not None else -1.0,
            "max_mm": float(batch["num_mm_atoms"].max().item()) if batch is not None else -1.0,
            "max_probes": float(batch["num_probes"].max().item()) if batch is not None else -1.0,
            "max_probe_edges": float(batch["num_probe_edges"].max().item()) if batch is not None else -1.0,
        })
        if total_norm is not None:
            stats["gnorm_preclip"] = float(total_norm.detach().item())
        if isinstance(output, dict):
            stats.update(self._brief_tensor_stats("pred_log_rho", output.get("log_rho")))
            stats.update(self._brief_tensor_stats("pred_color", output.get("color")))
        if isinstance(loss_dict, dict):
            loss = loss_dict.get("loss")
            if isinstance(loss, torch.Tensor):
                stats["loss"] = float(loss.detach().item())
        if hasattr(underlying, "last_debug_stats"):
            stats.update(getattr(underlying, "last_debug_stats"))

        def _fmt(k, v):
            if isinstance(v, float):
                return f"{k}={v:.4g}"
            return f"{k}={v}"

        logging.warning(
            "debug_snapshot reason=%s | %s",
            reason,
            " ".join(_fmt(k, v) for k, v in sorted(stats.items())),
        )
        self._debug_events_logged += 1

    def _is_oom_error(self, exc: BaseException) -> bool:
        """
        统一识别 CUDA OOM 及其常见变体。

        CUDA 异步执行时，显存不足不一定总以 torch.cuda.OutOfMemoryError 抛出；
        也可能在 cuBLAS/cuDNN/cuSOLVER 分配 workspace 时表现为 RuntimeError。
        这里使用类型判断加关键字匹配，保证 forward、autograd.grad、loss、
        backward、梯度裁剪各阶段都能进入同一套跳过逻辑。
        """
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
        msg = str(exc).lower()
        markers = (
            "out of memory",
            "cuda error: out of memory",
            "cublas_status_alloc_failed",
            "cusolver_status_alloc_failed",
            "cudnn_status_alloc_failed",
            "cuda runtime error",
            "failed to allocate",
            "allocation failed",
        )
        return any(marker in msg for marker in markers)

    def _cleanup_after_oom(self) -> None:
        """
        OOM 后的最佳努力清理。

        注意：DDP backward 阶段 OOM 后并不能保证计算图和 NCCL 状态完全可恢复；
        因此这里清梯度、触发 Python GC、释放 PyTorch 缓存后，还会通过
        all-reduce 让所有 rank 同步跳过该 batch，避免某个 rank 单独进入参数更新。
        """
        self.optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()

    @staticmethod
    def _all_reduce_max_if_initialized(value: torch.Tensor) -> torch.Tensor:
        """Synchronize a skip flag only when this run actually uses DDP."""
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(
                value,
                op=torch.distributed.ReduceOp.MAX,
            )
        return value

    def _synchronize_backward_skip_state(
        self,
        backward_nonfinite: bool,
        gnorm_spike: bool,
        total_norm,
    ) -> tuple[bool, bool, float]:
        """Return one shared backward-skip decision for every rank.

        A rank whose local gradients are finite must still skip when another
        rank reports a nonfinite norm.  Reducing the reason flags separately
        also keeps rank-0 logging accurate when the problem originates on a
        different GPU.
        """
        finite_norm = (
            float(total_norm.detach().item())
            if total_norm is not None and torch.isfinite(total_norm)
            else 0.0
        )
        state = torch.tensor(
            [
                1.0 if backward_nonfinite else 0.0,
                1.0 if gnorm_spike else 0.0,
                finite_norm,
            ],
            device=self.local_rank,
            dtype=torch.float32,
        )
        self._all_reduce_max_if_initialized(state)
        return bool(state[0].item()), bool(state[1].item()), float(state[2].item())

    def _update_amp_scaler_after_synchronized_skip(
        self,
        backward_nonfinite: bool,
    ) -> None:
        """Reset GradScaler state without letting rank-local scales diverge.

        ``GradScaler.update()`` normally reacts to the local ``found_inf``
        value.  After a globally synchronized skip those local values may
        differ, so every rank instead applies the same explicit scale update.
        """
        if not self.amp_grad_scaler.is_enabled():
            return
        current_scale = float(self.amp_grad_scaler.get_scale())
        next_scale = current_scale
        if backward_nonfinite:
            next_scale *= float(self.amp_grad_scaler.get_backoff_factor())
        self.amp_grad_scaler.update(new_scale=next_scale)

    def _fail_if_skip_is_forbidden(self, category: str, detail: str = "") -> None:
        """Turn any skipped update into a terminal error for paired formal runs."""
        if not self.require_zero_skips:
            return
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(
            "strict paired run forbids skipped updates "
            f"({category}){suffix}; restart the affected paired experiment"
        )

    def _sync_cuda_if_debug(self) -> None:
        """
        调试 CUDA 异步错误时使用的同步点。

        正式训练保持 cuda_sync_debug=False，避免频繁 synchronize 破坏吞吐；
        定位偶发 OOM/非法访问时开启，可把错误更准确地归因到 forward、
        autograd.grad 或 backward 某个阶段。
        """
        if self.cuda_sync_debug:
            torch.cuda.synchronize(self.local_rank)

    def _batch_size_stats(self, batch) -> dict:
        """从 CPU batch 中提取会显著影响显存的规模统计。"""
        return {
            "max_qm": int(batch["num_nodes"].max().item()),
            "max_mm": int(batch["num_mm_atoms"].max().item()),
            "max_probes": int(batch["num_probes"].max().item()),
            "max_probe_edges": int(batch["num_probe_edges"].max().item()),
        }

    def _size_skip_reason(self, stats: dict) -> str:
        """
        按配置的硬上限决定是否在训练前跳过超大 batch。

        这是 OOM 前的主动保护，特别适合 batch_size > 1 时避免某个 batch
        混入一个极大 MM 体系或极多 probe 边，导致某个 DDP rank 单独爆显存。
        """
        reasons = []
        if self.max_train_mm_atoms is not None and stats["max_mm"] > self.max_train_mm_atoms:
            reasons.append(f"max_mm={stats['max_mm']}>{self.max_train_mm_atoms}")
        if self.max_train_probe_edges is not None and stats["max_probe_edges"] > self.max_train_probe_edges:
            reasons.append(f"max_probe_edges={stats['max_probe_edges']}>{self.max_train_probe_edges}")
        if self.max_train_probes is not None and stats["max_probes"] > self.max_train_probes:
            reasons.append(f"max_probes={stats['max_probes']}>{self.max_train_probes}")
        return ", ".join(reasons)

    def _needs_probe_grad_this_epoch(self) -> bool:
        """
        判断当前 epoch 是否真的需要计算 ∂log(ρ̂)/∂probe_xyz。

        QMFieldMultiTaskLoss 在 Phase 1 只启用密度损失，梯度和颜色损失权重为 0。
        这时计算 autograd.grad 既浪费显存，也会放大数值不稳定风险。
        """
        if self.density_only or not self.compute_probe_grad:
            return False
        if isinstance(self.criterion, QMFieldMultiTaskLoss):
            return self.current_epoch >= self._phase1_end
        return True

    def _needs_probe_xyz_grad_this_epoch(self) -> bool:
        return (
            self._needs_probe_grad_this_epoch()
            or self._needs_color_probe_grad_this_epoch()
        )

    @staticmethod
    def _tensor_is_finite(value) -> bool:
        """只检查张量本身是否全为有限数；非张量对象视为有限。"""
        if isinstance(value, torch.Tensor):
            return bool(torch.isfinite(value.detach()).all().item())
        return True

    def _loss_dict_is_finite(self, loss_dict) -> bool:
        """检查 loss 字典中的所有张量分项，避免某个 NaN 分项被日志路径漏掉。"""
        if loss_dict is None:
            return True
        return all(self._tensor_is_finite(v) for v in loss_dict.values())

    def _batch_finite_skip_reason(self, batch) -> str:
        """
        训练前检查关键标签和固化外场是否含有 NaN/Inf。

        这一步在 CPU batch 上执行，发生在 _to_device 之前。它的目的不是替代
        loss 内部的数值保护，而是尽早拦截坏样本，避免把 NaN/Inf 搬到 GPU 后
        污染 autograd 图或触发难恢复的 DDP backward 异常。
        """
        keys = (
            ("probe_target", "qm_mm_potential", "qm_mm_field")
            if self.density_only
            else (
                "probe_target",
                "probe_grad",
                "probe_lambda2",
                "probe_sl2rho",
                "probe_rdg",
                "qm_mm_potential",
                "qm_mm_field",
            )
        )
        for key in keys:
            value = batch.get(key)
            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all().item():
                return f"{key} contains NaN/Inf"
        return ""

    def _model_weights_finite(self) -> bool:
        """检查模型参数是否全部有限，用于 optimizer.step() 后的安全检查。"""
        for p in self.model.parameters():
            if p is not None and not torch.isfinite(p.data).all():
                return False
        return True

    def _rollback_to_checkpoint(self) -> bool:
        """
        从最近的 checkpoint 恢复模型、优化器和调度器状态。

        当 optimizer.step() 后检测到权重 NaN 时调用。返回 True 表示恢复成功。
        """
        if not self.checkpoint_path.exists():
            return False
        try:
            ckpt = torch.load(self.checkpoint_path, map_location=f"cuda:{self.local_rank}")
            underlying = self.model.module if hasattr(self.model, "module") else self.model
            underlying.load_state_dict(ckpt["model"])
            self.optimizer.load_state_dict(ckpt["optimizer"])
            if "scheduler" in ckpt:
                self.scheduler.load_state_dict(ckpt["scheduler"])
            else:
                self.scheduler.last_epoch = int(ckpt.get("step", 0))
            if "criterion" in ckpt:
                self.criterion.load_state_dict(ckpt["criterion"], strict=False)
            self.step = ckpt["step"]
            return True
        except Exception:
            return False

    def _get_phase(self) -> int:
        """根据当前训练 epoch 推断课程调度阶段 (1/2/3)。"""
        if self.current_epoch < self._phase1_end:
            return 1
        if self.current_epoch < self._phase2_end:
            return 2
        return 3

    def _train_epoch(self):
        """
        执行一个完整训练 epoch，遍历 train_dl 的所有 batch。

        OOM 防护策略：

        1. 动态 activation checkpointing（主动预防）：
          每个 batch 前根据 batch["num_nodes"].max() 和 batch["num_mm_atoms"].max()
          决定是否同时启用 atom_encoder 和 probe_readout 的 checkpoint。
          checkpointing 通过反向阶段重算中间激活降低显存峰值。

        2. size-based skip（主动跳过）：
          若 YAML 设置了 max_train_mm_atoms / max_train_probe_edges /
          max_train_probes，则在数据迁移到 GPU 之前同步跳过超大 batch。

        3. 统一 OOM / 非有限数 try-except（被动恢复）：
          _to_device、forward、autograd.grad、loss、backward、clip_grad_norm_
          都纳入保护。OOM 或 NaN/Inf 后清理显存，并通过 all-reduce 让所有 GPU
          同步跳过，避免坏梯度进入 optimizer.step() 污染参数。

        限制：
          DDP backward OOM 不是任何情况下都能安全恢复；若 NCCL collective 已经
          进入异常状态，进程仍可能需要重启。因此 size-based skip 和 checkpoint
          是首选，OOM 捕获只是最后兜底。

        Y-Branch 模型输出处理：
          - 模型可能返回 dict {"log_rho": [B,P], "color": [B,P]}（Y-Branch）
            或直接返回 tensor [B,P]（旧后端兼容）
          - autograd 仅对 log_rho 求导，Branch B 的 color 不参与梯度计算
          - QMFieldMultiTaskLoss 接收完整 batch dict 用于 mask/region 加权
        """
        for batch_cpu in self.train_dl:
            if self.max_steps is not None and self.step >= self.max_steps:
                return True
            self._attempted_batches += 1
            self._seen_systems += int(batch_cpu["num_nodes"].numel())
            self._seen_probes += int(batch_cpu["num_probes"].sum().item())
            stats = self._batch_size_stats(batch_cpu)
            max_qm_atoms = stats["max_qm"]
            max_mm_atoms = stats["max_mm"]
            max_probes = stats["max_probes"]
            max_probe_edges = stats["max_probe_edges"]
            need_loss_probe_grad = self._needs_probe_grad_this_epoch()
            need_probe_xyz_grad = self._needs_probe_xyz_grad_this_epoch()
            need_color = self._needs_color_this_epoch()
            uses_precomputed_field = self._batch_uses_precomputed_field(batch_cpu)

            # Phase 2+ 启用 create_graph=True，显存需求约翻倍，此时 probe
            # checkpoint 仍然有价值。Phase 1 预计算 V/E 时，MM 原子数不再影响
            # 前向显存，不应仅因 max_mm 很大就让 probe readout 走非基准路径。
            if self.activation_checkpoint:
                need_atom_ckpt = (
                    max_qm_atoms > self.checkpoint_atom_threshold
                    or (
                        not uses_precomputed_field
                        and max_mm_atoms > self.checkpoint_mm_threshold
                    )
                )
                need_probe_ckpt = need_probe_xyz_grad or (
                    self.checkpoint_probe_edge_threshold is not None
                    and max_probe_edges > self.checkpoint_probe_edge_threshold
                )
            else:
                need_atom_ckpt = False
                need_probe_ckpt = False
            atom_ckpt_active, probe_ckpt_active = self._set_model_checkpoint(
                need_atom_ckpt,
                need_probe_ckpt,
            )
            self._set_model_debug_stats(self.debug_spike_stats)

            # ── 训练前 size/NaN 同步跳过 ───────────────────────────────────
            # 这里必须先 all-reduce 再 continue，保证所有 rank 对同一个 batch
            # 做出一致决定，避免 DDP collective 次数不匹配。
            size_reason = self._size_skip_reason(stats)
            finite_reason = self._batch_finite_skip_reason(batch_cpu)
            pre_skip_local = 1.0 if (size_reason or finite_reason) else 0.0
            pre_skip_flag = torch.tensor(pre_skip_local, device=self.local_rank)
            self._all_reduce_max_if_initialized(pre_skip_flag)
            if pre_skip_flag.item() > 0.0:
                if size_reason:
                    self._size_skip_count += 1
                if finite_reason:
                    self._nonfinite_skip_count += 1
                if self.local_rank == 0 and self.global_rank == 0:
                    if size_reason:
                        logging.warning(
                            f"step: {self.step + 1} batch 规模超过配置阈值，"
                            f"所有 GPU 同步跳过本 batch ({size_reason})"
                        )
                    elif finite_reason:
                        logging.warning(
                            f"step: {self.step + 1} 训练输入含有非有限数，"
                            f"所有 GPU 同步跳过本 batch ({finite_reason})"
                        )
                self._fail_if_skip_is_forbidden(
                    "preflight",
                    size_reason or finite_reason,
                )
                continue

            # ── _to_device + forward + autograd.grad + loss 的 OOM 保护 ───
            batch     = None
            output    = None
            loss       = None
            loss_dict  = None
            total_norm = None
            oom_local  = False
            nonfinite_local = False
            nonfinite_reason = ""

            try:
                batch = self._to_device(batch_cpu)

                # Phase 1 只训练密度项，不需要 probe 坐标梯度。
                # Phase 2/3 才打开 requires_grad，供 L_grad 使用。
                need_loss_probe_grad = self._needs_probe_grad_this_epoch()
                need_probe_xyz_grad = self._needs_probe_xyz_grad_this_epoch()
                pred_grad = None
                if need_probe_xyz_grad:
                    probe_xyz = batch["probe_xyz"].detach().requires_grad_(True)
                    batch["probe_xyz"] = probe_xyz

                # ── 前向传播 ─────────────────────────────────────────────────
                with self._amp_autocast():
                    output = self.model(batch, compute_color=need_color)
                self._sync_cuda_if_debug()

                # 兼容 Y-Branch（返回 dict）和旧后端（返回 tensor）
                if isinstance(output, dict):
                    pred_log_rho = output["log_rho"]       # [B, P]
                    pred_color   = output.get("color")     # [B, P] 或 None
                else:
                    pred_log_rho = output                  # [B, P]
                    pred_color   = None
                nonfinite_reasons = []
                if not self._tensor_is_finite(pred_log_rho):
                    nonfinite_local = True
                    nonfinite_reasons.append("pred_log_rho")
                if need_color:
                    sign_logit = (
                        output.get("sign_logit")
                        if isinstance(output, dict)
                        else None
                    )
                    if pred_color is not None and not self._tensor_is_finite(pred_color):
                        nonfinite_local = True
                        nonfinite_reasons.append("pred_color")
                    if sign_logit is not None and not self._tensor_is_finite(sign_logit):
                        nonfinite_local = True
                        nonfinite_reasons.append("sign_logit")
                if nonfinite_reasons:
                    nonfinite_reason = "+".join(nonfinite_reasons)

                pred_log_rho_loss, pred_color_loss, output_loss = self._prepare_amp_loss_inputs(
                    pred_log_rho,
                    pred_color,
                    output,
                )

                # ── 可选：计算 ∇log(ρ̂) ──────────────────────────────────────
                if need_loss_probe_grad and not nonfinite_local:
                    # 对与 loss 一致的 bounded log_rho 关于 probe_xyz 求导。
                    # create_graph=True 使梯度损失仍能通过 loss.backward()
                    # 反传到模型参数；这是显存峰值最高的训练阶段之一。
                    with self._loss_autocast():
                        pred_log_rho_for_grad = self._bound_log_rho_for_losses(pred_log_rho_loss)
                        pred_grad = torch.autograd.grad(
                            outputs=pred_log_rho_for_grad.sum(),
                            inputs=probe_xyz,
                            create_graph=True,
                        )[0]  # [B, P, 3]，量纲 Å⁻¹
                    if self.amp_loss_fp32:
                        pred_grad = pred_grad.float()
                    self._sync_cuda_if_debug()
                    if not self._tensor_is_finite(pred_grad):
                        nonfinite_local = True
                        nonfinite_reason = "pred_grad"

                # ── 统一损失计算 ─────────────────────────────────────────────
                if not nonfinite_local:
                    with self._loss_autocast():
                        loss_dict = self.criterion(
                            pred_log_rho   = pred_log_rho_loss,
                            pred_color     = pred_color_loss,
                            target_rho     = batch["probe_target"],
                            target_lambda2 = batch.get("probe_lambda2"),
                            pred_grad      = pred_grad,
                            target_grad    = batch.get("probe_grad"),
                            input_dict     = batch,
                            model_output   = output_loss if isinstance(output_loss, dict) else None,
                            epoch          = self.current_epoch,
                            as_dict        = True,
                        )
                    loss = loss_dict["loss"]
                    if not self._loss_dict_is_finite(loss_dict):
                        nonfinite_local = True
                        nonfinite_reason = "loss_dict"

            except RuntimeError as e:
                if self._is_oom_error(e):
                    oom_local = True
                    self._cleanup_after_oom()
                    if self.local_rank == 0 and self.global_rank == 0:
                        logging.warning(
                            f"step: {self.step + 1} 本卡前向/损失阶段 OOM "
                            f"(max_qm={max_qm_atoms}, max_mm={max_mm_atoms}, "
                            f"max_probes={max_probes}, max_probe_edges={max_probe_edges}, "
                            f"ckpt_atom={'on' if atom_ckpt_active else 'off'}, "
                            f"ckpt_probe={'on' if probe_ckpt_active else 'off'})，等待 all-reduce 同步跳过"
                        )
                else:
                    raise

            # ── NaN / OOM 联合 all-reduce ─────────────────────────────────
            # 即使只有单个 rank OOM，也要求所有 rank 同步跳过本 batch；
            # 否则健康 rank 会进入 backward 的梯度 all-reduce 并等待失败 rank。
            self.optimizer.zero_grad(set_to_none=True)
            nan_val = (
                0.0 if loss is None
                else (1.0 if (torch.isnan(loss) or torch.isinf(loss)) else 0.0)
            )
            _skip_flag = torch.tensor(
                max(1.0 if oom_local else 0.0, nan_val, 1.0 if nonfinite_local else 0.0),
                device=self.local_rank,
            )
            self._all_reduce_max_if_initialized(_skip_flag)

            if _skip_flag.item() > 0.0:
                self._cleanup_after_oom()
                if oom_local:
                    self._oom_skip_count += 1
                if nonfinite_local or nan_val > 0.0:
                    self._nonfinite_skip_count += 1
                if oom_local:
                    reason = "OOM"
                elif nonfinite_reason:
                    reason = f"NaN/Inf {nonfinite_reason}"
                else:
                    reason = "NaN/Inf loss"
                if self.local_rank == 0 and self.global_rank == 0:
                    logging.warning(
                        f"step: {self.step + 1} 检测到 {reason}，"
                        f"所有 GPU 同步跳过本 batch（参数不更新）"
                    )
                    self._log_debug_snapshot(
                        reason=reason,
                        batch=batch,
                        output=output,
                        loss_dict=loss_dict,
                        total_norm=total_norm,
                    )
                self._fail_if_skip_is_forbidden(
                    "forward_or_loss",
                    reason,
                )
                continue

            # ── backward + 梯度裁剪 ─────────────────────────────────────────
            # 注意：loss.backward() 内部触发 DDP 梯度 all-reduce。如果某个 rank
            # 在 backward 中途 OOM，其他 rank 已经在等待该 rank 的梯度同步，
            # 捕获 OOM 后跳到不同的 collective 会导致永久死锁。
            # 因此这里 **不捕获** backward OOM，让进程崩溃后从 checkpoint 恢复。
            # 前置的 size-based skip 和 activation checkpointing 负责主动预防 OOM。
            backward_nonfinite = False
            if self.amp_grad_scaler.is_enabled():
                self.amp_grad_scaler.scale(loss).backward()
            else:
                loss.backward()
            self._sync_cuda_if_debug()
            all_params = list(self.model.parameters()) + list(self.criterion.parameters())
            if self.amp_grad_scaler.is_enabled():
                self.amp_grad_scaler.unscale_(self.optimizer)
            if self.grad_clip_norm is None or self.grad_clip_norm <= 0.0:
                total_norm = torch.norm(
                    torch.stack([
                        p.grad.detach().norm(2)
                        for p in all_params
                        if p.grad is not None
                    ]),
                    2,
                )
            else:
                total_norm = torch.nn.utils.clip_grad_norm_(
                    all_params,
                    max_norm=self.grad_clip_norm,
                )
            if not torch.isfinite(total_norm):
                backward_nonfinite = True
                self.optimizer.zero_grad(set_to_none=True)

            if (
                self.gnorm_debug_threshold is not None
                and total_norm is not None
                and torch.isfinite(total_norm)
                and total_norm.item() > self.gnorm_debug_threshold
                and self.local_rank == 0
                and self.global_rank == 0
            ):
                logging.warning(
                    f"step: {self.step + 1} 观察到高裁剪前 gnorm "
                    f"({total_norm.item():.1f})，本 batch 仍按 clip_grad_norm_ 更新"
                )
                self._log_debug_snapshot(
                    reason=f"high_gnorm_preclip({total_norm.item():.1f})",
                    batch=batch,
                    output=output,
                    loss_dict=loss_dict,
                    total_norm=total_norm,
                )

            # ── 梯度范数尖峰保护 ─────────────────────────────────────────────
            # 即使 clip 后梯度有限，原始 gnorm 极大意味着优化方向不可靠。
            # 跳过这类 batch 防止权重被推入不稳定区域。
            gnorm_spike = False
            if (
                self.gnorm_spike_skip_threshold is not None
                and not backward_nonfinite
                and total_norm is not None
            ):
                if total_norm.item() > self.gnorm_spike_skip_threshold:
                    gnorm_spike = True
                    self.optimizer.zero_grad(set_to_none=True)

            (
                backward_nonfinite,
                gnorm_spike,
                synchronized_total_norm,
            ) = self._synchronize_backward_skip_state(
                backward_nonfinite,
                gnorm_spike,
                total_norm,
            )
            if backward_nonfinite or gnorm_spike:
                self._nonfinite_skip_count += 1
                self.optimizer.zero_grad(set_to_none=True)
                if backward_nonfinite:
                    reason = "NaN/Inf grad_norm"
                else:
                    reason = f"gnorm spike ({synchronized_total_norm:.1f})"
                if self.local_rank == 0 and self.global_rank == 0:
                    logging.warning(
                        f"step: {self.step + 1} 检测到 {reason}，"
                        "所有 GPU 同步跳过本 batch（参数不更新）"
                    )
                    self._log_debug_snapshot(
                        reason=reason,
                        batch=batch,
                        output=output,
                        loss_dict=loss_dict,
                        total_norm=total_norm,
                    )
                self._update_amp_scaler_after_synchronized_skip(
                    backward_nonfinite,
                )
                self._fail_if_skip_is_forbidden("backward", reason)
                continue

            if self.amp_grad_scaler.is_enabled():
                self.amp_grad_scaler.step(self.optimizer)
                self.amp_grad_scaler.update()
            else:
                self.optimizer.step()
            self.scheduler.step()
            self.step += 1

            # ── 权重 NaN 检测 + checkpoint 回滚 ──────────────────────────────
            # optimizer.step() 后检查权重是否被污染。如果是，回滚到最近的
            # checkpoint，避免 NaN 权重在后续所有 batch 中持续产生 NaN 输出。
            weight_nan_local = 0.0 if self._model_weights_finite() else 1.0
            weight_nan_flag = torch.tensor(weight_nan_local, device=self.local_rank)
            self._all_reduce_max_if_initialized(weight_nan_flag)
            if weight_nan_flag.item() > 0.0:
                self._nonfinite_skip_count += 1
                self._fail_if_skip_is_forbidden("post_update_nonfinite")
                if self._rollback_to_checkpoint():
                    if self.local_rank == 0 and self.global_rank == 0:
                        logging.warning(
                            f"step: {self.step} optimizer.step() 后检测到权重 NaN，"
                            f"已回滚到最近 checkpoint (step={self.step})"
                        )
                else:
                    if self.local_rank == 0 and self.global_rank == 0:
                        logging.error(
                            "optimizer.step() 后检测到权重 NaN，且无可用 checkpoint 回滚！"
                        )
                continue
            self._successful_optimizer_steps += 1

            # The update is known to be finite on every rank. Persist the
            # rolling snapshot before beginning another optimizer step.
            self._save_step_checkpoint_if_due()

            # ── 课程阶段转换通知 ─────────────────────────────────────────────
            if (
                not self.density_only
                and self.local_rank == 0
                and self.global_rank == 0
            ):
                if self.current_epoch >= self._phase1_end and not self._phase_notified[2]:
                    self._phase_notified[2] = True
                    logging.info("=" * 60)
                    logging.info("课程调度：进入 Phase 2/3 — 线性渐入 L_grad + L_sign")
                    logging.info("=" * 60)
                if self.current_epoch >= self._phase2_end and not self._phase_notified[3]:
                    self._phase_notified[3] = True
                    logging.info("=" * 60)
                    logging.info("课程调度：进入 Phase 3/3 — 主损失已完全激活")
                    logging.info("=" * 60)

            # ── Rank-0 结构化日志记录 ────────────────────────────────────────
            if self.local_rank == 0 and self.global_rank == 0:
                if self.step % self.log_steps == 0:
                    if self.density_only:
                        last_lr = self.optimizer.param_groups[-1]["lr"]
                        logging.info(
                            f"epoch: {self.current_epoch} step: {self.step} "
                            f"density_loss: {loss.item():.4f}"
                            f" | L_rho={loss_dict['loss_rho'].item():.4f}"
                            f" n_density={int(loss_dict.get('n_density', 0).item())}"
                            f" excluded_density={int(loss_dict.get('n_density_excluded', 0).item())}"
                            f" | gnorm={total_norm.item():.2f}"
                            f" lr={last_lr:.1e}"
                        )
                        self.tensorboard.add_scalar(
                            "train/density_loss", loss.item(), global_step=self.step
                        )
                        self.tensorboard.add_scalar(
                            "train/parameter_norm", total_norm, global_step=self.step
                        )
                        self.tensorboard.add_scalar(
                            "lr", last_lr, global_step=self.step
                        )
                        self.tensorboard.add_scalar(
                            "train/attempted_batches",
                            self._attempted_batches,
                            global_step=self.step,
                        )
                        self.tensorboard.add_scalar(
                            "train/successful_optimizer_steps",
                            self._successful_optimizer_steps,
                            global_step=self.step,
                        )
                        self.tensorboard.add_scalar(
                            "train/seen_systems",
                            self._seen_systems,
                            global_step=self.step,
                        )
                        self.tensorboard.add_scalar(
                            "train/seen_probes",
                            self._seen_probes,
                            global_step=self.step,
                        )
                        self.tensorboard.add_scalar(
                            "train/oom_skip_total",
                            self._oom_skip_count,
                            global_step=self.step,
                        )
                        self.tensorboard.add_scalar(
                            "train/size_skip_total",
                            self._size_skip_count,
                            global_step=self.step,
                        )
                        self.tensorboard.add_scalar(
                            "train/nonfinite_skip_total",
                            self._nonfinite_skip_count,
                            global_step=self.step,
                        )
                        self.tensorboard.flush()
                        continue
                    last_lr = self.optimizer.param_groups[-1]["lr"]
                    phase = self._get_phase()

                    # ── 结构化控制台输出 ─────────────────────────────────────
                    if loss_dict is not None:
                        log_str = (
                            f"epoch: {self.current_epoch} step: {self.step} [Phase {phase}/3] "
                            f"loss: {loss.item():.4f}"
                            f" | L_rho={loss_dict['loss_rho'].item():.4f}"
                            f" L_sign={loss_dict['loss_sign'].item():.4f}"
                            f" L_grad={loss_dict['loss_grad'].item():.4f}"
                            f" n_rho={int(loss_dict.get('n_density', 0).item())}"
                            f" excluded_rho={int(loss_dict.get('n_density_excluded', 0).item())}"
                            f" | gnorm={total_norm.item():.2f}"
                            f" lr={last_lr:.1e}"
                        )
                        if atom_ckpt_active or probe_ckpt_active:
                            ckpt_parts = []
                            if atom_ckpt_active:
                                ckpt_parts.append("atom")
                            if probe_ckpt_active:
                                ckpt_parts.append("probe")
                            log_str += " [ckpt:" + ",".join(ckpt_parts) + "]"
                        if self.amp_enabled:
                            log_str += f" [amp:{self.amp_precision}/{self.amp_loss_policy}]"
                            if self.amp_grad_scaler.is_enabled():
                                log_str += f" scale={self.amp_grad_scaler.get_scale():.0f}"
                    else:
                        log_str = (
                            f"step: {self.step} loss: {loss.item():.6f} "
                            f"grad_norm: {total_norm.item():.4f} lr: {last_lr:.6f}"
                        )
                    logging.info(log_str)

                    # ── TensorBoard 标量 ────────────────────────────────────
                    self.tensorboard.add_scalar("train/loss",            loss.item(),                global_step=self.step)
                    self.tensorboard.add_scalar("train/grad_norm",       total_norm,                 global_step=self.step)
                    self.tensorboard.add_scalar("lr",                    last_lr,                    global_step=self.step)
                    self.tensorboard.add_scalar("train/checkpoint_used", 1.0 if (atom_ckpt_active or probe_ckpt_active) else 0.0, global_step=self.step)
                    self.tensorboard.add_scalar("train/checkpoint_atom", 1.0 if atom_ckpt_active else 0.0, global_step=self.step)
                    self.tensorboard.add_scalar("train/checkpoint_probe", 1.0 if probe_ckpt_active else 0.0, global_step=self.step)
                    self.tensorboard.add_scalar("train/oom_skip_total",  self._oom_skip_count,       global_step=self.step)
                    self.tensorboard.add_scalar("train/size_skip_total", self._size_skip_count,      global_step=self.step)
                    self.tensorboard.add_scalar("train/nonfinite_skip_total", self._nonfinite_skip_count, global_step=self.step)
                    self.tensorboard.add_scalar("train/phase",           float(phase),               global_step=self.step)
                    self.tensorboard.add_scalar("train/amp_enabled", 1.0 if self.amp_enabled else 0.0, global_step=self.step)
                    if self.amp_grad_scaler.is_enabled():
                        self.tensorboard.add_scalar("train/amp_scale", self.amp_grad_scaler.get_scale(), global_step=self.step)

                    if loss_dict is not None:
                        for k, v in loss_dict.items():
                            if k != "loss":
                                self.tensorboard.add_scalar(f"train/{k}", v.item(), global_step=self.step)

                    self.tensorboard.flush()

        return False


    def _to_device(self, batch):
        """将 batch 中的张量迁移到当前 rank 绑定的 GPU。"""
        return {
            k: v.to(self.local_rank) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    def _slice_probe_batch(self, batch, start: int, end: int):
        """
        构造验证阶段的 probe micro-batch。

        atom_xyz、QM 边、MM 点电荷等体系级字段保持不变；probe_xyz、标签
        以及 probe-QM 边按 [start, end) 切片。边的 probe 端索引会减去 start，
        保证切片后的 probe_readout 仍然看到从 0 开始的局部索引。
        """
        sliced = dict(batch)
        old_num_probes = batch["num_probes"]
        width = max(0, int(end) - int(start))
        new_num_probes = (old_num_probes - int(start)).clamp(min=0, max=width)
        sliced["num_probes"] = new_num_probes

        probe_tensor_keys = (
            "probe_xyz",
            "probe_target",
            "probe_grad",
            "probe_grad_mask",
            "probe_lambda2",
            "probe_hessian_mask",
            "probe_sl2rho",
            "probe_rdg",
            "probe_rdg_mask",
            "probe_region_id",
            "probe_region_membership",
            "probe_supervision_weight",
        )
        for key in probe_tensor_keys:
            if key in batch:
                sliced[key] = batch[key][:, start:end, ...]

        edge_list = []
        disp_list = []
        edge_counts = []
        for b in range(batch["probe_edges"].shape[0]):
            n_edges = int(batch["num_probe_edges"][b].item())
            n_probe = int(old_num_probes[b].item())
            edges_b = batch["probe_edges"][b, :n_edges]
            disp_b = batch["probe_edges_displacement"][b, :n_edges]
            if n_edges == 0:
                keep = torch.zeros((0,), dtype=torch.bool, device=edges_b.device)
            else:
                dst = edges_b[:, 1]
                keep = (dst >= start) & (dst < end) & (dst < n_probe)
            kept_edges = edges_b[keep].clone()
            if kept_edges.numel() > 0:
                kept_edges[:, 1] -= int(start)
            kept_disp = disp_b[keep]
            edge_list.append(kept_edges)
            disp_list.append(kept_disp)
            edge_counts.append(torch.tensor(kept_edges.shape[0], device=edges_b.device))

        sliced["probe_edges"] = pad_and_stack(edge_list)
        sliced["probe_edges_displacement"] = pad_and_stack(disp_list)
        sliced["num_probe_edges"] = torch.stack(edge_counts)
        return sliced

    @torch.no_grad()
    def _valid_epoch(self):
        """
        验证阶段：计算最小在线选模指标。

        指标概览：
          1. NMAPE_rho  — 电子密度积分归一化 MAE (%)
          2. NMAPE_rho_lt_0p1 / gt_0p1 — 低密度界面区与高密度核心区 NMAPE (%)
          3. NMAE_grad  — 密度梯度幅度相对 MAE (%)，仅作诊断

        ModelSelectScore 只使用三项密度 NMAPE，避免 color/sign head 或
        数据集特定 region mask 影响主干模型选择。
        """
        _infer_model = self.model.module if hasattr(self.model, "module") else self.model
        device = self.local_rank

        # ── 累加器（全部为标量 tensor，方便 all_reduce）──────────────────────
        acc = {k: torch.tensor(0.0, device=device) for k in [
            "nmape_rho_num", "nmape_rho_den",         # ρ NMAPE
            "nmape_low_num", "nmape_low_den",         # rho < 0.1
            "nmape_high_num", "nmape_high_den",       # rho > 0.1
            "grad_mae_sum", "grad_ref_sum",            # ∇ρ NMAE
            "raw_gt7", "raw_gt100", "raw_nonfinite", # pre-bound stability
            "density_label_points", "density_excluded_points",
        ]}
        raw_max = torch.tensor(-float("inf"), device=device)
        validation_oom_skips = torch.tensor(0.0, device=device)
        if self.validate_color_metrics:
            acc.update({
                k: torch.tensor(0.0, device=device)
                for k in [
                    "nci_sign_correct", "nci_sign_count",
                    "nci_sign_pos_correct", "nci_sign_pos_count",
                    "nci_sign_neg_correct", "nci_sign_neg_count",
                    "nci_sign_margin1_correct", "nci_sign_margin1_count",
                    "nci_sign_margin2_correct", "nci_sign_margin2_count",
                ]
            })

        crit = self.criterion
        rho_split_threshold = 0.1
        nci_rho_max = 0.12
        nci_rdg_max = 0.70

        def _accumulate_microbatch(batch, log_preds, pred_grad, model_output=None):
            nonlocal raw_max
            # ── 公共掩码 ──────────────────────────────────────────────────────
            target_rho = batch["probe_target"]                      # [B, P]
            label_valid_mask = torch.isfinite(target_rho) & (target_rho > 1e-12)
            valid_mask = crit.density_valid_mask(target_rho, batch)
            valid_f = valid_mask.float()
            acc["density_label_points"] += label_valid_mask.float().sum()
            acc["density_excluded_points"] += (
                label_valid_mask & (~valid_mask)
            ).float().sum()

            # Count raw outputs before the stable soft bound. This sentinel
            # exposed the historical iodine failure even when bounded NMAPE
            # remained finite and apparently usable.
            raw = log_preds.detach()
            if isinstance(model_output, dict):
                raw = model_output.get("raw_log_rho_nn", raw).detach()
            raw_finite = torch.isfinite(raw)
            # Raw-network sentinels cover every label-valid point, including
            # excluded ECP cores; exclusion only changes supervised accuracy.
            raw_valid = label_valid_mask & raw_finite
            acc["raw_gt7"] += (raw_valid & (raw > 7.0)).float().sum()
            acc["raw_gt100"] += (raw_valid & (raw > 100.0)).float().sum()
            acc["raw_nonfinite"] += (label_valid_mask & (~raw_finite)).float().sum()
            if raw_valid.any():
                raw_max = torch.maximum(raw_max, raw[raw_valid].max())

            # ── (1) NMAPE_rho ─────────────────────────────────────────────────
            log_preds_c = self._bound_log_rho_for_losses(log_preds.detach())
            public_rho = (
                model_output.get("public_rho")
                if isinstance(model_output, dict)
                else None
            )
            preds_rho = (
                public_rho.detach()
                if isinstance(public_rho, torch.Tensor)
                else torch.exp(log_preds_c)
            )
            rho_ae = (torch.abs(target_rho - preds_rho) * valid_f).sum()
            rho_ref = (torch.abs(target_rho) * valid_f).sum()
            acc["nmape_rho_num"] += rho_ae
            acc["nmape_rho_den"] += rho_ref

            low_mask = valid_mask & (target_rho < rho_split_threshold)
            high_mask = valid_mask & (target_rho > rho_split_threshold)
            low_f = low_mask.float()
            high_f = high_mask.float()
            acc["nmape_low_num"] += (torch.abs(target_rho - preds_rho) * low_f).sum()
            acc["nmape_low_den"] += (torch.abs(target_rho) * low_f).sum()
            acc["nmape_high_num"] += (torch.abs(target_rho - preds_rho) * high_f).sum()
            acc["nmape_high_den"] += (torch.abs(target_rho) * high_f).sum()

            # ── (2) NMAE_grad ─────────────────────────────────────────────────
            target_grad = batch.get("probe_grad")                   # [B, P, 3]
            grad_mask = valid_mask
            if "probe_grad_mask" in batch:
                grad_mask = grad_mask & batch["probe_grad_mask"].bool()
            if pred_grad is not None and target_grad is not None and grad_mask.any():
                if (
                    isinstance(model_output, dict)
                    and model_output.get("_validation_grad_is_public", False)
                ):
                    grad_phys_pred = pred_grad.detach()
                else:
                    rho_pred = torch.exp(log_preds_c)
                    grad_phys_pred = rho_pred.unsqueeze(-1) * pred_grad.detach() * crit.BOHR_TO_ANG
                pred_norm = torch.norm(grad_phys_pred, dim=-1)      # [B, P]
                true_norm = torch.norm(target_grad, dim=-1)         # [B, P]
                grad_f = grad_mask.float()
                grad_ae = (torch.abs(pred_norm - true_norm) * grad_f).sum()
                grad_ref = (true_norm * grad_f).sum()
                acc["grad_mae_sum"] += grad_ae
                acc["grad_ref_sum"] += grad_ref

            if self.validate_color_metrics:
                target_lambda2 = batch.get("probe_lambda2")
                hessian_mask = valid_mask
                if "probe_hessian_mask" in batch:
                    hessian_mask = hessian_mask & batch["probe_hessian_mask"].bool()
                if target_lambda2 is not None and hessian_mask.any():
                    target_rdg = batch.get("probe_rdg")
                    nci_color_mask = hessian_mask
                    if target_rdg is not None and "probe_rdg_mask" in batch:
                        nci_color_mask = (
                            nci_color_mask
                            & batch["probe_rdg_mask"].bool()
                            & torch.isfinite(target_rdg)
                            & (target_rho <= nci_rho_max)
                            & (target_rdg <= nci_rdg_max)
                        )
                    if nci_color_mask.any():
                        pred_sign = None
                        if isinstance(model_output, dict) and model_output.get("sign_logit") is not None:
                            pred_sign = model_output["sign_logit"].detach() >= 0
                        elif isinstance(model_output, dict) and model_output.get("color_class") is not None:
                            pred_sign = model_output["color_class"].detach() >= 0
                        if pred_sign is not None:
                            target_sign = target_lambda2 >= 0
                            nci_color_f = nci_color_mask.float()
                            sign_correct = (pred_sign == target_sign).float() * nci_color_f
                            acc["nci_sign_correct"] += sign_correct.sum()
                            acc["nci_sign_count"] += nci_color_f.sum()

                            pos_mask = nci_color_mask & target_sign
                            neg_mask = nci_color_mask & (~target_sign)
                            acc["nci_sign_pos_correct"] += sign_correct[pos_mask].sum()
                            acc["nci_sign_pos_count"] += pos_mask.float().sum()
                            acc["nci_sign_neg_correct"] += sign_correct[neg_mask].sum()
                            acc["nci_sign_neg_count"] += neg_mask.float().sum()

                            tau = float(getattr(crit, "lambda2_tanh_tau", 0.0))
                            margin1_mask = nci_color_mask & (target_lambda2.abs() > tau)
                            margin2_mask = nci_color_mask & (target_lambda2.abs() > 2.0 * tau)
                            acc["nci_sign_margin1_correct"] += sign_correct[margin1_mask].sum()
                            acc["nci_sign_margin1_count"] += margin1_mask.float().sum()
                            acc["nci_sign_margin2_correct"] += sign_correct[margin2_mask].sum()
                            acc["nci_sign_margin2_count"] += margin2_mask.float().sum()

        for full_batch_cpu in self.valid_dl:
            # Keep the complete validation graph on CPU.  Moving all 65k
            # probes and all probe edges to CUDA before slicing defeats the
            # purpose of val_probe_micro_batch and can consume almost 24 GiB.
            p_max = int(full_batch_cpu["num_probes"].max().item())
            micro = self.val_probe_micro_batch if self.val_probe_micro_batch > 0 else p_max
            use_micro = (
                micro > 0
                and micro < p_max
                and hasattr(_infer_model, "atom_model")
                and hasattr(_infer_model, "probe_model")
            )

            try:
                if use_micro:
                    ranges = [(s, min(s + micro, p_max)) for s in range(0, p_max, micro)]
                    # atom_model only consumes system/QM/MM fields.  Reuse the
                    # first CPU-sliced batch to avoid transferring the full
                    # probe pool merely to compute atom representations.
                    atom_batch_cpu = self._slice_probe_batch(
                        full_batch_cpu,
                        ranges[0][0],
                        ranges[0][1],
                    )
                    atom_batch = self._to_device(atom_batch_cpu)
                    atom_repr_scalar, atom_repr_vector = _infer_model.atom_model(atom_batch)
                    del atom_batch_cpu, atom_batch
                    full_batch = None
                else:
                    atom_repr_scalar = atom_repr_vector = None
                    ranges = [(0, p_max)]
                    full_batch = self._to_device(full_batch_cpu)

                for start, end in ranges:
                    if use_micro:
                        batch_cpu = self._slice_probe_batch(full_batch_cpu, start, end)
                        batch = self._to_device(batch_cpu)
                        del batch_cpu
                    else:
                        batch = dict(full_batch)
                    if int(batch["num_probes"].max().item()) == 0:
                        continue

                    pred_grad = None
                    compute_color_metrics = self.validate_color_metrics
                    need_probe_xyz_grad = (
                        self.validate_grad_metrics
                        or (
                            compute_color_metrics
                            and bool(getattr(_infer_model, "needs_probe_grad_for_color", False))
                        )
                    )
                    if need_probe_xyz_grad:
                        # ── 前向传播（需要 autograd 以获取 ∇log(ρ̂)）────────
                        probe_xyz = batch["probe_xyz"].detach().requires_grad_(True)
                        batch["probe_xyz"] = probe_xyz

                        with torch.enable_grad():
                            if use_micro:
                                output = _infer_model.probe_model(
                                    batch,
                                    atom_repr_scalar,
                                    atom_repr_vector,
                                    compute_color=compute_color_metrics,
                                )
                            else:
                                output = _infer_model(batch, compute_color=compute_color_metrics)
                            log_preds = output["log_rho"] if isinstance(output, dict) else output

                            if self.validate_grad_metrics:
                                # The router exposes a region-aware public field:
                                # physical core, C2 transition, and the historical
                                # bounded neural field outside. Differentiate that
                                # field directly so validation matches inference.
                                public_rho = (
                                    output.get("public_rho")
                                    if isinstance(output, dict)
                                    else None
                                )
                                if isinstance(public_rho, torch.Tensor):
                                    pred_grad = torch.autograd.grad(
                                        outputs=public_rho.sum(), inputs=probe_xyz,
                                        create_graph=False,
                                    )[0] * crit.BOHR_TO_ANG
                                    output["_validation_grad_is_public"] = True
                                else:
                                    log_preds_for_grad = self._bound_log_rho_for_losses(log_preds)
                                    pred_grad = torch.autograd.grad(
                                        outputs=log_preds_for_grad.sum(), inputs=probe_xyz,
                                        create_graph=False,
                                    )[0]  # [B, P, 3]
                    else:
                        probe_xyz = None
                        if use_micro:
                            output = _infer_model.probe_model(
                                batch,
                                atom_repr_scalar,
                                atom_repr_vector,
                                compute_color=compute_color_metrics,
                            )
                        else:
                            output = _infer_model(batch, compute_color=compute_color_metrics)
                        log_preds = output["log_rho"] if isinstance(output, dict) else output

                    _accumulate_microbatch(batch, log_preds, pred_grad, output)
                    del batch, output, log_preds, pred_grad, probe_xyz

            except RuntimeError as e:
                if self._is_oom_error(e):
                    self._cleanup_after_oom()
                    validation_oom_skips += 1.0
                    if self.local_rank == 0 and self.global_rank == 0:
                        oom_stats = self._batch_size_stats(full_batch_cpu)
                        logging.warning(
                            f"验证 batch OOM，已跳过该验证 batch "
                            f"(max_qm={oom_stats['max_qm']}, "
                            f"max_mm={oom_stats['max_mm']}, "
                            f"max_probes={p_max}, "
                            f"max_probe_edges={oom_stats['max_probe_edges']}, "
                            f"micro={micro})"
                        )
                    continue
                raise

        # ── 多卡 all-reduce ───────────────────────────────────────────────────
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(
                validation_oom_skips,
                op=torch.distributed.ReduceOp.SUM,
            )
        if validation_oom_skips.item() > 0:
            # Never select a checkpoint from silently incomplete validation.
            # This is especially important in DDP, where an OOM on a nonzero
            # rank was previously absent from the rank-0 log.
            raise RuntimeError(
                "验证不完整：共有 "
                f"{int(validation_oom_skips.item())} 个 batch 因 OOM 被跳过；"
                "请减小 memory.val_probe_micro_batch 后重新验证。"
            )

        if torch.distributed.is_initialized():
            for v in acc.values():
                torch.distributed.all_reduce(v, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(raw_max, op=torch.distributed.ReduceOp.MAX)

        # ── 汇总指标 ─────────────────────────────────────────────────────────
        metrics = {}

        # (1) NMAPE_rho (%)
        den = acc["nmape_rho_den"].clamp(min=1e-12)
        global_nmape = acc["nmape_rho_num"] / den
        low_nmape = (
            acc["nmape_low_num"] / acc["nmape_low_den"].clamp(min=1e-12)
            if acc["nmape_low_den"].item() > 0
            else global_nmape
        )
        high_nmape = (
            acc["nmape_high_num"] / acc["nmape_high_den"].clamp(min=1e-12)
            if acc["nmape_high_den"].item() > 0
            else global_nmape
        )
        metrics["val/NMAPE_rho"] = (global_nmape * 100.0).item()
        metrics["val/NMAPE_rho_lt_0p1"] = (low_nmape * 100.0).item()
        metrics["val/NMAPE_rho_gt_0p1"] = (high_nmape * 100.0).item()
        metrics["val/RawLogRhoGT7"] = int(acc["raw_gt7"].item())
        metrics["val/RawLogRhoGT100"] = int(acc["raw_gt100"].item())
        metrics["val/RawLogRhoNonfinite"] = int(acc["raw_nonfinite"].item())
        metrics["val/RawLogRhoMax"] = raw_max.item()
        metrics["val/DensityLabelPoints"] = int(acc["density_label_points"].item())
        metrics["val/DensityExcludedPoints"] = int(acc["density_excluded_points"].item())

        # (2) NMAE_grad (%)
        if acc["grad_ref_sum"].item() > 0:
            metrics["val/NMAE_grad"] = (acc["grad_mae_sum"] / acc["grad_ref_sum"].clamp(min=1e-12) * 100.0).item()

        if self.validate_color_metrics and acc["nci_sign_count"].item() > 0:
            metrics["val/NCI_Sign_Acc"] = (
                acc["nci_sign_correct"] / acc["nci_sign_count"].clamp(min=1.0) * 100.0
            ).item()
            if acc["nci_sign_pos_count"].item() > 0:
                metrics["val/NCI_Sign_PosAcc"] = (
                    acc["nci_sign_pos_correct"]
                    / acc["nci_sign_pos_count"].clamp(min=1.0)
                    * 100.0
                ).item()
            if acc["nci_sign_neg_count"].item() > 0:
                metrics["val/NCI_Sign_NegAcc"] = (
                    acc["nci_sign_neg_correct"]
                    / acc["nci_sign_neg_count"].clamp(min=1.0)
                    * 100.0
                ).item()
            if acc["nci_sign_margin1_count"].item() > 0:
                metrics["val/NCI_Sign_Acc_absL2_gt_tau"] = (
                    acc["nci_sign_margin1_correct"]
                    / acc["nci_sign_margin1_count"].clamp(min=1.0)
                    * 100.0
                ).item()
            if acc["nci_sign_margin2_count"].item() > 0:
                metrics["val/NCI_Sign_Acc_absL2_gt_2tau"] = (
                    acc["nci_sign_margin2_correct"]
                    / acc["nci_sign_margin2_count"].clamp(min=1.0)
                    * 100.0
                ).item()

        model_select_score = 0.40 * global_nmape + 0.40 * low_nmape + 0.20 * high_nmape
        metrics["val/ModelSelectScore"] = (model_select_score * 100.0).item()

        return metrics
        

    def fit(self, train_dl, valid_dl, epochs):

        self.train_dl = train_dl
        # 直接保留 DataLoader 引用，让 _valid_epoch 正常流式迭代验证集。
        self.valid_dl = valid_dl
        target_epochs = int(epochs)
        if target_epochs <= 0:
            raise ValueError("epochs 必须是正整数")
        self._target_epochs = target_epochs

        epoch = self.start_epoch
        if epoch >= target_epochs and self.local_rank == 0 and self.global_rank == 0:
            logging.info(
                f"epoch: {epoch}/{target_epochs} 已达到目标 epoch，训练循环不再继续"
            )

        while epoch < target_epochs:
            self.current_epoch = int(epoch)
            sampler = getattr(self.train_dl, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            self.model.train()
            reached_step_limit = self._train_epoch()
            self.model.eval()
            if reached_step_limit:
                if self.local_rank == 0 and self.global_rank == 0:
                    logging.info(
                        f"step limit reached: {self.step}; saving a restartable smoke snapshot"
                    )
                    self._save_checkpoint(
                        epoch,
                        self.latest_checkpoint_path,
                        epochs_completed=epoch,
                    )
                    self._save_checkpoint(
                        epoch,
                        self.final_checkpoint_path,
                        epochs_completed=epoch,
                    )
                if torch.distributed.is_initialized():
                    torch.distributed.barrier()
                break
            epochs_completed = epoch + 1
            if self.local_rank == 0 and self.global_rank == 0:
                logging.info(
                    f"epoch: {epochs_completed}/{target_epochs} step: {self.step} "
                    "训练阶段完成，开始验证前保存 checkpoint_latest.pt"
                )
                self._save_checkpoint(
                    epoch,
                    self.latest_checkpoint_path,
                    epochs_completed=epochs_completed,
                )
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            should_validate = (
                epochs_completed % self.validation_interval_epochs == 0
                or epochs_completed == target_epochs
            )
            if not should_validate:
                if self.local_rank == 0 and self.global_rank == 0:
                    logging.info(
                        f"epoch: {epochs_completed}/{target_epochs} step: {self.step} "
                        f"validation deferred (interval={self.validation_interval_epochs})"
                    )
                epoch += 1
                continue
            validation_started = time.perf_counter()
            metrics = self._valid_epoch()
            metrics["val/WallSeconds"] = time.perf_counter() - validation_started
            if self.model_select_metric not in metrics:
                available = ", ".join(sorted(metrics))
                raise RuntimeError(
                    "配置的 checkpoint 选模指标不存在: "
                    f"{self.model_select_metric!r}; 当前验证指标: {available}"
                )
            select_score = float(metrics[self.model_select_metric])

            if self.local_rank == 0 and self.global_rank == 0:
                # 只在 rank 0 写日志和 checkpoint，避免多进程重复写入。
                logging.info(
                    f"epoch: {epochs_completed}/{target_epochs} step: {self.step} "
                    + " ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
                )
                for k, v in metrics.items(): self.tensorboard.add_scalar(k, v, global_step=self.step)
                self.tensorboard.flush()

                if "val/NMAPE_rho" in metrics:
                    self.best_nmape = min(self.best_nmape, metrics["val/NMAPE_rho"])

                checkpoint_is_safe = True
                if self.model_select_max_raw_gt7 is not None:
                    checkpoint_is_safe &= (
                        metrics.get("val/RawLogRhoGT7", 0)
                        <= int(self.model_select_max_raw_gt7)
                    )
                if self.model_select_max_raw_nonfinite is not None:
                    checkpoint_is_safe &= (
                        metrics.get("val/RawLogRhoNonfinite", 0)
                        <= int(self.model_select_max_raw_nonfinite)
                    )
                if not checkpoint_is_safe:
                    logging.warning(
                        "checkpoint 未通过 raw log-density 安全门，不替换 best: "
                        f"raw>7={metrics.get('val/RawLogRhoGT7', 0)} "
                        f"nonfinite={metrics.get('val/RawLogRhoNonfinite', 0)}"
                    )
                if not np.isfinite(select_score):
                    logging.warning(
                        "checkpoint 选模指标不是有限数，不替换 best: "
                        f"{self.model_select_metric}={select_score}"
                    )
                improved = checkpoint_is_safe and self._model_select_improved(select_score)
                if improved:
                    self.best_model_select_score = select_score

                # Persist the already-updated best fields. Saving latest before
                # these assignments made checkpoint metadata lag one epoch and
                # left first-epoch safe snapshots with misleading infinities.
                self._save_checkpoint(
                    epoch,
                    self.latest_checkpoint_path,
                    epochs_completed=epochs_completed,
                )
                if improved:
                    self._save_checkpoint(epoch, epochs_completed=epochs_completed)
                if epochs_completed == target_epochs:
                    self._save_checkpoint(
                        epoch,
                        self.final_checkpoint_path,
                        epochs_completed=epochs_completed,
                    )
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            # epoch 必须递增，DistributedSampler.set_epoch(epoch) 才会在下一轮产生新的洗牌顺序。
            epoch += 1
