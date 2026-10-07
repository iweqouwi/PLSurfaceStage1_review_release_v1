"""
QM/MM 电子结构性质预测训练入口。

具体功能：
  1. 读取 YAML 训练配置，构建 DeepDFT-PaiNN 模型、QMField 数据集和多任务损失。
  2. 在单机多 GPU 上使用 torch.multiprocessing.spawn 启动 DDP 训练。
  3. 支持自动选择空闲 GPU，也支持在配置文件中显式指定物理 GPU 编号。
  4. 支持从 checkpoint 断点续训，并把日志、TensorBoard 和 checkpoint 写入配置目录。

	用法示例：
	  从发布的基座训练配置启动训练：
	    python -u src/train_qmmm.py \
	      --config experiments/r2scan3c_base_train_eval/configs/painn_r2scan3c_base_train.yaml

	  检查最终配置并构建模型，不启动训练：
	    python -u src/train_qmmm.py \
	      --config experiments/r2scan3c_base_train_eval/configs/charge3net_r2scan3c_base_train.yaml \
	      --print-config \
	      --dry-run

	  后台运行并保存日志：
	    nohup python -u src/train_qmmm.py \
	      --config experiments/r2scan3c_base_train_eval/configs/painn_r2scan3c_base_train.yaml \
	      > train.log 2>&1 &

命令行参数：
  --config, -c:
      YAML 配置文件路径。配置中包含数据目录、模型超参数、loss 权重、
      DDP 进程数、GPU 列表、优化器和学习率调度等设置。
  --dry-run:
      可选，只解析、校验配置并构建模型，不分配 GPU 或启动训练。
  --print-config:
      可选，打印 extends 合并和内部规范化后的最终配置，方便归档审计。

单位约定：
  坐标保持 Å；电子结构标签保持原子单位，包括 rho_au、grad_rho_au
  和 lambda2_au。loss.py 负责把 autograd 的 Å 坐标导数
  换算到与目标梯度一致的单位。
"""

import os
import sys
import argparse
import socket
import copy
import hashlib
import re
from pathlib import Path
import yaml
import subprocess  # 用于调用系统的 nvidia-smi 命令获取显卡信息
from functools import partial

# 确保项目根目录在 Python 路径中，以便后续能够正常导入 src. 下的代码
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import torch.multiprocessing as mp
from datetime import timedelta
from torch.distributed import init_process_group, destroy_process_group

# ── 项目内部模块导入（保持原样） ───────────────────────────────────────────────
from src.data.graph_construction import GraphConstructor
from src.data.dataset import DensityDatamodule
from src.models.deepdft_painn import DeepDFTPainnModel
from src.models.charge3net_adapter import make_charge3net_model
from src.models.loss import QMFieldMultiTaskLoss
from src.trainer import Trainer
from src.models.scheduler import PowerDecayScheduler


# =============================================================================
# 辅助函数：自动检测并挑选空闲显卡
# =============================================================================
def get_free_gpus(num_required: int, max_memory_usage: int = 2048) -> list:
    """
    这个函数的作用是像“抢座”一样，帮你自动找到机器上空闲的显卡。
    它会调用显卡驱动的命令，找出已用显存小于 max_memory_usage 的卡，
    并优先把剩余显存最大的卡分配给你。
    """
    try:
        # 调用系统的 nvidia-smi 命令，查询每张卡的编号、已用显存和空闲显存
        smi_output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.used,memory.free', '--format=csv,nounits,noheader'],
            encoding='utf-8'
        )
        
        available_gpus = []
        # 按行解析 nvidia-smi 的输出
        for line in smi_output.strip().split('\n'):
            if not line.strip():
                continue
                
            # 解析出：卡号, 已用显存, 剩余显存
            idx, mem_used, mem_free = [x.strip() for x in line.split(',')]
            
            # 如果已用显存低于我们设置的阈值（默认 2048 MB），就认为它是“空闲”的
            if int(mem_used) < max_memory_usage:
                available_gpus.append({
                    'index': idx,
                    'free_mem': int(mem_free)
                })
        
        # 【关键步骤】按照剩余显存 (free_mem) 从大到小排序，优先用最空的卡
        available_gpus.sort(key=lambda x: x['free_mem'], reverse=True)
        
        # 检查找到的空闲卡数量够不够你要的配置 (num_required)
        if len(available_gpus) < num_required:
            found_indices = [g['index'] for g in available_gpus]
            raise RuntimeError(
                f"需要 {num_required} 张空闲 GPU，但只找到 {len(available_gpus)} 张符合条件的 GPU。空闲列表: {found_indices}"
            )
        
        # 截取你需要数量的卡，只保留它们的真实物理编号（比如 ['2', '3']）
        selected_gpus = [g['index'] for g in available_gpus[:num_required]]
        
        return selected_gpus
        
    except Exception as e:
        raise RuntimeError(f"检测空闲 GPU 失败，请检查 nvidia-smi 是否可用: {e}")


def normalize_gpu_ids(raw_gpu_ids) -> list[str]:
    """规范化配置中的物理 GPU 编号；空值表示由脚本自动挑选空闲 GPU。"""
    if raw_gpu_ids is None:
        return []

    if isinstance(raw_gpu_ids, str):
        raw_gpu_ids = raw_gpu_ids.strip()
        if not raw_gpu_ids:
            return []
        gpu_ids = [item.strip() for item in raw_gpu_ids.split(",") if item.strip()]
    elif isinstance(raw_gpu_ids, (list, tuple)):
        gpu_ids = [str(item).strip() for item in raw_gpu_ids if str(item).strip()]
    else:
        raise ValueError("gpu_ids 必须是列表（如 [0, 3]）、逗号分隔字符串（如 '0,3'）或空值")

    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"gpu_ids 中存在重复 GPU 编号: {gpu_ids}")

    invalid_ids = [gpu_id for gpu_id in gpu_ids if not gpu_id.isdigit()]
    if invalid_ids:
        raise ValueError(f"gpu_ids 只能包含物理 GPU 数字编号，非法值: {invalid_ids}")

    return gpu_ids


def is_port_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def choose_master_port(preferred_port: int, host: str = "127.0.0.1") -> int:
    """优先使用 preferred_port；若端口被占用，则向操作系统申请一个本地空闲端口。"""
    if is_port_available(host, preferred_port):
        return preferred_port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def normalize_float32_matmul_precision(value) -> str:
    """Normalize torch.set_float32_matmul_precision values."""
    raw = str(value or "medium").strip().lower()
    aliases = {
        "default": "medium",
        "tf32": "medium",
        "fast": "medium",
        "highest": "highest",
        "fp32": "highest",
        "high": "high",
        "medium": "medium",
    }
    precision = aliases.get(raw, raw)
    if precision not in {"highest", "high", "medium"}:
        raise ValueError("precision.float32_matmul_precision must be one of: highest, high, medium")
    return precision


def configure_float32_matmul_precision(cfg: dict, rank: int) -> str:
    """Apply global matmul precision before model construction."""
    precision_cfg = cfg.setdefault("precision", {})
    precision = normalize_float32_matmul_precision(
        precision_cfg.get("float32_matmul_precision", "medium")
    )
    precision_cfg["float32_matmul_precision"] = precision
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(precision)
    elif rank == 0:
        print("[precision] torch.set_float32_matmul_precision 不可用，跳过 TF32 matmul 设置")
    return precision


def normalize_adamw_impl(value) -> str:
    raw = str(value or "foreach").strip().lower().replace("-", "_")
    aliases = {
        "auto": "foreach",
        "none": "default",
        "torch": "default",
        "loop": "for_loop",
        "forloop": "for_loop",
    }
    impl = aliases.get(raw, raw)
    if impl not in {"default", "foreach", "fused", "for_loop"}:
        raise ValueError("optimizer.impl must be one of: default, foreach, fused, for_loop")
    return impl


def build_adamw_optimizer(params, optimizer_cfg: dict, rank: int):
    """Build AdamW with an explicit implementation path.

    GPU3 smoke tests showed foreach/fused AdamW were faster than the default
    path while preserving finite loss and gradients.  foreach is the default
    because it is broadly supported across CUDA/PyTorch builds; fused remains
    opt-in through config/CLI.
    """
    impl = normalize_adamw_impl(optimizer_cfg.get("impl", "foreach"))
    base_kwargs = {
        "lr": optimizer_cfg["lr"],
        "weight_decay": optimizer_cfg.get("weight_decay", 0.0),
        "betas": tuple(optimizer_cfg.get("betas", [0.9, 0.999])),
        "eps": optimizer_cfg.get("eps", 1e-8),
    }
    impl_kwargs = {
        "default": {},
        "foreach": {"foreach": True},
        "fused": {"fused": True},
        "for_loop": {"foreach": False, "fused": False},
    }[impl]

    try:
        optimizer = torch.optim.AdamW(params, **base_kwargs, **impl_kwargs)
        return optimizer, impl
    except (TypeError, RuntimeError) as exc:
        if impl == "default":
            raise
        if rank == 0:
            print(f"[optimizer] AdamW impl={impl} 不可用，回退 default。原因: {exc}")
        return torch.optim.AdamW(params, **base_kwargs), "default"


def resolve_target_epochs(cfg: dict) -> int:
    """解析 epoch 训练预算。"""
    if cfg.get("epochs") is None:
        raise ValueError("训练配置必须设置顶层 epochs")
    epochs = int(cfg["epochs"])
    if epochs <= 0:
        raise ValueError("epochs 必须是正整数")
    return epochs


BACKBONE_TO_BACKEND = {
    "painn": "deepdft_painn",
    "deepdft_painn": "deepdft_painn",
    "charge3net": "deepdft_charge3net",
    "deepdft_charge3net": "deepdft_charge3net",
    "deepdft_charge3net_official": "deepdft_charge3net",
}


BACKEND_TO_BACKBONE = {
    "deepdft_painn": "painn",
    "deepdft_charge3net": "charge3net",
    "deepdft_charge3net_official": "charge3net",
}


def _deep_update(base: dict, update: dict) -> dict:
    for key, value in (update or {}).items():
        if (
            isinstance(value, dict)
            and isinstance(base.get(key), dict)
        ):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


_ENV_REFERENCE = re.compile(r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)\}|(?P<plain>[A-Za-z_][A-Za-z0-9_]*))")


def _expand_config_environment(value):
    """Recursively expand environment variables in a public YAML configuration.

    Published configs name data and output roots through ``PLSURFACE_*``
    variables.  Expanding after ``extends`` has been resolved means a child
    config can override either a complete path or just the variable-bearing
    parent value.  A missing referenced variable is an actionable setup error;
    silently retaining ``${...}`` would otherwise lead to confusing HDF5 path
    errors later in a long training or inference job.
    """

    if isinstance(value, dict):
        return {key: _expand_config_environment(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_expand_config_environment(child) for child in value]
    if isinstance(value, tuple):
        return tuple(_expand_config_environment(child) for child in value)
    if not isinstance(value, str):
        return value

    missing = []
    for match in _ENV_REFERENCE.finditer(value):
        name = match.group("braced") or match.group("plain")
        if name not in os.environ:
            missing.append(name)
    if missing:
        raise EnvironmentError(
            "Configuration references unset environment variable(s): "
            + ", ".join(sorted(set(missing)))
        )
    return os.path.expandvars(os.path.expanduser(value))


def load_config_file(config_path: str | os.PathLike, _seen: set[Path] | None = None) -> dict:
    """Load a YAML config, resolving ``extends`` and public path variables."""
    path = Path(config_path).expanduser().resolve()
    seen = set() if _seen is None else set(_seen)
    if path in seen:
        chain = " -> ".join(str(p) for p in [*seen, path])
        raise ValueError(f"配置 extends 存在循环引用: {chain}")
    seen.add(path)

    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件必须是 YAML mapping: {path}")

    parent_ref = cfg.pop("extends", None)
    if parent_ref is None:
        return _expand_config_environment(cfg)

    parent_ref = _expand_config_environment(parent_ref)
    parent_path = Path(parent_ref).expanduser()
    if not parent_path.is_absolute():
        parent_path = path.parent / parent_path
    parent_cfg = load_config_file(parent_path, seen)
    return _expand_config_environment(_deep_update(parent_cfg, cfg))


RUN_KEYS = {
    "seed",
    "epochs",
    "nprocs",
    "gpu_ids",
    "master_port",
    "gpu_memory_threshold_mb",
    "log_dir",
    "checkpoint_path",
    "initialization_checkpoint_path",
    "log_steps",
    "checkpoint_steps",
}


def normalize_model_backend(cfg: dict) -> tuple[str, str]:
    model_cfg = cfg.setdefault("model", {})
    raw = model_cfg.get("backbone", model_cfg.get("backend"))
    if raw is None:
        raise ValueError("训练配置必须显式设置 model.backbone")
    key = str(raw).strip().lower()
    backend = BACKBONE_TO_BACKEND.get(key)
    if backend is None:
        raise ValueError("model.backbone/backend 只支持 painn 或 charge3net")
    backbone = BACKEND_TO_BACKBONE[backend]
    model_cfg["backbone"] = backbone
    model_cfg["backend"] = backend
    return backbone, backend


def normalize_run_section(cfg: dict) -> None:
    run_cfg = cfg.get("run") or {}
    if run_cfg and not isinstance(run_cfg, dict):
        raise ValueError("run 必须是 mapping")
    for key, value in run_cfg.items():
        if key not in RUN_KEYS:
            raise ValueError(f"未知 run 配置项: {key}")
        cfg[key] = copy.deepcopy(value)


def normalize_model_section(cfg: dict) -> None:
    model_cfg = cfg.setdefault("model", {})
    qmmm_field = model_cfg.get("qmmm_field", model_cfg.get("qmmm_field_defaults", {})) or {}
    if not isinstance(qmmm_field, dict):
        raise ValueError("model.qmmm_field 必须是 mapping")

    if "backbones" in model_cfg:
        raise ValueError("model.backbones 已废弃；请在具体实验配置中使用 model.painn 或 model.charge3net")

    specs = {
        "deepdft_painn": ("deepdft_painn", "painn"),
        "deepdft_charge3net": (
            "deepdft_charge3net",
            "deepdft_charge3net_official",
            "charge3net",
        ),
    }
    for target_key, source_keys in specs.items():
        found = False
        merged = {}
        _deep_update(merged, copy.deepcopy(qmmm_field))
        for source_key in source_keys:
            if source_key not in model_cfg:
                continue
            value = model_cfg[source_key]
            if not isinstance(value, dict):
                raise ValueError(f"model.{source_key} 必须是 mapping")
            found = True
            _deep_update(merged, copy.deepcopy(value))
        if found:
            model_cfg[target_key] = merged


def prepare_training_config(cfg: dict) -> dict:
    """Normalize author-friendly config sections to the training runtime schema."""
    if not isinstance(cfg, dict):
        raise ValueError("训练配置必须是 mapping")
    if "profiles" in cfg or "profile" in cfg:
        raise ValueError("profiles/profile 已废弃；请使用独立 experiments/*.yaml 表达训练任务")
    normalize_run_section(cfg)
    normalize_model_section(cfg)
    normalize_model_backend(cfg)
    return cfg


def _require_mapping(parent: dict, key: str) -> dict:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} 必须是 mapping")
    return value


def _require_keys(mapping: dict, path: str, keys: tuple[str, ...]) -> None:
    missing = [key for key in keys if key not in mapping or mapping[key] is None]
    if missing:
        raise ValueError(f"{path} 缺少必填项: {missing}")


def validate_training_config(cfg: dict) -> None:
    """Fail fast when an experiment YAML is incomplete."""
    _require_keys(
        cfg,
        "run",
        (
            "seed",
            "epochs",
            "nprocs",
            "gpu_memory_threshold_mb",
            "log_dir",
            "log_steps",
        ),
    )
    resolve_target_epochs(cfg)
    if int(cfg["nprocs"]) <= 0:
        raise ValueError("run.nprocs 必须是正整数")
    if int(cfg.get("checkpoint_steps", 0) or 0) < 0:
        raise ValueError("run.checkpoint_steps 不能为负数")

    data_cfg = _require_mapping(cfg, "data")
    _require_keys(
        data_cfg,
        "data",
        (
            "data_root",
            "batch_size",
            "val_batch_size",
            "train_probes",
            "val_probes",
            "val_frac",
            "train_workers",
            "val_workers",
        ),
    )
    for key in ("batch_size", "val_batch_size", "train_probes", "val_probes"):
        if int(data_cfg[key]) <= 0:
            raise ValueError(f"data.{key} 必须是正整数")

    graph_cfg = _require_mapping(cfg, "graph")
    _require_keys(graph_cfg, "graph", ("cutoff",))
    if float(graph_cfg["cutoff"]) <= 0.0:
        raise ValueError("graph.cutoff 必须为正数")

    model_cfg = _require_mapping(cfg, "model")
    backbone, backend = normalize_model_backend(cfg)
    required_model_key = {
        "painn": "deepdft_painn",
        "charge3net": "deepdft_charge3net",
    }[backbone]
    if required_model_key not in model_cfg:
        raise ValueError(f"model.{backbone} 缺失或未规范化为 model.{required_model_key}")
    if backend == "deepdft_painn":
        _require_keys(model_cfg[required_model_key], f"model.{backbone}", ("num_interactions", "hidden_size"))
    else:
        _require_keys(model_cfg[required_model_key], f"model.{backbone}", ("num_interactions", "num_neighbors", "mul", "lmax"))

    optimizer_cfg = _require_mapping(cfg, "optimizer")
    _require_keys(optimizer_cfg, "optimizer", ("lr",))
    scheduler_cfg = _require_mapping(cfg, "scheduler")
    _require_keys(scheduler_cfg, "scheduler", ("alpha", "beta"))
    _require_mapping(cfg, "loss")
    _require_mapping(cfg, "memory")
    _require_mapping(cfg, "resume")
    training_cfg = cfg.get("training", {})
    if not isinstance(training_cfg, dict):
        raise ValueError("training 必须是 mapping")
    density_only = bool(training_cfg.get("density_only", False))
    no_curriculum = bool(training_cfg.get("no_curriculum", False))
    if density_only:
        if not no_curriculum:
            raise ValueError(
                "density_only requires training.no_curriculum=true; "
                "do not emulate it with phase boundaries"
            )
        loss_cfg = cfg["loss"]
        if bool(loss_cfg.get("compute_probe_grad", False)):
            raise ValueError("density_only requires loss.compute_probe_grad=false")
        if float(loss_cfg.get("w_grad", 0.0)) != 0.0:
            raise ValueError("density_only requires loss.w_grad=0")
        if float(loss_cfg.get("w_sign", loss_cfg.get("w_color", 0.0))) != 0.0:
            raise ValueError("density_only requires loss.w_sign=0")
        if not cfg.get("initialization_checkpoint_path"):
            raise ValueError(
                "density_only ablations require initialization_checkpoint_path"
            )
        validation_cfg = cfg.get("validation", {})
        if bool(validation_cfg.get("grad_metrics", False)):
            raise ValueError("density_only requires validation.grad_metrics=false")
        if bool(validation_cfg.get("color_metrics", validation_cfg.get("sign_metrics", False))):
            raise ValueError("density_only requires validation.color_metrics=false")
    elif no_curriculum:
        raise ValueError("training.no_curriculum is only valid with density_only=true")
    if "validation" in cfg:
        validation_cfg = cfg["validation"]
        if not isinstance(validation_cfg, dict):
            raise ValueError("validation 必须是 mapping")
        model_select_metric = str(
            validation_cfg.get("model_select_metric", "val/ModelSelectScore")
        ).strip()
        if not model_select_metric:
            raise ValueError("validation.model_select_metric 不能为空")
        model_select_mode = str(
            validation_cfg.get("model_select_mode", "min")
        ).strip().lower()
        if model_select_mode not in {"min", "max"}:
            raise ValueError("validation.model_select_mode 只能是 min 或 max")


def dry_run_training_config(cfg: dict) -> None:
    model = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
    apply_trainable_policy(model, cfg, rank=0)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        "[dry-run] "
        f"backend={cfg['model']['backend']} "
        f"model={type(model).__name__} "
        f"params={n_params:,} trainable={n_trainable:,} "
        f"epochs={cfg['epochs']} nprocs={cfg['nprocs']} "
        f"gpu_ids={cfg.get('gpu_ids', [])}"
    )


def model_state_sha256(state_dict: dict) -> str:
    """Return a deterministic content hash for a model state dictionary."""
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        value = state_dict[key]
        digest.update(key.encode("utf-8"))
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"state_dict entry {key!r} is not a tensor")
        tensor = value.detach().cpu().contiguous()
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def strict_load_initialization_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | os.PathLike,
) -> str:
    """Strictly restore the paired initial state before the optimizer exists."""
    path = Path(checkpoint_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"initialization checkpoint does not exist: {path}")
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError("initialization checkpoint must be a mapping")
    state_dict = payload.get("model", payload.get("state_dict", payload))
    if not isinstance(state_dict, dict):
        raise TypeError("initialization checkpoint has no model state_dict")
    state_hash = model_state_sha256(state_dict)
    expected_hash = payload.get("state_dict_sha256")
    if expected_hash is not None and str(expected_hash) != state_hash:
        raise RuntimeError(
            "initialization checkpoint state hash mismatch: "
            f"expected {expected_hash}, got {state_hash}"
        )
    model.load_state_dict(state_dict, strict=True)
    loaded_hash = model_state_sha256(model.state_dict())
    if loaded_hash != state_hash:
        raise RuntimeError(
            "strict initialization load succeeded but model state hash differs"
        )
    return loaded_hash


def apply_trainable_policy(model: torch.nn.Module, cfg: dict, rank: int) -> None:
    trainable_cfg = cfg.get("trainable") or {}
    policy = str(trainable_cfg.get("policy", "all")).strip().lower()
    if bool(trainable_cfg.get("freeze_except_color_head", False)):
        policy = "color_head"
    aliases = {
        "full": "all",
        "probe": "probe_density",
        "head": "density_head",
        "color": "color_head",
    }
    policy = aliases.get(policy, policy)
    if policy == "all":
        return
    if policy not in {"probe_density", "density_head", "color_head"}:
        raise ValueError(
            "trainable.policy must be one of: all, probe_density, density_head, color_head"
        )

    color_tokens = tuple(trainable_cfg.get("color_head_name_tokens", [
        "head_color",
        "color_classifier",
    ]))
    # PaiNN and Charge3Net expose the same semantic probe stages under
    # different module names.  Keep the public policy architecture-neutral:
    # ``probe_density`` means the complete atom-to-probe density decoder, not
    # specifically PaiNN's historical ``probe_readout`` attribute.
    probe_prefixes = ("probe_readout.", "probe_decoder.")
    density_head_prefixes = (
        "probe_readout.head_density.",
        "probe_decoder.density_readout.",
    )
    density_head_exact = {"probe_decoder.log_rho_bias"}
    trainable_names = []
    for name, param in model.named_parameters():
        if policy == "color_head":
            trainable = any(token in name for token in color_tokens)
        elif policy == "density_head":
            trainable = (
                name in density_head_exact
                or name.startswith(density_head_prefixes)
            )
        else:
            trainable = (
                name.startswith(probe_prefixes)
                and not any(token in name for token in color_tokens)
            )
        param.requires_grad = bool(trainable)
        if param.requires_grad:
            trainable_names.append(name)

    if not trainable_names:
        raise ValueError(f"trainable.policy={policy!r} 没有匹配到参数")

    loss_cfg = cfg.setdefault("loss", {})
    if policy == "color_head":
        loss_cfg["w_rho"] = 0.0
        loss_cfg["w_grad"] = 0.0
        loss_cfg["compute_probe_grad"] = False
        loss_cfg["phase1_end"] = 0
        loss_cfg["phase2_end"] = 0

    if rank == 0:
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"[trainable] policy={policy}: "
            f"训练 {len(trainable_names)} 个参数张量，"
            f"共 {n_trainable:,} 个参数"
        )


def apply_density_only_freeze(model: torch.nn.Module, cfg: dict, rank: int) -> None:
    """Keep auxiliary compatibility modules fixed in density-only experiments."""
    training_cfg = cfg.get("training") or {}
    if not bool(training_cfg.get("density_only", False)):
        return
    trainable_cfg = cfg.get("trainable") or {}
    auxiliary_tokens = tuple(trainable_cfg.get("color_head_name_tokens", [
        "head_color",
        "color_classifier",
    ]))
    frozen = 0
    for name, parameter in model.named_parameters():
        if any(token in name for token in auxiliary_tokens):
            parameter.requires_grad_(False)
            frozen += parameter.numel()
    if frozen <= 0:
        raise RuntimeError("density_only could not identify auxiliary head parameters")
    if rank == 0:
        print(f"[density-only] fixed auxiliary parameters: {frozen:,}")


# =============================================================================
# 模型工厂：根据配置文件实例化模型 (保持原样)
# =============================================================================
def build_model(cfg: dict, cutoff: float) -> torch.nn.Module:
    """根据 cfg["model"]["backend"] 实例化对应模型。"""
    m = cfg["model"]
    _backbone, backend = normalize_model_backend(cfg)

    if backend == "deepdft_painn":
        p = m.get("deepdft_painn", {})
        decoder = p.get("probe_decoder", {})
        obsolete_painn_keys = {
            "field_channels",
            "probe_decoder_type",
            "e3_probe_num_interactions",
            "e3_probe_num_neighbors",
            "e3_probe_mul",
            "e3_probe_lmax",
            "e3_probe_basis",
            "e3_probe_num_basis",
            "e3_probe_radial_hidden",
        }
        obsolete_decoder_keys = {
            "type",
            "num_interactions",
            "num_neighbors",
            "mul",
            "hidden_size",
            "lmax",
            "basis",
            "num_basis",
            "radial_hidden",
        }
        found_obsolete = sorted(
            key for key in obsolete_painn_keys if key in p
        ) + sorted(
            f"probe_decoder.{key}" for key in obsolete_decoder_keys if key in decoder
        )
        if found_obsolete:
            raise ValueError(
                "PaiNN only supports the native probe readout; remove obsolete "
                "e3/tensor decoder settings: " + ", ".join(found_obsolete)
            )
        model = DeepDFTPainnModel(
            num_interactions        = p.get("num_interactions", 3),
            hidden_size             = p.get("hidden_size", 128),
            cutoff                  = cutoff,
            distance_embedding_size = p.get("distance_embedding_size") or None,
            output_bias_init        = p.get("output_bias_init", -6.10),
            mm_eps                  = p.get("mm_eps", 1e-8),
            mm_field_chunk_size     = p.get("mm_field_chunk_size", 1024),
            field_transform_mode    = p.get("field_transform_mode", "asinh_rescaled"),
            field_input_mode        = p.get("field_input_mode", "full"),
            field_center_mode       = p.get("field_center_mode", "none"),
            field_v_scale           = p.get("field_v_scale", 10.0),
            field_e_scale           = p.get("field_e_scale", 1.0),
            field_feature_clip      = p.get("field_feature_clip", 6.0),
            use_potential_gauge_residual = p.get("use_potential_gauge_residual", False),
            use_mm_field_embedding  = p.get("use_mm_field_embedding", True),
            color_hidden_size       = decoder.get("color_hidden", p.get("color_hidden", None)),
            color_dropout           = decoder.get("color_dropout", p.get("color_dropout", 0.0)),
            probe_update_residual_bound = decoder.get("update_residual_bound", None),
            probe_update_residual_bound_mode = decoder.get("update_residual_bound_mode", "none"),
            iodine_near_core_correction = decoder.get("iodine_near_core_correction", None),
            element_radial_residual_gate = decoder.get("element_radial_residual_gate", None),
            element_physics_trust_router = decoder.get("element_physics_trust_router", None),
        )
    elif backend in {"deepdft_charge3net", "deepdft_charge3net_official"}:
        model = make_charge3net_model(backend, m, cutoff)
    else:
        raise ValueError(f"未知的模型后端 backend='{backend}'")

    return model


# =============================================================================
# 单进程训练函数（每张显卡都会独立运行一遍这个函数）
# =============================================================================
def train_worker(rank: int, cfg: dict):
    """
    这就是多卡训练真正的干活函数。
    假设你申请了 4 张卡，系统会克隆出 4 个进程，它们会同时执行这个函数。
    参数 `rank` 代表当前进程分配到的“逻辑卡号”（0, 1, 2, 3）。
    """
    
    # 1. 设置随机数种子，注意加上 rank！
    # 为什么？为了保证每次训练可复现，同时又保证不同显卡上的数据增强/随机采样不一样。
    torch.manual_seed(cfg["seed"] + rank)
    np.random.seed(cfg["seed"] + rank)

    distributed = int(cfg["nprocs"]) > 1

    # 2. 初始化分布式通信组 (DDP 的核心)
    # 这一步让不同显卡上的进程相互“打招呼”并连接起来，方便后面算完梯度互相平均。
    # 因为是单机多卡，world_size (总卡数) 就是 cfg["nprocs"]。
    if distributed:
        init_process_group(
            backend="nccl",              # NVIDIA 卡的官方推荐通信后端
            init_method="env://",        # 读取我们在 main 函数里配置的环境变量来寻址
            rank=rank,                   # 告诉系统我是第几号卡
            world_size=cfg["nprocs"],    # 告诉系统总共有几张卡
            timeout=timedelta(minutes=10),# 如果10分钟连不上就报错超时
        )
    
    # 3. 【极度重要】将当前进程与它专属的显卡绑定！
    # 比如 rank=1 的进程，只允许使用 cuda:1 显卡。如果不写这句，所有进程都会挤到 cuda:0 上导致显存爆炸。
    torch.cuda.set_device(rank) 
    matmul_precision = configure_float32_matmul_precision(cfg, rank)

    print(f"[Rank {rank}/{cfg['nprocs']}] 初始化完成，正在使用逻辑 GPU cuda:{rank} 训练。")

    # 4. 初始化数据模块, partial 叫做偏函数, 提前帮一个函数“填好”部分参数，然后返回一个新的、需要参数更少的函数。
    graph_constructor_factory = partial(GraphConstructor, cutoff=cfg["graph"]["cutoff"])
    d = cfg["data"] # 这个 d 就是配置文件里 data: 下的所有配置项，方便我们后续调用
    datamodule = DensityDatamodule(
        data_root          = d["data_root"],
        graph_constructor  = graph_constructor_factory,
        train_probes       = d["train_probes"],
        val_probes         = d["val_probes"],
        test_probes        = d.get("test_probes", d["val_probes"]),
        train_sampling_seed = d.get("train_sampling_seed", d.get("loader_seed", cfg["seed"])),
        val_sampling_seed  = d.get("val_sampling_seed", None),
        test_sampling_seed = d.get("test_sampling_seed", None),
        train_graph_kwargs = {
            "controlled_probe_manifest": d.get("train_controlled_probe_manifest"),
            "controlled_probes": d.get("train_controlled_probes", 0),
            "controlled_element_repeat_factors": d.get(
                "train_controlled_element_repeat_factors", {}
            ),
            "controlled_shell_repeat_factors": d.get(
                "train_controlled_shell_repeat_factors", {}
            ),
            "controlled_loss_weight": d.get("train_controlled_loss_weight", 1.0),
        },
        batch_size         = d["batch_size"],
        val_batch_size     = d.get("val_batch_size", d["batch_size"]),
        train_workers      = d["train_workers"],
        val_workers        = d["val_workers"],
        pin_memory         = d.get("pin_memory", False),
        train_persistent_workers = d.get("train_persistent_workers", d.get("persistent_workers", False)),
        val_persistent_workers   = d.get("val_persistent_workers", d.get("persistent_workers", False)),
        train_prefetch_factor    = d.get("train_prefetch_factor", d.get("prefetch_factor", None)),
        val_prefetch_factor      = d.get("val_prefetch_factor", d.get("prefetch_factor", None)),
        val_frac           = d["val_frac"],
        split_file         = d.get("split_file", None),
        drop_last          = d.get("drop_last", False),
        loader_seed        = d.get("loader_seed", cfg["seed"]),
    )

    # 5. 构建模型与损失函数
    model = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
    initialization_state_hash = None
    initialization_checkpoint_path = cfg.get("initialization_checkpoint_path")
    if initialization_checkpoint_path:
        initialization_state_hash = strict_load_initialization_checkpoint(
            model,
            initialization_checkpoint_path,
        )
    apply_trainable_policy(model, cfg, rank)
    apply_density_only_freeze(model, cfg, rank)

    # 只有 0 号主进程负责打印信息，防止 4 张卡同时打印导致屏幕信息重复混乱
    if rank == 0:
        backend = cfg["model"].get("backend", "painn_single").lower()
        n_params = sum(p.numel() for p in model.parameters())
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"模型后端：{backend.upper()}  |  参数量：{n_params:,} ({n_params / 1e6:.2f}M) "
            f"| 可训练：{n_trainable:,} ({n_trainable / 1e6:.2f}M)"
        )

    l = cfg["loss"]
    # QMFieldMultiTaskLoss 只接收真正参与训练优化的超参数。
    # sign(lambda2)*rho 在推理阶段由 sign_logit 与 rho 派生，不作为独立
    # 回归目标；sign head 用 soft lambda2 标签训练。
    criterion = QMFieldMultiTaskLoss(
        eps            = l.get("eps",            1e-8),
        huber_delta    = l.get("huber_delta",    1.0),
        alpha_dir      = l.get("alpha_dir",      0.1),
        rho_log_min    = l.get("rho_log_min",    -30.0),
        rho_log_max    = l.get("rho_log_max",    6.0),
        log_rho_bound_mode = l.get("log_rho_bound_mode", "soft"),
        log_rho_bound_tau = l.get("log_rho_bound_tau", 1.0),
        log_rho_diff_clip = l.get("log_rho_diff_clip", 100.0),
        log_rho_diff_clip_mode = l.get("log_rho_diff_clip_mode", "hard"),
        grad_huber_delta = l.get("grad_huber_delta", 2.0),
        grad_diff_clip = l.get("grad_diff_clip", 100.0),
        grad_diff_clip_mode = l.get("grad_diff_clip_mode", "hard"),
        lambda2_tanh_tau = l.get("lambda2_tanh_tau", 0.02),
        sign_nci_focus_weight = l.get("sign_nci_focus_weight", 1.0),
        sign_background_weight = l.get("sign_background_weight", 0.25),
        sign_rdg_focus_max = l.get("sign_rdg_focus_max", 0.70),
        sign_rho_focus_max = l.get("sign_rho_focus_max", 0.12),
        phase1_end     = l.get("phase1_end",     10),
        phase2_end     = l.get("phase2_end",     40),
        w_rho          = l.get("w_rho"),
        w_sign         = l.get("w_sign", l.get("w_color")),
        w_grad         = l.get("w_grad"),
        density_exclusion_radii_angs = l.get("density_exclusion_radii_angs"),
        density_only   = bool((cfg.get("training") or {}).get("density_only", False)),
    )

    compute_probe_grad = l.get("compute_probe_grad", False)

    if rank == 0:
        print(f"损失函数：{criterion}")
        if compute_probe_grad:
            print("  ↳ 已启用探针坐标梯度监督，训练显存占用将增加约 30~50%")
        if initialization_state_hash:
            print(f"[initialization] strict state hash: {initialization_state_hash}")
        precision_cfg = cfg.get("precision", {})
        print(
            "AMP 精度："
            f"{precision_cfg.get('amp_precision', 'fp32')} "
            f"(loss_policy={precision_cfg.get('amp_loss_policy', 'fp32_loss')})"
        )
        print(f"FP32 matmul precision：{matmul_precision}")
        print(
            "DataLoader："
            f"train_workers={d['train_workers']} val_workers={d['val_workers']} "
            f"pin_memory={d.get('pin_memory', False)} "
            f"train_persistent={d.get('train_persistent_workers', d.get('persistent_workers', False))} "
            f"train_prefetch={d.get('train_prefetch_factor', d.get('prefetch_factor', None))}"
        )

    # 6. 设置优化器和学习率调度器
    o = cfg["optimizer"]
    all_params = (
        [p for p in model.parameters() if p.requires_grad]
        + [p for p in criterion.parameters() if p.requires_grad]
    )
    if not all_params:
        raise ValueError("没有可训练参数；请检查 trainable 配置")
    optimizer, optimizer_impl = build_adamw_optimizer(all_params, o, rank)
    if rank == 0:
        print(f"优化器：AdamW impl={optimizer_impl}")
    
    scheduler_config = cfg.get("scheduler", {}) 
    scheduler = PowerDecayScheduler(optimizer, 
        alpha=scheduler_config.get("alpha"), 
        beta=scheduler_config.get("beta")
    )

    mem_cfg = cfg.get("memory", {})
    precision_cfg = cfg.get("precision", {})
    
    # 7. 实例化 Trainer
    # Trainer 内部会自动接管 DDP 的包裹逻辑（即用 DistributedDataParallel 包装 model）
    trainer = Trainer(
        model                      = model,
        optimizer                  = optimizer,
        scheduler                  = scheduler,
        criterion                  = criterion,
        log_dir                    = cfg["log_dir"],
        gpu_id                     = rank,  # 单机多卡下，显卡 ID 就是 rank
        global_rank                = rank,  # 单机多卡下，全局 Rank 也是 rank
        load_checkpoint_path       = cfg.get("checkpoint_path", None),
        log_steps                  = cfg.get("log_steps", 50),
        checkpoint_steps           = cfg.get("checkpoint_steps", 0),
        compute_probe_grad         = compute_probe_grad,
        checkpoint_atom_threshold  = mem_cfg.get("checkpoint_atom_threshold"),
        checkpoint_mm_threshold    = mem_cfg.get("checkpoint_mm_threshold"),
        activation_checkpoint      = mem_cfg.get("activation_checkpoint", True),
        max_train_mm_atoms         = mem_cfg.get("max_train_mm_atoms"),
        max_train_probe_edges      = mem_cfg.get("max_train_probe_edges"),
        max_train_probes           = mem_cfg.get("max_train_probes"),
        val_probe_micro_batch      = mem_cfg.get("val_probe_micro_batch", 0),
        cuda_sync_debug            = mem_cfg.get("cuda_sync_debug", False),
        grad_clip_norm             = mem_cfg.get("grad_clip_norm", 10.0),
        gnorm_spike_skip_threshold = mem_cfg.get("gnorm_spike_skip_threshold", 1000.0),
        gnorm_debug_threshold      = mem_cfg.get("gnorm_debug_threshold"),
        checkpoint_probe_edge_threshold = mem_cfg.get("checkpoint_probe_edge_threshold"),
        debug_spike_stats          = mem_cfg.get("debug_spike_stats", False),
        debug_max_events           = mem_cfg.get("debug_max_events", 20),
        resume_config              = cfg.get("resume", {}),
        validation_config          = cfg.get("validation", {}),
        amp_precision              = precision_cfg.get("amp_precision", "fp32"),
        amp_loss_policy            = precision_cfg.get("amp_loss_policy", "fp32_loss"),
        amp_grad_scaler_config     = precision_cfg.get("grad_scaler", {}),
        use_ddp                    = distributed,
        density_only               = bool((cfg.get("training") or {}).get("density_only", False)),
        require_zero_skips         = bool((cfg.get("training") or {}).get("require_zero_skips", False)),
        validation_interval_epochs = int((cfg.get("training") or {}).get("validation_interval_epochs", 1)),
        initialization_state_hash  = initialization_state_hash,
        max_steps                  = (cfg.get("training") or {}).get("max_steps"),
    )

    train_dl = datamodule.train_dataloader()
    val_dl   = datamodule.val_dataloader()
    target_epochs = resolve_target_epochs(cfg)

    if rank == 0:
        print(f"训练集大小：{len(datamodule.train_set)} 样本")
        print(f"验证集大小：{len(datamodule.val_set)} 样本")
        print(f"每个 epoch 的训练 batch 数（本 rank）：{len(train_dl):,}")
        print(f"目标训练 epoch 数：{target_epochs:,}")
        print(f"续训起点：epoch={trainer.start_epoch:,}, step={trainer.step:,}")
        print("====== 开始训练 ======")

    # 8. 启动训练循环
    trainer.fit(
        train_dl = train_dl,
        valid_dl = val_dl,
        epochs   = target_epochs,
    )

    # 9. 训练结束后，和平解散通信组，释放资源
    if distributed and torch.distributed.is_initialized():
        destroy_process_group()


# =============================================================================
# 主进程入口
# =============================================================================
def main():
    # 1. 解析命令行参数
    parser = argparse.ArgumentParser(description="QMEnvironmentEncoder 预训练（单机多卡版）")
    parser.add_argument("--config", "-c", type=str, required=True, help="YAML 训练配置路径")
    parser.add_argument("--dry-run", action="store_true", help="只解析、校验配置并构建模型，不启动训练")
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="打印 extends 合并和规范化后的最终配置后退出；可与 --dry-run 联用",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="仅用于可复现 smoke；在达到成功更新数后安全退出",
    )
    args = parser.parse_args()

    # 2. 读取 YAML 配置文件，并归一化 author-friendly 配置层级。
    cfg = prepare_training_config(load_config_file(args.config))
    if args.max_steps is not None:
        if int(args.max_steps) <= 0:
            parser.error("--max-steps 必须是正整数")
        cfg.setdefault("training", {})["max_steps"] = int(args.max_steps)
    validate_training_config(cfg)

    if args.print_config:
        print(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        # A diagnostic flag must never have the surprising side effect of
        # allocating GPUs and starting a production training run. When paired
        # with --dry-run we still continue to the explicit model-build check.
        if not args.dry_run:
            return
    if args.dry_run:
        dry_run_training_config(cfg)
        return

    # 3. 分配显卡：gpu_ids 非空时直接使用指定物理卡；为空时保留原自动抢卡逻辑。
    requested_nprocs = int(cfg.get("nprocs", 1))
    configured_gpus = normalize_gpu_ids(cfg.get("gpu_ids", []))
    if configured_gpus:
        free_gpus = configured_gpus
        num_gpus = len(free_gpus)
        if requested_nprocs != num_gpus:
            print(f"[*] gpu_ids 指定了 {num_gpus} 张 GPU，覆盖配置中的 nprocs={requested_nprocs}")
        cfg["nprocs"] = num_gpus
        print(f"[*] 使用配置指定的物理 GPU: {free_gpus}")
    else:
        num_gpus = requested_nprocs  # 从配置中读取需要用几张卡
        cfg["nprocs"] = num_gpus
        print(f"[*] 正在自动检测并分配 {num_gpus} 张空闲 GPU...")
        free_gpus = get_free_gpus(num_gpus, max_memory_usage=cfg["gpu_memory_threshold_mb"])
    
    # 设置 CUDA_VISIBLE_DEVICES，把选择到的物理 GPU 映射成本进程可见的逻辑 GPU。
    # 假设系统里有 0,1,2,3 四张卡，1 和 3 是空的。
    # free_gpus 会等于 ['1', '3']。
    # 设置这个环境变量后，我们代码接下来的部分就只能“看到”这两张卡了。
    # 并且 PyTorch 会把物理卡 1 叫做逻辑卡 cuda:0，物理卡 3 叫做逻辑卡 cuda:1。
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(free_gpus)
    print(f"[*] 抢卡成功！已锁定物理显卡: {free_gpus} (它们将被映射为逻辑显卡 cuda:0 ~ cuda:{num_gpus-1})")

    # 4. 配置单机多卡网络通信环境变量
    # 因为剔除了多机逻辑，我们强制写死主节点地址为本机 localhost (127.0.0.1)
    master_addr = "127.0.0.1"
    requested_master_port = int(cfg.get("master_port", 29500))
    master_port = choose_master_port(requested_master_port, host=master_addr)
    if master_port != requested_master_port:
        print(f"[*] DDP 端口 {requested_master_port} 已被占用，自动改用空闲端口 {master_port}")

    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["WORLD_SIZE"]  = str(num_gpus) # 既然是单机，总卡数就是你申请的卡数
    os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1" # 防死锁保护机制
    os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)

    print(f"配置文件：{args.config}")
    print(f"数据路径：{cfg['data']['data_root']}")

    # 5. 启动训练。
    # 单卡任务不需要再经 mp.spawn 拉起子进程；直接运行可以避免 nohup/setsid
    # 后台启动时 spawn 子进程偶发卡在初始化 I/O。多卡 DDP 仍使用原 spawn 路径。
    if num_gpus == 1:
        train_worker(0, cfg)
    else:
        # mp.spawn 会启动 num_gpus 个训练进程，并把进程序号 (0, 1, 2...)
        # 传递给 train_worker 的第一个参数 rank。
        mp.spawn(
            fn      = train_worker,  # 要执行的任务函数
            args    = (cfg,),        # 传给任务函数的额外参数 (去掉了冗余的 env 参数)
            nprocs  = num_gpus,      # 要克隆几个进程（一般等于卡数）
            join    = True,          # 主进程在这里阻塞等待，直到所有子进程训练结束
        )

    print("====== 训练顺利完成 ======")


if __name__ == "__main__":
    main()
