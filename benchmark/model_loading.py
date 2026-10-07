"""Checkpoint loading and loss-bound helpers shared by both evaluators.

``load_model`` implements the strict 816-benchmark contract: every state-dict
key must match exactly.  ``load_state`` implements the tip3p/zero-shot
contract, where the deterministic element router has no learned weights and
its missing buffers may be initialized from the explicit configuration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.models.loss import QMFieldMultiTaskLoss
from src.train_qmmm import build_model, load_config_file, prepare_training_config

from benchmark.common import PROJECT, portable_path, sha256


def load_model(
    model_spec: Any,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any], dict[str, Any]]:
    raw = load_config_file(model_spec.config)
    if model_spec.proatom_override:
        backbone = raw["model"]["backbone"]
        raw["model"][backbone]["probe_decoder"]["element_physics_trust_router"]["proatom_reference"] = str(
            model_spec.proatom_override.relative_to(PROJECT)
        )
    config = prepare_training_config(raw)
    model = build_model(config, cutoff=float(config["graph"]["cutoff"]))
    checkpoint = torch.load(model_spec.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    current = model.state_dict()
    missing = sorted(set(current) - set(state))
    unexpected = sorted(set(state) - set(current))
    mismatch = sorted(
        key for key in set(current) & set(state) if tuple(current[key].shape) != tuple(state[key].shape)
    )
    if missing or unexpected or mismatch:
        raise RuntimeError(
            f"{model_spec.name}: strict checkpoint load failed: "
            f"missing={missing[:5]} unexpected={unexpected[:5]} mismatch={mismatch[:5]}"
        )
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, config, {
        "checkpoint": portable_path(model_spec.checkpoint),
        "checkpoint_sha256": sha256(model_spec.checkpoint),
        "config": portable_path(model_spec.config),
        "config_sha256": sha256(model_spec.config),
        "proatom_override": portable_path(model_spec.proatom_override) if model_spec.proatom_override else None,
    }


def load_state(model: torch.nn.Module, checkpoint_path: Path) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    # The read-only vacuum PaiNN base predates the deterministic element router.
    # The router contains no learned weights: its missing buffers are initialized
    # exclusively from the explicit configuration and may therefore be added at
    # zero-shot time.  Keep strict loading for every learned/model key instead
    # of silently accepting arbitrary architecture drift.
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = [
        key for key in missing
        if ".element_physics_trust_router." in key
    ]
    disallowed_missing = sorted(set(missing) - set(allowed_missing))
    if unexpected or disallowed_missing:
        raise RuntimeError(
            "checkpoint/model mismatch: "
            f"missing={disallowed_missing} unexpected={unexpected}"
        )
    metadata = {
        key: checkpoint.get(key)
        for key in ("epoch", "epochs_completed", "next_epoch", "step", "best_nmape", "best_model_select_score")
        if key in checkpoint
    }
    metadata["load_audit"] = {
        "matched_state_keys": len(state) - len(unexpected),
        "router_buffers_initialized_from_config": sorted(allowed_missing),
    }
    return metadata


def load_state_with_color_head(
    model: torch.nn.Module,
    checkpoint_path: Path,
    color_head_checkpoint: Path | None = None,
) -> dict:
    """Load a density checkpoint and optionally overlay a color-head-only one.

    The full-gradient/NCI role may be shipped as two files: the density
    checkpoint plus a checkpoint containing only the
    ``probe_readout.head_color.*`` tensors.  The overlay is strict: the
    color-head file must contain exactly those keys, and the composed
    state must remain strictly loadable by the model.
    """
    metadata = load_state(model, checkpoint_path)
    if color_head_checkpoint is None:
        return metadata
    head = torch.load(color_head_checkpoint, map_location="cpu", weights_only=False)
    head_state = head.get("model", head) if isinstance(head, dict) else head
    head_state = {key.removeprefix("module."): value for key, value in head_state.items()}
    color_keys = [key for key in head_state if ".head_color." in key]
    if not color_keys or len(color_keys) != len(head_state):
        raise RuntimeError(
            "color-head checkpoint must contain only probe_readout.head_color.* tensors"
        )
    overlay = {key: head_state[key] for key in color_keys}
    _missing, unexpected = model.load_state_dict(overlay, strict=False)
    if unexpected:
        raise RuntimeError(f"color-head overlay keys unknown to the model: {unexpected}")
    metadata["color_head_overlay"] = {
        "head_color_tensors": len(color_keys),
        "source": str(color_head_checkpoint),
    }
    return metadata


def is_cuda_oom(error: RuntimeError) -> bool:
    """Recognize CUDA OOM errors without hiding unrelated runtime failures."""
    return "out of memory" in str(error).lower()


def make_bound(cfg: dict, device: torch.device) -> QMFieldMultiTaskLoss:
    loss = cfg["loss"]
    return QMFieldMultiTaskLoss(
        eps=loss.get("eps", 1.0e-8),
        rho_log_min=loss.get("rho_log_min", -20.0),
        rho_log_max=loss.get("rho_log_max", 7.0),
        log_rho_bound_mode=loss.get("log_rho_bound_mode", "soft"),
        log_rho_bound_tau=loss.get("log_rho_bound_tau", 0.25),
        lambda2_tanh_tau=loss.get("lambda2_tanh_tau", 0.001),
        w_rho=1.0,
        w_sign=0.0,
        w_grad=0.0,
        density_exclusion_radii_angs=loss.get("density_exclusion_radii_angs"),
    ).to(device).eval()
