#!/usr/bin/env python3
"""Attach a freshly configured router to immutable neural checkpoint weights."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from recalibration_common import portable, require_within, write_json_atomic  # noqa: E402
from src.models.physics_trust_router import ElementPhysicsTrustRouter  # noqa: E402
from src.train_qmmm import build_model, prepare_training_config  # noqa: E402


ROUTER_TOKEN = "element_physics_trust_router"
ENV_REFERENCE = re.compile(
    r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)\}|(?P<plain>[A-Za-z_][A-Za-z0-9_]*))"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _deep_update(base: dict, update: dict) -> dict:
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _expand_model_paths(value):
    """Expand model artifact variables, leaving unrelated data paths alone."""

    if isinstance(value, dict):
        return {key: _expand_model_paths(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_expand_model_paths(child) for child in value]
    if not isinstance(value, str):
        return value
    names = {
        match.group("braced") or match.group("plain")
        for match in ENV_REFERENCE.finditer(value)
    }
    missing = sorted(name for name in names if name not in os.environ)
    if missing:
        raise EnvironmentError(
            "Model configuration references unset environment variable(s): "
            + ", ".join(missing)
        )
    return os.path.expandvars(os.path.expanduser(value))


def load_model_config(path: Path, seen: set[Path] | None = None) -> dict:
    """Resolve YAML inheritance and return only sections needed to build a model."""

    resolved = path.expanduser().resolve()
    visited = set() if seen is None else set(seen)
    if resolved in visited:
        raise ValueError(f"configuration extends cycle at {resolved}")
    visited.add(resolved)
    payload = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"configuration must be a YAML mapping: {resolved}")
    parent = payload.pop("extends", None)
    if parent is None:
        merged = payload
    else:
        parent_path = Path(os.path.expanduser(os.path.expandvars(str(parent))))
        if not parent_path.is_absolute():
            parent_path = resolved.parent / parent_path
        merged = _deep_update(load_model_config(parent_path, visited), payload)
    minimal = {
        "graph": copy.deepcopy(merged.get("graph", {})),
        "model": copy.deepcopy(merged.get("model", {})),
    }
    return _expand_model_paths(minimal)


def is_router_state_key(key: str) -> bool:
    """Recognize router state regardless of the backbone/decoder path."""

    return key == ROUTER_TOKEN or key.startswith(f"{ROUTER_TOKEN}.") or f".{ROUTER_TOKEN}." in key


def strip_router_state(state: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Drop every source-router buffer so new configuration cannot be overwritten."""

    removed = sorted(key for key in state if is_router_state_key(key))
    return {key: value for key, value in state.items() if key not in removed}, removed


def verify_nonrouter_values(
    source: dict[str, torch.Tensor], saved: dict[str, torch.Tensor]
) -> int:
    """Require every immutable neural tensor to survive bootstrap exactly."""

    missing = sorted(key for key in source if key not in saved)
    changed = sorted(
        key for key, value in source.items()
        if key in saved and not torch.equal(value.detach().cpu(), saved[key].detach().cpu())
    )
    if missing or changed:
        raise RuntimeError(
            "saved checkpoint changed non-router state: "
            f"missing={missing}, changed={changed}"
        )
    return len(source)


def find_named_router(model: torch.nn.Module) -> tuple[str, ElementPhysicsTrustRouter]:
    routers = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, ElementPhysicsTrustRouter)
    ]
    if len(routers) != 1:
        raise ValueError(f"expected exactly one ElementPhysicsTrustRouter, found {[name for name, _ in routers]}")
    return routers[0]


def normalise_state(checkpoint: object) -> tuple[dict, dict[str, torch.Tensor]]:
    has_model_wrapper = isinstance(checkpoint, dict) and "model" in checkpoint
    payload = dict(checkpoint) if has_model_wrapper else {}
    state = checkpoint["model"] if has_model_wrapper else checkpoint
    if not isinstance(state, dict):
        raise TypeError("checkpoint must be a model state dict or a mapping containing 'model'")
    return dict(payload), {
        str(key).removeprefix("module."): value for key, value in state.items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--provenance", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory does not exist: {run_dir}")
    output = require_within(args.output, run_dir, label="bootstrap checkpoint")
    provenance = (
        require_within(args.provenance, run_dir, label="checkpoint provenance")
        if args.provenance
        else None
    )
    cfg = prepare_training_config(load_model_config(args.config))
    model = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
    router_name, router = find_named_router(model)
    checkpoint = torch.load(args.source_checkpoint, map_location="cpu", weights_only=False)
    payload, source_state = normalise_state(checkpoint)
    nonrouter_source, removed_source_keys = strip_router_state(source_state)

    target_state = model.state_dict()
    target_router_keys = {key for key in target_state if is_router_state_key(key)}
    target_nonrouter_keys = set(target_state) - target_router_keys
    source_keys = set(nonrouter_source)
    missing_nonrouter = sorted(target_nonrouter_keys - source_keys)
    unexpected_nonrouter = sorted(source_keys - set(target_state))
    if missing_nonrouter or unexpected_nonrouter:
        raise RuntimeError(
            "source/target non-router checkpoint schema mismatch: "
            f"missing={missing_nonrouter}, unexpected={unexpected_nonrouter}"
        )

    incompatible = model.load_state_dict(nonrouter_source, strict=False)
    missing = sorted(incompatible.missing_keys)
    unexpected = sorted(incompatible.unexpected_keys)
    if set(missing) != target_router_keys or unexpected:
        raise RuntimeError(
            "bootstrap load did not isolate router buffers exactly: "
            f"missing={missing}, expected_router={sorted(target_router_keys)}, unexpected={unexpected}"
        )

    payload["model"] = model.state_dict()
    payload["physics_trust_router"] = {
        "schema": "element-physics-trust-router-checkpoint-v2",
        "source_checkpoint": portable(args.source_checkpoint),
        "source_checkpoint_sha256": sha256(args.source_checkpoint),
        "runtime_config": portable(args.config),
        "router_module": router_name,
        "proatom_reference": router.proatom_reference,
        "removed_source_router_keys": removed_source_keys,
        "new_router_persistent_state_keys": sorted(target_router_keys),
        "nonrouter_schema_verified": True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)

    # A strict reload verifies that the saved state contains the new router
    # buffers rather than only relying on the in-memory non-strict bootstrap.
    clone = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
    saved = torch.load(output, map_location="cpu", weights_only=False)
    clone.load_state_dict(saved["model"], strict=True)
    nonrouter_tensors_verified = verify_nonrouter_values(
        nonrouter_source, saved["model"]
    )
    report = {
        **payload["physics_trust_router"],
        "output": portable(output),
        "output_sha256": sha256(output),
        "state_keys": len(saved["model"]),
        "nonrouter_tensors_verified": nonrouter_tensors_verified,
        "nonrouter_tensors_bitwise_equal": True,
        "strict_reload_verified": True,
    }
    if provenance:
        write_json_atomic(provenance, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
