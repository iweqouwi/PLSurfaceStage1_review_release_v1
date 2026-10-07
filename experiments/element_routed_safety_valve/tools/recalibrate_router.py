#!/usr/bin/env python3
"""Create and lock reproducible post-training element-router recalibration runs.

This command deliberately does not launch expensive GPU jobs.  It creates the
isolated run layout, records immutable source hashes, and freezes the
validation-only route selection before any test audit is permitted.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

try:
    import yaml
except ImportError as error:  # pragma: no cover - environment guard
    raise RuntimeError("PyYAML is required for recalibration run configuration") from error

from recalibration_common import (  # noqa: E402
    EXPERIMENT,
    RUNS,
    assert_disjoint_partitions,
    portable,
    read_json,
    require_within,
    sha256_file,
    write_json_atomic,
)


def run_dir(run_id: str) -> Path:
    if not run_id or any(character in run_id for character in "/\\") or run_id in {".", ".."}:
        raise ValueError("--run-id must be a simple directory name")
    return RUNS / run_id


def final_checkpoint(path: Path, *, allow_latest: bool) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {resolved}")
    if resolved.name == "checkpoint_latest.pt" and not allow_latest:
        raise ValueError(
            "checkpoint_latest.pt may still be changing; select an immutable final or best "
            "checkpoint, or pass --allow-latest only after training has stopped"
        )
    return resolved


def init(args: argparse.Namespace) -> None:
    directory = run_dir(args.run_id).resolve()
    if directory.exists() and any(directory.iterdir()) and not args.resume:
        raise FileExistsError(f"run directory already exists: {directory}; use --resume to reuse it")
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("manifests", "controlled_shells", "features", "artifacts", "checkpoints", "results"):
        (directory / name).mkdir(exist_ok=True)
    checkpoint = final_checkpoint(args.source_checkpoint, allow_latest=args.allow_latest)
    config = args.source_config.expanduser().resolve()
    split = args.split_file.expanduser().resolve()
    if not config.is_file() or not split.is_file():
        raise FileNotFoundError("--source-config and --split-file must both exist")
    payload = {
        "schema": "element-router-recalibration-run-v1",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run_id": args.run_id,
        "experiment": portable(EXPERIMENT),
        "source": {
            "checkpoint": portable(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "config": portable(config),
            "config_sha256": sha256_file(config),
            "data_root": str(args.data_root),
            "split_file": portable(split),
            "split_sha256": sha256_file(split),
        },
        "protocol": {
            "physical_prior_fit": "prior_fit only; normalized radius 0.01 <= r/r_vdw <= 0.20; nearest-center points only",
            "degree_selection": "prior_degree_select only",
            "route_selection": "route_selection / original validation only",
            "test_audit": "test_audit / original test only after route selection is frozen",
            "checkpoint_policy": "source weights remain frozen; only router configuration and buffers are added",
        },
        "route_selection": {"frozen": False},
    }
    config_path = directory / "config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(f"initialized {directory}")
    print("next: build the center manifest under manifests/, then generate controlled shells and features")


def freeze(args: argparse.Namespace) -> None:
    directory = run_dir(args.run_id).resolve()
    config_path = directory / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"run is not initialized: {directory}")
    selection = require_within(args.selection, directory, label="selection")
    center_manifest = require_within(args.center_manifest, directory, label="center manifest")
    if not selection.is_file() or not center_manifest.is_file():
        raise FileNotFoundError("selection and center manifest must exist before freezing")
    selection_payload = read_json(selection)
    if selection_payload.get("selection_partition") not in {"validation only", "route_selection"}:
        raise ValueError("only a validation-only route selection may be frozen")
    manifest = read_json(center_manifest)
    assert_disjoint_partitions(manifest)
    if manifest.get("route_manifest_frozen"):
        raise ValueError("center manifest already records a frozen route selection; create a new run")
    lock = {
        "schema": "element-router-route-selection-lock-v1",
        "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "selection": portable(selection),
        "selection_sha256": sha256_file(selection),
        "center_manifest": portable(center_manifest),
        "center_manifest_sha256": sha256_file(center_manifest),
        "allows_test_audit": True,
    }
    lock_path = directory / "manifests" / "route_selection.lock.json"
    write_json_atomic(lock_path, lock)
    manifest["route_manifest_frozen"] = True
    manifest["route_selection_lock"] = portable(lock_path)
    write_json_atomic(center_manifest, manifest)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["route_selection"] = {
        "frozen": True,
        "lock": portable(lock_path),
        "selection_sha256": lock["selection_sha256"],
    }
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"froze validation-only route selection: {lock_path}")


def status(args: argparse.Namespace) -> None:
    directory = run_dir(args.run_id).resolve()
    config = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
    print(json.dumps(config.get("route_selection", {}), indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init")
    init_parser.add_argument("--run-id", required=True)
    init_parser.add_argument("--source-checkpoint", type=Path, required=True)
    init_parser.add_argument("--source-config", type=Path, required=True)
    init_parser.add_argument("--data-root", required=True)
    init_parser.add_argument("--split-file", type=Path, required=True)
    init_parser.add_argument("--allow-latest", action="store_true")
    init_parser.add_argument("--resume", action="store_true")
    init_parser.set_defaults(func=init)

    freeze_parser = subparsers.add_parser("freeze-selection")
    freeze_parser.add_argument("--run-id", required=True)
    freeze_parser.add_argument("--selection", type=Path, required=True)
    freeze_parser.add_argument("--center-manifest", type=Path, required=True)
    freeze_parser.set_defaults(func=freeze)

    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("--run-id", required=True)
    status_parser.set_defaults(func=status)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
