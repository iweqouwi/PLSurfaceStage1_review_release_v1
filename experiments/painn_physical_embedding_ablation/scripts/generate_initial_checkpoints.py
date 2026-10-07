"""Create deterministic, strict-loadable initial PaiNN states for all seeds."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from common import EXPERIMENT_ROOT, atomic_json, utc_now
from src.train_qmmm import (
    build_model,
    load_config_file,
    model_state_sha256,
    prepare_training_config,
)


def make_one(config_path: Path, seed: int, destination: Path) -> dict:
    cfg = prepare_training_config(load_config_file(config_path))
    cfg["seed"] = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    state_hash = model_state_sha256(state)
    payload = {
        "schema": "painn-physical-embedding-ablation-initial-state-v1",
        "seed": int(seed),
        "model": state,
        "state_dict_sha256": state_hash,
        "parameter_count": sum(value.numel() for value in state.values()),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)
    return {
        "seed": int(seed),
        "path": str(destination),
        "state_dict_sha256": state_hash,
        "parameter_count": payload["parameter_count"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(EXPERIMENT_ROOT / "configs/runs/full_seed42.yaml"),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2026, 3407])
    parser.add_argument(
        "--output-dir",
        default=str(EXPERIMENT_ROOT / "initializations"),
    )
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    output_dir = Path(args.output_dir).resolve()
    records = [
        make_one(config_path, seed, output_dir / f"seed{seed}.pt")
        for seed in args.seeds
    ]
    atomic_json(
        output_dir / "manifest.json",
        {
            "generated_at": utc_now(),
            "config": str(config_path),
            "records": records,
        },
    )
    for record in records:
        print(
            f"seed={record['seed']} hash={record['state_dict_sha256']} "
            f"path={record['path']}"
        )


if __name__ == "__main__":
    main()
