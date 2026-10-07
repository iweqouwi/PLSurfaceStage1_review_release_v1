#!/usr/bin/env python3
"""Evaluate the checkpoint of every formal ablation run on the test set.

For each run config the script locates ``<run.log_dir>/<checkpoint-name>`` and
launches ``evaluate_density_only.py`` with the same config. Frozen results are
written to ``--output-dir`` as ``<variant>_seed<seed>_best_test.json`` plus a
per-system CSV, exactly matching the cached schema under
``evaluation/best_checkpoint_test/``.

Examples:
    # All nine validation-selected checkpoints on the full test split.
    python experiments/painn_physical_embedding_ablation/scripts/evaluate_all.py \
        --env PLSURFACE_DATA_ROOT=/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1

    # A tiny smoke: final checkpoint from a --max-steps run, one batch only.
    python experiments/painn_physical_embedding_ablation/scripts/evaluate_all.py \
        --checkpoint-name checkpoint_final.pt --max-batches 1 --device cpu
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from common import EXPERIMENT_ROOT, PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT))
from src.train_qmmm import load_config_file, prepare_training_config

VARIANTS = ("full", "potential_only", "qm_only")
SEEDS = (42, 2026, 3407)

EVALUATE_SCRIPT = EXPERIMENT_ROOT / "scripts" / "evaluate_density_only.py"


def default_configs() -> list[Path]:
    return [
        EXPERIMENT_ROOT / "configs" / "runs" / f"{variant}_seed{seed}.yaml"
        for variant in VARIANTS
        for seed in SEEDS
    ]


def variant_and_seed(path: Path) -> tuple[str | None, int | None]:
    """Parse ``<variant>_seed<seed>`` from a config filename, else (None, None)."""
    stem = path.stem
    if "_seed" not in stem:
        return None, None
    variant, seed_text = stem.rsplit("_seed", 1)
    return variant, int(seed_text)


def run_one(
    config_path: Path,
    *,
    checkpoint_name: str,
    split: str,
    device: str,
    micro_batch: int,
    max_batches: int | None,
    output_dir: Path,
    env: dict[str, str],
) -> int:
    # The config loader expands ${...} references while parsing, so the extra
    # environment variables must be visible before load_config_file runs.
    previous = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        cfg = prepare_training_config(load_config_file(config_path))
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    log_dir = Path(str(cfg["log_dir"]))
    if not log_dir.is_absolute():
        log_dir = PROJECT_ROOT / log_dir
    checkpoint = log_dir / checkpoint_name
    if not checkpoint.exists():
        print(
            f"[evaluate_all] missing checkpoint: {checkpoint} "
            f"(expected from run.log_dir in {config_path.name})"
        )
        return 2

    variant, seed = variant_and_seed(config_path)
    if variant is None:
        variant = str(cfg["model"]["deepdft_painn"]["field_input_mode"])
        seed = int(cfg["seed"])
    output_prefix = output_dir / f"{variant}_seed{seed}_best_test"
    command = [
        sys.executable,
        str(EVALUATE_SCRIPT),
        "--config",
        str(config_path),
        "--checkpoint",
        str(checkpoint),
        "--split",
        split,
        "--device",
        device,
        "--micro-batch",
        str(int(micro_batch)),
        "--output-prefix",
        str(output_prefix),
    ]
    if max_batches is not None:
        command += ["--max-batches", str(int(max_batches))]
    child_env = os.environ.copy()
    child_env.update(env)
    print(f"[evaluate_all] {' '.join(command)}")
    return subprocess.call(command, cwd=PROJECT_ROOT, env=child_env)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        nargs="*",
        default=[str(path) for path in default_configs()],
        help="Run configs to evaluate, in order (default: the nine formal configs).",
    )
    parser.add_argument(
        "--checkpoint-name",
        default="checkpoint.pt",
        help="Checkpoint file inside each run.log_dir (default: checkpoint.pt).",
    )
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--micro-batch", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        default=str(EXPERIMENT_ROOT / "evaluation" / "best_checkpoint_test"),
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra environment variables for child processes (repeatable).",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Keep evaluating remaining configs after a failure.",
    )
    args = parser.parse_args()

    env = {}
    for item in args.env:
        if "=" not in item:
            parser.error(f"--env expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        env[key] = value

    config_paths = [Path(raw).resolve() for raw in args.configs]
    if not config_paths:
        parser.error("no configs to evaluate")
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for config_path in config_paths:
        print(f"\n=== evaluate_all: {config_path.name} ===")
        code = run_one(
            config_path,
            checkpoint_name=args.checkpoint_name,
            split=args.split,
            device=args.device,
            micro_batch=args.micro_batch,
            max_batches=args.max_batches,
            output_dir=output_dir,
            env=env,
        )
        results.append((config_path, code))
        print(
            f"=== evaluate_all: {config_path.name} "
            f"{'PASS' if code == 0 else f'FAIL ({code})'} ==="
        )
        if code != 0 and not args.continue_on_error:
            break

    failed = [path for path, code in results if code != 0]
    print(f"\n[evaluate_all] {len(results)} launched, {len(failed)} failed.")
    for path in failed:
        print(f"  FAILED: {path}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
