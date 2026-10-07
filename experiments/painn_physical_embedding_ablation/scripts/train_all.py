#!/usr/bin/env python3
"""Run the nine formal PaiNN ablation trainings sequentially on a single host.

Each run is executed as ``python src/train_qmmm.py --config <run yaml>`` with
the project root as working directory, in the order given by ``--configs``.
Run outputs land in ``experiments/painn_physical_embedding_ablation/runs/``
(see each config's ``run.log_dir``).

Examples:
    # The full formal matrix, respecting each config's own gpu_ids.
    python experiments/painn_physical_embedding_ablation/scripts/train_all.py

    # Sequentially on one GPU, with the dataset root provided explicitly.
    python experiments/painn_physical_embedding_ablation/scripts/train_all.py \
        --gpu 0 --env PLSURFACE_DATA_ROOT=/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1

    # Configuration-only validation (no data, no GPU): --dry-run.
    python experiments/painn_physical_embedding_ablation/scripts/train_all.py --dry-run
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from common import EXPERIMENT_ROOT, PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT))

VARIANTS = ("full", "potential_only", "qm_only")
SEEDS = (42, 2026, 3407)

TRAIN_SCRIPT = PROJECT_ROOT / "src" / "train_qmmm.py"


def default_configs() -> list[Path]:
    return [
        EXPERIMENT_ROOT / "configs" / "runs" / f"{variant}_seed{seed}.yaml"
        for variant in VARIANTS
        for seed in SEEDS
    ]


def make_gpu_override_yaml(config_path: Path, gpu: int, workdir: Path) -> Path:
    """Write a tiny ``extends`` yaml that pins ``run.gpu_ids`` for one launch."""
    override = workdir / f"{config_path.stem}.gpu{gpu}.yaml"
    payload = {
        "extends": str(config_path.resolve()),
        "run": {"gpu_ids": [int(gpu)]},
    }
    override.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )
    return override


def run_one(
    config_path: Path,
    *,
    gpu: int | None,
    max_steps: int | None,
    dry_run: bool,
    env: dict[str, str],
    workdir: Path,
) -> int:
    launch_config = config_path
    if gpu is not None:
        launch_config = make_gpu_override_yaml(config_path, gpu, workdir)
    command = [sys.executable, "-u", str(TRAIN_SCRIPT), "--config", str(launch_config)]
    if max_steps is not None:
        command += ["--max-steps", str(int(max_steps))]
    if dry_run:
        command.append("--dry-run")
    child_env = os.environ.copy()
    child_env.update(env)
    print(f"[train_all] {' '.join(command)}")
    return subprocess.call(command, cwd=PROJECT_ROOT, env=child_env)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        nargs="*",
        default=[str(path) for path in default_configs()],
        help="Run configs to train, in order (default: the nine formal configs).",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="Override every config's gpu_ids with this single GPU.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Forwarded to train_qmmm.py for reproducible smokes.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Forward --dry-run: parse configs and build models without training.",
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
        help="Keep launching remaining configs after a failed run.",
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
        parser.error("no configs to run")
    workdir = Path(tempfile.mkdtemp(prefix="painn_ablation_gpu_"))
    try:
        results = []
        for config_path in config_paths:
            print(f"\n=== train_all: {config_path.name} ===")
            code = run_one(
                config_path,
                gpu=args.gpu,
                max_steps=args.max_steps,
                dry_run=args.dry_run,
                env=env,
                workdir=workdir,
            )
            results.append((config_path, code))
            print(f"=== train_all: {config_path.name} {'PASS' if code == 0 else f'FAIL ({code})'} ===")
            if code != 0 and not args.continue_on_error:
                break
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    failed = [path for path, code in results if code != 0]
    print(f"\n[train_all] {len(results)} launched, {len(failed)} failed.")
    for path in failed:
        print(f"  FAILED: {path}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
