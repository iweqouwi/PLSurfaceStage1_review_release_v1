#!/usr/bin/env python3
"""Create, run, inspect, and reproduce ORCA SCC-FMO2 campaigns."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pdbbind_prepare.fmo2 import (  # noqa: E402
    Fmo2Config,
    campaign_status,
    create_campaign,
    run_coordinator,
    run_worker_task,
    scheduler_tick,
    submit_coordinator,
)


DEFAULT_CONFIG = PROJECT_ROOT / "pdbbind_prepare/configs/fmo2_r2scan3c.default.json"
# Keep optional defaults inside the standalone release.  Historical campaign
# trees are intentionally not guessed: cluster users should pass their shared
# storage paths explicitly (as shown in crystal/fmo2/README.md).
DEFAULT_CAMPAIGN = REPO_ROOT / "run/fmo2_campaign"
DEFAULT_SUCCESS = REPO_ROOT / "run/qmmm_result/success"
DEFAULT_INPUT = REPO_ROOT / "run/qmmm_input"
DEFAULT_WORKER = PROJECT_ROOT / "slurm/fmo2_worker.sh"
DEFAULT_COORDINATOR = PROJECT_ROOT / "slurm/fmo2_coordinator.sh"


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))


def _load_config(path: str | Path) -> Fmo2Config:
    return Fmo2Config.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _only_values(raw_values: list[str]) -> list[str]:
    return [item.strip().lower() for raw in raw_values for item in raw.split(",") if item.strip()]


def _add_scheduler_options(parser: argparse.ArgumentParser, *, coordinator: bool = False) -> None:
    parser.add_argument("--worker-script", default=str(DEFAULT_WORKER))
    if coordinator:
        parser.add_argument("--coordinator-script", default=str(DEFAULT_COORDINATOR))
    parser.add_argument("--orca", default=os.environ.get("ORCA_PATH", "orca"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--sbatch", default="sbatch")
    parser.add_argument("--poll-interval", type=float, default=15.0)
    parser.add_argument("--reconcile-interval", type=float, default=300.0)
    parser.add_argument("--min-wave-jobs", type=int, default=256)
    parser.add_argument("--max-wave-jobs", type=int, default=100000)
    parser.add_argument("--max-wait-seconds", type=float, default=60.0)
    parser.add_argument("--job-record-reserve", type=int, default=128)


def _tick_from_args(args: argparse.Namespace, *, submit: bool, force_reconcile: bool) -> dict[str, Any]:
    return scheduler_tick(
        args.campaign_root,
        worker_script=args.worker_script,
        orca=args.orca,
        python=args.python,
        sbatch=args.sbatch,
        min_wave_jobs=args.min_wave_jobs,
        max_wave_jobs=args.max_wave_jobs,
        max_wait_seconds=args.max_wait_seconds,
        reconcile_interval=args.reconcile_interval,
        job_record_reserve=args.job_record_reserve,
        submit=submit,
        force_reconcile=force_reconcile,
    )


def _submit_coordinator_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return submit_coordinator(
        args.campaign_root,
        coordinator_script=args.coordinator_script,
        worker_script=args.worker_script,
        orca=args.orca,
        python=args.python,
        sbatch=args.sbatch,
        poll_interval=args.poll_interval,
        reconcile_interval=args.reconcile_interval,
        min_wave_jobs=args.min_wave_jobs,
        max_wave_jobs=args.max_wave_jobs,
        max_wait_seconds=args.max_wait_seconds,
        job_record_reserve=args.job_record_reserve,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="prepare systems and initialize the durable queue")
    prepare.add_argument("--campaign-root", default=str(DEFAULT_CAMPAIGN))
    prepare.add_argument("--success-dir", default=str(DEFAULT_SUCCESS))
    prepare.add_argument("--input-root", default=str(DEFAULT_INPUT))
    prepare.add_argument("--source-cache", default="")
    prepare.add_argument("--config", default=str(DEFAULT_CONFIG))
    prepare.add_argument("--only", action="append", default=[])
    prepare.add_argument("--limit", type=int, default=0)
    prepare.add_argument("--overwrite", action="store_true")
    prepare.add_argument("--submit", action="store_true")
    _add_scheduler_options(prepare, coordinator=True)

    submit = commands.add_parser("submit", help="submit the single Slurm-resident coordinator")
    submit.add_argument("--campaign-root", default=str(DEFAULT_CAMPAIGN))
    _add_scheduler_options(submit, coordinator=True)

    tick = commands.add_parser("tick", help="run one idempotent scheduler iteration")
    tick.add_argument("--campaign-root", default=str(DEFAULT_CAMPAIGN))
    tick.add_argument("--force-reconcile", action="store_true")
    tick.add_argument("--no-submit", action="store_true")
    _add_scheduler_options(tick)

    coordinator = commands.add_parser("run-coordinator", help="run the coordinator loop")
    coordinator.add_argument("--campaign-root", default=str(DEFAULT_CAMPAIGN))
    _add_scheduler_options(coordinator)

    status = commands.add_parser("status", help="report campaign, queue, and system states")
    status.add_argument("--campaign-root", default=str(DEFAULT_CAMPAIGN))
    status.add_argument("--summary-only", action="store_true")

    worker = commands.add_parser("run-worker", help="execute one 1-based Slurm array chunk")
    worker.add_argument("--manifest", required=True)
    worker.add_argument("--task-index", required=True, type=int)
    worker.add_argument("--chunk-size", required=True, type=int)
    worker.add_argument("--orca", default=os.environ.get("ORCA_PATH", "orca"))
    worker.add_argument("--scratch-root")
    worker.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        campaign_root = Path(args.campaign_root).resolve()
        source_cache = Path(args.source_cache).resolve() if args.source_cache else campaign_root / "source_cache"
        result = create_campaign(
            campaign_root=campaign_root,
            success_dir=args.success_dir,
            input_root=args.input_root,
            source_cache=source_cache,
            config=_load_config(args.config),
            only=_only_values(args.only),
            limit=args.limit,
            overwrite=args.overwrite,
        )
        if args.submit and (result.get("scheduler") or {}).get("status") == "running":
            result["submission"] = _submit_coordinator_from_args(args)
        _print_json(result)
        return 0
    if args.command == "submit":
        _print_json(_submit_coordinator_from_args(args))
        return 0
    if args.command == "tick":
        _print_json(
            _tick_from_args(
                args,
                submit=not args.no_submit,
                force_reconcile=args.force_reconcile,
            )
        )
        return 0
    if args.command == "run-coordinator":
        _print_json(
            run_coordinator(
                args.campaign_root,
                worker_script=args.worker_script,
                orca=args.orca,
                python=args.python,
                sbatch=args.sbatch,
                poll_interval=args.poll_interval,
                reconcile_interval=args.reconcile_interval,
                min_wave_jobs=args.min_wave_jobs,
                max_wave_jobs=args.max_wave_jobs,
                max_wait_seconds=args.max_wait_seconds,
                job_record_reserve=args.job_record_reserve,
            )
        )
        return 0
    if args.command == "status":
        result = campaign_status(args.campaign_root)
        if args.summary_only:
            result.pop("systems", None)
        _print_json(result)
        return 0
    if args.command == "run-worker":
        _print_json(
            run_worker_task(
                manifest=args.manifest,
                task_index=args.task_index,
                chunk_size=args.chunk_size,
                orca=args.orca,
                scratch_root=args.scratch_root,
                dry_run=args.dry_run,
            )
        )
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
