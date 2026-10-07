"""Campaign creation, wave manifests, and the Slurm worker entry point.

The scientific state machine lives in :mod:`pdbbind_prepare.fmo2.core`; the
durable per-system scheduler lives in :mod:`pdbbind_prepare.fmo2.scheduler`.
This module deliberately contains no global-stage collector path.  A campaign
is created once and is then advanced by the asynchronous scheduler.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .events import emit_async_completion
from .core import prepare_system
from .models import Fmo2Config, JobSpec
from .orca import run_job
from .sources import discover_sources
from .state import (
    canonical_hash,
    read_json,
    read_jsonl_slice,
    write_indexed_jsonl_atomic,
    write_json_atomic,
    write_jsonl_atomic,
)


CAMPAIGN_SCHEMA_VERSION = 2
WAVE_SCHEMA_VERSION = 2


def wave_dir(async_root: str | Path, wave_id: int) -> Path:
    """Return the immutable directory for one scheduler wave."""

    return Path(async_root) / "waves" / f"wave_{int(wave_id):05d}"


def scaled_walltime(per_job_walltime: str, chunk_size: int) -> str:
    """Scale a Slurm duration for sequential jobs packed in one array task."""

    value = per_job_walltime.strip()
    if not value:
        return ""
    day_count = 0
    clock = value
    if "-" in value:
        day_raw, clock = value.split("-", 1)
        day_count = int(day_raw)
    fields = [int(x) for x in clock.split(":")]
    if len(fields) == 3:
        hours, minutes, seconds = fields
    elif len(fields) == 2:
        hours, minutes, seconds = 0, fields[0], fields[1]
    elif len(fields) == 1:
        hours, minutes, seconds = 0, fields[0], 0
    else:
        raise ValueError(f"Invalid Slurm walltime: {per_job_walltime!r}")
    if min(day_count, hours, minutes, seconds) < 0 or minutes >= 60 or seconds >= 60:
        raise ValueError(f"Invalid Slurm walltime: {per_job_walltime!r}")
    total = ((day_count * 24 + hours) * 3600 + minutes * 60 + seconds) * int(chunk_size)
    if total <= 0:
        raise ValueError(f"Invalid Slurm walltime: {per_job_walltime!r}")
    days, remainder = divmod(total, 24 * 3600)
    scaled_hours, remainder = divmod(remainder, 3600)
    scaled_minutes, scaled_seconds = divmod(remainder, 60)
    clock_value = f"{scaled_hours:02d}:{scaled_minutes:02d}:{scaled_seconds:02d}"
    return f"{days}-{clock_value}" if days else clock_value


def write_wave(
    async_root: str | Path,
    wave_id: int,
    jobs: list[JobSpec],
    *,
    max_array_size: int = 600,
) -> dict[str, Any]:
    """Write one immutable, resource-bucketed wave and return its summary."""

    root = wave_dir(async_root, wave_id)
    buckets: dict[tuple[str, int, int, str, str, int, str], list[JobSpec]] = defaultdict(list)
    for job in jobs:
        buckets[
            (
                job.resource_bucket,
                job.nprocs,
                job.maxcore_mb,
                job.partition,
                job.memory,
                job.max_concurrent,
                job.walltime,
            )
        ].append(job)
    bucket_rows: list[dict[str, Any]] = []
    for key, items in sorted(buckets.items()):
        name, nprocs, maxcore_mb, partition, memory, max_concurrent, walltime = key
        bucket_root = root / "buckets" / name
        manifest_path, index_path = write_indexed_jsonl_atomic(
            bucket_root / "jobs.jsonl", (item.to_dict() for item in items)
        )
        chunk_size = max(1, math.ceil(len(items) / max_array_size))
        array_tasks = math.ceil(len(items) / chunk_size)
        resources = {
            "bucket": name,
            "job_count": len(items),
            "manifest": str(manifest_path),
            "manifest_index": str(index_path),
            "nprocs": nprocs,
            "maxcore_mb": maxcore_mb,
            "partition": partition,
            "memory": memory,
            "max_concurrent": max_concurrent,
            "job_walltime": walltime,
            "walltime": scaled_walltime(walltime, chunk_size) if walltime else "",
            "chunk_size": chunk_size,
            "array_tasks": array_tasks,
        }
        write_json_atomic(bucket_root / "resources.json", resources)
        bucket_rows.append(resources)

    all_jobs_path, all_jobs_index = write_indexed_jsonl_atomic(
        root / "jobs.jsonl", (item.to_dict() for item in jobs)
    )
    summary: dict[str, Any] = {
        "schema_version": WAVE_SCHEMA_VERSION,
        "wave_id": int(wave_id),
        "status": "pending" if jobs else "empty",
        "job_count": len(jobs),
        "job_kind_counts": dict(Counter(item.job_kind for item in jobs)),
        "system_count": len({item.system_id for item in jobs}),
        "all_jobs": str(all_jobs_path),
        "all_jobs_index": str(all_jobs_index),
        "jobs_hash": canonical_hash(
            [
                [item.system_id, item.job_id, item.job_kind, item.cycle, item.attempt, item.charge_state]
                for item in jobs
            ]
        ),
        "buckets": bucket_rows,
    }
    write_json_atomic(root / "summary.json", summary)
    lines = [
        "bucket\tmanifest\tnprocs\tmaxcore_mb\tpartition\tmemory\tmax_concurrent"
        "\tjob_walltime\twalltime\tchunk_size\tarray_tasks\tjob_count"
    ]
    for row in bucket_rows:
        lines.append(
            "\t".join(
                str(row[key])
                for key in (
                    "bucket",
                    "manifest",
                    "nprocs",
                    "maxcore_mb",
                    "partition",
                    "memory",
                    "max_concurrent",
                    "job_walltime",
                    "walltime",
                    "chunk_size",
                    "array_tasks",
                    "job_count",
                )
            )
        )
    (root / "buckets.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary["buckets_tsv"] = str(root / "buckets.tsv")
    write_json_atomic(root / "summary.json", summary)
    return summary


def create_campaign(
    *,
    campaign_root: str | Path,
    success_dir: str | Path,
    input_root: str | Path,
    source_cache: str | Path,
    config: Fmo2Config,
    only: Iterable[str] = (),
    limit: int = 0,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Prepare systems and initialize the only supported async scheduler."""

    root = Path(campaign_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    campaign_path = root / "campaign.json"
    if campaign_path.exists() and not overwrite:
        raise FileExistsError(f"Campaign already exists: {campaign_path}")
    if campaign_path.exists():
        existing = read_json(campaign_path)
        if existing.get("method") != "orca_r2scan3c_pc_mulliken_scc_fmo2":
            raise ValueError(f"Refusing to overwrite an unrelated campaign root: {root}")
        for generated in (root / "systems", root / "async", root / "prepare_failures.jsonl"):
            if generated.is_dir():
                shutil.rmtree(generated)
            else:
                generated.unlink(missing_ok=True)

    config.validate()
    sources = discover_sources(
        success_dir=Path(success_dir),
        input_root=Path(input_root),
        cache_root=Path(source_cache),
        only=only,
        limit=limit,
    )
    prepared: list[str] = []
    initial_jobs: list[JobSpec] = []
    failures: list[dict[str, str]] = []
    for source in sources:
        system_dir = root / "systems" / source.system_id
        try:
            initial_jobs.extend(
                prepare_system(
                    source=source,
                    system_dir=system_dir,
                    campaign_root=root,
                    config=config,
                    overwrite=overwrite,
                )
            )
            prepared.append(source.system_id)
        except Exception as exc:
            failures.append({"system_id": source.system_id, "error": repr(exc)})

    status = "ready" if initial_jobs else ("failed" if failures else "complete")
    campaign = {
        "schema_version": CAMPAIGN_SCHEMA_VERSION,
        "method": "orca_r2scan3c_pc_mulliken_scc_fmo2",
        "orchestration_mode": "per_system_async",
        "status": status,
        "config": config.to_dict(),
        "config_hash": canonical_hash(config.to_dict()),
        "paths": {
            "success_dir": str(Path(success_dir).resolve()),
            "input_root": str(Path(input_root).resolve()),
            "source_cache": str(Path(source_cache).resolve()),
        },
        "source_count": len(sources),
        "prepared_systems": prepared,
        "prepare_failures": failures,
        "initial_job_count": len(initial_jobs),
    }
    write_json_atomic(campaign_path, campaign)
    write_jsonl_atomic(root / "prepare_failures.jsonl", failures)

    scheduler: dict[str, Any] | None = None
    if initial_jobs:
        # Local import avoids a module cycle: the scheduler consumes the
        # campaign produced above and queues each system's pending generation.
        from .scheduler import initialize_scheduler

        scheduler = initialize_scheduler(root)
    return {**campaign, "scheduler": scheduler}


def campaign_status(campaign_root: str | Path) -> dict[str, Any]:
    """Return compact campaign and per-system status without reading outputs."""

    root = Path(campaign_root).resolve()
    campaign = read_json(root / "campaign.json")
    counts: Counter[str] = Counter()
    details: list[dict[str, Any]] = []
    for system_id in campaign.get("prepared_systems", []):
        state = read_json(root / "systems" / system_id / "state.json")
        status = str(state["status"])
        counts[status] += 1
        details.append(
            {
                "system_id": system_id,
                "status": status,
                "cycle": state.get("cycle"),
                "pending_job_count": len(state.get("pending_jobs", [])),
            }
        )
    result: dict[str, Any] = {
        "campaign_root": str(root),
        "campaign_status": campaign["status"],
        "orchestration_mode": campaign.get("orchestration_mode"),
        "prepared_system_count": len(campaign.get("prepared_systems", [])),
        "system_status_counts": dict(counts),
        "prepare_failure_count": len(campaign.get("prepare_failures", [])),
        "systems": details,
    }
    async_state = root / "async" / "state.json"
    if async_state.is_file():
        from .scheduler import scheduler_status

        result["scheduler"] = scheduler_status(root)
    return result


def run_worker_task(
    *,
    manifest: str | Path,
    task_index: int,
    chunk_size: int,
    orca: str,
    scratch_root: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one 1-based Slurm array chunk and emit async completion hints."""

    if task_index <= 0 or chunk_size <= 0:
        raise ValueError("task_index and chunk_size are 1-based positive integers")
    start = (task_index - 1) * chunk_size
    records = read_jsonl_slice(manifest, start, start + chunk_size)
    if not records:
        return {"status": "empty", "task_index": task_index, "job_count": 0, "results": []}
    scratch = Path(scratch_root or os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR") or "/tmp")
    results: list[dict[str, Any]] = []
    for raw in records:
        job = JobSpec.from_dict(raw)
        result = run_job(job, orca=orca, scratch_root=scratch, dry_run=dry_run)
        if not dry_run:
            emit_async_completion(job, result)
        results.append(result)
    failed = [
        item
        for item in results
        if item.get("status") not in ({"dry_run", "pass"} if dry_run else {"pass"})
    ]
    return {
        "status": "failed" if failed else ("dry_run" if dry_run else "pass"),
        "task_index": task_index,
        "job_count": len(results),
        "failed_count": len(failed),
        "results": results,
    }


def submit_sbatch(command: list[str]) -> str:
    """Submit a command and return the numeric Slurm job identifier."""

    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"sbatch failed ({completed.returncode}): {completed.stderr.strip() or completed.stdout.strip()}"
        )
    raw = completed.stdout.strip().split(";", 1)[0]
    match = re.search(r"\d+", raw)
    if match is None:
        raise RuntimeError(f"Cannot parse sbatch job ID from {completed.stdout!r}")
    return match.group(0)
