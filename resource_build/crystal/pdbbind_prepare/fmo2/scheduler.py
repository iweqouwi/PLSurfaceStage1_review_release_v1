"""Durable per-system scheduler for SCC-FMO2 campaigns.

This is the only production scheduler.  Systems are independent, so each one
advances as soon as its own current generation is terminal.  SQLite stores only
active work; completed queue rows are removed to prevent the unbounded database
growth seen in the retired migration-era scheduler.
"""

from __future__ import annotations

import fcntl
import json
import re
import sqlite3
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .events import job_token
from .core import advance_system
from .models import JobSpec
from .state import read_json, write_json_atomic
from .campaign import submit_sbatch, wave_dir, write_wave


SCHEDULER_SCHEMA_VERSION = 2
# ``resource_build`` is the standalone release root.  The Slurm wrappers use
# this value to locate ``crystal/fmo2`` and ``crystal/slurm`` after the package
# has been copied out of the larger research repository.
RELEASE_ROOT = Path(__file__).resolve().parents[3]
TERMINAL_SYSTEM_STATES = {"complete", "failed", "nonconverged"}
TERMINAL_SLURM_STATES = {
    "BOOT_FAIL",
    "CANCELLED",
    "COMPLETED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "TIMEOUT",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _scheduler_root(campaign_root: str | Path) -> Path:
    return Path(campaign_root).resolve() / "async"


@contextmanager
def _file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _connect(scheduler_root: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(scheduler_root / "queue.sqlite3", timeout=60.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=DELETE")
    connection.execute("PRAGMA synchronous=FULL")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS queue (
            token TEXT PRIMARY KEY,
            system_id TEXT NOT NULL,
            payload TEXT NOT NULL,
            state TEXT NOT NULL CHECK (state IN ('ready', 'assigned')),
            wave_id INTEGER,
            enqueued_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS queue_state_idx ON queue(state, enqueued_at);
        CREATE INDEX IF NOT EXISTS queue_system_idx ON queue(system_id);
        CREATE TABLE IF NOT EXISTS waves (
            wave_id INTEGER PRIMARY KEY,
            state TEXT NOT NULL CHECK (state IN ('claimed', 'materialized', 'submitted', 'terminal')),
            created_at REAL NOT NULL,
            job_count INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    connection.commit()
    return connection


def _insert_jobs(connection: sqlite3.Connection, jobs: Iterable[JobSpec]) -> int:
    now = time.time()
    inserted = 0
    for job in jobs:
        cursor = connection.execute(
            "INSERT OR IGNORE INTO queue(token, system_id, payload, state, wave_id, enqueued_at) "
            "VALUES (?, ?, ?, 'ready', NULL, ?)",
            (
                job_token(job),
                job.system_id,
                json.dumps(job.to_dict(), sort_keys=True),
                now,
            ),
        )
        inserted += max(0, int(cursor.rowcount))
    return inserted


def _delete_jobs(connection: sqlite3.Connection, jobs: Iterable[JobSpec]) -> int:
    tokens = [(job_token(job),) for job in jobs]
    if not tokens:
        return 0
    before = connection.total_changes
    connection.executemany("DELETE FROM queue WHERE token = ?", tokens)
    return connection.total_changes - before


def _result_is_terminal(job: JobSpec) -> bool:
    result_path = Path(job.result_dir) / "result.json"
    if not result_path.is_file():
        return False
    try:
        result = read_json(result_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return int(result.get("attempt", 0)) >= int(job.attempt) and str(result.get("status", "")) in {
        "pass",
        "failed",
        "error",
    }


def _active_master_ids() -> set[str]:
    completed = subprocess.run(
        ["squeue", "--me", "-h", "-o", "%A"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return set()
    return {line.strip() for line in completed.stdout.splitlines() if line.strip()}


def _slurm_jobs_terminal(job_ids: Iterable[str], active_ids: set[str]) -> bool:
    ids = [str(value) for value in job_ids if str(value)]
    if not ids or any(job_id in active_ids for job_id in ids):
        return False
    completed = subprocess.run(
        ["sacct", "-n", "-j", ",".join(ids), "--format=State", "-P"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return False
    states = [line.split("|", 1)[0].strip().split("+", 1)[0] for line in completed.stdout.splitlines()]
    states = [state for state in states if state]
    return bool(states) and all(state in TERMINAL_SLURM_STATES for state in states)


def _wave_submission(scheduler_root: Path, wave_id: int) -> dict[str, Any] | None:
    path = wave_dir(scheduler_root, wave_id) / "submission.json"
    return read_json(path) if path.is_file() else None


def _refresh_terminal_waves(
    connection: sqlite3.Connection,
    scheduler_root: Path,
    active_ids: set[str],
) -> set[int]:
    terminal: set[int] = set()
    rows = connection.execute("SELECT wave_id FROM waves WHERE state = 'submitted'").fetchall()
    for row in rows:
        wave_id = int(row["wave_id"])
        submission = _wave_submission(scheduler_root, wave_id)
        if not submission:
            continue
        ids = [str(item["job_id"]) for item in submission.get("arrays", [])]
        if _slurm_jobs_terminal(ids, active_ids):
            connection.execute("UPDATE waves SET state = 'terminal' WHERE wave_id = ?", (wave_id,))
            terminal.add(wave_id)
    connection.commit()
    return terminal


def _release_lost_assignment(
    connection: sqlite3.Connection,
    token: str,
    *,
    terminal_waves: set[int],
) -> bool:
    row = connection.execute("SELECT state, wave_id FROM queue WHERE token = ?", (token,)).fetchone()
    if row is None:
        return False
    lost = (
        row["state"] == "assigned"
        and row["wave_id"] is not None
        and int(row["wave_id"]) in terminal_waves
    )
    if lost:
        connection.execute(
            "UPDATE queue SET state = 'ready', wave_id = NULL, enqueued_at = ? WHERE token = ?",
            (time.time(), token),
        )
    return bool(lost)


def _event_systems(scheduler_root: Path) -> tuple[set[str], list[Path]]:
    systems: set[str] = set()
    paths: list[Path] = []
    event_root = scheduler_root / "events"
    if not event_root.is_dir():
        return systems, paths
    for system_dir in event_root.iterdir():
        if not system_dir.is_dir():
            continue
        events = list(system_dir.glob("*.json"))
        if events:
            systems.add(system_dir.name)
            paths.extend(events)
    return systems, paths


def _claim_wave(
    connection: sqlite3.Connection,
    *,
    max_wave_jobs: int,
    min_wave_jobs: int,
    max_wait_seconds: float,
) -> int | None:
    count_row = connection.execute(
        "SELECT COUNT(*) AS n, MIN(enqueued_at) AS oldest FROM queue WHERE state = 'ready'"
    ).fetchone()
    count = int(count_row["n"])
    oldest = count_row["oldest"]
    if count <= 0:
        return None
    waited = 0.0 if oldest is None else max(0.0, time.time() - float(oldest))
    if count < min_wave_jobs and waited < max_wait_seconds:
        return None
    connection.execute("BEGIN IMMEDIATE")
    next_row = connection.execute("SELECT value FROM metadata WHERE key = 'next_wave'").fetchone()
    wave_id = int(next_row["value"]) if next_row else 0
    rows = connection.execute(
        "SELECT token FROM queue WHERE state = 'ready' ORDER BY enqueued_at, token LIMIT ?",
        (int(max_wave_jobs),),
    ).fetchall()
    tokens = [str(row["token"]) for row in rows]
    if not tokens:
        connection.rollback()
        return None
    placeholders = ",".join("?" for _ in tokens)
    connection.execute(
        f"UPDATE queue SET state = 'assigned', wave_id = ? WHERE token IN ({placeholders})",
        (wave_id, *tokens),
    )
    connection.execute(
        "INSERT INTO waves(wave_id, state, created_at, job_count) VALUES (?, 'claimed', ?, ?)",
        (wave_id, time.time(), len(tokens)),
    )
    connection.execute(
        "INSERT INTO metadata(key, value) VALUES ('next_wave', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(wave_id + 1),),
    )
    connection.commit()
    return wave_id


def _materialize_claimed_waves(connection: sqlite3.Connection, scheduler_root: Path) -> int:
    materialized = 0
    rows = connection.execute("SELECT wave_id FROM waves WHERE state = 'claimed' ORDER BY wave_id").fetchall()
    for row in rows:
        wave_id = int(row["wave_id"])
        jobs = [
            JobSpec.from_dict(json.loads(item["payload"]))
            for item in connection.execute(
                "SELECT payload FROM queue WHERE wave_id = ? ORDER BY token", (wave_id,)
            ).fetchall()
        ]
        write_wave(scheduler_root, wave_id, jobs)
        connection.execute("UPDATE waves SET state = 'materialized' WHERE wave_id = ?", (wave_id,))
        connection.commit()
        materialized += 1
    return materialized


def _retire_empty_unsubmitted_waves(connection: sqlite3.Connection, scheduler_root: Path) -> int:
    """Retire dry-run waves whose jobs were completed outside Slurm.

    This keeps a later coordinator submission from spending scheduler records
    on a materialized wave after all of its logical jobs have already produced
    terminal results.
    """

    rows = connection.execute(
        "SELECT wave_id FROM waves "
        "WHERE state IN ('claimed', 'materialized') "
        "AND NOT EXISTS (SELECT 1 FROM queue WHERE queue.wave_id = waves.wave_id)"
    ).fetchall()
    for row in rows:
        wave_id = int(row["wave_id"])
        summary_path = wave_dir(scheduler_root, wave_id) / "summary.json"
        if summary_path.is_file():
            summary = read_json(summary_path)
            summary["status"] = "terminal_cached"
            write_json_atomic(summary_path, summary)
        connection.execute("UPDATE waves SET state = 'terminal' WHERE wave_id = ?", (wave_id,))
    connection.commit()
    return len(rows)


def _queue_record_capacity(reserve: int) -> tuple[int, int, int]:
    queue = subprocess.run(
        ["squeue", "-r", "--me", "-h"],
        check=False,
        capture_output=True,
        text=True,
    )
    if queue.returncode != 0:
        return 0, 0, 0
    active = len([line for line in queue.stdout.splitlines() if line.strip()])
    config = subprocess.run(
        ["scontrol", "show", "config"],
        check=False,
        capture_output=True,
        text=True,
    )
    match = re.search(r"^MaxJobCount\s*=\s*(\d+)", config.stdout, re.M)
    if config.returncode != 0 or match is None:
        # Fail closed: an unknown scheduler limit must never be interpreted as
        # permission to enqueue thousands of records.
        return active, active + int(reserve), 0
    maximum = int(match.group(1))
    return active, maximum, max(0, maximum - active - int(reserve))


def _submit_materialized_waves(
    connection: sqlite3.Connection,
    campaign_root: Path,
    scheduler_root: Path,
    *,
    worker_script: str | Path,
    orca: str,
    python: str,
    sbatch: str,
    job_record_reserve: int,
) -> list[dict[str, Any]]:
    worker = Path(worker_script).resolve()
    rows = connection.execute("SELECT wave_id FROM waves WHERE state = 'materialized' ORDER BY wave_id").fetchall()
    submitted: list[dict[str, Any]] = []
    for row in rows:
        wave_id = int(row["wave_id"])
        root = wave_dir(scheduler_root, wave_id)
        summary = read_json(root / "summary.json")
        submission_path = root / "submission.json"
        submission = read_json(submission_path) if submission_path.is_file() else {
            "schema_version": SCHEDULER_SCHEMA_VERSION,
            "wave_id": wave_id,
            "arrays": [],
            "status": "submitting",
        }
        existing = {str(item["bucket"]): item for item in submission.get("arrays", [])}
        remaining = [bucket for bucket in summary.get("buckets", []) if str(bucket["bucket"]) not in existing]
        needed = sum(int(bucket["array_tasks"]) for bucket in remaining)
        active, maximum, available = _queue_record_capacity(job_record_reserve)
        if needed > available:
            submission.update(
                {
                    "status": "waiting_capacity",
                    "needed_records": needed,
                    "active_records": active,
                    "max_job_count": maximum,
                    "checked_at": _utc_now(),
                }
            )
            write_json_atomic(submission_path, submission)
            break
        logs = scheduler_root / "slurm_logs"
        logs.mkdir(parents=True, exist_ok=True)
        arrays = list(submission.get("arrays", []))
        for bucket in remaining:
            bucket_name = str(bucket["bucket"])
            throttle = int(bucket.get("max_concurrent", 0)) or 1
            array_spec = f"1-{int(bucket['array_tasks'])}%{throttle}"
            exported = ",".join(
                [
                    "ALL",
                    "FMO2_ROLE=worker",
                    f"FMO2_PYTHON={python}",
                    f"FMO2_PROJECT_DIR={RELEASE_ROOT}",
                    f"FMO2_CAMPAIGN_ROOT={campaign_root}",
                    f"FMO2_MANIFEST={bucket['manifest']}",
                    f"FMO2_CHUNK_SIZE={int(bucket['chunk_size'])}",
                    f"FMO2_ORCA={orca}",
                ]
            )
            command = [
                sbatch,
                "--parsable",
                f"--job-name=fmo2_w{wave_id:05d}_{bucket_name}",
                f"--output={logs}/w{wave_id:05d}_{bucket_name}_%A_%a.out",
                f"--error={logs}/w{wave_id:05d}_{bucket_name}_%A_%a.err",
                f"--partition={bucket['partition']}",
                "--nodes=1",
                f"--ntasks={int(bucket['nprocs'])}",
                "--cpus-per-task=1",
                f"--mem={bucket['memory']}",
                f"--array={array_spec}",
                f"--export={exported}",
            ]
            if bucket.get("walltime"):
                command.append(f"--time={bucket['walltime']}")
            command.append(str(worker))
            job_id = submit_sbatch(command)
            arrays.append(
                {
                    "bucket": bucket_name,
                    "job_id": job_id,
                    "array": array_spec,
                    "submitted_at": _utc_now(),
                }
            )
            submission.update({"status": "submitting", "arrays": arrays})
            write_json_atomic(submission_path, submission)
        submission.update({"status": "submitted", "arrays": arrays, "submitted_at": _utc_now()})
        write_json_atomic(submission_path, submission)
        summary["status"] = "submitted"
        summary["submission"] = str(submission_path)
        write_json_atomic(root / "summary.json", summary)
        connection.execute("UPDATE waves SET state = 'submitted' WHERE wave_id = ?", (wave_id,))
        connection.commit()
        submitted.append({"wave_id": wave_id, "job_count": summary["job_count"], "arrays": arrays})
    return submitted


def _system_status_counts(campaign_root: Path, system_ids: Iterable[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for system_id in system_ids:
        counts[str(read_json(campaign_root / "systems" / system_id / "state.json")["status"])] += 1
    return counts


def initialize_scheduler(campaign_root: str | Path) -> dict[str, Any]:
    """Create a fresh queue from each prepared system's current generation."""

    root = Path(campaign_root).resolve()
    scheduler_root = _scheduler_root(root)
    scheduler_root.mkdir(parents=True, exist_ok=True)
    with _file_lock(scheduler_root / ".coordinator.lock"):
        state_path = scheduler_root / "state.json"
        if state_path.is_file():
            return scheduler_status(root)
        campaign_path = root / "campaign.json"
        campaign = read_json(campaign_path)
        if campaign.get("orchestration_mode") != "per_system_async":
            raise ValueError("Campaign is not configured for per-system asynchronous scheduling")
        connection = _connect(scheduler_root)
        initial_jobs: list[JobSpec] = []
        for system_id in campaign.get("prepared_systems", []):
            system_state = read_json(root / "systems" / system_id / "state.json")
            if str(system_state.get("status")) in TERMINAL_SYSTEM_STATES:
                continue
            initial_jobs.extend(JobSpec.from_dict(raw) for raw in system_state.get("pending_jobs", []))
        with connection:
            inserted = _insert_jobs(connection, initial_jobs)
            connection.execute("INSERT OR IGNORE INTO metadata(key, value) VALUES ('next_wave', '0')")
        counts = _system_status_counts(root, campaign.get("prepared_systems", []))
        all_terminal = sum(counts[state] for state in TERMINAL_SYSTEM_STATES) == len(
            campaign.get("prepared_systems", [])
        )
        state = {
            "schema_version": SCHEDULER_SCHEMA_VERSION,
            "status": "complete" if all_terminal else "running",
            "mode": "per_system_async",
            "initialized_at": _utc_now(),
            "last_full_reconcile_epoch": 0.0,
            "coordinator_job_id": None,
            "queue_counts": {"ready": inserted},
            "system_status_counts": dict(counts),
        }
        write_json_atomic(state_path, state)
        campaign["status"] = "complete" if all_terminal else "ready"
        campaign["scheduler_state"] = str(state_path)
        write_json_atomic(campaign_path, campaign)
        connection.close()
        return state


def scheduler_tick(
    campaign_root: str | Path,
    *,
    worker_script: str | Path,
    orca: str,
    python: str,
    sbatch: str = "sbatch",
    min_wave_jobs: int = 256,
    max_wave_jobs: int = 100000,
    max_wait_seconds: float = 60.0,
    reconcile_interval: float = 300.0,
    job_record_reserve: int = 128,
    submit: bool = True,
    force_reconcile: bool = False,
) -> dict[str, Any]:
    """Advance ready systems once and dispatch resource-bucketed waves."""

    if min_wave_jobs <= 0 or max_wave_jobs < min_wave_jobs:
        raise ValueError("Require 0 < min_wave_jobs <= max_wave_jobs")
    root = Path(campaign_root).resolve()
    scheduler_root = _scheduler_root(root)
    state_path = scheduler_root / "state.json"
    with _file_lock(scheduler_root / ".coordinator.lock"):
        state = read_json(state_path)
        campaign = read_json(root / "campaign.json")
        connection = _connect(scheduler_root)
        active_ids = _active_master_ids()
        terminal_waves = _refresh_terminal_waves(connection, scheduler_root, active_ids)
        event_system_ids, captured_events = _event_systems(scheduler_root)
        now = time.time()
        full_reconcile = force_reconcile or (
            now - float(state.get("last_full_reconcile_epoch", 0.0)) >= float(reconcile_interval)
        )
        system_ids = set(campaign.get("prepared_systems", [])) if full_reconcile else event_system_ids
        advanced = 0
        enqueued = 0
        recovered = 0
        consumed = 0
        for system_id in sorted(system_ids):
            system_dir = root / "systems" / system_id
            with _file_lock(system_dir / ".scheduler.lock"):
                system_state = read_json(system_dir / "state.json")
                if str(system_state.get("status")) in TERMINAL_SYSTEM_STATES:
                    cursor = connection.execute("DELETE FROM queue WHERE system_id = ?", (system_id,))
                    consumed += max(0, int(cursor.rowcount))
                    continue
                pending = [JobSpec.from_dict(raw) for raw in system_state.get("pending_jobs", [])]
                completed = [job for job in pending if _result_is_terminal(job)]
                consumed += _delete_jobs(connection, completed)
                if pending and len(completed) == len(pending):
                    outcome = advance_system(system_dir, root, campaign_stage=None)
                    advanced += 1
                    enqueued += _insert_jobs(connection, outcome.jobs)
                    if outcome.status in TERMINAL_SYSTEM_STATES:
                        connection.execute("DELETE FROM queue WHERE system_id = ?", (system_id,))
                    continue
                for job in pending:
                    if job in completed:
                        continue
                    token = job_token(job)
                    row = connection.execute("SELECT state FROM queue WHERE token = ?", (token,)).fetchone()
                    if row is None:
                        recovered += _insert_jobs(connection, [job])
                    elif _release_lost_assignment(connection, token, terminal_waves=terminal_waves):
                        recovered += 1
        connection.commit()
        for event in captured_events:
            event.unlink(missing_ok=True)
        if full_reconcile:
            state["last_full_reconcile_epoch"] = time.time()
        retired = _retire_empty_unsubmitted_waves(connection, scheduler_root)
        claimed = _claim_wave(
            connection,
            max_wave_jobs=max_wave_jobs,
            min_wave_jobs=min_wave_jobs,
            max_wait_seconds=max_wait_seconds,
        )
        materialized = _materialize_claimed_waves(connection, scheduler_root)
        submitted = (
            _submit_materialized_waves(
                connection,
                root,
                scheduler_root,
                worker_script=worker_script,
                orca=orca,
                python=python,
                sbatch=sbatch,
                job_record_reserve=job_record_reserve,
            )
            if submit
            else []
        )
        queue_counts = {
            str(row["state"]): int(row["n"])
            for row in connection.execute("SELECT state, COUNT(*) AS n FROM queue GROUP BY state")
        }
        counts = (
            _system_status_counts(root, campaign.get("prepared_systems", []))
            if full_reconcile
            else Counter(state.get("system_status_counts", {}))
        )
        all_terminal = full_reconcile and sum(counts[item] for item in TERMINAL_SYSTEM_STATES) == len(
            campaign.get("prepared_systems", [])
        )
        state.update(
            {
                "status": "complete" if all_terminal else "running",
                "last_tick_at": _utc_now(),
                "last_tick": {
                    "full_reconcile": full_reconcile,
                    "candidate_system_count": len(system_ids),
                    "advanced_system_count": advanced,
                    "enqueued_job_count": enqueued,
                    "recovered_job_count": recovered,
                    "consumed_job_count": consumed,
                    "retired_cached_wave_count": retired,
                    "claimed_wave_id": claimed,
                    "materialized_wave_count": materialized,
                    "submitted_wave_count": len(submitted),
                },
                "queue_counts": queue_counts,
                "system_status_counts": dict(counts),
            }
        )
        write_json_atomic(state_path, state)
        if all_terminal:
            has_failures = bool(campaign.get("prepare_failures")) or bool(
                counts.get("failed") or counts.get("nonconverged")
            )
            campaign["status"] = "complete_with_failures" if has_failures else "complete"
            write_json_atomic(root / "campaign.json", campaign)
        elif submitted:
            campaign["status"] = "running"
            write_json_atomic(root / "campaign.json", campaign)
        connection.close()
        return {**state, "submitted_waves": submitted}


def run_coordinator(
    campaign_root: str | Path,
    *,
    worker_script: str | Path,
    orca: str,
    python: str,
    sbatch: str = "sbatch",
    poll_interval: float = 15.0,
    reconcile_interval: float = 300.0,
    min_wave_jobs: int = 256,
    max_wave_jobs: int = 100000,
    max_wait_seconds: float = 60.0,
    job_record_reserve: int = 128,
) -> dict[str, Any]:
    """Run the restartable Slurm-resident coordinator until completion."""

    while True:
        result = scheduler_tick(
            campaign_root,
            worker_script=worker_script,
            orca=orca,
            python=python,
            sbatch=sbatch,
            min_wave_jobs=min_wave_jobs,
            max_wave_jobs=max_wave_jobs,
            max_wait_seconds=max_wait_seconds,
            reconcile_interval=reconcile_interval,
            job_record_reserve=job_record_reserve,
            submit=True,
        )
        print(json.dumps(result, sort_keys=True), flush=True)
        if result.get("status") == "complete":
            return result
        time.sleep(max(1.0, float(poll_interval)))


def submit_coordinator(
    campaign_root: str | Path,
    *,
    coordinator_script: str | Path,
    worker_script: str | Path,
    orca: str,
    python: str,
    sbatch: str = "sbatch",
    poll_interval: float = 15.0,
    reconcile_interval: float = 300.0,
    min_wave_jobs: int = 256,
    max_wave_jobs: int = 100000,
    max_wait_seconds: float = 60.0,
    job_record_reserve: int = 128,
) -> dict[str, Any]:
    """Submit exactly one coordinator, or report the active one."""

    root = Path(campaign_root).resolve()
    scheduler_root = _scheduler_root(root)
    state_path = scheduler_root / "state.json"
    coordinator = Path(coordinator_script).resolve()
    worker = Path(worker_script).resolve()
    with _file_lock(scheduler_root / ".coordinator.lock"):
        state = read_json(state_path)
        existing = state.get("coordinator_job_id")
        if existing and str(existing) in _active_master_ids():
            return {"status": "already_running", "job_id": str(existing)}
        logs = scheduler_root / "slurm_logs"
        logs.mkdir(parents=True, exist_ok=True)
        exported = ",".join(
            [
                "ALL",
                "FMO2_ROLE=coordinator",
                f"FMO2_PYTHON={python}",
                f"FMO2_PROJECT_DIR={RELEASE_ROOT}",
                f"FMO2_CAMPAIGN_ROOT={root}",
                f"FMO2_WORKER_SCRIPT={worker}",
                f"FMO2_ORCA={orca}",
                f"FMO2_SBATCH={sbatch}",
                f"FMO2_POLL_INTERVAL={poll_interval}",
                f"FMO2_RECONCILE_INTERVAL={reconcile_interval}",
                f"FMO2_MIN_WAVE_JOBS={min_wave_jobs}",
                f"FMO2_MAX_WAVE_JOBS={max_wave_jobs}",
                f"FMO2_MAX_WAIT_SECONDS={max_wait_seconds}",
                f"FMO2_JOB_RECORD_RESERVE={job_record_reserve}",
            ]
        )
        command = [
            sbatch,
            "--parsable",
            "--job-name=fmo2_coordinator",
            f"--output={logs}/coordinator_%j.out",
            f"--error={logs}/coordinator_%j.err",
            "--partition=hpc-resource",
            "--nodes=1",
            "--ntasks=1",
            "--cpus-per-task=1",
            "--mem=4G",
            f"--export={exported}",
            str(coordinator),
        ]
        job_id = submit_sbatch(command)
        state["coordinator_job_id"] = job_id
        state["coordinator_submitted_at"] = _utc_now()
        write_json_atomic(state_path, state)
        return {"status": "submitted", "job_id": job_id, "command": command}


def scheduler_status(campaign_root: str | Path) -> dict[str, Any]:
    """Return scheduler state plus live queue and wave counts."""

    scheduler_root = _scheduler_root(campaign_root)
    state = read_json(scheduler_root / "state.json")
    connection = _connect(scheduler_root)
    queue_counts = {
        str(row["state"]): int(row["n"])
        for row in connection.execute("SELECT state, COUNT(*) AS n FROM queue GROUP BY state")
    }
    wave_counts = {
        str(row["state"]): int(row["n"])
        for row in connection.execute("SELECT state, COUNT(*) AS n FROM waves GROUP BY state")
    }
    connection.close()
    return {**state, "queue_counts": queue_counts, "wave_counts": wave_counts}
