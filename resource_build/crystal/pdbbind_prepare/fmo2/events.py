"""Durable completion hints for the per-system asynchronous scheduler."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import JobSpec
from .state import canonical_hash, write_json_atomic


def job_token(job: JobSpec) -> str:
    """Return the stable identity of one logical job attempt."""

    return canonical_hash(
        {
            "system_id": job.system_id,
            "job_id": job.job_id,
            "job_kind": job.job_kind,
            "cycle": job.cycle,
            "attempt": job.attempt,
            "charge_state": job.charge_state,
            "result_dir": job.result_dir,
        }
    )


def emit_async_completion(job: JobSpec, result: dict[str, Any]) -> Path | None:
    """Atomically emit a completion hint when asynchronous mode is active.

    Events are hints rather than the scientific source of truth. The coordinator
    always validates ``result.json`` and periodically reconciles system state, so
    a delayed or duplicated event is harmless.
    """

    async_root = Path(job.campaign_root) / "async"
    if not (async_root / "state.json").is_file():
        return None
    token = job_token(job)
    event_path = async_root / "events" / job.system_id / f"{token}.json"
    return write_json_atomic(
        event_path,
        {
            "schema_version": 1,
            "token": token,
            "system_id": job.system_id,
            "job_id": job.job_id,
            "job_kind": job.job_kind,
            "cycle": job.cycle,
            "attempt": job.attempt,
            "result_status": result.get("status"),
            "completed_at": datetime.now(timezone.utc).isoformat(),
        },
    )
