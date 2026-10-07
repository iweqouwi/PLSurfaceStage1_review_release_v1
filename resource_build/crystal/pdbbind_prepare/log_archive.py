"""Helpers to summarize and archive per-task Slurm batch logs."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PREPARE_SUMMARY_DIR = PROJECT_DIR / "logs" / "prepare_summaries"
DEFAULT_PREPARE_SUMMARY_JSON = PROJECT_DIR / "logs" / "prepare_summary.json"
DEFAULT_PREPARE_FAILURES_JSONL = PROJECT_DIR / "logs" / "prepare_failures.jsonl"


def _task_failure_records(summary: dict[str, Any]) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for item in summary.get("results") or []:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status", "")).lower()
        if status in {"pass", "skipped"}:
            continue
        failure = {
            "pdb_id": item.get("pdb_id"),
            "status": item.get("status"),
            "action": item.get("action"),
            "error": item.get("error"),
            "traceback": item.get("traceback"),
            "complex_dir": item.get("complex_dir"),
            "output_dir": item.get("output_dir"),
            "reason": item.get("reason"),
        }
        failures.append({k: v for k, v in failure.items() if v not in (None, "")})
    return failures


def summarize_task_logs(
    summary_dir: str | Path,
    *,
    output_path: str | Path,
    failure_path: str | Path | None = None,
    delete_source: bool = False,
) -> dict[str, Any]:
    """Aggregate per-task summary JSON files into one compact summary."""

    summary_root = Path(summary_dir)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if failure_path is not None:
        failure_out = Path(failure_path)
        failure_out.parent.mkdir(parents=True, exist_ok=True)
    else:
        failure_out = output.with_suffix(".failures.jsonl")

    files = sorted(
        p for p in summary_root.glob("*.json") if p.is_file() and p.name != output.name
    )
    task_summaries: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    invalid_summaries: list[dict[str, Any]] = []
    pass_count = 0
    skipped_count = 0
    fail_count = 0

    for path in files:
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            failure = {
                "status": "invalid_summary",
                "summary_path": str(path),
                "error": str(exc),
            }
            invalid_summaries.append(failure)
            failures.append(failure)
            continue
        if not isinstance(data, dict):
            failure = {
                "status": "invalid_summary",
                "summary_path": str(path),
                "error": "summary JSON root is not an object",
            }
            invalid_summaries.append(failure)
            failures.append(failure)
            continue
        task_summaries.append(data)
        pass_count += int(data.get("pass_count", 0) or 0)
        skipped_count += int(data.get("skipped_count", 0) or 0)
        fail_count += int(data.get("fail_count", 0) or 0)
        failures.extend(_task_failure_records(data))

    aggregated = {
        "summary_dir": str(summary_root),
        "task_file_count": len(files),
        "pass_count": pass_count,
        "skipped_count": skipped_count,
        "fail_count": fail_count,
        "failure_count": len(failures),
        "failures": failures,
        "invalid_task_file_count": len(invalid_summaries),
        "invalid_task_summaries": invalid_summaries,
        "loaded_task_file_count": len(task_summaries),
        "task_summaries": [str(p) for p in files],
    }
    with output.open("w", encoding="utf-8") as f:
        json.dump(aggregated, f, indent=2, sort_keys=True)
        f.write("\n")
    with failure_out.open("w", encoding="utf-8") as f:
        for record in failures:
            f.write(json.dumps(record, sort_keys=True) + "\n")
    if delete_source and summary_root.exists():
        shutil.rmtree(summary_root)
    aggregated["summary_path"] = str(output)
    aggregated["failure_path"] = str(failure_out)
    return aggregated


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Archive per-task prepare summaries into the final prepare summary files. "
            "By default this targets struct_prepare/logs/prepare_summaries and removes "
            "that source directory after a successful archive."
        )
    )
    parser.add_argument(
        "--summary-dir",
        default=str(DEFAULT_PREPARE_SUMMARY_DIR),
        help="Directory containing per-task summary JSON files.",
    )
    parser.add_argument(
        "--output-path",
        default=str(DEFAULT_PREPARE_SUMMARY_JSON),
        help="Final aggregated summary JSON path.",
    )
    parser.add_argument(
        "--failure-path",
        default=str(DEFAULT_PREPARE_FAILURES_JSONL),
        help="Final failures JSONL path.",
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--delete-source",
        dest="delete_source",
        action="store_true",
        help="Remove the source summary directory after successful archiving.",
    )
    source_group.add_argument(
        "--keep-source",
        dest="delete_source",
        action="store_false",
        help="Keep the source summary directory after successful archiving.",
    )
    parser.set_defaults(delete_source=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for manually finalizing interrupted Slurm array logs."""

    args = _build_arg_parser().parse_args(argv)
    summary_dir = Path(args.summary_dir)

    if not summary_dir.exists():
        print(f"Summary directory not found: {summary_dir}")
        return 1
    if not summary_dir.is_dir():
        print(f"Summary path is not a directory: {summary_dir}")
        return 1

    json_files = sorted(p for p in summary_dir.glob("*.json") if p.is_file())
    if not json_files:
        print(f"No per-task summary JSON files found in: {summary_dir}")
        return 1

    summary = summarize_task_logs(
        summary_dir,
        output_path=args.output_path,
        failure_path=args.failure_path,
        delete_source=args.delete_source,
    )
    print(f"Archived {summary['task_file_count']} task summaries")
    print(f"Summary: {summary['summary_path']}")
    print(f"Failures: {summary['failure_path']}")
    print(
        "Counts: "
        f"pass={summary['pass_count']} "
        f"skipped={summary['skipped_count']} "
        f"fail={summary['fail_count']} "
        f"failure_records={summary['failure_count']} "
        f"invalid_summaries={summary['invalid_task_file_count']}"
    )
    if args.delete_source:
        print(f"Removed source summary directory: {summary_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
