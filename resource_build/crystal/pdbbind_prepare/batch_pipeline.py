"""Command-line entrypoint for batch PDBbind preparation and ORCA inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .cleanup_outputs import (
    DEFAULT_ORCA_INPUT_ROOT,
    DEFAULT_PREPARED_ROOT,
    SUCCESS_LIST_NAME,
    compact_cleanup_summary,
    clean_output_roots,
)
from .config import load_batch_config
from .dataset_discovery import (
    completed_pdb_ids,
    discover_input_complexes,
    discovery_summary,
    processed_pdb_ids,
    read_completed_csv_pdb_ids,
    read_manifest,
    read_pdb_id_list,
    write_manifest,
)
from .report import write_json


DEFAULT_COMPLETED_RESULT_DIR = "r2scan3c_gas_complex_result"
DEFAULT_MANIFEST = "todo_manifest.jsonl"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# These paths are release-local placeholders.  They avoid silently writing
# into the original author's campaign tree when optional defaults are used.
DEFAULT_TESTSET_MANIFEST = "todo_manifest.jsonl"
DEFAULT_TESTSET_BUCKET_ROOT = "orca_resource_buckets"


def _add_config_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None, help="Optional JSON config overriding defaults")


def _add_input_roots(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--input-root",
        action="append",
        required=True,
        help="PDBbind/CASF-style input root. Repeat for multiple roots.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch prepare PDBbind complexes and write ORCA QMMM inputs."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    discover = sub.add_parser("discover", help="Discover uncomputed PDB IDs")
    _add_input_roots(discover)
    _add_config_arg(discover)
    discover.add_argument("--computed-result-dir", default=DEFAULT_COMPLETED_RESULT_DIR)
    discover.add_argument(
        "--include-pdb-id-file",
        default=None,
        help="Optional text file limiting discovery to these PDB IDs.",
    )
    discover.add_argument(
        "--exclude-pdb-id-file",
        action="append",
        default=[],
        help="Text file of PDB IDs to skip, e.g. known SCF failures. Repeatable.",
    )
    discover.add_argument(
        "--completed-csv",
        action="append",
        default=[],
        help="CSV with a pdbid column listing already completed systems. Repeatable.",
    )
    discover.add_argument(
        "--completed-archive-root",
        action="append",
        default=[],
        help="Directory containing *_complex.tar.gz archives to skip. Repeatable.",
    )
    discover.add_argument(
        "--exclude-processed-root",
        action="append",
        default=[],
        help=(
            "Prepared-complex output root to exclude from discovery when a PDB ID "
            "is already complete there. Repeat for multiple roots."
        ),
    )
    discover.add_argument("--manifest", default=DEFAULT_MANIFEST)
    discover.add_argument("--summary", default=None)
    discover.add_argument("--max-depth", type=int, default=2)

    prepare = sub.add_parser("prepare", help="Run or resume structure preparation")
    _add_config_arg(prepare)
    prepare.add_argument("--manifest", default=DEFAULT_MANIFEST)
    prepare.add_argument("--output-root", default=DEFAULT_PREPARED_ROOT)
    prepare.add_argument("--workers", type=int, default=None)
    prepare.add_argument(
        "--summary-dir",
        default=None,
        help="Directory for batch summary/failure files. Defaults to output root.",
    )
    prepare.add_argument(
        "--summary-name",
        default="batch_summary.json",
        help="Summary JSON filename, useful for Slurm array chunks.",
    )

    write_orca = sub.add_parser("write-orca", help="Write ORCA QMMM inputs from prepared complexes")
    _add_config_arg(write_orca)
    write_orca.add_argument("--manifest", default=None)
    write_orca.add_argument("--pdb-id", action="append", default=None)
    write_orca.add_argument(
        "--pdb-id-file",
        default=None,
        help="Text file with one PDB ID per line. Blank lines and # comments are ignored.",
    )
    write_orca.add_argument("--prepared-root", default=DEFAULT_PREPARED_ROOT)
    write_orca.add_argument("--orca-output-root", default=DEFAULT_ORCA_INPUT_ROOT)
    write_orca.add_argument("--workers", type=int, default=1)
    write_orca.add_argument(
        "--summary-dir",
        default=None,
        help="Directory for batch summary/failure files. Defaults to ORCA output root.",
    )
    write_orca.add_argument(
        "--summary-name",
        default="batch_orca_summary.json",
        help="Summary JSON filename, useful for Slurm array chunks.",
    )

    bucket_orca = sub.add_parser("bucket-orca", help="Write ORCA calculation PDB ID lists by QM atom count")
    bucket_orca.add_argument("--orca-output-root", default=DEFAULT_ORCA_INPUT_ROOT)
    bucket_orca.add_argument("--bucket-output-root", default=DEFAULT_TESTSET_BUCKET_ROOT)
    bucket_orca.add_argument(
        "--completed-archive-root",
        action="append",
        default=[],
        help="Directory containing successful *_complex.tar.gz archives to skip. Repeatable.",
    )
    bucket_orca.add_argument(
        "--scf-failed-pdb-id-file",
        action="append",
        default=[],
        help="Text file of known SCF-failed PDB IDs to skip. Repeatable.",
    )
    bucket_orca.add_argument(
        "--details",
        action="store_true",
        help="Print per-bucket details instead of the compact summary.",
    )

    cleanup = sub.add_parser("cleanup", help="Clean failed prepared/ORCA output directories")
    cleanup.add_argument("--prepared-root", default=DEFAULT_PREPARED_ROOT)
    cleanup.add_argument("--orca-output-root", default=DEFAULT_ORCA_INPUT_ROOT)
    cleanup.add_argument("--success-filename", default=SUCCESS_LIST_NAME)
    cleanup.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be removed without deleting directories.",
    )
    cleanup.add_argument(
        "--details",
        action="store_true",
        help="Print full successful and removed PDB ID details.",
    )
    cleanup.add_argument(
        "--no-require-minimized",
        dest="require_minimized",
        action="store_false",
        help="Treat AMBER build completion as enough for prepared outputs.",
    )
    cleanup.add_argument(
        "--no-require-prepared-for-orca",
        dest="require_prepared_for_orca",
        action="store_false",
        help="Do not require each ORCA input PDB ID to also be successful in the prepared root.",
    )
    cleanup.set_defaults(require_minimized=True, require_prepared_for_orca=True)

    run_all = sub.add_parser("run-all", help="Discover, prepare, then write ORCA inputs")
    _add_input_roots(run_all)
    _add_config_arg(run_all)
    run_all.add_argument("--computed-result-dir", default=DEFAULT_COMPLETED_RESULT_DIR)
    run_all.add_argument("--include-pdb-id-file", default=None)
    run_all.add_argument("--exclude-pdb-id-file", action="append", default=[])
    run_all.add_argument("--completed-csv", action="append", default=[])
    run_all.add_argument("--completed-archive-root", action="append", default=[])
    run_all.add_argument(
        "--exclude-processed-root",
        action="append",
        default=[],
        help=(
            "Prepared-complex output root to exclude from discovery when a PDB ID "
            "is already complete there. Repeat for multiple roots."
        ),
    )
    run_all.add_argument("--manifest", default=DEFAULT_MANIFEST)
    run_all.add_argument("--prepared-root", default=DEFAULT_PREPARED_ROOT)
    run_all.add_argument("--orca-output-root", default=DEFAULT_ORCA_INPUT_ROOT)
    run_all.add_argument("--max-depth", type=int, default=2)
    run_all.add_argument("--prepare-workers", type=int, default=None)
    run_all.add_argument("--orca-workers", type=int, default=1)

    return parser


def _discover(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    completed = completed_pdb_ids(args.computed_result_dir)
    excluded: dict[str, str] = {}
    include_ids = None
    if getattr(args, "include_pdb_id_file", None):
        include_ids = set(read_pdb_id_list(args.include_pdb_id_file))
    for archive_root in getattr(args, "completed_archive_root", []) or []:
        for pdb_id in completed_pdb_ids(archive_root):
            excluded[pdb_id] = "completed_archive"
    for csv_path in getattr(args, "completed_csv", []) or []:
        for pdb_id in read_completed_csv_pdb_ids(csv_path):
            excluded[pdb_id] = "completed_csv"
    for skip_path in getattr(args, "exclude_pdb_id_file", []) or []:
        for pdb_id in read_pdb_id_list(skip_path):
            excluded[pdb_id] = "scf_failed_skip"
    minimize_enabled = bool((config.get("prepare") or {}).get("minimize", True))
    processed: set[str] = set()
    for output_root in getattr(args, "exclude_processed_root", []) or []:
        processed.update(
            processed_pdb_ids(
                output_root,
                require_minimized=minimize_enabled,
            )
        )
    ligand_formats = ((config.get("prepare") or {}).get("ligand_formats")) or ["sdf", "mol2"]
    records = discover_input_complexes(
        args.input_root,
        include_ids=include_ids,
        completed_ids=completed,
        processed_ids=processed,
        excluded_ids=excluded,
        ligand_formats=ligand_formats,
        max_depth=int(args.max_depth),
    )
    manifest_path = write_manifest(records, args.manifest)
    summary = discovery_summary(
        records,
        completed_count=len(completed),
        processed_count=len(processed),
    )
    if include_ids is not None:
        record_ids = {str(getattr(r, "pdb_id", "")).lower() for r in records}
        summary["include_pdb_id_count"] = len(include_ids)
        summary["include_missing_count"] = len(include_ids - record_ids)
    summary["special_excluded_pdb_id_count"] = len(excluded)
    summary["manifest"] = str(manifest_path)
    summary_path = Path(args.summary) if args.summary else Path(args.manifest).with_suffix(".summary.json")
    write_json(summary, summary_path)
    summary["summary"] = str(summary_path)
    return summary


def _prepare(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    from .batch_prepare import run_batch_prepare

    records = read_manifest(args.manifest)
    return run_batch_prepare(
        records,
        args.output_root,
        config,
        workers=args.workers,
        summary_dir=args.summary_dir,
        summary_name=args.summary_name,
    )


def read_pdb_id_file(path: str | Path) -> list[str]:
    return read_pdb_id_list(path)


def _write_orca(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    from .orca_input import run_batch_write_orca

    records = read_manifest(args.manifest) if args.manifest else None
    pdb_ids = list(args.pdb_id or [])
    if args.pdb_id_file:
        pdb_ids.extend(read_pdb_id_file(args.pdb_id_file))
    return run_batch_write_orca(
        prepared_root=args.prepared_root,
        orca_output_root=args.orca_output_root,
        config=config,
        records=records,
        pdb_ids=pdb_ids or None,
        workers=int(args.workers),
        summary_dir=args.summary_dir,
        summary_name=args.summary_name,
    )


def _cleanup(args: argparse.Namespace) -> dict[str, Any]:
    summary = clean_output_roots(
        prepared_root=args.prepared_root,
        orca_output_root=args.orca_output_root,
        success_filename=args.success_filename,
        require_minimized=args.require_minimized,
        require_prepared_for_orca=args.require_prepared_for_orca,
        dry_run=args.dry_run,
    )
    return summary if args.details else compact_cleanup_summary(summary)


def _bucket_orca(args: argparse.Namespace) -> dict[str, Any]:
    from .resource_buckets import write_bucket_manifest

    completed: set[str] = set()
    for root in getattr(args, "completed_archive_root", []) or []:
        completed.update(completed_pdb_ids(root))
    scf_failed: set[str] = set()
    for path in getattr(args, "scf_failed_pdb_id_file", []) or []:
        if Path(path).exists():
            scf_failed.update(read_pdb_id_list(path))

    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for report_path in sorted(Path(args.orca_output_root).glob("*/orca_input_report.json")):
        try:
            import json

            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception as exc:
            skipped.append({"report": str(report_path), "reason": "invalid_report", "error": str(exc)})
            continue
        pdb_id = str(report.get("pdb_id") or report_path.parent.name).lower()
        if report.get("status") != "pass":
            skipped.append({"pdb_id": pdb_id, "report": str(report_path), "reason": "orca_input_not_pass"})
            continue
        if pdb_id in completed:
            skipped.append({"pdb_id": pdb_id, "report": str(report_path), "reason": "completed_archive"})
            continue
        if pdb_id in scf_failed:
            skipped.append({"pdb_id": pdb_id, "report": str(report_path), "reason": "scf_failed_skip"})
            continue
        bucket = report.get("resource_bucket")
        records.append(
            {
                "pdb_id": pdb_id,
                "report": str(report_path),
                "inp": report.get("inp"),
                "qm_atom_count": report.get("qm_atom_count"),
                "resource_bucket": bucket,
            }
        )

    summary = write_bucket_manifest(records=records, output_root=args.bucket_output_root)
    summary["orca_output_root"] = str(args.orca_output_root)
    summary["skipped_count"] = len(skipped)
    skipped_path = Path(args.bucket_output_root) / "skipped.jsonl"
    with skipped_path.open("w", encoding="utf-8") as f:
        for item in skipped:
            import json

            f.write(json.dumps(item, sort_keys=True) + "\n")
    summary["skipped"] = str(skipped_path)
    if args.details:
        return summary
    compact = dict(summary)
    compact.pop("buckets", None)
    return compact


def _run_all(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    from .batch_prepare import run_batch_prepare
    from .orca_input import run_batch_write_orca

    discover_args = argparse.Namespace(
        input_root=args.input_root,
        computed_result_dir=args.computed_result_dir,
        include_pdb_id_file=args.include_pdb_id_file,
        exclude_pdb_id_file=args.exclude_pdb_id_file,
        completed_csv=args.completed_csv,
        completed_archive_root=args.completed_archive_root,
        exclude_processed_root=args.exclude_processed_root,
        manifest=args.manifest,
        summary=None,
        max_depth=args.max_depth,
    )
    discover_summary = _discover(discover_args, config)
    records = read_manifest(args.manifest)
    prepare_summary = run_batch_prepare(
        records,
        args.prepared_root,
        config,
        workers=args.prepare_workers,
    )
    orca_summary = run_batch_write_orca(
        prepared_root=args.prepared_root,
        orca_output_root=args.orca_output_root,
        config=config,
        records=records,
        workers=int(args.orca_workers),
    )
    return {
        "discover": discover_summary,
        "prepare": {
            "output_root": prepare_summary.get("output_root"),
            "selected_count": prepare_summary.get("selected_count"),
            "pass_count": prepare_summary.get("pass_count"),
            "skipped_count": prepare_summary.get("skipped_count"),
            "fail_count": prepare_summary.get("fail_count"),
        },
        "write_orca": {
            "orca_output_root": orca_summary.get("orca_output_root"),
            "pdb_id_count": orca_summary.get("pdb_id_count"),
            "pass_count": orca_summary.get("pass_count"),
            "fail_count": orca_summary.get("fail_count"),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_batch_config(args.config) if hasattr(args, "config") else {}
    if args.command == "discover":
        summary = _discover(args, config)
    elif args.command == "prepare":
        summary = _prepare(args, config)
    elif args.command == "write-orca":
        summary = _write_orca(args, config)
    elif args.command == "cleanup":
        summary = _cleanup(args)
    elif args.command == "bucket-orca":
        summary = _bucket_orca(args)
    elif args.command == "run-all":
        summary = _run_all(args, config)
    else:  # pragma: no cover - argparse prevents this
        parser.error(f"Unsupported command: {args.command}")
        return 2

    import json

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
