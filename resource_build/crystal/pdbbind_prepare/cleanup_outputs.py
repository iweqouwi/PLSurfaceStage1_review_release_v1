"""Remove incomplete crystal-preparation outputs and record reusable results.

This module backs the ``cleanup`` command in :mod:`batch_pipeline`.  It is
kept with the preparation code because completeness is defined by the files
that this workflow writes, not by a generic directory convention.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .dataset_discovery import PDB_ID_RE
from .report import prepared_complex_is_complete, read_json


# Defaults intentionally stay relative.  Release users should normally pass
# explicit roots, so invoking a command from a new checkout cannot target a
# machine-specific production directory.
DEFAULT_PREPARED_ROOT = "prepared_complexes"
DEFAULT_ORCA_INPUT_ROOT = "orca_inputs"
SUCCESS_LIST_NAME = "successful_pdb_ids.txt"


def _pdb_dirs(root: Path) -> list[Path]:
    """Return only PDB-ID-shaped child directories in a stable order."""

    if not root.exists():
        return []
    return sorted(
        (path for path in root.iterdir() if path.is_dir() and PDB_ID_RE.match(path.name)),
        key=lambda path: path.name.lower(),
    )


def _write_success_list(root: Path, pdb_ids: list[str], filename: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    out = root / filename
    text = "\n".join(sorted(pdb_ids))
    out.write_text((text + "\n") if text else "", encoding="utf-8")
    return out


def _remove_dir(path: Path, *, dry_run: bool) -> None:
    if not dry_run:
        shutil.rmtree(path)


def clean_prepared_root(
    prepared_root: str | Path,
    *,
    success_filename: str = SUCCESS_LIST_NAME,
    require_minimized: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Remove incomplete prepared complexes and list the outputs safe to reuse."""

    root = Path(prepared_root)
    successful: list[str] = []
    removed: list[dict[str, str]] = []
    for complex_dir in _pdb_dirs(root):
        pdb_id = complex_dir.name.lower()
        if prepared_complex_is_complete(complex_dir, require_minimized=require_minimized):
            successful.append(pdb_id)
            continue
        removed.append({"pdb_id": pdb_id, "path": str(complex_dir), "reason": "incomplete_prepare"})
        _remove_dir(complex_dir, dry_run=dry_run)

    success_list = root / success_filename
    if not dry_run:
        success_list = _write_success_list(root, successful, success_filename)
    return {
        "root": str(root),
        "success_list": str(success_list),
        "success_count": len(successful),
        "removed_count": len(removed),
        "successful_pdb_ids": successful,
        "removed": removed,
        "dry_run": dry_run,
    }


def _reported_file_exists(report: dict[str, Any], key: str, output_dir: Path) -> bool:
    value = report.get(key)
    if not isinstance(value, str) or not value:
        return False
    path = Path(value)
    return path.exists() or (output_dir / path.name).exists()


def _orca_input_is_complete(output_dir: Path) -> bool:
    report_path = output_dir / "orca_input_report.json"
    if not report_path.exists():
        return False
    try:
        report = read_json(report_path)
    except Exception:
        return False
    if report.get("status") != "pass":
        return False
    required = ("qmmm_manifest", "xyz", "inp", "plain_prmtop")
    if any(not _reported_file_exists(report, key, output_dir) for key in required):
        return False
    orca_mm = report.get("orca_mm") or {}
    return orca_mm.get("enabled") is False or _reported_file_exists(report, "orcaff", output_dir)


def clean_orca_input_root(
    orca_output_root: str | Path,
    *,
    success_filename: str = SUCCESS_LIST_NAME,
    require_prepared_ids: set[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Remove incomplete ORCA-input directories and list complete inputs."""

    root = Path(orca_output_root)
    required = {pdb_id.lower() for pdb_id in require_prepared_ids} if require_prepared_ids else None
    successful: list[str] = []
    removed: list[dict[str, str]] = []
    for output_dir in _pdb_dirs(root):
        pdb_id = output_dir.name.lower()
        if required is not None and pdb_id not in required:
            reason = "prepared_output_not_successful"
        elif _orca_input_is_complete(output_dir):
            successful.append(pdb_id)
            continue
        else:
            reason = "incomplete_orca_input"
        removed.append({"pdb_id": pdb_id, "path": str(output_dir), "reason": reason})
        _remove_dir(output_dir, dry_run=dry_run)

    success_list = root / success_filename
    if not dry_run:
        success_list = _write_success_list(root, successful, success_filename)
    return {
        "root": str(root),
        "success_list": str(success_list),
        "success_count": len(successful),
        "removed_count": len(removed),
        "successful_pdb_ids": successful,
        "removed": removed,
        "dry_run": dry_run,
    }


def clean_output_roots(
    *,
    prepared_root: str | Path = DEFAULT_PREPARED_ROOT,
    orca_output_root: str | Path = DEFAULT_ORCA_INPUT_ROOT,
    success_filename: str = SUCCESS_LIST_NAME,
    require_minimized: bool = True,
    require_prepared_for_orca: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Clean both workflow stages, optionally requiring paired prepared output."""

    prepared = clean_prepared_root(
        prepared_root,
        success_filename=success_filename,
        require_minimized=require_minimized,
        dry_run=dry_run,
    )
    required_ids = set(prepared["successful_pdb_ids"]) if require_prepared_for_orca else None
    orca = clean_orca_input_root(
        orca_output_root,
        success_filename=success_filename,
        require_prepared_ids=required_ids,
        dry_run=dry_run,
    )
    return {
        "prepared": prepared,
        "orca_input": orca,
        "success_filename": success_filename,
        "require_minimized": require_minimized,
        "require_prepared_for_orca": require_prepared_for_orca,
        "dry_run": dry_run,
    }


def compact_cleanup_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Drop per-complex records from normal CLI output, keeping counts and paths."""

    compact = dict(summary)
    for key in ("prepared", "orca_input"):
        section = dict(compact[key])
        section.pop("successful_pdb_ids", None)
        section.pop("removed", None)
        compact[key] = section
    return compact
