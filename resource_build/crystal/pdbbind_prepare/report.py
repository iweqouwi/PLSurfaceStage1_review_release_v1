"""Preparation report helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REQUIRED_PREPARED_FILES = (
    "production.top.gz",
    "production.rst",
    "ligand_atom_indices.json",
)

PREP_STATE_COMPLETE = "complete"
PREP_STATE_READY_FOR_MINIMIZATION = "ready_for_minimization"
PREP_STATE_NEEDS_FULL_PREPARE = "needs_full_prepare"


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(data: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def read_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")
    return data


def prepared_complex_is_complete(
    complex_dir: str | Path,
    *,
    require_minimized: bool = True,
) -> bool:
    """Return whether a prepared PDBbind complex is ready for Stage 1.

    In the parallel prepare pipeline a sample can be interrupted after AMBER
    build but before minimization. That intermediate state has a passing QC
    report but is not a final prepared complex when minimization is enabled.
    """

    root = Path(complex_dir)
    report_path = root / "prep_report.json"
    if not report_path.exists():
        return False
    if any(not (root / name).exists() for name in REQUIRED_PREPARED_FILES):
        return False
    try:
        report = read_json(report_path)
    except Exception:
        return False
    if report.get("status") != "pass":
        return False
    if require_minimized:
        protocol = report.get("protocol") or {}
        minimization = report.get("minimization") or {}
        if protocol.get("minimize") is not True:
            return False
        if minimization.get("enabled") is False:
            return False
        if not minimization:
            return False
    return True


def amber_build_is_complete(complex_dir: str | Path) -> bool:
    """Return whether the AMBER build stage can be reused.

    This intentionally does not require minimization. It is the reusable
    boundary between structural/parameter preparation and later dynamics-style
    stages such as minimization, equilibration, or production MD.
    """

    root = Path(complex_dir)
    report_path = root / "prep_report.json"
    if not report_path.exists():
        return False
    if any(not (root / name).exists() for name in REQUIRED_PREPARED_FILES):
        return False
    try:
        report = read_json(report_path)
    except Exception:
        return False
    return report.get("status") == "pass"


def prepared_state(
    complex_dir: str | Path,
    *,
    require_minimized: bool = True,
) -> str:
    """Classify the next action needed for a prepared complex directory."""

    if prepared_complex_is_complete(complex_dir, require_minimized=require_minimized):
        return PREP_STATE_COMPLETE
    if require_minimized and amber_build_is_complete(complex_dir):
        return PREP_STATE_READY_FOR_MINIMIZATION
    return PREP_STATE_NEEDS_FULL_PREPARE
