#!/usr/bin/env python3
"""Shared invariants for post-training element-router recalibration runs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable


EXPERIMENT = Path(__file__).resolve().parents[1]
ROOT = EXPERIMENT.parents[1]
RUNS = EXPERIMENT / "runs"


def sha256_file(path: Path) -> str:
    """Return a streaming SHA256 digest for a regular file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write deterministic JSON without exposing partially written manifests."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=False)
            handle.write("\n")
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_int_csv(value: str) -> tuple[int, ...]:
    """Parse a nonempty comma-delimited integer list with stable de-duplication."""

    values = tuple(dict.fromkeys(int(item.strip()) for item in value.split(",") if item.strip()))
    if not values:
        raise ValueError("expected at least one integer")
    return values


def parse_float_csv(value: str) -> tuple[float, ...]:
    values = tuple(dict.fromkeys(float(item.strip()) for item in value.split(",") if item.strip()))
    if not values:
        raise ValueError("expected at least one floating-point value")
    return values


def portable(path: Path) -> str:
    """Prefer a repository-relative path in generated provenance records."""

    resolved = path.expanduser().resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def require_within(path: Path, parent: Path, *, label: str) -> Path:
    """Resolve *path* and reject writes outside a declared run directory."""

    resolved = path.expanduser().resolve()
    root = parent.expanduser().resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{label} must be inside {root}: {resolved}") from error
    return resolved


def partition_groups(manifest: dict, partition: str) -> set[str]:
    """Return the PDB groups declared for one recalibration partition."""

    try:
        item = manifest["partitions"][partition]
    except KeyError as error:
        raise ValueError(f"unknown recalibration partition {partition!r}") from error
    groups = item.get("pdb_groups")
    if groups is None:
        groups = [center["pdb_group"] for center in item.get("centers", [])]
    return {str(group).lower() for group in groups}


def assert_disjoint_partitions(manifest: dict) -> None:
    """Verify that all generated partitions remain PDB-group disjoint."""

    seen: dict[str, str] = {}
    for partition in manifest.get("partitions", {}):
        for group in partition_groups(manifest, partition):
            previous = seen.setdefault(group, partition)
            if previous != partition:
                raise ValueError(
                    f"PDB group {group!r} appears in both {previous!r} and {partition!r}"
                )


def validate_feature_partition(
    arrays: dict,
    manifest: dict,
    partition: str,
    *,
    purpose: str,
) -> None:
    """Reject feature arrays whose PDB groups do not match their declared role."""

    if partition == "test_audit" or partition == "test":
        raise ValueError(f"test data must not be used for {purpose}")
    if "pdb_group" not in arrays:
        raise ValueError(
            "partition validation requires a pdb_group feature field; regenerate features "
            "from the recalibration center manifest"
        )
    expected = partition_groups(manifest, partition)
    observed = {str(value).lower() for value in arrays["pdb_group"]}
    unexpected = observed - expected
    if unexpected:
        sample = sorted(unexpected)[:8]
        raise ValueError(
            f"{purpose} contains PDB groups outside {partition}: {sample}"
        )
    if not observed:
        raise ValueError(f"{purpose} contains no feature rows")


def all_paths_exist(paths: Iterable[Path], *, label: str) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing {label}: {missing}")
