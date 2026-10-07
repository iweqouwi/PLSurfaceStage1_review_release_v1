#!/usr/bin/env python3
"""Assemble the public source tree from an explicit multi-root whitelist.

The research workspace contains active runs, logs, caches and implementation
experiments.  This utility therefore never copies a directory wholesale.  The
release manifest names each allowed source root, source subpath and destination
subpath explicitly.  It is intended for maintainers refreshing this release;
reviewers only need the already assembled tree.

Source roots may contain environment-variable references, which keeps internal
author workstation paths out of the public manifest.  The generated checksum
manifest records only public relative paths and file hashes.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

try:
    from tools.release_path_policy import private_path_hits
except ModuleNotFoundError:  # Direct execution as ``python tools/assemble_release.py``.
    from release_path_policy import private_path_hits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Public release manifest. Source roots are expanded from its environment variables.",
    )
    parser.add_argument(
        "--release-root",
        type=Path,
        required=True,
        help="Existing or new release directory. Only declared destination subpaths are written.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-private-path-scan",
        action="store_true",
        help="Only for an intermediate assembly before portability patches. Never use for publication.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relative(value: str, *, label: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not value:
        raise ValueError(f"{label} must be a nonempty safe relative path: {value!r}")
    return path


def expand_source_root(value: str) -> Path:
    expanded = os.path.expanduser(os.path.expandvars(value))
    if "$" in expanded:
        raise ValueError(
            "An environment variable in source_root was not defined: " + value
        )
    path = Path(expanded).resolve()
    if not path.is_dir():
        raise NotADirectoryError(f"Declared source_root does not exist: {path}")
    return path


def matches(path: str, patterns: list[str]) -> bool:
    """Match both root-level and recursive patterns predictably."""

    for pattern in patterns:
        token = str(pattern)
        if fnmatch.fnmatchcase(path, token):
            return True
        if token.startswith("**/") and fnmatch.fnmatchcase(path, token[3:]):
            return True
    return False


def copy_mapping(
    specification: dict[str, Any],
    *,
    release_root: Path,
    overwrite: bool,
) -> list[dict[str, Any]]:
    required = {"source_root", "source", "destination"}
    missing = sorted(required - set(specification))
    if missing:
        raise ValueError(f"Release mapping missing fields: {missing}")
    source_root = expand_source_root(str(specification["source_root"]))
    source_relative = safe_relative(str(specification["source"]), label="source")
    destination_relative = safe_relative(
        str(specification["destination"]), label="destination"
    )
    source = source_root / source_relative
    if not source.exists():
        raise FileNotFoundError(f"Declared release source does not exist: {source}")
    include = [str(item) for item in specification.get("include", ["**/*"])]
    exclude = [str(item) for item in specification.get("exclude", [])]
    if not isinstance(specification.get("include", ["**/*"]), list):
        raise ValueError("mapping.include must be a list")
    if not isinstance(specification.get("exclude", []), list):
        raise ValueError("mapping.exclude must be a list")
    files = [source] if source.is_file() else sorted(item for item in source.rglob("*") if item.is_file())
    records: list[dict[str, Any]] = []
    for candidate in files:
        local = candidate.name if source.is_file() else candidate.relative_to(source).as_posix()
        if not matches(local, include) or matches(local, exclude):
            continue
        destination = release_root / destination_relative
        if source.is_file():
            destination = destination / candidate.name if destination.suffix == "" else destination
        else:
            destination = destination / local
        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite {destination}; pass --overwrite after checking the target."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate, destination)
        records.append(
            {
                "release_path": destination.relative_to(release_root).as_posix(),
                "bytes": destination.stat().st_size,
                "sha256": sha256(destination),
            }
        )
    if not records and not bool(specification.get("allow_empty", False)):
        raise RuntimeError(
            f"Mapping selected no files: {source_root}/{source_relative} -> {destination_relative}"
        )
    return records


def main() -> int:
    args = parse_args()
    manifest_path = args.manifest.expanduser().resolve()
    release_root = args.release_root.expanduser().resolve()
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    if not isinstance(manifest, dict) or manifest.get("schema") != "plsurface-source-release-v2":
        raise ValueError("Expected schema: plsurface-source-release-v2")
    mappings = manifest.get("mappings")
    if not isinstance(mappings, list) or not mappings:
        raise ValueError("release manifest requires a nonempty mappings list")
    release_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for mapping in mappings:
        if not isinstance(mapping, dict):
            raise ValueError("Each release mapping must be a mapping")
        records.extend(copy_mapping(mapping, release_root=release_root, overwrite=args.overwrite))
    paths = [item["release_path"] for item in records]
    duplicate_paths = sorted({item for item in paths if paths.count(item) > 1})
    if duplicate_paths:
        raise RuntimeError("Multiple mappings wrote the same release file: " + ", ".join(duplicate_paths[:20]))
    if not args.skip_private_path_scan:
        hits = private_path_hits(release_root)
        if hits:
            raise RuntimeError("Private paths remain in assembled tree:\n" + "\n".join(hits[:80]))
    payload = {
        "schema": "plsurface-source-file-manifest-v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "release_manifest": manifest_path.name,
        "file_count": len(records),
        "total_bytes": sum(item["bytes"] for item in records),
        "files": sorted(records, key=lambda item: item["release_path"]),
    }
    payload["aggregate_sha256"] = hashlib.sha256(
        "\n".join(
            f"{item['release_path']}\t{item['sha256']}" for item in payload["files"]
        ).encode("utf-8")
    ).hexdigest()
    metadata = release_root / "metadata"
    metadata.mkdir(exist_ok=True)
    (metadata / "source_file_manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"file_count": payload["file_count"], "total_bytes": payload["total_bytes"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
