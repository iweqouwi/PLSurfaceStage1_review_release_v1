"""Dependency-light shared utilities for the density benchmark suite."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_path(path: Path) -> str:
    """Describe release and data-package paths without a builder-specific prefix."""

    resolved = path.expanduser().resolve()
    data_root_value = os.environ.get("PLSURFACE_DATA_ROOT")
    if data_root_value:
        data_root = Path(os.path.expanduser(data_root_value)).resolve()
        try:
            relative = resolved.relative_to(data_root)
        except ValueError:
            pass
        else:
            return f"${{PLSURFACE_DATA_ROOT}}/{relative.as_posix()}"
    try:
        return resolved.relative_to(PROJECT).as_posix()
    except ValueError:
        return str(resolved)


def file_artifact(path: Path) -> dict[str, Any]:
    """Return the portable identity needed to reject a look-alike input file."""

    return {
        "path": portable_path(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def data_artifact(path: Path) -> dict[str, Any]:
    """Freeze the evaluated HDF5 identity, including its companion contract."""

    if not path.is_file():
        return {"path": portable_path(path), "kind": "hdf5_directory"}
    artifact: dict[str, Any] = {"kind": "hdf5_file", **file_artifact(path)}
    companion = Path(f"{path}.manifest.json")
    if companion.is_file():
        artifact["companion_manifest"] = file_artifact(companion)
    return artifact


def prediction_cache_artifact(path: Path) -> dict[str, Any]:
    """Identify the NPY cache root and its per-file checksum manifest."""

    artifact: dict[str, Any] = {
        "path": portable_path(path),
        "format": "one finite float array per system in .npy format",
    }
    companion = path.parent / "manifest.json"
    if companion.is_file():
        artifact["manifest"] = file_artifact(companion)
    return artifact


def finite(value: Any) -> Any:
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return finite(value.tolist())
    if isinstance(value, dict):
        return {str(key): finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    return value


def atomic_json(path: Path, payload: Any) -> None:
    """Write a sanitized, finite-only JSON artifact atomically (manifest style)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(finite(payload), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_json_shard(path: Path, payload: Any) -> None:
    """Write a shard JSON atomically, preserving NaN payloads (shard style)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=False) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def pdb_id_from_system(system: str) -> str:
    pdb_id = str(system).split("_", 1)[0].lower()
    if len(pdb_id) != 4 or not pdb_id.isalnum():
        raise ValueError(f"cannot derive a four-character PDB ID from {system!r}")
    return pdb_id
