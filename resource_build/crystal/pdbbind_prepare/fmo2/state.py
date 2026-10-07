"""Atomic persistence helpers for resumable SCC-FMO2 campaigns."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from itertools import islice
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def canonical_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return target


def write_jsonl_atomic(path: str | Path, records: Iterable[dict[str, Any]]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return target


def jsonl_index_path(path: str | Path) -> Path:
    target = Path(path)
    return target.with_name(f"{target.stem}.index.npz")


def write_indexed_jsonl_atomic(path: str | Path, records: Iterable[dict[str, Any]]) -> tuple[Path, Path]:
    """Write JSONL plus byte offsets so array workers can seek to one slice."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp = Path(name)
    offsets: list[int] = [0]
    try:
        with os.fdopen(fd, "wb") as handle:
            for record in records:
                encoded = (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
                handle.write(encoded)
                offsets.append(offsets[-1] + len(encoded))
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink()
    index = write_npz_atomic(jsonl_index_path(target), offsets=np.asarray(offsets, dtype=np.int64))
    return target, index


def read_jsonl_slice(path: str | Path, start: int, stop: int) -> list[dict[str, Any]]:
    """Read a zero-based half-open record slice, using the byte index when present."""

    target = Path(path)
    if start < 0 or stop < start:
        raise ValueError(f"Invalid JSONL slice [{start}:{stop}]")
    index = jsonl_index_path(target)
    lines: list[str]
    if index.exists():
        offsets = np.asarray(np.load(index)["offsets"], dtype=np.int64).reshape(-1)
        record_count = max(0, len(offsets) - 1)
        effective_stop = min(stop, record_count)
        if start >= effective_stop:
            return []
        with target.open("rb") as handle:
            handle.seek(int(offsets[start]))
            raw = handle.read(int(offsets[effective_stop] - offsets[start]))
        lines = raw.decode("utf-8").splitlines()
    else:
        with target.open("r", encoding="utf-8") as handle:
            lines = list(islice(handle, start, stop))
    records: list[dict[str, Any]] = []
    for offset, raw in enumerate(lines, start + 1):
        line = raw.strip()
        if not line:
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{target}:{offset}: expected JSON object")
        records.append(value)
    return records


def write_npz_atomic(path: str | Path, **arrays: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".npz", dir=target.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        np.savez_compressed(tmp, **arrays)
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return target
