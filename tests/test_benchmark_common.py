"""Unit tests for shared common helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark.common import (
    atomic_json,
    atomic_json_shard,
    finite,
    pdb_id_from_system,
    sha256,
)


def test_sha256_is_stable(tmp_path: Path) -> None:
    path = tmp_path / "payload.bin"
    path.write_bytes(b"hello world")
    assert sha256(path) == "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"


def test_pdb_id_from_system() -> None:
    assert pdb_id_from_system("1a4w_697_TIP3P_complex") == "1a4w"
    with pytest.raises(ValueError):
        pdb_id_from_system("1A4")


def test_atomic_json_sanitizes_non_finite_values(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    atomic_json(path, {"value": float("nan"), "ok": 1.5, "text": "hi"})
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == {"value": None, "ok": 1.5, "text": "hi"}


def test_atomic_json_shard_preserves_nan(tmp_path: Path) -> None:
    path = tmp_path / "shard.json"
    atomic_json_shard(path, {"value": float("nan")})
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["value"] != payload["value"]  # NaN survives the round trip


def test_finite_recurses_through_containers() -> None:
    assert finite({"a": [1, float("inf"), 2.5]}) == {"a": [1, None, 2.5]}
