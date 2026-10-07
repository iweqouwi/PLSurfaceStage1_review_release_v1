#!/usr/bin/env python3
"""Verify a fresh surface-ESP rerun against the published release cache.

The published release cache lives at
``${PLSURFACE_ESP_DATA_ROOT}/esp/strict_unbound/systems/<system_id>/`` and is
the frozen result cache shipped with the paper.  This verifier recomputes
nothing; it compares, system by system and point by point, the rerun's
``surface_esp_samples.npz`` against the cache, and reports the maximum absolute
difference for every compared field.

Geometry, normals, and mask fields must reproduce exactly.  ESP fields must
reproduce within ``atol`` au (default 1e-6, rtol 0), which absorbs GPU backend
reduction-order noise while still failing on any real numerical drift.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

EXACT_FIELDS = (
    "points_angs",
    "normals",
    "ligand_distance_angs",
    "is_core_5A",
    "is_context_8A",
)
AU_FIELDS = (
    "esp_qm_polarized_au",
    "esp_embedding_au",
    "esp_qmmm_total_au",
    "reference_esp_qm_polarized_au",
    "reference_esp_qmmm_total_au",
    "error_esp_qm_polarized_au",
)
COMPARE_FIELDS = (*EXACT_FIELDS, *AU_FIELDS)


def _load_table(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as table:
        return {name: np.asarray(table[name]) for name in table.files}


def _compare_one(run_dir: Path, cache_dir: Path, atol: float) -> dict[str, Any]:
    fresh = run_dir / "surface_esp_samples.npz"
    cached = cache_dir / "surface_esp_samples.npz"
    if not fresh.is_file():
        raise FileNotFoundError(f"rerun artifact missing: {fresh}")
    if not cached.is_file():
        raise FileNotFoundError(f"release cache artifact missing: {cached}")
    run_table = _load_table(fresh)
    cache_table = _load_table(cached)

    missing = [f for f in COMPARE_FIELDS if f not in run_table or f not in cache_table]
    if missing:
        raise KeyError(f"npz tables lack compared fields {missing}")

    fields: dict[str, dict[str, float | int]] = {}
    passed = True
    for name in COMPARE_FIELDS:
        a = run_table[name]
        b = cache_table[name]
        if a.shape != b.shape:
            passed = False
            fields[name] = {"shape_run": list(a.shape), "shape_cache": list(b.shape), "max_abs_diff": float("nan")}
            continue
        delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
        max_abs = float(np.max(delta)) if delta.size else 0.0
        if name in AU_FIELDS:
            ok = bool(np.allclose(a, b, rtol=0.0, atol=atol))
        else:
            ok = max_abs == 0.0
        if not ok:
            passed = False
        fields[name] = {
            "n": int(delta.size),
            "max_abs_diff": max_abs,
            "passed": ok,
        }
    return {"passed": passed, "fields": fields}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="fresh batch run root containing systems/<system_id>/")
    parser.add_argument(
        "--cache-root",
        default=None,
        help="release cache root containing systems/<system_id>/ (default: ${PLSURFACE_ESP_DATA_ROOT}/esp/strict_unbound)",
    )
    parser.add_argument("--systems", nargs="*", default=None, help="restrict verification to these system ids")
    parser.add_argument("--atol", type=float, default=1e-6, help="absolute tolerance in au for ESP fields (rtol=0)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    systems_root = run_dir / "systems"
    if not systems_root.is_dir():
        raise FileNotFoundError(f"run dir has no systems/ subdirectory: {systems_root}")
    if args.cache_root:
        cache_root = Path(args.cache_root).expanduser().resolve()
    else:
        root = os.environ.get("PLSURFACE_ESP_DATA_ROOT")
        if not root:
            raise RuntimeError("--cache-root is required when ${PLSURFACE_ESP_DATA_ROOT} is not set")
        cache_root = Path(root).expanduser() / "esp" / "strict_unbound"

    system_ids = args.systems or sorted(p.name for p in systems_root.iterdir() if p.is_dir())
    results: dict[str, dict[str, Any]] = {}
    for system_id in system_ids:
        try:
            results[system_id] = _compare_one(
                systems_root / system_id, cache_root / "systems" / system_id, args.atol
            )
        except Exception as exc:  # noqa: BLE001 - verification records failures
            results[system_id] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}

    failed = [sid for sid, record in results.items() if not record["passed"]]
    worst: dict[str, float] = {}
    for sid, record in results.items():
        for name, field in record.get("fields", {}).items():
            value = field.get("max_abs_diff", float("nan"))
            if np.isfinite(value) and value > worst.get(name, -1.0):
                worst[name] = value
    payload = {
        "schema": "plsurface-esp-release-cache-verification-v1",
        "status": "passed" if not failed else "failed",
        "run_dir": str(run_dir),
        "cache_root": str(cache_root),
        "systems_checked": len(results),
        "failed_systems": failed,
        "atol_au": args.atol,
        "rtol": 0.0,
        "compared_fields": list(COMPARE_FIELDS),
        "worst_max_abs_diff_by_field_au": worst,
    }
    out = run_dir / "verify_release_cache.json"
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
