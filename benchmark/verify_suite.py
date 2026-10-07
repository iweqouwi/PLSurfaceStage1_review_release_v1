#!/usr/bin/env python3
"""Unified GPU-inference verification of the three-stage density experiments.

The suite ties together the three experiments that form one logical story:

1. ``experiments/r2scan3c_base_train_eval`` - base-model training on r2SCAN-3c
   and the fixed 816-system leakage-audited test, compared against traditional
   baselines (FMO2 / GFN2-xTB / SAD).
2. ``experiments/wb97xd4_tzvp_finetune_final`` - fine-tuning transfer of the
   same base models to the wB97X-D4/def2-TZVP benchmark.
3. ``experiments/tip3p_r2scan3c_explicit_water_finetune`` - fine-tuning
   transfer to explicit-water TIP3P systems.

Subcommands:

- ``check``: static contract checks (specs, configs, checkpoints and manifests
  exist and are referenced correctly).
- ``verify``: fresh GPU inference with the current code, the reorganized
  configurations and the archived weights, followed by a pointwise comparison
  against the released per-PDB prediction caches under the test-cache root.
  No metrics are recomputed from the released caches: every comparison uses
  predictions produced by this run, which is what validates that the code and
  the configuration files are correct.

Requires ``PLSURFACE_DATA_ROOT``; the test-cache root defaults to
``${PLSURFACE_DATA_ROOT}/test_caches`` and can be overridden with
``PLSURFACE_TEST_CACHE_ROOT``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from benchmark.common import sha256
from benchmark.release_catalog import (
    DENSITY_SUITE_IDS,
    OPTIONAL_NCI_SUITE_IDS,
    density_spec_payload,
    expand_runtime_path,
    load_catalog,
    resolve_project_path,
)
from benchmark.spec import load_spec, model_specs, resolve

EVALUATE_DENSITY = PROJECT / "benchmark" / "evaluate_density.py"

# Max per-system relative deviation allowed between a fresh GPU run and the
# released cache.  Measured GPU run-to-run noise is ~1e-6 relative; the
# threshold only guards against logic/config drift, which is orders of
# magnitude larger.
GPU_SMOKE_REL_TOLERANCE = 2e-4

def data_root() -> Path:
    value = os.environ.get("PLSURFACE_DATA_ROOT")
    if not value:
        raise RuntimeError("PLSURFACE_DATA_ROOT is not set")
    return Path(value).expanduser().resolve()


def cache_root() -> Path:
    value = os.environ.get("PLSURFACE_TEST_CACHE_ROOT")
    if value:
        return Path(value).expanduser().resolve()
    return (data_root() / "test_caches").resolve()


def subprocess_env(threads: int = 2) -> dict:
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(threads)
    return env


def released_cache_directory(suite_id: str, suite: dict) -> Path:
    """Map a catalog cache path through the optional reviewer cache override."""

    default_root = (data_root() / "test_caches").resolve()
    configured = expand_runtime_path(
        suite["cache_dir"], label=f"density_suites.{suite_id}.cache_dir"
    )
    try:
        relative = configured.relative_to(default_root)
    except ValueError as error:
        raise ValueError(
            f"density_suites.{suite_id}.cache_dir must live under "
            "${PLSURFACE_DATA_ROOT}/test_caches"
        ) from error
    return cache_root() / relative


def density_benchmarks(catalog: dict) -> tuple[tuple[str, str, Path, Path], ...]:
    """Resolve the three catalog-declared suites in their publication order."""

    entries = []
    for suite_id in DENSITY_SUITE_IDS:
        suite = catalog["density_suites"][suite_id]
        entries.append(
            (
                suite_id,
                str(suite["name"]),
                resolve_project_path(suite["benchmark"], label=f"density_suites.{suite_id}.benchmark"),
                released_cache_directory(suite_id, suite),
            )
        )
    return tuple(entries)


def cache_reproduction_audit_failures(suite_id: str, suite: dict, name: str) -> int:
    """Reject a cache-only result when its declared model replay audit failed.

    A cached metric is useful evidence only after the catalog-bound checkpoint
    can reproduce the cached predictions.  This gate deliberately runs in the
    static command: it gives reviewers an actionable provenance error before
    they spend GPU time on a configuration known not to match its release
    cache.
    """

    audit = suite.get("cache_reproduction_audit")
    if audit is None:
        return 0
    try:
        path = resolve_project_path(
            audit["path"],
            label=f"density_suites.{suite_id}.cache_reproduction_audit.path",
        )
        payload = json.loads(path.read_text(encoding="utf-8"))
        audited_roles = payload["roles"]
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as error:
        print(f"FAIL {name}: unreadable cache-reproduction audit: {error}")
        return 1
    failures = 0
    for role, expected_status in audit["required_roles"].items():
        observed = audited_roles.get(role)
        status = observed.get("status") if isinstance(observed, dict) else None
        if status == expected_status:
            continue
        reason = observed.get("reason") if isinstance(observed, dict) else None
        detail = f" status={status!r}, expected={expected_status!r}"
        if reason:
            detail += f"; {reason}"
        print(f"FAIL {name}: cache-reproduction audit role {role!r}{detail}")
        failures += 1
    return failures


def static_check() -> int:
    """Verify catalog/spec agreement, active weights, policies and caches."""

    failures = 0
    catalog = load_catalog()
    seen_checkpoints: dict[Path, str] = {}
    for suite_id, name, spec_path, released_cache in density_benchmarks(catalog):
        if not spec_path.is_file():
            print(f"FAIL {name}: missing benchmark.yaml {spec_path}")
            failures += 1
            continue
        spec, _root = load_spec(spec_path)
        _expected_path, expected_spec = density_spec_payload(catalog, suite_id)
        if spec != expected_spec:
            print(f"FAIL {name}: benchmark.yaml differs from configs/release/catalog.yaml")
            failures += 1
        for model, expected_model in zip(spec.get("models", []), expected_spec["models"]):
            config = resolve(spec_path.parent, model["config"])
            checkpoint = resolve(spec_path.parent, model["checkpoint"])
            if not config.is_file():
                print(f"FAIL {name}: missing config {config}")
                failures += 1
            if not checkpoint.is_file():
                print(f"FAIL {name}: missing checkpoint {checkpoint}")
                failures += 1
            if model != expected_model:
                print(f"FAIL {name}: model binding differs from generated catalog binding")
                failures += 1
            if not (released_cache / model["name"]).is_dir():
                print(f"FAIL {name}: missing released cache {released_cache / model['name']}")
                failures += 1
        audit_csv = resolve(spec_path.parent, spec["audit_csv"])
        if not audit_csv.is_file():
            print(f"FAIL {name}: missing audit CSV {audit_csv}")
            failures += 1
        for model in catalog["density_suites"][suite_id]["models"]:
            path = resolve_project_path(model["checkpoint"], label=f"density_suites.{suite_id}.checkpoint")
            seen_checkpoints[path] = str(model["checkpoint_sha256"])
        failures += cache_reproduction_audit_failures(
            suite_id, catalog["density_suites"][suite_id], name
        )
    for suite_id in OPTIONAL_NCI_SUITE_IDS:
        suite = catalog["optional_nci_suites"][suite_id]
        config = resolve_project_path(suite["config"], label=f"optional_nci_suites.{suite_id}.config")
        checkpoint = resolve_project_path(suite["checkpoint"], label=f"optional_nci_suites.{suite_id}.checkpoint")
        if not config.is_file():
            print(f"FAIL optional NCI {suite_id}: missing config {config}")
            failures += 1
        seen_checkpoints[checkpoint] = str(suite["checkpoint_sha256"])
    for path, expected in seen_checkpoints.items():
        if not path.is_file():
            print(f"FAIL {path.relative_to(PROJECT)}: checkpoint missing")
            failures += 1
        elif sha256(path) != expected:
            print(f"FAIL {path.relative_to(PROJECT)}: SHA-256 mismatch")
            failures += 1
    if failures == 0:
        print("PASS static contract check")
    return failures


def pick_gpu() -> int:
    """Return the real GPU index with the most free memory.

    The verification may run beside other GPU jobs, so inference is placed on
    the least loaded device instead of assuming an idle round-robin.
    """
    try:
        import subprocess as _subprocess

        listing = _subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        free = [int(line.split(",")[1]) for line in listing.splitlines() if "," in line]
        if free:
            return free.index(max(free))
    except Exception:  # noqa: BLE001 - fall back to GPU 0
        pass
    return 0


def compare_cache(fresh_dir: Path, released_dir: Path, tag: str) -> tuple[bool, int, float]:
    """Pointwise comparison of a fresh NPY cache against the released one."""
    released_by_name = {path.name.lower(): path for path in released_dir.glob("*.npy")}
    compared = 0
    worst = 0.0
    ok = True
    for npy in sorted(fresh_dir.glob("*.npy")):
        released = released_by_name.get(npy.name.lower())
        if released is None:
            print(f"FAIL {tag}: no released counterpart for {npy.name}")
            ok = False
            continue
        fresh = np.load(npy, allow_pickle=False)
        frozen = np.load(released, allow_pickle=False)
        if fresh.shape != frozen.shape or fresh.dtype != frozen.dtype or not np.all(np.isfinite(fresh)):
            print(f"FAIL {tag}: {npy.name} invalid shape/dtype/finiteness")
            ok = False
            continue
        scale = float(np.max(np.abs(frozen))) + 1e-6
        relative = float(np.max(np.abs(fresh - frozen))) / scale
        worst = max(worst, relative)
        compared += 1
    if compared == 0:
        print(f"FAIL {tag}: no caches produced")
        ok = False
    elif worst > GPU_SMOKE_REL_TOLERANCE:
        print(f"FAIL {tag}: worst relative deviation {worst:.3e} > {GPU_SMOKE_REL_TOLERANCE}")
        ok = False
    else:
        print(f"PASS {tag}: {compared} systems, worst relative deviation {worst:.3e}")
    return ok, compared, worst


def verify_gpu_benchmark(name: str, spec_path: Path, released_root: Path, scratch: Path, systems: int) -> bool:
    """Fresh inference for every model role of one benchmark, one model at a time.

    Each model runs on the least-loaded GPU with a bounded batch size so the
    verification can share the machine with other GPU jobs.
    """
    _spec, root = load_spec(spec_path)
    models = model_specs(_spec, root)
    ok = True
    fresh_root = scratch / f"bench_{name.replace(' ', '_').replace('/', '_')}"
    for model in models:
        gpu = pick_gpu()
        command = [
            sys.executable, str(EVALUATE_DENSITY),
            "--spec", str(spec_path),
            "--device", f"cuda:{gpu}",
            "--prediction-only",
            "--only-models", model.name,
            "--limit-systems", str(systems),
            "--batch-size", "2048",
            "--cache-dir", str(fresh_root),
        ]
        print("+", " ".join(command), flush=True)
        result = subprocess.run(command, cwd=PROJECT, env=subprocess_env(2))
        if result.returncode != 0:
            print(f"FAIL {name}:{model.name}: inference exited {result.returncode}")
            ok = False
            continue
        role_ok, compared, worst = compare_cache(
            fresh_root / model.name, released_root / model.name, f"{name}:{model.name}"
        )
        if compared != systems:
            print(f"FAIL {name}:{model.name}: expected {systems} systems, compared {compared}")
            ok = False
        ok = ok and role_ok
    return ok


def verify(systems: int) -> int:
    failures = 0
    catalog = load_catalog()
    with tempfile.TemporaryDirectory(prefix="plsurface_gpu_verify.") as temporary:
        scratch = Path(temporary)
        for _suite_id, name, spec_path, released_root in density_benchmarks(catalog):
            print(f"== benchmark: {name}", flush=True)
            if not verify_gpu_benchmark(name, spec_path, released_root, scratch, systems):
                failures += 1
    print(f"verify finished: {failures} failure(s)")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="subcommand", required=True)
    subcommands.add_parser("check", help="static contract checks only")
    verify_parser = subcommands.add_parser(
        "verify",
        help="fresh GPU inference on all model roles and comparison against the released caches",
    )
    verify_parser.add_argument(
        "--systems-per-model",
        type=int,
        default=3,
        help="systems inferred per model role; default 3",
    )
    args = parser.parse_args()
    if args.subcommand == "check":
        failures = static_check()
    else:
        failures = verify(args.systems_per_model)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
