"""Opt-in isolated-GPU regression tests for the direct Coulomb CUDA path.

Run these tests only after fixing the visible GPU before Python starts, e.g.::

    CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_surface_esp_gpu_coulomb.py

The subprocesses are deliberate: CUDA visibility must be established before
PyTorch is imported, independently of what other pytest modules imported.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _one_visible_cuda_device_or_skip() -> str:
    """Require explicit single-GPU isolation from the test invoker."""

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible or "," in visible:
        pytest.skip(
            "GPU Coulomb integration test is opt-in; start pytest with exactly "
            "one CUDA_VISIBLE_DEVICES device"
        )
    if importlib.util.find_spec("torch") is None:
        pytest.skip("PyTorch is unavailable")
    return visible


def _run_json_program(program: str, *, cuda_visible_devices: str) -> dict[str, object]:
    """Run a fresh CUDA process and decode its final JSON diagnostic."""

    environment = dict(os.environ)
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": cuda_visible_devices,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONPATH": str(ROOT)
            + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""),
        }
    )
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr + "\n" + completed.stdout
    try:
        return json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:  # pragma: no cover - diagnostic
        raise AssertionError(f"CUDA Coulomb subprocess emitted no JSON: {completed.stdout!r}") from exc


_SINGLE_GPU_PROGRAM = r'''
import json
import numpy as np
import torch

from src.surface_esp.electrostatics import coulomb_potential

if not torch.cuda.is_available():
    print(json.dumps({"skip": "PyTorch CUDA is unavailable"}))
    raise SystemExit(0)
if torch.cuda.device_count() != 1:
    print(json.dumps({"skip": "PyTorch does not see exactly one CUDA device"}))
    raise SystemExit(0)

rng = np.random.default_rng(20260730)
targets = rng.normal(size=(53, 3)).astype(np.float64)
sources = rng.normal(size=(127, 3)).astype(np.float64)
charges = rng.normal(size=127).astype(np.float64)
cpu = coulomb_potential(
    targets, sources, charges, workers=1, target_chunk_size=11, backend="cpu"
)
gpu = coulomb_potential(
    targets,
    sources,
    charges,
    backend="torch_cuda",
    device="cuda:0",
    gpu_target_chunk_size=13,
)
try:
    coulomb_potential(
        targets[:1], sources, charges, backend="torch_cuda", device="cuda:1"
    )
except ValueError as exc:
    invalid_device_rejected = "logical cuda:0" in str(exc)
else:
    invalid_device_rejected = False
delta = gpu - cpu
print(json.dumps({
    "cuda_device_count": int(torch.cuda.device_count()),
    "invalid_device_rejected": invalid_device_rejected,
    "max_abs": float(np.max(np.abs(delta))),
    "mean_abs": float(np.mean(np.abs(delta))),
    "result_dtype": str(gpu.dtype),
    "finite": bool(np.all(np.isfinite(gpu))),
}))
'''


def test_torch_cuda_coulomb_matches_cpu_float64_under_single_gpu_isolation() -> None:
    """The GPU direct sum agrees with bounded CPU float64 arithmetic to 1e-11."""

    visible = _one_visible_cuda_device_or_skip()
    payload = _run_json_program(_SINGLE_GPU_PROGRAM, cuda_visible_devices=visible)
    if payload.get("skip"):
        pytest.skip(str(payload["skip"]))

    assert payload["cuda_device_count"] == 1
    assert payload["invalid_device_rejected"] is True
    assert payload["result_dtype"] == "float64"
    assert payload["finite"] is True
    # Different CPU/GPU BLAS reduction trees are expected, but both execute
    # float64 arithmetic.  This is deliberately looser than observed error.
    assert float(payload["max_abs"]) <= 1.0e-11


_MULTI_GPU_PROGRAM = r'''
import json
import torch

from src.surface_esp.electrostatics import coulomb_potential

if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    print(json.dumps({"skip": "fewer than two CUDA devices are visible"}))
    raise SystemExit(0)

try:
    coulomb_potential(
        [[0.0, 0.0, 1.0]],
        [[0.0, 0.0, 0.0]],
        [1.0],
        backend="torch_cuda",
        device="cuda:0",
    )
except RuntimeError as exc:
    print(json.dumps({
        "cuda_device_count": int(torch.cuda.device_count()),
        "rejected": "requires exactly one CUDA-visible device" in str(exc),
    }))
else:
    print(json.dumps({"cuda_device_count": int(torch.cuda.device_count()), "rejected": False}))
'''


def test_torch_cuda_coulomb_rejects_multiple_visible_devices() -> None:
    """The isolation guard rejects a fresh process that can see two devices."""

    _one_visible_cuda_device_or_skip()
    payload = _run_json_program(_MULTI_GPU_PROGRAM, cuda_visible_devices="0,1")
    if payload.get("skip"):
        pytest.skip(str(payload["skip"]))

    assert int(payload["cuda_device_count"]) >= 2
    assert payload["rejected"] is True
