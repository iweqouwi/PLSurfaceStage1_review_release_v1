"""Opt-in integration contract for the GPU4PySCF Becke grid backend.

Run this test in an already isolated CUDA process, for example::

    CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_surface_esp_gpu_grid.py

Keeping the CUDA import in a subprocess is intentional: GPU4PySCF must see
the one-device ``CUDA_VISIBLE_DEVICES`` setting before CuPy is imported.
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
    """Require the caller to establish GPU isolation before pytest starts."""

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible or "," in visible:
        pytest.skip(
            "GPU-grid integration test is opt-in; start pytest with exactly one "
            "CUDA_VISIBLE_DEVICES device"
        )
    if importlib.util.find_spec("cupy") is None or importlib.util.find_spec("gpu4pyscf") is None:
        pytest.skip("CuPy/GPU4PySCF is unavailable")
    return visible


def test_gpu4pyscf_grid_matches_cpu_pyscf_when_unpadded_and_unsorted() -> None:
    """Coordinates are exact and GPU Becke weights stay within audited FP noise.

    ``alignment=1`` removes backend-specific zero-weight padding and
    ``sort_grids=False`` fixes the common pre-sort order.  Production's
    ``grid_backend='gpu4pyscf'`` contract should use these settings before it
    transfers the GPU grid back to NumPy for the existing cutoff/model path.
    """

    visible = _one_visible_cuda_device_or_skip()
    program = r'''
import json
import numpy as np
from pyscf import gto
from pyscf.dft.gen_grid import Grids as CPUGrids
import cupy as cp
from gpu4pyscf.dft.gen_grid import Grids as GPUGrids

if cp.cuda.runtime.getDeviceCount() != 1:
    print(json.dumps({"skip": "CuPy does not see exactly one device"}))
    raise SystemExit(0)
cp.cuda.Device(0).use()
mol = gto.M(
    atom="O 0 0 0; H 0 -1.43042809 1.10715266; H 0 1.43042809 1.10715266",
    basis="sto-3g", unit="Bohr", verbose=0,
)
cpu = CPUGrids(mol)
cpu.level = 1
cpu.alignment = 1
cpu.build(with_non0tab=False, sort_grids=False)
gpu = GPUGrids(mol)
gpu.level = 1
gpu.alignment = 1
gpu.build(with_non0tab=False, sort_grids=False)
cp.cuda.Stream.null.synchronize()
gpu_coords = cp.asnumpy(gpu.coords)
gpu_weights = cp.asnumpy(gpu.weights)
delta = gpu_weights - cpu.weights
print(json.dumps({
    "cpu_points": int(len(cpu.weights)),
    "gpu_points": int(len(gpu_weights)),
    "coordinates_bitwise_equal": bool(np.array_equal(cpu.coords, gpu_coords)),
    "coordinate_max_abs": float(np.max(np.abs(cpu.coords - gpu_coords))),
    "weight_max_abs": float(np.max(np.abs(delta))),
    "weight_l1_abs": float(np.sum(np.abs(delta))),
    "weight_sum_abs": float(abs(np.sum(cpu.weights) - np.sum(gpu_weights))),
}))
'''
    environment = dict(os.environ)
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": visible,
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
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:  # pragma: no cover - integration diagnostic
        raise AssertionError(f"GPU grid subprocess emitted no JSON: {completed.stdout!r}") from exc
    if payload.get("skip"):
        pytest.skip(str(payload["skip"]))

    assert payload["cpu_points"] == payload["gpu_points"]
    assert payload["coordinates_bitwise_equal"] is True
    assert payload["coordinate_max_abs"] == 0.0
    # GPU4PySCF's Becke kernel follows the same quadrature but its floating
    # point reduction order is not bitwise identical to CPU libdft.  The 417
    # atom production audit observed max |dw|=2.16e-12 and L1=1.55e-10, so
    # these deliberately conservative limits protect the scientific contract.
    assert payload["weight_max_abs"] <= 3.0e-12
    assert payload["weight_l1_abs"] <= 2.0e-10
    assert payload["weight_sum_abs"] <= 1.0e-10
