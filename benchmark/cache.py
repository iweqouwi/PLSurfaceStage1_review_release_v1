"""Per-PDB NPY prediction-cache contracts shared by the benchmark suite.

The released NN test caches use exactly one format: one typed ``.npy`` file per
PDB and field.  Density caches are a single ``float32`` ``<pdb_id>.npy`` per
system; gradient/NCI caches store one typed NPY per field and PDB under
``<cache>/<field>/<pdb_id>.npy``.  All writes are atomic and every read is
validated against the declared dtype and shape.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from benchmark.common import pdb_id_from_system

NPY_CACHE_DTYPES = {
    "selected_probe_index": np.dtype(np.int64),
    "raw_log_rho": np.dtype(np.float32),
    "density_prediction": np.dtype(np.float32),
    "density_target": np.dtype(np.float32),
    "density_valid_mask": np.dtype(np.uint8),
    "density_gradient_prediction": np.dtype(np.float32),
    "density_gradient_target": np.dtype(np.float32),
    "density_gradient_mask": np.dtype(np.uint8),
    "nci_sign_prediction": np.dtype(np.uint8),
    "nci_lambda2_target": np.dtype(np.float32),
    "nci_hessian_mask": np.dtype(np.uint8),
    "nci_rdg_target": np.dtype(np.float32),
    "nci_rdg_mask": np.dtype(np.uint8),
    "probe_region_id": np.dtype(np.int16),
    "nearest_atomic_number": np.dtype(np.int16),
    "nearest_norm_vdw": np.dtype(np.float32),
    "probe_source": np.dtype(np.int8),
}


def cache_fields() -> tuple[str, ...]:
    return tuple(NPY_CACHE_DTYPES)


def cache_file_path(cache_dir: Path, system: str, field: str) -> Path:
    filename = f"{pdb_id_from_system(system)}.npy"
    return cache_dir / field / filename


def valid_npy_cache(
    path: Path,
    field: str,
    expected_points: int | None = None,
) -> bool:
    if not path.is_file():
        return False
    try:
        array = np.load(path, allow_pickle=False, mmap_mode="r")
    except (OSError, ValueError):
        return False
    vector_field = field in {
        "density_gradient_prediction",
        "density_gradient_target",
    }
    return bool(
        array.dtype == NPY_CACHE_DTYPES[field]
        and array.ndim == (2 if vector_field else 1)
        and (expected_points is None or len(array) == expected_points)
        and (not vector_field or array.shape[1:] == (3,))
        and np.isfinite(array).all()
    )


def write_npy_cache(path: Path, field: str, values: np.ndarray) -> None:
    array = np.ascontiguousarray(values, dtype=NPY_CACHE_DTYPES[field])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(temporary, path)
    if not valid_npy_cache(path, field, len(array)):
        raise RuntimeError(f"invalid {field} cache after atomic write: {path}")


def cache_has_system(
    cache_dir: Path,
    system: str,
    expected_points: int | None,
) -> bool:
    return all(
        valid_npy_cache(cache_file_path(cache_dir, system, field), field, expected_points)
        for field in cache_fields()
    )


def write_system_cache(
    cache_dir: Path,
    system: str,
    payload: dict[str, np.ndarray],
) -> dict[str, str]:
    expected = set(cache_fields())
    if set(payload) != expected:
        raise ValueError(
            f"unexpected NPY cache payload keys: expected={sorted(expected)}, "
            f"actual={sorted(payload)}"
        )
    count = len(payload["density_prediction"])
    if any(len(values) != count for values in payload.values()):
        raise ValueError("NPY cache arrays have inconsistent lengths")
    written = {}
    for field in cache_fields():
        path = cache_file_path(cache_dir, system, field)
        write_npy_cache(path, field, payload[field])
        written[field] = str(path)
    return written


def initialize_npy_cache(path: Path) -> None:
    """Create the per-field, per-PDB NPY tree without embedding run metadata."""
    path.mkdir(parents=True, exist_ok=True)
    for field in cache_fields():
        (path / field).mkdir(parents=True, exist_ok=True)


def prediction_path(cache_dir: Path, model: str, system_id: str, use_pdb_id: bool = False) -> Path:
    """Path of the one-array-per-system prediction cache for the density benchmark.

    ``use_pdb_id=True`` names files by the four-character PDB ID (the TIP3P
    release layout); the default names them by the full HDF5 system id.
    """
    name = pdb_id_from_system(system_id) if use_pdb_id else system_id
    return cache_dir / model / f"{name}.npy"


def load_prediction(path: Path, expected: int) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    value = np.load(path, allow_pickle=False, mmap_mode="r")
    if (
        value.dtype != np.dtype(np.float32)
        or value.ndim != 1
        or len(value) != expected
        or not np.all(np.isfinite(value))
    ):
        raise ValueError(f"invalid cache: {path}")
    return np.asarray(value)
