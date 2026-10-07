"""Contracts for the per-PDB gradient/NCI NPY cache layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from benchmark.cache import (
    NPY_CACHE_DTYPES,
    cache_fields,
    cache_has_system,
    load_prediction,
    write_system_cache,
)


def _nci_payload(points: int = 7) -> dict[str, np.ndarray]:
    payload = {}
    for field in cache_fields():
        dtype = NPY_CACHE_DTYPES[field]
        shape = (points, 3) if field in {
            "density_gradient_prediction",
            "density_gradient_target",
        } else (points,)
        payload[field] = np.zeros(shape, dtype=dtype)
    return payload


def test_nci_cache_has_seventeen_typed_field_directories(tmp_path: Path) -> None:
    payload = _nci_payload()
    written = write_system_cache(tmp_path, "1ABC_example", payload)

    assert len(written) == 17
    assert cache_has_system(tmp_path, "1abc_example", 7)
    for field, expected in payload.items():
        path = tmp_path / field / "1abc.npy"
        actual = np.load(path, allow_pickle=False)
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape


def test_gradient_mask_is_vector_aligned_but_one_dimensional(tmp_path: Path) -> None:
    payload = _nci_payload()
    write_system_cache(tmp_path, "1abc", payload)

    mask = np.load(tmp_path / "density_gradient_mask" / "1abc.npy")
    gradient = np.load(tmp_path / "density_gradient_prediction" / "1abc.npy")
    assert mask.shape == (7,)
    assert gradient.shape == (7, 3)


def test_cache_rejects_missing_fields(tmp_path: Path) -> None:
    payload = _nci_payload(3)
    payload.pop("nci_sign_prediction")
    with np.testing.assert_raises(ValueError):
        write_system_cache(tmp_path, "1abc_example", payload)


def test_density_prediction_cache_requires_float32_and_exact_length(tmp_path: Path) -> None:
    path = tmp_path / "1abc.npy"
    np.save(path, np.zeros(3, dtype=np.float64))
    with np.testing.assert_raises(ValueError):
        load_prediction(path, 3)

    np.save(path, np.zeros(3, dtype=np.float32))
    with np.testing.assert_raises(ValueError):
        load_prediction(path, 4)

    assert load_prediction(path, 3).dtype == np.float32
