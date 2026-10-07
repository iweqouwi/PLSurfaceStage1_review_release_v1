"""Numerical contracts for high-resolution pocket ESP cube helpers."""

from __future__ import annotations

from io import StringIO

import numpy as np

from src.surface_esp.electrostatics import coulomb_potential
from src.surface_esp.volume import (
    CubeGrid,
    append_cube_values,
    grid_around_points,
    laplace_fmm_potential,
    write_cube_header,
)


def test_cube_target_traversal_has_z_as_fast_axis() -> None:
    grid = CubeGrid(np.array([1.0, 2.0, 3.0]), (2, 2, 3), 0.1)
    targets = grid.targets_bohr(0, grid.voxel_count)
    np.testing.assert_allclose(targets[:4], [[1, 2, 3], [1, 2, 3.1], [1, 2, 3.2], [1, 2.1, 3]])
    np.testing.assert_allclose(targets[-1], [1.1, 2.1, 3.2])


def test_grid_encloses_padded_points_at_exact_spacing() -> None:
    points = np.asarray([[0.0, 1.0, 2.0], [1.0, 3.0, 5.0]])
    grid = grid_around_points(points, spacing_bohr=0.1, padding_angs=1.0)
    lower = grid.origin_bohr
    upper = grid.maximum_bohr
    assert np.all(lower <= (points.min(axis=0) - 1.0) / 0.529177210903)
    assert np.all(upper >= (points.max(axis=0) + 1.0) / 0.529177210903)
    assert grid.spacing_bohr == 0.1


def test_fmm_restores_atomic_unit_coulomb_kernel() -> None:
    sources = np.asarray([[0.0, 0.0, 0.0], [1.5, -0.2, 0.3]])
    charges = np.asarray([1.2, -0.7])
    targets = np.asarray([[2.0, 1.0, -0.4], [-1.0, 0.5, 0.8]])
    expected = coulomb_potential(targets, sources, charges, workers=1)
    actual = laplace_fmm_potential(targets, sources, charges, eps=1.0e-12)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-10, atol=1.0e-11)


def test_fmm_target_chunking_is_numerically_invariant() -> None:
    rng = np.random.default_rng(20260731)
    sources = rng.normal(size=(11, 3))
    charges = rng.normal(size=(11,))
    targets = rng.normal(size=(17, 3)) + np.array([3.0, -2.0, 1.0])
    whole = laplace_fmm_potential(targets, sources, charges, eps=1.0e-12)
    chunked = laplace_fmm_potential(targets, sources, charges, eps=1.0e-12, target_chunk_size=4)
    np.testing.assert_allclose(chunked, whole, rtol=1.0e-10, atol=1.0e-11)


def test_fmm_spawned_target_workers_match_serial_blocks() -> None:
    """CPU-process target parallelism must not change the FMM field."""

    rng = np.random.default_rng(20260801)
    sources = rng.normal(size=(23, 3))
    charges = rng.normal(size=(23,))
    targets = rng.normal(size=(31, 3)) + np.array([2.0, -3.0, 4.0])
    serial = laplace_fmm_potential(
        targets, sources, charges, eps=1.0e-12, target_chunk_size=7, target_workers=1
    )
    parallel = laplace_fmm_potential(
        targets, sources, charges, eps=1.0e-12, target_chunk_size=7, target_workers=2
    )
    np.testing.assert_allclose(parallel, serial, rtol=1.0e-10, atol=1.0e-11)


def test_cube_header_and_value_count() -> None:
    grid = CubeGrid(np.zeros(3), (2, 2, 2), 0.1)
    handle = StringIO()
    write_cube_header(
        handle,
        grid,
        np.asarray([1]),
        np.asarray([[0.0, 0.0, 0.0]]),
        title="test",
        subtitle="ESP in atomic units",
    )
    append_cube_values(handle, np.arange(8, dtype=float))
    lines = handle.getvalue().splitlines()
    assert [int(lines[i].split()[0]) for i in (3, 4, 5)] == [2, 2, 2]
    values = [float(value) for line in lines[7:] for value in line.split()]
    assert values == list(range(8))
