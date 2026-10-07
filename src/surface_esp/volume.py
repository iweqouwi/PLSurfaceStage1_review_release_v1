"""Volume-grid and fast multipole helpers for pocket ESP cube files.

The surface pipeline represents the neural electron density as conserved
Becke-grid charges.  Directly evaluating those charges on a 0.1 Bohr cube is
quadratic in the number of sources and voxels, so this module uses FMM3D's
Laplace kernel while keeping the same nuclear-minus-electron definition used
by :mod:`src.surface_esp.density_source`.

Cube values are stored in atomic units.  Coordinates and axis increments in a
Gaussian cube header are also Bohr, even though pocket selection is performed
in Angstrom elsewhere in the project.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, TextIO

import numpy as np

from .electrostatics import ANGS_TO_BOHR, BOHR_TO_ANGS


# ``fmm3dpy`` 2.1.0 is a serial Fortran build in the deployment environment.
# A Python thread pool cannot make two calls concurrent (and was measured to
# add overhead), so the opt-in throughput backend below uses spawned processes
# instead.  These module globals are populated only in those CPU-only child
# processes; they are deliberately not inherited from a CUDA worker via fork.
_FMM_WORKER_SOURCES: np.ndarray | None = None
_FMM_WORKER_CHARGES: np.ndarray | None = None
_FMM_WORKER_EPS: float | None = None


def _fmm_target_values(
    source_columns: np.ndarray,
    charges: np.ndarray,
    target_columns: np.ndarray,
    *,
    eps: float,
) -> np.ndarray:
    """Run one FMM3D target-only call using already-normalized arrays."""

    import fmm3dpy

    result = fmm3dpy.lfmm3d(
        eps=float(eps),
        sources=source_columns,
        charges=charges,
        targets=target_columns,
        pgt=1,
    )
    values = np.asarray(result.pottarg, dtype=np.float64).reshape((-1,))
    del result
    return values


def _init_fmm_target_worker(source_columns: np.ndarray, charges: np.ndarray, eps: float) -> None:
    """Initialize one spawned, CPU-only FMM target worker.

    This function has to remain module-level to be usable with the ``spawn``
    context.  Spawn (rather than fork) is essential because the parent paired
    PB worker owns a CUDA context by the time it reaches FMM evaluation.
    """

    import os

    # The packaged FMM3D is serial.  Pin other numerical libraries to one
    # thread as a defensive measure, so several FMM processes cannot
    # accidentally oversubscribe their parent worker's CPU allocation.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    global _FMM_WORKER_SOURCES, _FMM_WORKER_CHARGES, _FMM_WORKER_EPS
    _FMM_WORKER_SOURCES = np.ascontiguousarray(source_columns, dtype=np.float64)
    _FMM_WORKER_CHARGES = np.ascontiguousarray(charges, dtype=np.float64)
    _FMM_WORKER_EPS = float(eps)


def _parallel_fmm_target_block(start: int, target_columns: np.ndarray) -> tuple[int, np.ndarray]:
    """Evaluate one target block in a spawned FMM worker."""

    if _FMM_WORKER_SOURCES is None or _FMM_WORKER_CHARGES is None or _FMM_WORKER_EPS is None:
        raise RuntimeError("FMM target worker was not initialized")
    values = _fmm_target_values(
        _FMM_WORKER_SOURCES,
        _FMM_WORKER_CHARGES,
        np.ascontiguousarray(target_columns, dtype=np.float64),
        eps=_FMM_WORKER_EPS,
    )
    return int(start), values


@dataclass(frozen=True)
class CubeGrid:
    """Axis-aligned Gaussian cube grid with C-order scalar traversal."""

    origin_bohr: np.ndarray
    shape: tuple[int, int, int]
    spacing_bohr: float

    def __post_init__(self) -> None:
        origin = np.asarray(self.origin_bohr, dtype=np.float64).reshape((3,))
        shape = tuple(int(value) for value in self.shape)
        if any(value <= 1 for value in shape):
            raise ValueError("every cube dimension must contain at least two voxels")
        if not np.all(np.isfinite(origin)) or self.spacing_bohr <= 0:
            raise ValueError("cube origin and spacing must be finite and positive")
        object.__setattr__(self, "origin_bohr", origin)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "spacing_bohr", float(self.spacing_bohr))

    @property
    def voxel_count(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def axes_bohr(self) -> np.ndarray:
        return np.eye(3, dtype=np.float64) * self.spacing_bohr

    @property
    def maximum_bohr(self) -> np.ndarray:
        return self.origin_bohr + (np.asarray(self.shape) - 1) * self.spacing_bohr

    def targets_bohr(self, start: int, stop: int) -> np.ndarray:
        """Return flattened cube targets in the ordering required by cube files."""

        start = int(start)
        stop = int(stop)
        if not 0 <= start <= stop <= self.voxel_count:
            raise IndexError("cube target bounds are outside the flattened grid")
        flat = np.arange(start, stop, dtype=np.int64)
        ny, nz = self.shape[1], self.shape[2]
        ix, rem = np.divmod(flat, ny * nz)
        iy, iz = np.divmod(rem, nz)
        coords = np.empty((len(flat), 3), dtype=np.float64)
        coords[:, 0] = self.origin_bohr[0] + ix * self.spacing_bohr
        coords[:, 1] = self.origin_bohr[1] + iy * self.spacing_bohr
        coords[:, 2] = self.origin_bohr[2] + iz * self.spacing_bohr
        return coords

    def blocks(self, maximum_voxels: int) -> Iterator[tuple[int, int, np.ndarray]]:
        """Yield bounded-memory target blocks without changing cube traversal."""

        block = int(maximum_voxels)
        if block <= 0:
            raise ValueError("maximum_voxels must be positive")
        for start in range(0, self.voxel_count, block):
            stop = min(start + block, self.voxel_count)
            yield start, stop, self.targets_bohr(start, stop)


def grid_around_points(
    points_angs: np.ndarray,
    *,
    spacing_bohr: float = 0.1,
    padding_angs: float = 1.0,
) -> CubeGrid:
    """Build the smallest axis-aligned grid enclosing a padded surface patch."""

    points = np.asarray(points_angs, dtype=np.float64).reshape((-1, 3))
    if len(points) == 0 or not np.all(np.isfinite(points)):
        raise ValueError("surface points must be a nonempty finite array")
    if padding_angs < 0:
        raise ValueError("padding_angs must be nonnegative")
    minimum = (np.min(points, axis=0) - float(padding_angs)) * ANGS_TO_BOHR
    maximum = (np.max(points, axis=0) + float(padding_angs)) * ANGS_TO_BOHR
    # Ceil makes the last point fall inside the cube even when a span is not an
    # exact multiple of the requested spacing.
    shape = tuple((np.ceil((maximum - minimum) / spacing_bohr).astype(int) + 1).tolist())
    return CubeGrid(minimum, shape, spacing_bohr)


def laplace_fmm_potential(
    targets_bohr: np.ndarray,
    sources_bohr: np.ndarray,
    source_charges_e: np.ndarray,
    *,
    eps: float = 1.0e-8,
    target_chunk_size: int | None = None,
    target_workers: int = 1,
) -> np.ndarray:
    """Evaluate ``sum(q/r)`` with FMM3D at arbitrary target coordinates.

    FMM3D defines its Laplace kernel as ``1/(4*pi*r)``.  The final factor of
    ``4*pi`` restores the atomic-unit Coulomb convention used by this project.

    ``target_workers`` is an opt-in throughput control.  It distributes
    independent target blocks to *spawned* CPU-only processes while every
    process evaluates the identical FMM source cloud, precision and target
    coordinates.  It therefore changes neither the PB numerical definition nor
    the requested FMM tolerance.  It does raise peak host memory because each
    process owns FMM3D work arrays, so production callers should benchmark it
    at 2, then 3, before using all cores available to a paired-PB worker.
    """

    targets = np.ascontiguousarray(targets_bohr, dtype=np.float64).reshape((-1, 3))
    sources = np.ascontiguousarray(sources_bohr, dtype=np.float64).reshape((-1, 3))
    charges = np.ascontiguousarray(source_charges_e, dtype=np.float64).reshape((-1,))
    if len(sources) != len(charges):
        raise ValueError("source coordinate and charge counts differ")
    if len(targets) == 0:
        return np.empty((0,), dtype=np.float64)
    if not 0 < eps < 1:
        raise ValueError("FMM precision must lie between zero and one")
    if target_chunk_size is not None and int(target_chunk_size) <= 0:
        raise ValueError("FMM target_chunk_size must be positive when supplied")
    workers = int(target_workers)
    if workers <= 0:
        raise ValueError("FMM target_workers must be positive")
    # If parallel target evaluation was explicitly requested without a chunk
    # bound, split once per worker.  Production paired-PB calls always provide
    # an explicit memory-safe target_chunk_size.
    chunk = (
        len(targets)
        if target_chunk_size is None and workers == 1
        else max(1, int(np.ceil(len(targets) / workers)))
        if target_chunk_size is None
        else min(int(target_chunk_size), len(targets))
    )
    source_columns = np.ascontiguousarray(sources.T, dtype=np.float64)
    values = np.empty((len(targets),), dtype=np.float64)
    blocks = [
        (start, np.ascontiguousarray(targets[start:stop].T, dtype=np.float64))
        for start in range(0, len(targets), chunk)
        for stop in (min(start + chunk, len(targets)),)
    ]
    # The level-1 reaction quadrature has millions of sources and hundreds of
    # thousands of dielectric-interface targets.  FMM3D's native work arrays
    # scale sharply with simultaneous targets, so block targets without
    # changing the source cloud or the requested FMM tolerance.
    if workers == 1 or len(blocks) == 1:
        for start, target_columns in blocks:
            stop = start + target_columns.shape[1]
            values[start:stop] = _fmm_target_values(
                source_columns, charges, target_columns, eps=float(eps)
            )
    else:
        # Do not use ``fork`` here: this function is invoked after CUDA has
        # been initialized in a paired-PB worker.  ``spawn`` costs a one-off
        # setup copy of the source cloud per FMM process but is CUDA-safe and
        # avoids unsafe shared Fortran state.  Each returned block is written
        # to its original slice, making the result independent of completion
        # order.
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing as mp

        active_workers = min(workers, len(blocks))
        with ProcessPoolExecutor(
            max_workers=active_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_fmm_target_worker,
            initargs=(source_columns, charges, float(eps)),
        ) as pool:
            futures = [
                pool.submit(_parallel_fmm_target_block, start, target_columns)
                for start, target_columns in blocks
            ]
            for future in as_completed(futures):
                start, block_values = future.result()
                stop = start + len(block_values)
                values[start:stop] = block_values
    values *= 4.0 * np.pi
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("FMM returned a nonfinite electrostatic potential")
    return values


def qm_esp_sources(
    nuclear_coords_angs: np.ndarray,
    nuclear_charges_e: np.ndarray,
    electron_coords_bohr: np.ndarray,
    electron_source_charges_e: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine positive nuclei and negative electron quadrature into one FMM cloud."""

    nuclei = np.asarray(nuclear_coords_angs, dtype=np.float64).reshape((-1, 3))
    nuclear_q = np.asarray(nuclear_charges_e, dtype=np.float64).reshape((-1,))
    electrons = np.asarray(electron_coords_bohr, dtype=np.float64).reshape((-1, 3))
    electron_q = np.asarray(electron_source_charges_e, dtype=np.float64).reshape((-1,))
    if len(nuclei) != len(nuclear_q) or len(electrons) != len(electron_q):
        raise ValueError("QM ESP source coordinate and charge counts differ")
    sources = np.concatenate((nuclei * ANGS_TO_BOHR, electrons), axis=0)
    charges = np.concatenate((nuclear_q, -electron_q), axis=0)
    return np.ascontiguousarray(sources), np.ascontiguousarray(charges)


def write_cube_header(
    handle: TextIO,
    grid: CubeGrid,
    atomic_numbers: np.ndarray,
    atom_coords_angs: np.ndarray,
    *,
    title: str,
    subtitle: str,
) -> None:
    """Write a Gaussian cube header whose atom list matches a display structure."""

    z = np.asarray(atomic_numbers, dtype=np.int32).reshape((-1,))
    coords = np.asarray(atom_coords_angs, dtype=np.float64).reshape((-1, 3))
    if len(z) != len(coords):
        raise ValueError("cube atom identities and coordinates differ in length")
    handle.write(f"{title}\n{subtitle}\n")
    handle.write(
        f"{len(z):5d} {grid.origin_bohr[0]:13.6f} {grid.origin_bohr[1]:13.6f} "
        f"{grid.origin_bohr[2]:13.6f}\n"
    )
    for count, axis in zip(grid.shape, grid.axes_bohr):
        handle.write(
            f"{count:5d} {axis[0]:13.6f} {axis[1]:13.6f} {axis[2]:13.6f}\n"
        )
    for atom_z, coord_angs in zip(z, coords):
        coord_bohr = coord_angs * ANGS_TO_BOHR
        handle.write(
            f"{int(atom_z):5d} {float(atom_z):13.6f} {coord_bohr[0]:13.6f} "
            f"{coord_bohr[1]:13.6f} {coord_bohr[2]:13.6f}\n"
        )


def append_cube_values(handle: TextIO, values_au: np.ndarray) -> None:
    """Append one scalar block using the six-values-per-line cube convention."""

    values = np.asarray(values_au, dtype=np.float64).reshape((-1,))
    complete = len(values) // 6 * 6
    if complete:
        np.savetxt(handle, values[:complete].reshape((-1, 6)), fmt="%13.5E")
    if complete != len(values):
        handle.write(" ".join(f"{value:13.5E}" for value in values[complete:]))
        handle.write("\n")


def cube_spacing_from_header(path: str | Path) -> np.ndarray:
    """Read the three axis-vector lengths for a lightweight cube QA check."""

    with Path(path).open("r", encoding="ascii", errors="strict") as handle:
        lines = [next(handle) for _ in range(6)]
    axes = np.asarray([[float(value) for value in line.split()[1:4]] for line in lines[3:6]])
    return np.linalg.norm(axes, axis=1)


def grid_metadata(grid: CubeGrid) -> dict[str, object]:
    """Return JSON-ready cube geometry and an Angstrom interpretation."""

    return {
        "origin_bohr": grid.origin_bohr.tolist(),
        "maximum_bohr": grid.maximum_bohr.tolist(),
        "origin_angs": (grid.origin_bohr * BOHR_TO_ANGS).tolist(),
        "maximum_angs": (grid.maximum_bohr * BOHR_TO_ANGS).tolist(),
        "shape": list(grid.shape),
        "spacing_bohr": grid.spacing_bohr,
        "spacing_angs": grid.spacing_bohr * BOHR_TO_ANGS,
        "voxel_count": grid.voxel_count,
    }
