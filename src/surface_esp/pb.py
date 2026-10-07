"""Implicit-solvent Poisson/linear-PB volume solver for surface ESP.

This module contains the productionized finite-difference PB pieces that were
first validated in ``experiments/tmp_solvent_pb_surface_esp_20260731``.  It is
source-agnostic: callers provide a fixed source cloud (nuclei, MM charges and
negative electron-density quadrature, or an explicitly labelled control source)
and receptor atoms that define the dielectric cavity.  Coordinates at the API
boundary are explicit about units; potentials are atomic units.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyamg
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from .electrostatics import ANGS_TO_BOHR, AU_TO_KCAL_MOL_PER_E, AU_TO_VOLT, BOHR_TO_ANGS
from .ses import MASIF_VDW_RADII_ANGS
from .volume import laplace_fmm_potential


@dataclass(frozen=True)
class PBSpecification:
    """Numerical and dielectric parameters for one PB solve."""

    grid_spacing_angs: float = 1.25
    grid_padding_angs: float = 12.0
    eps_in: float = 2.0
    eps_out: float = 78.5
    smooth_width_angs: float = 0.75
    ionic_strength_m: float = 0.0
    source_smoothing_angs: float = 0.0
    fmm_eps: float = 1.0e-6
    cg_rtol: float = 1.0e-6
    cg_maxiter: int = 400
    compute_free_surface_fields: bool = False

    def validate(self) -> None:
        if self.grid_spacing_angs <= 0.0 or self.grid_padding_angs <= 0.0:
            raise ValueError("PB grid spacing and padding must be positive")
        if self.eps_in <= 0.0 or self.eps_out <= 0.0:
            raise ValueError("PB dielectric constants must be positive")
        if self.smooth_width_angs <= 0.0:
            raise ValueError("PB smooth width must be positive")
        if self.ionic_strength_m < 0.0:
            raise ValueError("PB ionic strength must be nonnegative")
        if self.source_smoothing_angs < 0.0:
            raise ValueError("PB source smoothing must be nonnegative")
        if not 0.0 < self.fmm_eps < 1.0:
            raise ValueError("PB FMM tolerance must lie in (0, 1)")
        if self.cg_rtol <= 0.0 or self.cg_maxiter <= 0:
            raise ValueError("PB CG tolerance/maxiter must be positive")

    def as_metadata(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PBFieldResult:
    """Solved PB grid and provenance."""

    qgrid_e: np.ndarray
    phi_solvated_total_au: np.ndarray
    grid_origin_angs: np.ndarray
    grid_shape: tuple[int, int, int]
    grid_spacing_angs: float
    eps_in: float
    eps_out: float
    smooth_width_angs: float
    ionic_strength_m: float
    source_total_charge_e: float
    source_charge_count: int
    point_source_total_charge_e: float
    point_source_count: int
    volume_source_total_charge_e: float
    volume_source_count: int
    source_smoothing_angs: float
    source_smoothing_seconds: float
    solve_iterations: int
    solve_residual: float
    solve_seconds: float
    boundary_fmm_seconds: float
    fmm_source_count: int
    deposition_seconds: float
    field_build_seconds: float

    def as_metadata(self) -> dict[str, Any]:
        return {
            "grid_origin_angs": self.grid_origin_angs.tolist(),
            "grid_shape": list(self.grid_shape),
            "grid_spacing_angs": self.grid_spacing_angs,
            "eps_in": self.eps_in,
            "eps_out": self.eps_out,
            "smooth_width_angs": self.smooth_width_angs,
            "ionic_strength_m": self.ionic_strength_m,
            "source_total_charge_e": self.source_total_charge_e,
            "source_charge_count": self.source_charge_count,
            "point_source_total_charge_e": self.point_source_total_charge_e,
            "point_source_count": self.point_source_count,
            "volume_source_total_charge_e": self.volume_source_total_charge_e,
            "volume_source_count": self.volume_source_count,
            "source_smoothing_angs": self.source_smoothing_angs,
            "source_smoothing_seconds": self.source_smoothing_seconds,
            "solve_iterations": self.solve_iterations,
            "solve_residual": self.solve_residual,
            "solve_seconds": self.solve_seconds,
            "boundary_fmm_seconds": self.boundary_fmm_seconds,
            "fmm_source_count": self.fmm_source_count,
            "deposition_seconds": self.deposition_seconds,
            "field_build_seconds": self.field_build_seconds,
        }


@dataclass(frozen=True)
class PBReactionGeometry:
    """Fixed dielectric grid plus the nodes needed for reaction-field PB."""

    grid_origin_angs: np.ndarray
    grid_shape: tuple[int, int, int]
    grid_spacing_angs: float
    eps_flat: np.ndarray
    kappa_flat: np.ndarray
    boundary: np.ndarray
    interface_left: np.ndarray
    interface_right: np.ndarray
    required_node_indices: np.ndarray
    required_inverse: np.ndarray


@dataclass(frozen=True)
class PBReactionFieldResult:
    """Reaction potential from a source-singularity-free linear-PB solve."""

    phi_reaction_au: np.ndarray
    grid_origin_angs: np.ndarray
    grid_shape: tuple[int, int, int]
    grid_spacing_angs: float
    eps_in: float
    eps_out: float
    smooth_width_angs: float
    ionic_strength_m: float
    interface_edge_count: int
    required_free_node_count: int
    solve_iterations: int
    solve_residual: float
    solve_seconds: float

    def as_metadata(self) -> dict[str, Any]:
        return {
            "grid_origin_angs": self.grid_origin_angs.tolist(),
            "grid_shape": list(self.grid_shape),
            "grid_spacing_angs": self.grid_spacing_angs,
            "eps_in": self.eps_in,
            "eps_out": self.eps_out,
            "smooth_width_angs": self.smooth_width_angs,
            "ionic_strength_m": self.ionic_strength_m,
            "interface_edge_count": self.interface_edge_count,
            "required_free_node_count": self.required_free_node_count,
            "solve_iterations": self.solve_iterations,
            "solve_residual": self.solve_residual,
            "solve_seconds": self.solve_seconds,
        }


def harmonic_mean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty_like(a, dtype=np.float64)
    np.multiply(a, b, out=out)
    np.multiply(out, 2.0, out=out)
    denom = a + b
    np.divide(out, denom, out=out, where=denom != 0.0)
    out[denom == 0.0] = 0.0
    return out


def grid_axes(origin_angs: np.ndarray, spacing_angs: float, shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = origin_angs[0] + spacing_angs * np.arange(shape[0], dtype=np.float64)
    ys = origin_angs[1] + spacing_angs * np.arange(shape[1], dtype=np.float64)
    zs = origin_angs[2] + spacing_angs * np.arange(shape[2], dtype=np.float64)
    return xs, ys, zs


def grid_points_bohr(origin_angs: np.ndarray, spacing_angs: float, shape: tuple[int, int, int]) -> np.ndarray:
    xs, ys, zs = grid_axes(origin_angs, spacing_angs, shape)
    coords = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape((-1, 3))
    return np.ascontiguousarray(coords * ANGS_TO_BOHR, dtype=np.float64)


def boundary_mask(shape: tuple[int, int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[[0, -1], :, :] = True
    mask[:, [0, -1], :] = True
    mask[:, :, [0, -1]] = True
    return mask.reshape((-1,), order="C")


def build_cartesian_box(points_angs: np.ndarray, *, spacing_angs: float, padding_angs: float) -> tuple[np.ndarray, tuple[int, int, int]]:
    pts = np.asarray(points_angs, dtype=np.float64).reshape((-1, 3))
    if len(pts) == 0 or not np.all(np.isfinite(pts)):
        raise ValueError("PB box points must be nonempty and finite")
    minimum = np.min(pts, axis=0) - float(padding_angs)
    maximum = np.max(pts, axis=0) + float(padding_angs)
    shape = tuple((np.ceil((maximum - minimum) / float(spacing_angs)).astype(int) + 1).tolist())
    if any(v < 4 for v in shape):
        raise ValueError(f"PB grid is too small: shape={shape}")
    return np.asarray(minimum, dtype=np.float64), shape


def cic_deposit(
    origin_angs: np.ndarray,
    spacing_angs: float,
    shape: tuple[int, int, int],
    points_angs: np.ndarray,
    charges_e: np.ndarray,
) -> np.ndarray:
    """Cloud-in-cell charge deposition preserving total charge exactly."""

    pts = np.asarray(points_angs, dtype=np.float64).reshape((-1, 3))
    q = np.asarray(charges_e, dtype=np.float64).reshape((-1,))
    if len(pts) != len(q):
        raise ValueError("charge deposition coordinate and charge lengths differ")
    if len(pts) == 0:
        return np.zeros(shape, dtype=np.float64)
    if not np.all(np.isfinite(pts)) or not np.all(np.isfinite(q)):
        raise ValueError("PB source coordinates or charges contain nonfinite values")

    frac = (pts - origin_angs[None, :]) / float(spacing_angs)
    i0 = np.floor(frac).astype(np.int64)
    d = frac - i0
    bad = (
        (i0[:, 0] < 0)
        | (i0[:, 1] < 0)
        | (i0[:, 2] < 0)
        | (i0[:, 0] >= shape[0] - 1)
        | (i0[:, 1] >= shape[1] - 1)
        | (i0[:, 2] >= shape[2] - 1)
    )
    if np.any(bad):
        raise ValueError(f"some source points fall outside the PB grid (count={int(np.sum(bad))})")

    qgrid = np.zeros(shape, dtype=np.float64)
    flat = qgrid.ravel(order="C")
    nx, ny, nz = shape
    del nx  # only ny/nz are needed for C-order flattened indexing

    wx0 = 1.0 - d[:, 0]
    wx1 = d[:, 0]
    wy0 = 1.0 - d[:, 1]
    wy1 = d[:, 1]
    wz0 = 1.0 - d[:, 2]
    wz1 = d[:, 2]
    weights = (
        (wx0, wy0, wz0),
        (wx0, wy0, wz1),
        (wx0, wy1, wz0),
        (wx0, wy1, wz1),
        (wx1, wy0, wz0),
        (wx1, wy0, wz1),
        (wx1, wy1, wz0),
        (wx1, wy1, wz1),
    )
    offsets = (
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 0),
        (0, 1, 1),
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, 0),
        (1, 1, 1),
    )
    for (dx, dy, dz), (wx, wy, wz) in zip(offsets, weights):
        idx = ((i0[:, 0] + dx) * ny + (i0[:, 1] + dy)) * nz + (i0[:, 2] + dz)
        np.add.at(flat, idx, q * wx * wy * wz)
    return qgrid


def build_eps_kappa_maps(
    receptor_coords_angs: np.ndarray,
    receptor_elements: np.ndarray,
    grid_coords_angs: np.ndarray,
    *,
    probe_radius_angs: float,
    eps_in: float,
    eps_out: float,
    smooth_width_angs: float,
    ionic_strength_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed dielectric and Debye maps from the receptor SES cavity."""

    elems = [str(elem).strip() for elem in receptor_elements]
    radii = np.asarray([MASIF_VDW_RADII_ANGS[str(elem)] for elem in elems], dtype=np.float64)
    if len(radii) == 0:
        raise ValueError("PB dielectric map requires receptor atoms")
    tree = cKDTree(np.asarray(receptor_coords_angs, dtype=np.float64))
    k = min(8, len(radii))
    dists, idx = tree.query(np.asarray(grid_coords_angs, dtype=np.float64), k=k)
    if dists.ndim == 1:
        dists = dists[:, None]
        idx = idx[:, None]
    nearest_surface = np.min(dists - radii[idx] - float(probe_radius_angs), axis=1)
    smooth = max(float(smooth_width_angs), 1.0e-6)
    water_weight = 0.5 * (1.0 + np.tanh(nearest_surface / smooth))
    eps = float(eps_in) + (float(eps_out) - float(eps_in)) * water_weight

    if ionic_strength_m <= 0.0:
        kappa_out = 0.0
    else:
        # Monovalent Debye screening in water at 298 K, Å^-1.  Current SBDD
        # default is zero salt, so no Bohr/Å ambiguity enters production runs.
        # The empirical 0.329 factor is in inverse Angstrom.  The finite
        # difference operator below is expressed in Bohr, so convert here.
        kappa_out = 0.329 * math.sqrt(float(ionic_strength_m)) * BOHR_TO_ANGS
    kappa = kappa_out * water_weight
    return np.asarray(eps, dtype=np.float64), np.asarray(kappa, dtype=np.float64)


def assemble_pb_operator(
    *,
    eps_flat: np.ndarray,
    kappa_flat: np.ndarray,
    grid_shape: tuple[int, int, int],
    spacing_bohr: float,
    rho_e_per_bohr3: np.ndarray,
    boundary_values_au: np.ndarray,
) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Assemble the symmetric finite-volume linear-PB system.

    The equation is ``-div(eps grad(phi)) + eps*kappa**2*phi = 4*pi*rho``.
    Boundary values are imposed by *Dirichlet elimination*: an
    interior--boundary edge contributes ``c`` to the interior diagonal and
    ``c*phi_boundary`` to its RHS, but no off-diagonal is retained.  This is
    essential: replacing only the boundary rows leaves a nonsymmetric matrix,
    for which CG and symmetric AMG are invalid.

    The returned matrix deliberately retains identity rows at boundary nodes;
    this makes it straightforward to inspect the full grid solution while
    remaining exactly symmetric positive definite.
    """

    shape = tuple(int(v) for v in grid_shape)
    if len(shape) != 3 or any(v < 3 for v in shape):
        raise ValueError(f"PB operator needs a 3-D grid of at least 3 nodes/axis, got {shape}")
    n = int(np.prod(shape))
    eps = np.asarray(eps_flat, dtype=np.float64).reshape((-1,))
    kappa = np.asarray(kappa_flat, dtype=np.float64).reshape((-1,))
    rho = np.asarray(rho_e_per_bohr3, dtype=np.float64).reshape((-1,))
    boundary = boundary_mask(shape)
    bvals = np.asarray(boundary_values_au, dtype=np.float64).reshape((-1,))
    if not (len(eps) == len(kappa) == len(rho) == len(boundary) == n):
        raise ValueError("PB operator arrays do not match grid shape")
    if len(bvals) != int(np.sum(boundary)):
        raise ValueError("PB boundary-value array does not match boundary-node count")
    if not np.all(np.isfinite(eps)) or np.any(eps <= 0.0):
        raise ValueError("PB epsilon map must be finite and positive")
    if not np.all(np.isfinite(kappa)) or np.any(kappa < 0.0):
        raise ValueError("PB kappa map must be finite and nonnegative")
    if not np.all(np.isfinite(rho)) or not np.all(np.isfinite(bvals)):
        raise ValueError("PB source density or boundary values contain nonfinite values")
    h = float(spacing_bohr)
    if h <= 0.0:
        raise ValueError("PB grid spacing must be positive")

    rhs = 4.0 * math.pi * rho
    diagonal = np.zeros((n,), dtype=np.float64)
    interior = ~boundary
    diagonal[interior] = eps[interior] * kappa[interior] ** 2

    # COO chunks are appreciably smaller than incrementally modifying a CSR
    # matrix, especially for the 0.75-A validation grid.  Grid dimensions are
    # far below int32 limits in this workflow.
    row_chunks: list[np.ndarray] = [np.flatnonzero(boundary).astype(np.int32, copy=False)]
    col_chunks: list[np.ndarray] = [np.flatnonzero(boundary).astype(np.int32, copy=False)]
    value_chunks: list[np.ndarray] = [np.ones(int(np.sum(boundary)), dtype=np.float64)]
    boundary_by_flat = np.zeros((n,), dtype=np.float64)
    boundary_by_flat[boundary] = bvals
    h2 = h * h

    def add_edges(offset: int, valid: np.ndarray) -> None:
        """Accumulate all valid positive-direction grid edges."""

        left = np.flatnonzero(np.asarray(valid, dtype=bool)).astype(np.int64, copy=False)
        if left.size == 0:
            return
        right = left + int(offset)
        coefficient = harmonic_mean(eps[left], eps[right]) / h2
        left_interior = interior[left]
        right_interior = interior[right]
        both = left_interior & right_interior
        if np.any(both):
            i = left[both]
            j = right[both]
            c = coefficient[both]
            diagonal[i] += c
            diagonal[j] += c
            row_chunks.extend((i.astype(np.int32, copy=False), j.astype(np.int32, copy=False)))
            col_chunks.extend((j.astype(np.int32, copy=False), i.astype(np.int32, copy=False)))
            value_chunks.extend((-c, -c))
        left_only = left_interior & ~right_interior
        if np.any(left_only):
            i = left[left_only]
            c = coefficient[left_only]
            diagonal[i] += c
            rhs[i] += c * boundary_by_flat[right[left_only]]
        right_only = ~left_interior & right_interior
        if np.any(right_only):
            j = right[right_only]
            c = coefficient[right_only]
            diagonal[j] += c
            rhs[j] += c * boundary_by_flat[left[right_only]]

    nx, ny, nz = shape
    flat = np.arange(n, dtype=np.int64)
    # Flat C ordering: z is the fast axis, then y, then x.
    add_edges(1, (flat < n - 1) & ((flat + 1) % nz != 0))
    add_edges(nz, (flat < n - nz) & (((flat // nz) % ny) != ny - 1))
    x_offset = ny * nz
    add_edges(x_offset, (flat < n - x_offset) & ((flat // x_offset) != nx - 1))

    diagonal[boundary] = 1.0
    rhs[boundary] = bvals
    diagonal_indices = np.arange(n, dtype=np.int32)
    row_chunks.append(diagonal_indices)
    col_chunks.append(diagonal_indices)
    value_chunks.append(diagonal)
    matrix = coo_matrix(
        (np.concatenate(value_chunks), (np.concatenate(row_chunks), np.concatenate(col_chunks))),
        shape=(n, n),
        dtype=np.float64,
    ).tocsr()
    matrix.sum_duplicates()
    return matrix, rhs, boundary


def _positive_grid_edges(shape: tuple[int, int, int]) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Return valid C-order flat-index pairs in +z, +y and +x directions."""

    nx, ny, nz = (int(v) for v in shape)
    n = nx * ny * nz
    flat = np.arange(n, dtype=np.int64)
    definitions = (
        (1, (flat < n - 1) & ((flat + 1) % nz != 0)),
        (nz, (flat < n - nz) & (((flat // nz) % ny) != ny - 1)),
        (ny * nz, (flat < n - ny * nz) & ((flat // (ny * nz)) != nx - 1)),
    )
    return tuple(
        (
            np.flatnonzero(valid).astype(np.int64, copy=False),
            np.flatnonzero(valid).astype(np.int64, copy=False) + int(offset),
        )
        for offset, valid in definitions
    )


def build_pb_reaction_geometry(
    *,
    grid_origin_angs: np.ndarray,
    grid_shape: tuple[int, int, int],
    spec: PBSpecification,
    receptor_coords_angs: np.ndarray,
    receptor_elements: np.ndarray,
    probe_radius_angs: float,
    eps_edge_tolerance: float = 1.0e-7,
) -> PBReactionGeometry:
    """Build the fixed geometry needed by a dielectric reaction-field solve.

    ``phi_vac`` is harmonic away from charges.  At zero salt the reaction RHS
    is therefore nonzero only across dielectric-transition edges, not at the
    nuclear cusps.  Returning only those edge endpoints plus outer-boundary
    nodes keeps expensive high-quality AO/NN vacuum-field evaluations local to
    the dielectric interface.
    """

    spec.validate()
    if spec.ionic_strength_m != 0.0:
        raise NotImplementedError(
            "reaction-field PB currently supports zero ionic strength only; "
            "a screened free-field source is required for nonzero salt"
        )
    tolerance = float(eps_edge_tolerance)
    if tolerance < 0.0:
        raise ValueError("eps_edge_tolerance must be nonnegative")
    shape = tuple(int(v) for v in grid_shape)
    coords_bohr = grid_points_bohr(grid_origin_angs, spec.grid_spacing_angs, shape)
    eps, kappa = build_eps_kappa_maps(
        receptor_coords_angs,
        receptor_elements,
        coords_bohr * BOHR_TO_ANGS,
        probe_radius_angs=probe_radius_angs,
        eps_in=spec.eps_in,
        eps_out=spec.eps_out,
        smooth_width_angs=spec.smooth_width_angs,
        ionic_strength_m=spec.ionic_strength_m,
    )
    boundary = boundary_mask(shape)
    edges: list[tuple[np.ndarray, np.ndarray]] = []
    for left, right in _positive_grid_edges(shape):
        changed = np.abs(eps[left] - eps[right]) > tolerance
        # Boundary equations are prescribed separately; their incident edges
        # are handled by Dirichlet elimination rather than the reaction RHS.
        changed &= ~boundary[left] & ~boundary[right]
        if np.any(changed):
            edges.append((left[changed], right[changed]))
    if edges:
        interface_left = np.concatenate([item[0] for item in edges])
        interface_right = np.concatenate([item[1] for item in edges])
    else:
        interface_left = np.empty((0,), dtype=np.int64)
        interface_right = np.empty((0,), dtype=np.int64)
    needed = np.unique(
        np.concatenate((np.flatnonzero(boundary), interface_left, interface_right))
    ).astype(np.int64, copy=False)
    inverse = np.full((int(np.prod(shape)),), -1, dtype=np.int64)
    inverse[needed] = np.arange(len(needed), dtype=np.int64)
    return PBReactionGeometry(
        grid_origin_angs=np.asarray(grid_origin_angs, dtype=np.float64),
        grid_shape=shape,
        grid_spacing_angs=float(spec.grid_spacing_angs),
        eps_flat=np.asarray(eps, dtype=np.float64),
        kappa_flat=np.asarray(kappa, dtype=np.float64),
        boundary=boundary,
        interface_left=interface_left,
        interface_right=interface_right,
        required_node_indices=needed,
        required_inverse=inverse,
    )


def solve_pb_reaction_field(
    geometry: PBReactionGeometry,
    free_potential_at_required_nodes_au: np.ndarray,
    *,
    spec: PBSpecification,
) -> PBReactionFieldResult:
    """Solve a source-singularity-free dielectric reaction-field PB problem.

    Let ``phi0 = phi_vac / eps_in``.  At zero ionic strength, ``phi0`` is
    harmonic away from the charge density.  The reaction ``psi=phi-phi0`` is
    driven only by ``grad(eps) dot grad(phi0)`` at the dielectric transition.
    The discrete RHS below uses ``(eps_i/eps_in) L_in - L_eps`` per endpoint;
    it cancels *exactly* in any constant-dielectric region, avoiding the
    catastrophic nuclear/electron grid cancellation of direct PB source
    deposition.  Boundary values follow the same solvent far-field convention
    as :func:`solve_pb_field`.
    """

    spec.validate()
    if spec.ionic_strength_m != 0.0:
        raise NotImplementedError("reaction-field PB currently supports zero ionic strength only")
    values = np.asarray(free_potential_at_required_nodes_au, dtype=np.float64).reshape((-1,))
    if len(values) != len(geometry.required_node_indices) or not np.all(np.isfinite(values)):
        raise ValueError("reaction free-potential values do not match required PB nodes")
    n = int(np.prod(geometry.grid_shape))
    phi_vac = np.zeros((n,), dtype=np.float64)
    phi_vac[geometry.required_node_indices] = values
    phi_ref = phi_vac / float(spec.eps_in)
    rhs = np.zeros((n,), dtype=np.float64)
    h2 = (float(spec.grid_spacing_angs) * ANGS_TO_BOHR) ** 2
    cref = float(spec.eps_in) / h2
    left = geometry.interface_left
    right = geometry.interface_right
    if len(left):
        ceps = harmonic_mean(geometry.eps_flat[left], geometry.eps_flat[right]) / h2
        delta = phi_ref[left] - phi_ref[right]
        # ``eps_i/eps_in * L_in - L_eps`` is zero edge-by-edge for a
        # constant epsilon, while retaining the physical dielectric-gradient
        # term across a transition edge.
        rhs[left] += ((geometry.eps_flat[left] / float(spec.eps_in)) * cref - ceps) * delta
        rhs[right] += ((geometry.eps_flat[right] / float(spec.eps_in)) * cref - ceps) * (-delta)
    boundary_values = phi_vac[geometry.boundary] * (
        1.0 / float(spec.eps_out) - 1.0 / float(spec.eps_in)
    )
    matrix, assembled_rhs, boundary = assemble_pb_operator(
        eps_flat=geometry.eps_flat,
        kappa_flat=geometry.kappa_flat,
        grid_shape=geometry.grid_shape,
        spacing_bohr=float(spec.grid_spacing_angs) * ANGS_TO_BOHR,
        rho_e_per_bohr3=rhs / (4.0 * math.pi),
        boundary_values_au=boundary_values,
    )
    if not np.array_equal(boundary, geometry.boundary):
        raise AssertionError("reaction geometry boundary does not match PB operator")
    started = time.perf_counter()
    ml = pyamg.smoothed_aggregation_solver(matrix, symmetry="symmetric")
    preconditioner = ml.aspreconditioner(cycle="V")
    iterations = 0

    def callback(_xk: np.ndarray) -> None:
        nonlocal iterations
        iterations += 1

    psi, info = cg(
        matrix,
        assembled_rhs,
        M=preconditioner,
        atol=0.0,
        rtol=float(spec.cg_rtol),
        maxiter=int(spec.cg_maxiter),
        callback=callback,
    )
    elapsed = time.perf_counter() - started
    if info != 0:
        raise RuntimeError(f"PB reaction solve did not converge cleanly: info={info}, iterations={iterations}")
    residual = float(np.linalg.norm(matrix @ psi - assembled_rhs) / max(1.0, np.linalg.norm(assembled_rhs)))
    if not np.all(np.isfinite(psi)):
        raise FloatingPointError("PB reaction solver returned nonfinite values")
    return PBReactionFieldResult(
        phi_reaction_au=psi.reshape(geometry.grid_shape, order="C"),
        grid_origin_angs=geometry.grid_origin_angs,
        grid_shape=geometry.grid_shape,
        grid_spacing_angs=float(spec.grid_spacing_angs),
        eps_in=float(spec.eps_in),
        eps_out=float(spec.eps_out),
        smooth_width_angs=float(spec.smooth_width_angs),
        ionic_strength_m=float(spec.ionic_strength_m),
        interface_edge_count=int(len(left)),
        required_free_node_count=int(len(geometry.required_node_indices)),
        solve_iterations=int(iterations),
        solve_residual=residual,
        solve_seconds=float(elapsed),
    )


def solve_pb_field(
    *,
    grid_origin_angs: np.ndarray,
    grid_shape: tuple[int, int, int],
    spec: PBSpecification,
    source_coords_bohr: np.ndarray,
    source_charges_e: np.ndarray,
    volume_charge_grid_e: np.ndarray | None = None,
    volume_source_count: int | None = None,
    receptor_coords_angs: np.ndarray,
    receptor_elements: np.ndarray,
    probe_radius_angs: float,
    cpu_workers: int = 1,
) -> PBFieldResult:
    """Solve the smoothed-dielectric finite-difference PB equation."""

    spec.validate()
    if int(cpu_workers) <= 0:
        raise ValueError("cpu_workers must be positive")
    started_total = time.perf_counter()
    source_coords_bohr = np.asarray(source_coords_bohr, dtype=np.float64).reshape((-1, 3))
    source_charges_e = np.asarray(source_charges_e, dtype=np.float64).reshape((-1,))
    if len(source_coords_bohr) != len(source_charges_e):
        raise ValueError("PB source coordinate and charge counts differ")

    grid_coords_bohr = grid_points_bohr(grid_origin_angs, spec.grid_spacing_angs, grid_shape)
    grid_coords_angs = grid_coords_bohr * BOHR_TO_ANGS
    eps_flat, kappa_flat = build_eps_kappa_maps(
        receptor_coords_angs,
        receptor_elements,
        grid_coords_angs,
        probe_radius_angs=probe_radius_angs,
        eps_in=spec.eps_in,
        eps_out=spec.eps_out,
        smooth_width_angs=spec.smooth_width_angs,
        ionic_strength_m=spec.ionic_strength_m,
    )
    h_bohr = float(spec.grid_spacing_angs) * ANGS_TO_BOHR
    cell_volume_bohr3 = h_bohr**3

    deposit_started = time.perf_counter()
    point_qgrid = cic_deposit(
        np.asarray(grid_origin_angs, dtype=np.float64),
        spec.grid_spacing_angs,
        grid_shape,
        source_coords_bohr * BOHR_TO_ANGS,
        source_charges_e,
    )
    if volume_charge_grid_e is None:
        volume_qgrid = np.zeros(grid_shape, dtype=np.float64)
        volume_count = 0
    else:
        volume_qgrid = np.asarray(volume_charge_grid_e, dtype=np.float64)
        if volume_qgrid.shape != tuple(grid_shape):
            raise ValueError(
                "volume_charge_grid_e shape does not match PB grid: "
                f"{volume_qgrid.shape} != {tuple(grid_shape)}"
            )
        if not np.all(np.isfinite(volume_qgrid)):
            raise ValueError("volume_charge_grid_e contains nonfinite values")
        volume_qgrid = np.ascontiguousarray(volume_qgrid, dtype=np.float64)
        volume_count = int(np.count_nonzero(volume_qgrid)) if volume_source_count is None else int(volume_source_count)
        if volume_count < 0:
            raise ValueError("volume_source_count must be nonnegative")
    qgrid = point_qgrid + volume_qgrid
    smoothing_seconds = 0.0
    if float(spec.source_smoothing_angs) > 0.0:
        smoothing_started = time.perf_counter()
        charge_before = float(np.sum(qgrid))
        # A finite-difference PB mesh cannot represent sub-Å nuclear/electron
        # cancellation faithfully when a neural QM density quadrature contains
        # millions of microscopic source points.  Gaussian filtering is a
        # conservative mesh-assignment regularization, analogous to the charge
        # spreading/spline assignment used by classical PB codes, and keeps the
        # total charge exactly after boundary truncation.
        qgrid = gaussian_filter(
            qgrid,
            sigma=float(spec.source_smoothing_angs) / float(spec.grid_spacing_angs),
            mode="constant",
            cval=0.0,
            truncate=3.0,
        )
        charge_after = float(np.sum(qgrid))
        if abs(charge_after) > 1.0e-14:
            qgrid *= charge_before / charge_after
        else:
            qgrid += charge_before / float(qgrid.size)
        smoothing_seconds = time.perf_counter() - smoothing_started
    deposition_seconds = time.perf_counter() - deposit_started
    rho = qgrid.reshape((-1,), order="C") / cell_volume_bohr3

    boundary = boundary_mask(grid_shape)
    # A charge placed exactly on a Dirichlet node is not represented by the
    # interior finite-volume equation (and would make the point-charge boundary
    # evaluation singular).  Well-padded source boxes must therefore leave the
    # outermost node layer empty.  This turns accidental tail truncation into a
    # visible failure instead of silently dropping charge.
    boundary_abs_charge = float(np.sum(np.abs(qgrid.reshape((-1,), order="C")[boundary])))
    total_abs_charge = max(1.0, float(np.sum(np.abs(qgrid))))
    if boundary_abs_charge > 1.0e-10 * total_abs_charge:
        raise ValueError(
            "PB source charge reaches the Dirichlet boundary "
            f"(|q_boundary|={boundary_abs_charge:.3e} e); enlarge the box or compact the volume source"
        )
    qgrid.reshape((-1,), order="C")[boundary] = 0.0
    boundary_coords_bohr = grid_coords_bohr[boundary]
    qgrid_flat = qgrid.reshape((-1,), order="C")
    source_mask = (~boundary) & (np.abs(qgrid_flat) > 1.0e-14)
    boundary_started = time.perf_counter()
    if np.any(source_mask):
        boundary_phi = (
            laplace_fmm_potential(
                boundary_coords_bohr,
                grid_coords_bohr[source_mask],
                qgrid_flat[source_mask],
                eps=spec.fmm_eps,
            )
            / float(spec.eps_out)
        )
    else:
        boundary_phi = np.zeros((len(boundary_coords_bohr),), dtype=np.float64)
    boundary_seconds = time.perf_counter() - boundary_started

    matrix, rhs, operator_boundary = assemble_pb_operator(
        eps_flat=eps_flat,
        kappa_flat=kappa_flat,
        grid_shape=grid_shape,
        spacing_bohr=h_bohr,
        rho_e_per_bohr3=rho,
        boundary_values_au=boundary_phi,
    )
    if not np.array_equal(operator_boundary, boundary):
        raise AssertionError("PB operator boundary mask differs from field boundary mask")

    solve_started = time.perf_counter()
    ml = pyamg.smoothed_aggregation_solver(matrix, symmetry="symmetric")
    preconditioner = ml.aspreconditioner(cycle="V")
    solve_iters = 0

    def callback(_xk: np.ndarray) -> None:
        nonlocal solve_iters
        solve_iters += 1

    phi, info = cg(
        matrix,
        rhs,
        M=preconditioner,
        atol=0.0,
        rtol=float(spec.cg_rtol),
        maxiter=int(spec.cg_maxiter),
        callback=callback,
    )
    solve_seconds = time.perf_counter() - solve_started
    if info != 0:
        raise RuntimeError(f"PB solve did not converge cleanly: info={info}, iterations={solve_iters}")
    if not np.all(np.isfinite(phi)):
        raise FloatingPointError("PB solver returned nonfinite potential values")
    residual = float(np.linalg.norm(matrix @ phi - rhs) / max(1.0, np.linalg.norm(rhs)))
    phi_grid = phi.reshape(grid_shape, order="C")

    return PBFieldResult(
        qgrid_e=qgrid,
        phi_solvated_total_au=phi_grid,
        grid_origin_angs=np.asarray(grid_origin_angs, dtype=np.float64),
        grid_shape=tuple(int(v) for v in grid_shape),
        grid_spacing_angs=float(spec.grid_spacing_angs),
        eps_in=float(spec.eps_in),
        eps_out=float(spec.eps_out),
        smooth_width_angs=float(spec.smooth_width_angs),
        ionic_strength_m=float(spec.ionic_strength_m),
        source_total_charge_e=float(np.sum(qgrid)),
        source_charge_count=int(len(source_charges_e) + volume_count),
        point_source_total_charge_e=float(np.sum(source_charges_e)),
        point_source_count=int(len(source_charges_e)),
        volume_source_total_charge_e=float(np.sum(volume_qgrid)),
        volume_source_count=int(volume_count),
        source_smoothing_angs=float(spec.source_smoothing_angs),
        source_smoothing_seconds=float(smoothing_seconds),
        solve_iterations=int(solve_iters),
        solve_residual=residual,
        solve_seconds=float(solve_seconds),
        boundary_fmm_seconds=float(boundary_seconds),
        fmm_source_count=int(np.sum(source_mask)),
        deposition_seconds=float(deposition_seconds),
        field_build_seconds=float(time.perf_counter() - started_total),
    )


def solve_pb_from_sources(
    *,
    source_coords_bohr: np.ndarray,
    source_charges_e: np.ndarray,
    receptor_coords_angs: np.ndarray,
    receptor_elements: np.ndarray,
    sample_points_angs: np.ndarray,
    probe_radius_angs: float,
    spec: PBSpecification,
    cpu_workers: int = 1,
) -> PBFieldResult:
    """Build a padded PB box around sources plus samples, then solve it."""

    all_points = np.concatenate(
        (
            np.asarray(source_coords_bohr, dtype=np.float64).reshape((-1, 3)) * BOHR_TO_ANGS,
            np.asarray(sample_points_angs, dtype=np.float64).reshape((-1, 3)),
        ),
        axis=0,
    )
    origin, shape = build_cartesian_box(
        all_points,
        spacing_angs=spec.grid_spacing_angs,
        padding_angs=spec.grid_padding_angs,
    )
    return solve_pb_field(
        grid_origin_angs=origin,
        grid_shape=shape,
        spec=spec,
        source_coords_bohr=source_coords_bohr,
        source_charges_e=source_charges_e,
        receptor_coords_angs=receptor_coords_angs,
        receptor_elements=receptor_elements,
        probe_radius_angs=probe_radius_angs,
        cpu_workers=cpu_workers,
    )


def sample_pb_grid(field: PBFieldResult, sample_points_angs: np.ndarray) -> np.ndarray:
    """Interpolate a solved PB grid at arbitrary Angstrom coordinates."""

    nx, ny, nz = field.grid_shape
    xs, ys, zs = grid_axes(field.grid_origin_angs, field.grid_spacing_angs, field.grid_shape)
    interp = RegularGridInterpolator((xs, ys, zs), field.phi_solvated_total_au, bounds_error=True)
    values = np.asarray(interp(np.asarray(sample_points_angs, dtype=np.float64)), dtype=np.float64)
    if values.shape != (len(sample_points_angs),):
        raise RuntimeError(f"unexpected PB sample shape {values.shape}; expected {(len(sample_points_angs),)}")
    return values


def sample_pb_reaction_grid(field: PBReactionFieldResult, sample_points_angs: np.ndarray) -> np.ndarray:
    """Interpolate a reaction-field PB grid at Angstrom coordinates."""

    xs, ys, zs = grid_axes(field.grid_origin_angs, field.grid_spacing_angs, field.grid_shape)
    interp = RegularGridInterpolator((xs, ys, zs), field.phi_reaction_au, bounds_error=True)
    return np.asarray(interp(np.asarray(sample_points_angs, dtype=np.float64)), dtype=np.float64)


def free_potential_from_pb_grid_charge(
    field: PBFieldResult,
    sample_points_angs: np.ndarray,
    *,
    fmm_eps: float = 1.0e-6,
    charge_threshold_e: float = 1.0e-14,
) -> np.ndarray:
    """Vacuum Coulomb field of the *regularized PB-grid* charge source.

    Together with :func:`sample_pb_grid`, this defines a reaction field that
    is free from point-source/grid-assignment singularities:
    ``phi_reaction = phi_pb_grid - phi_free_grid``.  A caller can add a more
    accurate AO or NN vacuum field afterwards, which is the standard
    reaction-potential correction for a finite-difference PB calculation.
    """

    threshold = float(charge_threshold_e)
    if threshold < 0.0:
        raise ValueError("charge_threshold_e must be nonnegative")
    qflat = np.asarray(field.qgrid_e, dtype=np.float64).reshape((-1,), order="C")
    mask = np.abs(qflat) > threshold
    if not np.any(mask):
        return np.zeros((len(sample_points_angs),), dtype=np.float64)
    all_points = grid_points_bohr(field.grid_origin_angs, field.grid_spacing_angs, field.grid_shape)
    return laplace_fmm_potential(
        np.asarray(sample_points_angs, dtype=np.float64) * ANGS_TO_BOHR,
        all_points[mask],
        qflat[mask],
        eps=float(fmm_eps),
    )


def surface_fields_from_pb(
    field: PBFieldResult,
    *,
    sample_points_angs: np.ndarray,
    source_coords_bohr: np.ndarray,
    source_charges_e: np.ndarray,
    fmm_eps: float = 1.0e-6,
    compute_free_surface_fields: bool = False,
) -> dict[str, np.ndarray]:
    """Return total solvated ESP, optionally plus free/reaction components.

    CASF EC scoring only consumes ``phi_solvated_total_*``.  The homogeneous
    Coulomb/free field over a million-point NN electron quadrature can dominate
    runtime and memory, so production keeps it off unless explicitly requested.
    """

    sample_points_bohr = np.asarray(sample_points_angs, dtype=np.float64) * ANGS_TO_BOHR
    phi_solvated = sample_pb_grid(field, sample_points_angs)
    fields = {
        "phi_solvated_total_au": phi_solvated,
        "phi_solvated_total_volt": phi_solvated * AU_TO_VOLT,
        "phi_solvated_total_kcal_mol_e": phi_solvated * AU_TO_KCAL_MOL_PER_E,
    }
    if not bool(compute_free_surface_fields):
        return fields

    phi_free = laplace_fmm_potential(
        sample_points_bohr,
        np.asarray(source_coords_bohr, dtype=np.float64).reshape((-1, 3)),
        np.asarray(source_charges_e, dtype=np.float64).reshape((-1,)),
        eps=fmm_eps,
    )
    phi_reaction = phi_solvated - phi_free
    fields.update(
        {
            "phi_free_au": phi_free,
            "phi_reaction_au": phi_reaction,
            "phi_free_volt": phi_free * AU_TO_VOLT,
            "phi_reaction_volt": phi_reaction * AU_TO_VOLT,
            "phi_free_kcal_mol_e": phi_free * AU_TO_KCAL_MOL_PER_E,
            "phi_reaction_kcal_mol_e": phi_reaction * AU_TO_KCAL_MOL_PER_E,
        }
    )
    return fields


def save_pb_field_npz(path: str | Path, field: PBFieldResult) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        qgrid_e=field.qgrid_e.astype(np.float32),
        phi_solvated_total_au=field.phi_solvated_total_au.astype(np.float32),
        grid_origin_angs=field.grid_origin_angs.astype(np.float32),
        grid_shape=np.asarray(field.grid_shape, dtype=np.int32),
        grid_spacing_angs=np.float32(field.grid_spacing_angs),
    )
