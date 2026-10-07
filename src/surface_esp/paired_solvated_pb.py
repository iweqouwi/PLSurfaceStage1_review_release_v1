"""Matched AO-density/NN-density implicit-solvent PB surface ESP benchmark.

This module deliberately does *not* compare a new neural PB calculation to a
previously generated surface map.  It constructs both source terms on exactly
the same finite-volume lattice and solves them with the same dielectric map,
Dirichlet boundary convention, nuclei, real-MM/charge-shift points and SES
sample locations.  Thus the only varying physical quantity is the electronic
density representation.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from .contracts import DensityDeployment, NumericalSpecification, StateSpecification, SurfaceSpecification
from .density_source import StrictDensityModel, _build_density_grid, _compact_support, build_density_quadrature
from .electrostatics import ANGS_TO_BOHR, density_matrix_electron_count, infer_ecp_consistent_nuclear_charges, load_chk_mol_dm
from .output import finite_metrics, write_json
from .pb import (
    PBSpecification,
    build_cartesian_box,
    build_pb_reaction_geometry,
    grid_points_bohr,
    sample_pb_reaction_grid,
    solve_pb_reaction_field,
)
from .system_loader import QMMMSystem, load_qmmm_system
from .volume import laplace_fmm_potential


@dataclass(frozen=True)
class PairedSolvatedPBRequest:
    """Inputs for one strictly matched AO-PB / NN-PB comparison."""

    system_dir: Path
    existing_surface_dir: Path
    output_dir: Path
    deployment: DensityDeployment
    state: StateSpecification
    surface: SurfaceSpecification
    numerics: NumericalSpecification
    pb: PBSpecification
    ao_density_backend: str = "gpu4pyscf"
    density_chunk_size: int = 4096
    # The strict deployment's quadrature level is the physically meaningful
    # default.  Level 0 is useful only as an explicitly requested numerical
    # speed/convergence control, not as a production reaction-field source.
    reaction_becke_grid_level: int = 1
    fmm_target_chunk_size: int = 65536
    # Parallelize independent, memory-bounded FMM target blocks in spawned
    # CPU-only processes.  One preserves the historical serial backend.
    fmm_target_workers: int = 1
    # Conservatively aggregate the level-1 electron quadrature before FMM.
    # Nuclei/MM point charges remain exact point sources.
    fmm_source_compression_angs: float = 0.25


@dataclass(frozen=True)
class VolumeDensitySource:
    """One conserved electron source on a fixed PB lattice."""

    electron_charge_grid_e: np.ndarray
    source_name: str
    raw_electron_count: float
    target_electron_count: float
    conservation_scale: float
    active_node_count: int
    total_interior_node_count: int
    cutoff_angs: float
    taper_width_angs: float
    evaluate_seconds: float
    backend: str
    density_min: float
    density_max: float

    def as_metadata(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "raw_electron_count": self.raw_electron_count,
            "target_electron_count": self.target_electron_count,
            "conservation_scale": self.conservation_scale,
            "active_node_count": self.active_node_count,
            "total_interior_node_count": self.total_interior_node_count,
            "cutoff_angs": self.cutoff_angs,
            "taper_width_angs": self.taper_width_angs,
            "evaluate_seconds": self.evaluate_seconds,
            "backend": self.backend,
            "density_min": self.density_min,
            "density_max": self.density_max,
        }


@dataclass(frozen=True)
class BeckeDensitySource:
    """Electron density represented by an atom-centred high-order quadrature."""

    electron_coords_bohr: np.ndarray
    electron_charges_e: np.ndarray
    source_name: str
    raw_electron_count: float
    target_electron_count: float
    conservation_scale: float
    grid_level: int
    kept_point_count: int
    total_point_count: int
    evaluate_seconds: float
    backend: str

    def as_metadata(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "raw_electron_count": self.raw_electron_count,
            "target_electron_count": self.target_electron_count,
            "conservation_scale": self.conservation_scale,
            "grid_level": self.grid_level,
            "kept_point_count": self.kept_point_count,
            "total_point_count": self.total_point_count,
            "evaluate_seconds": self.evaluate_seconds,
            "backend": self.backend,
        }


@dataclass(frozen=True)
class PairedSolvatedPBResult:
    system_id: str
    output_dir: Path
    metrics: dict[str, Any]


def _load_fixed_surface(surface_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load the immutable strict-300 SES samples rather than rebuilding MSMS."""

    directory = Path(surface_dir).expanduser().resolve()
    table_path = directory / "surface_esp_samples.npz"
    metadata_path = directory / "metadata.json"
    if not table_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"{directory}: need surface_esp_samples.npz and metadata.json")
    with np.load(table_path, allow_pickle=False) as table:
        required = ("points_angs", "normals", "ligand_distance_angs", "is_core_5A", "is_context_8A")
        missing = [name for name in required if name not in table.files]
        if missing:
            raise KeyError(f"{table_path}: missing fixed-surface arrays {missing}")
        # Keep the high-accuracy vacuum AO and NN fields from the strict run.
        # They are used only for the standard reaction-potential correction;
        # the PB reaction itself is reconstructed from the newly generated,
        # strictly matched uniform AO/NN volume sources below.
        arrays = {name: np.asarray(table[name]) for name in table.files}
    if arrays["points_angs"].ndim != 2 or arrays["points_angs"].shape[1] != 3:
        raise ValueError(f"{table_path}: points_angs is not (n,3)")
    n = len(arrays["points_angs"])
    if any(len(value) != n for value in arrays.values() if value.ndim >= 1):
        raise ValueError(f"{table_path}: fixed-surface field lengths differ")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return arrays, metadata


def _fixed_vacuum_fields(fixed_surface: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Obtain prevalidated high-resolution AO and NN vacuum total fields."""

    required = ("reference_esp_qmmm_total_au", "esp_qmmm_total_au")
    missing = [name for name in required if name not in fixed_surface]
    if missing:
        raise KeyError(
            "paired PB requires the strict-300 vacuum fields for reaction-potential correction; "
            f"fixed surface lacks {missing}"
        )
    ao = np.asarray(fixed_surface["reference_esp_qmmm_total_au"], dtype=np.float64)
    nn = np.asarray(fixed_surface["esp_qmmm_total_au"], dtype=np.float64)
    if not np.all(np.isfinite(ao)) or not np.all(np.isfinite(nn)):
        raise ValueError("strict vacuum AO/NN fields contain nonfinite values")
    return ao, nn


def _state_audit(system: QMMMSystem, state: StateSpecification) -> dict[str, Any]:
    """Small, explicit subset of the strict state contract needed here."""

    if system.chk_path is None:
        raise FileNotFoundError(f"{system.system_id}: paired AO-PB requires an AO chk file")
    if state.require_protein_system and not (
        system.system_id.endswith("_protein") or system.system_id.endswith(":protein:protein")
    ):
        raise ValueError(f"{system.system_id}: state requires a protein endpoint")
    qm_real = int(np.sum(~np.asarray(system.link_atom_mask, dtype=bool)))
    if state.qm_real_atoms_min is not None and not state.qm_real_atoms_min <= qm_real <= state.qm_real_atoms_max:
        raise ValueError(
            f"{system.system_id}: has {qm_real} QM real atoms, outside "
            f"{state.qm_real_atoms_min}..{state.qm_real_atoms_max}"
        )
    qm_ligand = int(np.sum(system.ligand_local_mask))
    if state.require_no_qm_ligand and qm_ligand:
        raise ValueError(f"{system.system_id}: protein endpoint unexpectedly contains {qm_ligand} QM ligand atoms")
    return {
        "result": "pass",
        "chk_required": True,
        "qm_real_atoms": qm_real,
        "qm_ligand_real_atoms": qm_ligand,
        "state_name": state.name,
    }


def _uniform_active_nodes(
    *,
    system: QMMMSystem,
    grid_origin_angs: np.ndarray,
    grid_shape: tuple[int, int, int],
    spec: PBSpecification,
    cutoff_angs: float,
    taper_width_angs: float,
    cpu_workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return interior grid nodes in the trained model's compact support."""

    all_points_bohr = grid_points_bohr(grid_origin_angs, spec.grid_spacing_angs, grid_shape)
    all_points_angs = all_points_bohr / ANGS_TO_BOHR
    nx, ny, nz = grid_shape
    interior_3d = np.ones(grid_shape, dtype=bool)
    interior_3d[[0, -1], :, :] = False
    interior_3d[:, [0, -1], :] = False
    interior_3d[:, :, [0, -1]] = False
    interior = interior_3d.reshape((-1,), order="C")
    nearest = cKDTree(system.qm_coords_angs).query(
        all_points_angs, k=1, workers=max(1, int(cpu_workers))
    )[0]
    active = interior & (nearest < float(cutoff_angs))
    support = _compact_support(nearest[active], float(cutoff_angs), float(taper_width_angs))
    # The strict cutoff test above should make all weights positive, but retain
    # this guard so an exact-boundary round-off cannot create a fake source.
    keep = support > 0.0
    indices = np.flatnonzero(active)[keep]
    return all_points_bohr, all_points_angs[indices], indices, support[keep]


def _evaluate_ao_density(
    mol: Any,
    dm: np.ndarray,
    coords_bohr: np.ndarray,
    *,
    backend: str,
    chunk_size: int,
) -> tuple[np.ndarray, str]:
    """Evaluate AO density in bounded chunks on CPU or one isolated GPU."""

    if int(chunk_size) <= 0:
        raise ValueError("density_chunk_size must be positive")
    kind = str(backend).strip().lower()
    if kind == "cpu":
        from pyscf.dft import numint

        result = np.empty((len(coords_bohr),), dtype=np.float64)
        for start in range(0, len(coords_bohr), int(chunk_size)):
            stop = min(start + int(chunk_size), len(coords_bohr))
            ao = numint.eval_ao(mol, coords_bohr[start:stop])
            result[start:stop] = np.asarray(numint.eval_rho(mol, ao, dm, xctype="LDA"), dtype=np.float64)
        return result, "pyscf_cpu_numint"
    if kind != "gpu4pyscf":
        raise ValueError("ao_density_backend must be 'gpu4pyscf' or 'cpu'")
    try:
        import cupy as cp
        from gpu4pyscf.dft import numint
    except ImportError as exc:  # pragma: no cover - host integration
        raise RuntimeError("gpu4pyscf AO density backend is unavailable") from exc
    visible = int(cp.cuda.runtime.getDeviceCount())
    if visible != 1:
        raise RuntimeError(
            "paired AO density requires exactly one CUDA-visible device; launch through the isolated runner"
        )
    cp.cuda.Device(0).use()
    dm_gpu = cp.asarray(np.asarray(dm, dtype=np.float64))
    # Reusing GDFTOpt avoids rebuilding the basis/grid optimization metadata for
    # every PB lattice chunk.  This is private GPU4PySCF API, therefore its use
    # is confined here and the exact backend name is written to metadata.
    gdftopt = numint._GDFTOpt.from_mol(mol)
    result = np.empty((len(coords_bohr),), dtype=np.float64)
    try:
        for start in range(0, len(coords_bohr), int(chunk_size)):
            stop = min(start + int(chunk_size), len(coords_bohr))
            ao = numint.eval_ao(
                mol,
                cp.asarray(coords_bohr[start:stop]),
                gdftopt=gdftopt,
                transpose=False,
            )
            rho = numint.eval_rho(mol, ao, dm_gpu, xctype="LDA")
            result[start:stop] = cp.asnumpy(rho)
        cp.cuda.Stream.null.synchronize()
    finally:
        del dm_gpu, gdftopt
        cp.get_default_memory_pool().free_all_blocks()
    return result, "gpu4pyscf_numint_uniform_lattice"


def _conserved_volume_source(
    *,
    source_name: str,
    raw_density: np.ndarray,
    support: np.ndarray,
    active_indices: np.ndarray,
    grid_shape: tuple[int, int, int],
    spacing_angs: float,
    target_electron_count: float,
    cutoff_angs: float,
    taper_width_angs: float,
    total_interior_node_count: int,
    evaluate_seconds: float,
    backend: str,
) -> VolumeDensitySource:
    density = np.asarray(raw_density, dtype=np.float64).reshape((-1,))
    if density.shape != np.asarray(support).reshape((-1,)).shape:
        raise ValueError(f"{source_name}: density/support lengths differ")
    if not np.all(np.isfinite(density)):
        raise FloatingPointError(f"{source_name}: nonfinite density")
    # A positive-semidefinite density matrix should not produce a materially
    # negative density.  Allow harmless floating point noise, then clip it.
    if density.size and float(np.min(density)) < -1.0e-9:
        raise FloatingPointError(f"{source_name}: materially negative AO density")
    density = np.maximum(density, 0.0)
    h_bohr = float(spacing_angs) * ANGS_TO_BOHR
    weighted = density * np.asarray(support, dtype=np.float64)
    raw_count = float(np.sum(weighted) * h_bohr**3)
    if not np.isfinite(raw_count) or raw_count <= 0.0:
        raise FloatingPointError(f"{source_name}: invalid uniform-grid electron count {raw_count}")
    target = float(target_electron_count)
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError(f"{source_name}: invalid target electron count {target}")
    scale = target / raw_count
    grid_flat = np.zeros((int(np.prod(grid_shape)),), dtype=np.float64)
    grid_flat[np.asarray(active_indices, dtype=np.int64)] = -weighted * h_bohr**3 * scale
    grid = grid_flat.reshape(grid_shape, order="C")
    if not np.isclose(-float(np.sum(grid)), target, rtol=1.0e-11, atol=1.0e-10):
        raise AssertionError(f"{source_name}: electron conservation failed")
    return VolumeDensitySource(
        electron_charge_grid_e=grid,
        source_name=source_name,
        raw_electron_count=raw_count,
        target_electron_count=target,
        conservation_scale=scale,
        active_node_count=int(len(active_indices)),
        total_interior_node_count=int(total_interior_node_count),
        cutoff_angs=float(cutoff_angs),
        taper_width_angs=float(taper_width_angs),
        evaluate_seconds=float(evaluate_seconds),
        backend=str(backend),
        density_min=float(np.min(density)) if density.size else float("nan"),
        density_max=float(np.max(density)) if density.size else float("nan"),
    )


def _build_ao_becke_source(
    *,
    system: QMMMSystem,
    mol: Any,
    dm: np.ndarray,
    model: StrictDensityModel,
    target_electron_count: float,
    grid_level: int,
    grid_backend: str,
    grid_device: str | None,
    taper_width_angs: float,
    cpu_workers: int,
    ao_backend: str,
    density_chunk_size: int,
) -> BeckeDensitySource:
    """Build a compact, high-order AO density quadrature for PB reaction FMM."""

    started = time.perf_counter()
    coords_all, weights_all, grid_meta = _build_density_grid(
        mol, grid_level=int(grid_level), backend=grid_backend, device=grid_device
    )
    coords_angs = coords_all / ANGS_TO_BOHR
    nearest = cKDTree(system.qm_coords_angs).query(
        coords_angs, k=1, workers=max(1, int(cpu_workers))
    )[0]
    keep = nearest < float(model.cutoff)
    coords = np.ascontiguousarray(coords_all[keep], dtype=np.float64)
    weights = np.asarray(weights_all[keep], dtype=np.float64)
    support = _compact_support(nearest[keep], float(model.cutoff), float(taper_width_angs))
    rho, backend = _evaluate_ao_density(
        mol, dm, coords, backend=ao_backend, chunk_size=density_chunk_size
    )
    if np.any(rho < -1.0e-9) or not np.all(np.isfinite(rho)):
        raise FloatingPointError("AO Becke density contains a nonfinite or materially negative value")
    raw = float(np.dot(np.maximum(rho, 0.0) * support, weights))
    if raw <= 0.0 or not np.isfinite(raw):
        raise FloatingPointError(f"invalid AO Becke electron count {raw}")
    target = float(target_electron_count)
    scale = target / raw
    electron = np.maximum(rho, 0.0) * support * weights * scale
    if not np.isclose(float(np.sum(electron)), target, rtol=1.0e-10, atol=1.0e-9):
        raise AssertionError("AO Becke source failed electron conservation")
    return BeckeDensitySource(
        electron_coords_bohr=coords,
        electron_charges_e=np.asarray(electron, dtype=np.float64),
        source_name="AO dm_real Becke density",
        raw_electron_count=raw,
        target_electron_count=target,
        conservation_scale=scale,
        grid_level=int(grid_level),
        kept_point_count=int(len(coords)),
        total_point_count=int(len(coords_all)),
        evaluate_seconds=float(time.perf_counter() - started),
        backend=f"{grid_meta['grid_backend']} + {backend}",
    )


def _build_nn_becke_source(
    *,
    system: QMMMSystem,
    model: StrictDensityModel,
    deployment: DensityDeployment,
    numerics: NumericalSpecification,
    grid_level: int,
) -> BeckeDensitySource:
    """Build the matched strict NN Becke source used for PB reaction FMM."""

    started = time.perf_counter()
    quadrature = build_density_quadrature(
        system,
        model,
        model_mode=deployment.nuclear_treatment,
        grid_level=int(grid_level),
        grid_backend=numerics.grid_backend,
        grid_device=numerics.grid_device,
        taper_width_angs=numerics.taper_width_angs,
        cpu_workers=numerics.cpu_workers,
    )
    return BeckeDensitySource(
        electron_coords_bohr=np.asarray(quadrature.coords_bohr, dtype=np.float64),
        electron_charges_e=np.asarray(quadrature.electron_source_charges, dtype=np.float64),
        source_name="strict NN Becke density",
        raw_electron_count=float(quadrature.raw_electron_count),
        target_electron_count=float(quadrature.target_electron_count),
        conservation_scale=float(quadrature.conservation_scale),
        grid_level=int(quadrature.grid_level),
        kept_point_count=int(quadrature.grid_kept_points),
        total_point_count=int(quadrature.grid_total_points),
        evaluate_seconds=float(time.perf_counter() - started),
        backend=str(quadrature.grid_backend),
    )


def _cic_compress_electron_sources(
    coords_bohr: np.ndarray,
    charges_e: np.ndarray,
    *,
    spacing_angs: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Conservatively compress an electron quadrature onto a fine CIC lattice.

    A level-1 Becke grid can have several million points.  Passing it directly
    to FMM3D exhausts RAM before the PB equation is even assembled.  CIC onto
    a 0.25-Å lattice preserves charge and Cartesian first moments exactly up
    to floating point summation, while the spacing is far finer than the
    1.0-Å PB lattice.  This is numerical source representation only: it does
    not alter the NN, the router, electron count, nuclei, or MM embedding.
    """

    coords = np.ascontiguousarray(coords_bohr, dtype=np.float64).reshape((-1, 3))
    charges = np.ascontiguousarray(charges_e, dtype=np.float64).reshape((-1,))
    if len(coords) != len(charges) or not len(coords):
        raise ValueError("electron source compression needs equal nonempty coordinates and charges")
    spacing = float(spacing_angs)
    if spacing <= 0.0:
        return coords, charges, {
            "enabled": False,
            "spacing_angs": spacing,
            "input_count": int(len(coords)),
            "output_count": int(len(coords)),
            "charge_error_e": 0.0,
            "first_moment_error_e_bohr": 0.0,
        }
    h = spacing * ANGS_TO_BOHR
    origin = (np.floor(np.min(coords, axis=0) / h).astype(np.int64) - 1) * h
    fractional = (coords - origin[None, :]) / h
    lower = np.floor(fractional).astype(np.int64)
    delta = fractional - lower
    shape = np.max(lower, axis=0) + 2
    if np.any(shape <= 1):
        raise AssertionError("invalid CIC source-compression lattice")
    ny, nz = (int(shape[1]), int(shape[2]))
    bins = int(np.prod(shape, dtype=np.int64))
    qgrid = np.zeros((bins,), dtype=np.float64)
    for dx in (0, 1):
        wx = (1.0 - delta[:, 0]) if dx == 0 else delta[:, 0]
        for dy in (0, 1):
            wy = (1.0 - delta[:, 1]) if dy == 0 else delta[:, 1]
            for dz in (0, 1):
                wz = (1.0 - delta[:, 2]) if dz == 0 else delta[:, 2]
                flat = ((lower[:, 0] + dx) * ny + (lower[:, 1] + dy)) * nz + (lower[:, 2] + dz)
                qgrid += np.bincount(flat, weights=charges * wx * wy * wz, minlength=bins)
    kept = np.flatnonzero(qgrid != 0.0)
    ix, rem = np.divmod(kept, ny * nz)
    iy, iz = np.divmod(rem, nz)
    compressed_coords = origin[None, :] + h * np.column_stack((ix, iy, iz))
    compressed_charges = qgrid[kept]
    original_charge = float(np.sum(charges))
    compressed_charge = float(np.sum(compressed_charges))
    original_moment = np.einsum("i,ij->j", charges, coords)
    compressed_moment = np.einsum("i,ij->j", compressed_charges, compressed_coords)
    charge_error = compressed_charge - original_charge
    moment_error = float(np.linalg.norm(compressed_moment - original_moment))
    if abs(charge_error) > 1.0e-10 * max(1.0, abs(original_charge)) or moment_error > 1.0e-9 * max(
        1.0, float(np.linalg.norm(original_moment))
    ):
        raise AssertionError("CIC electron-source compression failed conservation")
    return np.ascontiguousarray(compressed_coords), np.ascontiguousarray(compressed_charges), {
        "enabled": True,
        "spacing_angs": spacing,
        "input_count": int(len(coords)),
        "output_count": int(len(compressed_coords)),
        "charge_error_e": float(charge_error),
        "first_moment_error_e_bohr": moment_error,
    }


def _fmm_sources(
    point_coords_bohr: np.ndarray,
    point_charges_e: np.ndarray,
    electron: BeckeDensitySource,
    *,
    electron_compression_angs: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    electron_coords, electron_charges, audit = _cic_compress_electron_sources(
        electron.electron_coords_bohr,
        -electron.electron_charges_e,
        spacing_angs=electron_compression_angs,
    )
    coords = np.concatenate((point_coords_bohr, electron_coords), axis=0)
    charges = np.concatenate((point_charges_e, electron_charges), axis=0)
    audit = {
        **audit,
        "point_source_count_uncompressed": int(len(point_coords_bohr)),
        "combined_fmm_source_count": int(len(coords)),
    }
    return np.ascontiguousarray(coords, dtype=np.float64), np.ascontiguousarray(charges, dtype=np.float64), audit


def _reaction_free_potentials(
    *,
    geometry: Any,
    surface_points_angs: np.ndarray,
    source_coords_bohr: np.ndarray,
    source_charges_e: np.ndarray,
    fmm_eps: float,
    fmm_target_chunk_size: int,
    fmm_target_workers: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate one high-quality vacuum field at required PB and SES points."""

    all_grid = grid_points_bohr(
        geometry.grid_origin_angs, geometry.grid_spacing_angs, geometry.grid_shape
    )
    required = all_grid[geometry.required_node_indices]
    targets = np.concatenate((required, surface_points_angs * ANGS_TO_BOHR), axis=0)
    values = laplace_fmm_potential(
        targets,
        source_coords_bohr,
        source_charges_e,
        eps=fmm_eps,
        target_chunk_size=fmm_target_chunk_size,
        target_workers=fmm_target_workers,
    )
    return values[: len(required)], values[len(required) :]


def _field_metrics(predicted: np.ndarray, reference: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Metrics by fixed SES region, including a non-ambiguous sign score."""

    result: dict[str, dict[str, float]] = {}
    for name, mask in masks.items():
        selected = np.asarray(mask, dtype=bool)
        values = finite_metrics(np.asarray(predicted)[selected], np.asarray(reference)[selected])
        ref = np.asarray(reference, dtype=np.float64)[selected]
        pred = np.asarray(predicted, dtype=np.float64)[selected]
        stable = np.isfinite(ref) & np.isfinite(pred) & (np.abs(ref) >= 0.01)
        values["sign_threshold_au"] = 0.01
        values["sign_n"] = int(np.sum(stable))
        values["sign_agreement"] = (
            float(np.mean(np.sign(pred[stable]) == np.sign(ref[stable]))) if np.any(stable) else float("nan")
        )
        result[name] = values
    return result


def run_paired_solvated_pb_surface_esp(
    request: PairedSolvatedPBRequest,
    *,
    density_model: StrictDensityModel | None = None,
) -> PairedSolvatedPBResult:
    """Run one matched AO-density-PB vs NN-density-PB surface calculation."""

    if request.numerics.cpu_workers <= 0:
        raise ValueError("numerics.cpu_workers must be positive")
    if request.fmm_target_chunk_size <= 0:
        raise ValueError("fmm_target_chunk_size must be positive")
    if request.fmm_target_workers <= 0:
        raise ValueError("fmm_target_workers must be positive")
    started = time.perf_counter()
    timings_seconds: dict[str, float] = {}
    system = load_qmmm_system(request.system_dir, require_chk=True)
    audit = _state_audit(system, request.state)
    fixed_surface, original_surface_metadata = _load_fixed_surface(request.existing_surface_dir)
    surface_info = original_surface_metadata.get("surface", {})
    if str(surface_info.get("receptor_selection", "protein_only")).strip().lower() != "protein_only":
        raise ValueError(f"{system.system_id}: fixed surface is not protein-only")
    original_probe = surface_info.get("probe_radius_angs")
    if original_probe is not None and not np.isclose(float(original_probe), request.surface.probe_radius_angs):
        raise ValueError(
            f"{system.system_id}: fixed SES probe radius {original_probe} differs from paired PB request "
            f"{request.surface.probe_radius_angs}"
        )
    points_angs = np.asarray(fixed_surface["points_angs"], dtype=np.float64)
    atoms = system.surface_atoms("protein_only")
    model = density_model or StrictDensityModel(
        request.deployment.model_config_path,
        request.deployment.checkpoint_path,
        device=torch.device(request.numerics.device),
        probe_batch_size=request.numerics.probe_batch_size,
    )
    if model.config_path != request.deployment.model_config_path or model.checkpoint_path != request.deployment.checkpoint_path:
        raise ValueError("provided density_model does not match request deployment")

    mol, dm = load_chk_mol_dm(system.chk_path)
    dm_count = density_matrix_electron_count(mol, dm)
    nuclear_charges, removed_core = infer_ecp_consistent_nuclear_charges(system.qm_z, system.qm_charge, dm_count)
    target_electrons = float(np.sum(nuclear_charges) - system.qm_charge)
    if not np.isclose(dm_count, target_electrons, rtol=1.0e-8, atol=1.0e-7):
        raise ValueError(
            f"{system.system_id}: Tr[DS]={dm_count:.8f} and ECP-consistent target={target_electrons:.8f} disagree"
        )
    point_coords_bohr = np.concatenate(
        (system.qm_coords_angs * ANGS_TO_BOHR, system.mm_coords_angs * ANGS_TO_BOHR), axis=0
    )
    point_charges = np.concatenate((nuclear_charges, system.mm_charges_e), axis=0)
    box_points = np.concatenate((point_coords_bohr / ANGS_TO_BOHR, points_angs), axis=0)
    origin, shape = build_cartesian_box(
        box_points,
        spacing_angs=request.pb.grid_spacing_angs,
        padding_angs=request.pb.grid_padding_angs,
    )
    reaction_geometry = build_pb_reaction_geometry(
        grid_origin_angs=origin,
        grid_shape=shape,
        spec=request.pb,
        receptor_coords_angs=atoms.receptor_coords_angs,
        receptor_elements=atoms.receptor_elements,
        probe_radius_angs=request.surface.probe_radius_angs,
    )
    # A direct PB volume RHS aliases all-electron nuclear cusps at a 0.75--1.0
    # A mesh.  Instead, AO and NN sources are first represented on compact
    # atom-centred Becke quadratures and evaluated by FMM only at the PB
    # dielectric-transition/boundary nodes.  The resulting reaction equation
    # has no charge-density RHS in the solute interior.
    stage_started = time.perf_counter()
    ao_source = _build_ao_becke_source(
        system=system,
        mol=mol,
        dm=dm,
        model=model,
        target_electron_count=target_electrons,
        grid_level=request.reaction_becke_grid_level,
        grid_backend=request.numerics.grid_backend,
        grid_device=request.numerics.grid_device,
        taper_width_angs=request.numerics.taper_width_angs,
        cpu_workers=request.numerics.cpu_workers,
        ao_backend=request.ao_density_backend,
        density_chunk_size=request.density_chunk_size,
    )
    timings_seconds["ao_becke_source_total"] = float(time.perf_counter() - stage_started)
    stage_started = time.perf_counter()
    nn_source = _build_nn_becke_source(
        system=system,
        model=model,
        deployment=request.deployment,
        numerics=request.numerics,
        grid_level=request.reaction_becke_grid_level,
    )
    timings_seconds["nn_becke_source_total"] = float(time.perf_counter() - stage_started)
    if not np.isclose(ao_source.target_electron_count, nn_source.target_electron_count, rtol=1.0e-9, atol=1.0e-8):
        raise AssertionError("AO and NN reaction sources do not have the same electron count")
    stage_started = time.perf_counter()
    ao_fmm_coords, ao_fmm_charges, ao_fmm_compression = _fmm_sources(
        point_coords_bohr,
        point_charges,
        ao_source,
        electron_compression_angs=request.fmm_source_compression_angs,
    )
    timings_seconds["ao_cic_source_compression"] = float(time.perf_counter() - stage_started)
    stage_started = time.perf_counter()
    nn_fmm_coords, nn_fmm_charges, nn_fmm_compression = _fmm_sources(
        point_coords_bohr,
        point_charges,
        nn_source,
        electron_compression_angs=request.fmm_source_compression_angs,
    )
    timings_seconds["nn_cic_source_compression"] = float(time.perf_counter() - stage_started)
    stage_started = time.perf_counter()
    ao_required, ao_free_quadrature_surface = _reaction_free_potentials(
        geometry=reaction_geometry,
        surface_points_angs=points_angs,
        source_coords_bohr=ao_fmm_coords,
        source_charges_e=ao_fmm_charges,
        fmm_eps=request.pb.fmm_eps,
        fmm_target_chunk_size=request.fmm_target_chunk_size,
        fmm_target_workers=request.fmm_target_workers,
    )
    timings_seconds["ao_fmm_free_potential"] = float(time.perf_counter() - stage_started)
    stage_started = time.perf_counter()
    nn_required, nn_free_quadrature_surface = _reaction_free_potentials(
        geometry=reaction_geometry,
        surface_points_angs=points_angs,
        source_coords_bohr=nn_fmm_coords,
        source_charges_e=nn_fmm_charges,
        fmm_eps=request.pb.fmm_eps,
        fmm_target_chunk_size=request.fmm_target_chunk_size,
        fmm_target_workers=request.fmm_target_workers,
    )
    timings_seconds["nn_fmm_free_potential"] = float(time.perf_counter() - stage_started)
    stage_started = time.perf_counter()
    ao_field = solve_pb_reaction_field(reaction_geometry, ao_required, spec=request.pb)
    timings_seconds["ao_pb_reaction_solve"] = float(time.perf_counter() - stage_started)
    stage_started = time.perf_counter()
    nn_field = solve_pb_reaction_field(reaction_geometry, nn_required, spec=request.pb)
    timings_seconds["nn_pb_reaction_solve"] = float(time.perf_counter() - stage_started)
    phi_ao_reaction = sample_pb_reaction_grid(ao_field, points_angs)
    phi_nn_reaction = sample_pb_reaction_grid(nn_field, points_angs)
    phi_ao_free_exact, phi_nn_free_exact = _fixed_vacuum_fields(fixed_surface)
    phi_ao = phi_ao_free_exact + phi_ao_reaction
    phi_nn = phi_nn_free_exact + phi_nn_reaction
    error = phi_nn - phi_ao
    masks = {
        "all": np.ones((len(points_angs),), dtype=bool),
        "core_le_5A": np.asarray(fixed_surface["is_core_5A"], dtype=bool),
        "context_5_to_8A": np.asarray(fixed_surface["is_context_8A"], dtype=bool)
        & ~np.asarray(fixed_surface["is_core_5A"], dtype=bool),
    }
    metrics = _field_metrics(phi_nn, phi_ao, masks)
    reaction_source_audit = {
        "ao_becke_fmm_vs_strict_ao_vacuum": finite_metrics(ao_free_quadrature_surface, phi_ao_free_exact),
        "nn_becke_fmm_vs_strict_nn_vacuum": finite_metrics(nn_free_quadrature_surface, phi_nn_free_exact),
    }
    fields = {
        "phi_ao_pb_au": phi_ao,
        "phi_nn_pb_au": phi_nn,
        "error_nn_minus_ao_pb_au": error,
        "phi_ao_free_strict_ao_au": phi_ao_free_exact,
        "phi_nn_free_strict_nn_au": phi_nn_free_exact,
        "phi_ao_reaction_pb_au": phi_ao_reaction,
        "phi_nn_reaction_pb_au": phi_nn_reaction,
        "phi_ao_free_reaction_quadrature_au": ao_free_quadrature_surface,
        "phi_nn_free_reaction_quadrature_au": nn_free_quadrature_surface,
    }
    output_dir = Path(request.output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite paired PB output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{system.system_id}.paired_pb.partial-", dir=output_dir.parent))
    try:
        np.savez_compressed(
            temporary / "surface_esp_samples.npz",
            points_angs=points_angs,
            normals=np.asarray(fixed_surface["normals"], dtype=np.float64),
            ligand_distance_angs=np.asarray(fixed_surface["ligand_distance_angs"], dtype=np.float64),
            is_core_5A=np.asarray(fixed_surface["is_core_5A"], dtype=np.uint8),
            is_context_8A=np.asarray(fixed_surface["is_context_8A"], dtype=np.uint8),
            **fields,
        )
        patch_path = Path(request.existing_surface_dir).expanduser().resolve() / "receptor_ses_patch.npz"
        if patch_path.is_file():
            shutil.copy2(patch_path, temporary / "receptor_ses_patch.npz")
        np.savez_compressed(
            temporary / "pb_reaction_ao.npz",
            phi_reaction_au=ao_field.phi_reaction_au.astype(np.float32),
            grid_origin_angs=ao_field.grid_origin_angs.astype(np.float32),
            grid_shape=np.asarray(ao_field.grid_shape, dtype=np.int32),
            grid_spacing_angs=np.float32(ao_field.grid_spacing_angs),
        )
        np.savez_compressed(
            temporary / "pb_reaction_nn.npz",
            phi_reaction_au=nn_field.phi_reaction_au.astype(np.float32),
            grid_origin_angs=nn_field.grid_origin_angs.astype(np.float32),
            grid_shape=np.asarray(nn_field.grid_shape, dtype=np.int32),
            grid_spacing_angs=np.float32(nn_field.grid_spacing_angs),
        )
        metadata = {
            "schema": "plsurface-paired-ao-nn-solvated-pb-v1",
            "system_id": system.system_id,
            "source_dir": str(system.source_dir),
            "existing_surface_dir": str(Path(request.existing_surface_dir).expanduser().resolve()),
            "contract": {
                "same_frozen_geometry": True,
                "same_fixed_ses_samples": True,
                "same_pb_lattice": True,
                "same_dielectric_cavity": True,
                "same_effective_nuclei_and_orca_embedding": True,
                "only_changed_source": "AO dm_real versus NN electron density",
                "density_support": "same strict-model compact cutoff/taper applied to both AO and NN before exact electron-count conservation",
                "cavity_semantics": "smoothed union-of-expanded-atom-spheres approximation; not an exact Connolly re-entrant dielectric boundary",
                "source_singularity_treatment": "zero-salt dielectric reaction-field formulation driven only by epsilon-transition edges; high-order AO/NN Becke-FMM vacuum potentials avoid nuclear-cusp grid deposition",
                "fmm_target_chunking": "FMM targets are blocked without changing the source cloud or requested FMM tolerance",
                "fmm_target_parallelism": "independent FMM target blocks may run in spawned CPU-only processes; each block retains the same source cloud, target coordinates and FMM tolerance",
                "fmm_electron_compression": "CIC compression preserves electronic charge and Cartesian first moments; nuclear/MM point sources are never compressed",
            },
            "state": {"specification": request.state.as_metadata(), "audit": audit},
            "surface": {
                "fixed_surface_metadata": surface_info,
                "sample_count": int(len(points_angs)),
                "core_count": int(np.sum(masks["core_le_5A"])),
                "context_count": int(np.sum(masks["context_5_to_8A"])),
            },
            "deployment": request.deployment.as_metadata(),
            "model": {
                "config_path": str(model.config_path),
                "checkpoint_path": str(model.checkpoint_path),
                "checkpoint_audit": asdict(model.audit),
                "router_change": "none",
                "retraining": "none",
            },
            "ao_reference": {
                "chk_path": str(system.chk_path),
                "dm_electron_count": float(dm_count),
                "effective_nuclear_charge_e": float(np.sum(nuclear_charges)),
                "removed_ecp_core_electrons": float(removed_core),
                "nuclear_charge_source": "electron-count-inferred Def2-ECP effective charges",
                "density_source": ao_source.as_metadata(),
                "vacuum_surface_field": "reference_esp_qmmm_total_au from immutable strict-300 AO/QM-MM artifact",
            },
            "nn_source": {
                **nn_source.as_metadata(),
                "vacuum_surface_field": "esp_qmmm_total_au from immutable strict-300 NN/QM-MM artifact",
            },
            "point_sources": {
                "nuclear_count": int(len(nuclear_charges)),
                "nuclear_charge_e": float(np.sum(nuclear_charges)),
                "orca_mm_charge_shift_count": int(len(system.mm_charges_e)),
                "orca_mm_charge_shift_charge_e": float(np.sum(system.mm_charges_e)),
            },
            "pb": {
                "specification": request.pb.as_metadata(),
                "fmm_target_chunk_size": int(request.fmm_target_chunk_size),
                "fmm_target_workers": int(request.fmm_target_workers),
                "fmm_electron_compression_angs": float(request.fmm_source_compression_angs),
                "lattice_origin_angs": origin.tolist(),
                "lattice_shape": list(shape),
                "ao_field": ao_field.as_metadata(),
                "nn_field": nn_field.as_metadata(),
            },
            "reaction_source_audit": reaction_source_audit,
            "reaction_fmm_source_compression": {"ao": ao_fmm_compression, "nn": nn_fmm_compression},
            "metrics_nn_vs_ao_pb": metrics,
            "timings_seconds": timings_seconds,
            "elapsed_seconds": float(time.perf_counter() - started),
        }
        write_json(temporary / "metadata.json", metadata)
        write_json(temporary / "metrics.json", metrics)
        temporary.replace(output_dir)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return PairedSolvatedPBResult(system.system_id, output_dir, metrics)
