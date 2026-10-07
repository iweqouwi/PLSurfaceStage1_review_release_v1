"""Strict neural-density deployment and electron-number-conserving quadrature.

The model predicts density, not ESP.  We evaluate it on a PySCF Becke grid,
apply a smooth compact-support boundary at the trained probe cutoff, enforce
the known electron count, and treat the weighted density as positive Coulomb
source charges.  Every approximation is reported for convergence testing.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from src.data.collate import collate_list_of_dicts
from src.data.graph_construction import GraphConstructor
from src.train_qmmm import build_model, load_config_file, prepare_training_config

from .electrostatics import (
    ANGS_TO_BOHR,
    BOHR_TO_ANGS,
    audited_effective_nuclear_charges,
    coulomb_potential,
    density_matrix_electron_count,
    infer_ecp_consistent_nuclear_charges,
    load_chk_mol_dm,
)
from .system_loader import QMMMSystem


@dataclass(frozen=True)
class CheckpointAudit:
    """Proof that all tensors capable of changing density were loaded."""

    checkpoint_path: str
    checkpoint_sha256: str
    config_path: str
    config_sha256: str
    checkpoint_tensor_count: int
    model_tensor_count: int
    loaded_tensor_count: int
    ignored_color_keys: tuple[str, ...]
    deployment_router_keys: tuple[str, ...]


@dataclass(frozen=True)
class DensityQuadrature:
    """Conserved neural electron density represented by weighted source points."""

    coords_bohr: np.ndarray
    electron_source_charges: np.ndarray
    raw_rho_au: np.ndarray
    weights_bohr3: np.ndarray
    support_weight: np.ndarray
    raw_electron_count: float
    target_electron_count: float
    conservation_scale: float
    grid_level: int
    grid_backend: str
    grid_device: str | None
    grid_visible_device_count: int | None
    grid_build_seconds: float
    grid_transfer_seconds: float
    grid_total_points: int
    grid_kept_points: int
    grid_alignment: int
    grid_sort_grids: bool
    model_mode: str
    cutoff_angs: float
    taper_width_angs: float
    dm_reference_electron_count: float
    removed_ecp_core_electrons: float
    electron_count_source: str = "chk_density_matrix"
    nuclear_charge_source: str = "electron-count-inferred effective charges"


@dataclass(frozen=True)
class NeuralQMPotential:
    """Neural polarized-QM potential and its reconstruction diagnostics."""

    values_au: np.ndarray
    nuclear_au: np.ndarray
    electron_au: np.ndarray
    quadrature: DensityQuadrature
    effective_nuclear_charge: float
    net_qm_charge: float
    coulomb_backend: str
    coulomb_device: str | None
    nuclear_coulomb_seconds: float
    electron_coulomb_seconds: float
    checkpoint_audit: CheckpointAudit


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = _project_root() / path
    return path.resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()



class StrictDensityModel:
    """PaiNN density inference with a density-critical checkpoint contract.

    Model A predates the gradient-enhanced color head and deterministic physical
    router buffers.  Those keys may differ because ESP inference calls
    ``compute_color=False`` and the router is defined by a versioned deployment
    artifact.  No atom encoder, message, update, or density-head tensor may be
    absent, unexpected, or shape-mismatched.
    """

    _COLOR_PREFIXES = (
        "probe_readout.head_color.",
        "e3_probe_decoder.color_classifier.",
    )
    _DEPLOYMENT_PREFIXES = (
        "probe_readout.element_physics_trust_router.",
        "e3_probe_decoder.element_physics_trust_router.",
    )

    def __init__(
        self,
        config_path: str | Path,
        checkpoint_path: str | Path,
        *,
        device: torch.device,
        probe_batch_size: int = 2048,
    ) -> None:
        self.config_path = _resolve_project_path(config_path)
        self.checkpoint_path = _resolve_project_path(checkpoint_path)
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.cfg = prepare_training_config(load_config_file(self.config_path))
        self.cutoff = float(self.cfg["graph"]["cutoff"])
        self.probe_batch_size = int(probe_batch_size)
        if self.probe_batch_size <= 0:
            raise ValueError("probe batch size must be positive")
        self.model = build_model(self.cfg, cutoff=self.cutoff)
        self.audit = self._load_density_strict()
        self.model.to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.graph_constructor = GraphConstructor(cutoff=self.cutoff, num_probes=None)

    @classmethod
    def _has_prefix(cls, key: str, prefixes: tuple[str, ...]) -> bool:
        return any(key.startswith(prefix) for prefix in prefixes)

    def _load_density_strict(self) -> CheckpointAudit:
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
        state = {
            (key[7:] if key.startswith("module.") else key): value
            for key, value in state.items()
        }
        current = self.model.state_dict()
        compatible: dict[str, torch.Tensor] = {}
        ignored_color: set[str] = set()
        deployment_router: set[str] = set()
        violations: list[str] = []

        for key, value in state.items():
            if key not in current:
                if self._has_prefix(key, self._COLOR_PREFIXES):
                    ignored_color.add(key)
                else:
                    violations.append(f"unexpected checkpoint key {key}")
                continue
            if tuple(value.shape) != tuple(current[key].shape):
                if self._has_prefix(key, self._COLOR_PREFIXES):
                    ignored_color.add(key)
                else:
                    violations.append(
                        f"shape mismatch {key}: checkpoint={tuple(value.shape)} "
                        f"model={tuple(current[key].shape)}"
                    )
                continue
            compatible[key] = value

        for key in current:
            if key in compatible:
                continue
            if self._has_prefix(key, self._COLOR_PREFIXES):
                ignored_color.add(key)
            elif self._has_prefix(key, self._DEPLOYMENT_PREFIXES):
                deployment_router.add(key)
            else:
                violations.append(f"missing density-critical model key {key}")
        if violations:
            preview = "\n  - ".join(violations[:30])
            raise RuntimeError(f"strict density checkpoint audit failed:\n  - {preview}")

        missing, unexpected = self.model.load_state_dict(compatible, strict=False)
        permitted_missing = ignored_color | deployment_router
        unpermitted_missing = [key for key in missing if key not in permitted_missing]
        if unpermitted_missing or unexpected:
            raise RuntimeError(
                "strict density load produced unpermitted keys: "
                f"missing={unpermitted_missing}, unexpected={unexpected}"
            )
        return CheckpointAudit(
            checkpoint_path=str(self.checkpoint_path),
            checkpoint_sha256=_sha256(self.checkpoint_path),
            config_path=str(self.config_path),
            config_sha256=_sha256(self.config_path),
            checkpoint_tensor_count=len(state),
            model_tensor_count=len(current),
            loaded_tensor_count=len(compatible),
            ignored_color_keys=tuple(sorted(ignored_color)),
            deployment_router_keys=tuple(sorted(deployment_router)),
        )

    def _graph_batch(self, system: QMMMSystem, points_angs: np.ndarray) -> dict[str, Any]:
        graph = self.graph_constructor(
            {
                "qm_positions": system.qm_coords_angs.astype(np.float32),
                "qm_numbers": system.qm_z.astype(np.int64),
                "qm_fragment_mask": system.fragment_mask.astype(np.int8),
                "mm_positions": system.mm_coords_angs.astype(np.float32),
                "mm_charges": system.mm_charges_e.astype(np.float32),
                "probe_xyz": np.asarray(points_angs, dtype=np.float32),
            }
        )
        batch = collate_list_of_dicts([graph], pin_memory=False)
        return {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }

    @torch.inference_mode()
    def predict_density(self, system: QMMMSystem, points_angs: np.ndarray) -> np.ndarray:
        """Predict public electron density while reusing atom features by system."""

        points = np.asarray(points_angs, dtype=np.float32).reshape((-1, 3))
        if len(points) == 0:
            return np.empty((0,), dtype=np.float64)
        chunks: list[np.ndarray] = []
        cached_atom_repr = None
        loss_cfg = self.cfg.get("loss", {})
        rho_min = float(loss_cfg.get("rho_log_min", -30.0))
        rho_max = float(loss_cfg.get("rho_log_max", 7.0))
        for start in range(0, len(points), self.probe_batch_size):
            stop = min(start + self.probe_batch_size, len(points))
            batch = self._graph_batch(system, points[start:stop])
            if cached_atom_repr is None:
                cached_atom_repr = self.model.atom_model(batch)
            output = self.model.probe_model(
                batch,
                cached_atom_repr[0],
                cached_atom_repr[1],
                compute_color=False,
            )
            public = output.get("public_rho")
            if isinstance(public, torch.Tensor):
                rho = public[0, : stop - start]
            else:
                rho = torch.exp(output["log_rho"][0, : stop - start].clamp(rho_min, rho_max))
            chunks.append(rho.detach().cpu().numpy().astype(np.float64, copy=False))
        density = np.concatenate(chunks)
        if not np.all(np.isfinite(density)) or np.any(density < 0.0):
            raise FloatingPointError("neural public density contains nonfinite or negative values")
        return density


def _compact_support(distance_angs: np.ndarray, cutoff_angs: float, taper_angs: float) -> np.ndarray:
    """C2 support envelope that removes the model's outside-cutoff background."""

    if not 0 < taper_angs < cutoff_angs:
        raise ValueError("density taper must satisfy 0 < taper < cutoff")
    inner = cutoff_angs - taper_angs
    x = np.clip((cutoff_angs - distance_angs) / taper_angs, 0.0, 1.0)
    smooth = x**3 * (10.0 - 15.0 * x + 6.0 * x**2)
    smooth[distance_angs <= inner] = 1.0
    smooth[distance_angs >= cutoff_angs] = 0.0
    return smooth


def _build_density_grid(
    mol: Any,
    *,
    grid_level: int,
    backend: str,
    device: str | torch.device | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a deterministic levelled Becke grid on CPU or one isolated GPU.

    GPU4PySCF's grid kernel produces the same pre-sort coordinates as PySCF,
    but its default alignment pads the grid and its default sorting order is a
    different implementation.  ``alignment=1`` and ``sort_grids=False`` are
    therefore part of the numerical contract for both backends.
    """

    backend = str(backend).strip().lower()
    if backend not in {"cpu", "gpu4pyscf"}:
        raise ValueError("density grid backend must be 'cpu' or 'gpu4pyscf'")

    if backend == "cpu":
        from pyscf import dft

        started = time.perf_counter()
        grid = dft.gen_grid.Grids(mol)
        grid.level = int(grid_level)
        grid.alignment = 1
        grid.build(with_non0tab=False, sort_grids=False)
        build_seconds = time.perf_counter() - started
        coords = np.asarray(grid.coords, dtype=np.float64)
        weights = np.asarray(grid.weights, dtype=np.float64)
        return coords, weights, {
            "grid_backend": "pyscf",
            "grid_device": None,
            "grid_visible_device_count": None,
            "grid_build_seconds": float(build_seconds),
            "grid_transfer_seconds": 0.0,
            "grid_alignment": 1,
            "grid_sort_grids": False,
        }

    try:
        import cupy as cp
        from gpu4pyscf.dft.gen_grid import Grids as GPUGrids
    except ImportError as exc:  # pragma: no cover - environment integration
        raise RuntimeError(
            "gpu4pyscf density grid requested but cupy/gpu4pyscf is unavailable"
        ) from exc

    requested = "cuda:0" if device is None else str(device).strip().lower()
    if requested not in {"cuda", "cuda:0", "0"}:
        raise ValueError(
            "gpu4pyscf density grid must use logical cuda:0 in a worker with "
            "one CUDA-visible physical device"
        )
    visible = int(cp.cuda.runtime.getDeviceCount())
    if visible != 1:
        raise RuntimeError(
            "gpu4pyscf density grid requires exactly one CUDA-visible device; "
            "launch through the isolated multi-GPU batch runner or set "
            "CUDA_VISIBLE_DEVICES to one GPU before Python starts"
        )

    cp.cuda.Device(0).use()
    grid = GPUGrids(mol)
    grid.level = int(grid_level)
    grid.alignment = 1
    started = time.perf_counter()
    grid.build(with_non0tab=False, sort_grids=False)
    cp.cuda.Stream.null.synchronize()
    build_seconds = time.perf_counter() - started
    transfer_started = time.perf_counter()
    coords = np.asarray(cp.asnumpy(grid.coords), dtype=np.float64)
    weights = np.asarray(cp.asnumpy(grid.weights), dtype=np.float64)
    transfer_seconds = time.perf_counter() - transfer_started
    # The quadrature now lives in host NumPy arrays. Release this system's
    # temporary GPU buffers before the density model and AO reference run.
    del grid
    cp.get_default_memory_pool().free_all_blocks()
    return coords, weights, {
        "grid_backend": "gpu4pyscf",
        "grid_device": "cuda:0",
        "grid_visible_device_count": visible,
        "grid_build_seconds": float(build_seconds),
        "grid_transfer_seconds": float(transfer_seconds),
        "grid_alignment": 1,
        "grid_sort_grids": False,
    }


def build_geometry_only_grid_mol(system: QMMMSystem) -> Any:
    """Construct a PySCF molecule for Becke grids without requiring a chk file.

    PySCF Becke grid generation depends on atom identities and coordinates, not
    on a converged wavefunction.  Supplying an empty basis keeps this molecule
    lightweight and makes the NN deployment usable for CASF systems where the
    checkpoint wavefunction is deliberately absent.
    """

    from ase.data import chemical_symbols
    from pyscf import gto

    mol = gto.Mole()
    mol.atom = [
        (chemical_symbols[int(z)], tuple(float(x) for x in coord))
        for z, coord in zip(system.qm_z, system.qm_coords_angs)
    ]
    mol.unit = "Angstrom"
    # A tiny standard basis suppresses PySCF's per-atom "Basis not found"
    # warnings while keeping this molecule independent of any wavefunction.
    # Becke grid coordinates/weights are determined by atom identities and
    # geometry in this use case; no AO values or density matrix are evaluated.
    mol.basis = "sto-3g"
    mol.charge = int(system.qm_charge)
    # The checkpoint-free molecule is used only to generate Becke coordinates
    # and weights.  CASF qmmm metadata can carry a charge/multiplicity pair
    # inherited from ORCA bookkeeping that is parity-inconsistent for PySCF's
    # all-electron sto-3g placeholder.  PySCF validates ``N_electron % 2`` vs
    # ``mol.spin`` even though grid generation does not use the spin state, so
    # choose the smallest parity-consistent spin for this geometry-only grid.
    nelectron = int(np.sum(system.qm_z)) - int(system.qm_charge)
    requested_spin = max(0, int(system.multiplicity) - 1)
    mol.spin = requested_spin if (requested_spin - nelectron) % 2 == 0 else nelectron % 2
    mol.build(verbose=0)
    return mol


def build_geometry_density_quadrature(
    system: QMMMSystem,
    density_model: StrictDensityModel,
    *,
    model_mode: str,
    grid_level: int = 1,
    grid_backend: str = "cpu",
    grid_device: str | torch.device | None = None,
    taper_width_angs: float = 0.25,
    cpu_workers: int = 24,
) -> DensityQuadrature:
    """Evaluate an NN density quadrature using only geometry/QMMM metadata.

    Unlike :func:`build_density_quadrature`, this path never opens
    ``system.chk_path``.  It is therefore the production path for
    NN-density-only CASF scoring: the Becke grid is generated from the QM atom
    geometry, and the electron count is set by the deployment-declared nuclear
    treatment plus the ORCA total charge recorded in ``qmmm_region.json``.
    """

    from pyscf import lib

    mol = build_geometry_only_grid_mol(system)
    lib.num_threads(max(1, int(cpu_workers)))
    coords_bohr_all, weights_all, grid_meta = _build_density_grid(
        mol,
        grid_level=grid_level,
        backend=grid_backend,
        device=grid_device,
    )
    coords_angs_all = coords_bohr_all * BOHR_TO_ANGS
    nearest = cKDTree(system.qm_coords_angs).query(
        coords_angs_all, k=1, workers=max(1, int(cpu_workers))
    )[0]
    keep = nearest < density_model.cutoff
    coords_bohr = coords_bohr_all[keep]
    coords_angs = coords_angs_all[keep]
    weights = weights_all[keep]
    nearest = nearest[keep]
    support = _compact_support(nearest, density_model.cutoff, taper_width_angs)
    rho = density_model.predict_density(system, coords_angs)
    raw_count = float(np.dot(rho * support, weights))
    if not np.isfinite(raw_count) or raw_count <= 0.0:
        raise FloatingPointError(f"invalid raw neural electron count {raw_count}")

    effective_charges, removed_core, nuclear_source = audited_effective_nuclear_charges(
        system.qm_z,
        model_mode=model_mode,
    )
    target = float(np.sum(effective_charges) - system.qm_charge)
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError(f"{system.system_id}: invalid target electron count {target}")
    scale = target / raw_count
    electron_charges = rho * support * weights * scale
    if abs(float(np.sum(electron_charges)) - target) > 1.0e-8 * max(1.0, target):
        raise AssertionError("electron conservation failed after density rescaling")
    return DensityQuadrature(
        coords_bohr=coords_bohr,
        electron_source_charges=electron_charges,
        raw_rho_au=rho,
        weights_bohr3=weights,
        support_weight=support,
        raw_electron_count=raw_count,
        target_electron_count=target,
        conservation_scale=scale,
        grid_level=int(grid_level),
        grid_backend=str(grid_meta["grid_backend"]),
        grid_device=grid_meta["grid_device"],
        grid_visible_device_count=grid_meta["grid_visible_device_count"],
        grid_build_seconds=float(grid_meta["grid_build_seconds"]),
        grid_transfer_seconds=float(grid_meta["grid_transfer_seconds"]),
        grid_total_points=int(len(weights_all)),
        grid_kept_points=int(len(weights)),
        grid_alignment=int(grid_meta["grid_alignment"]),
        grid_sort_grids=bool(grid_meta["grid_sort_grids"]),
        model_mode=str(model_mode).strip().lower(),
        cutoff_angs=density_model.cutoff,
        taper_width_angs=float(taper_width_angs),
        dm_reference_electron_count=float("nan"),
        removed_ecp_core_electrons=float(removed_core),
        electron_count_source="geometry_qmmm_charge_no_chk",
        nuclear_charge_source=nuclear_source,
    )


def build_density_quadrature(
    system: QMMMSystem,
    density_model: StrictDensityModel,
    *,
    model_mode: str,
    grid_level: int = 1,
    grid_backend: str = "cpu",
    grid_device: str | torch.device | None = None,
    taper_width_angs: float = 0.25,
    cpu_workers: int = 24,
) -> DensityQuadrature:
    """Evaluate, compactly support, and electron-normalize a Becke density grid."""

    from pyscf import gto, lib

    mol, dm = load_chk_mol_dm(system.chk_path)
    lib.num_threads(max(1, int(cpu_workers)))
    mol_coords = mol.atom_coords(unit="Angstrom")
    if mol_coords.shape != system.qm_coords_angs.shape:
        raise ValueError(
            f"{system.system_id}: chk has {len(mol_coords)} atoms but model has "
            f"{len(system.qm_coords_angs)}"
        )
    alignment = float(np.max(np.linalg.norm(mol_coords - system.qm_coords_angs, axis=1)))
    if alignment > 0.02:
        raise ValueError(f"{system.system_id}: chk/model coordinates differ by {alignment:.4f} Å")
    mol_true_z = np.asarray(
        [gto.charge(mol.atom_pure_symbol(i)) for i in range(mol.natm)],
        dtype=np.int16,
    )
    if not np.array_equal(mol_true_z, system.qm_z.astype(np.int16)):
        raise ValueError(f"{system.system_id}: chk/model atomic numbers differ")

    coords_bohr_all, weights_all, grid_meta = _build_density_grid(
        mol,
        grid_level=grid_level,
        backend=grid_backend,
        device=grid_device,
    )
    coords_angs_all = coords_bohr_all * BOHR_TO_ANGS
    nearest = cKDTree(system.qm_coords_angs).query(
        coords_angs_all, k=1, workers=max(1, int(cpu_workers))
    )[0]
    keep = nearest < density_model.cutoff
    coords_bohr = coords_bohr_all[keep]
    coords_angs = coords_angs_all[keep]
    weights = weights_all[keep]
    nearest = nearest[keep]
    support = _compact_support(nearest, density_model.cutoff, taper_width_angs)
    rho = density_model.predict_density(system, coords_angs)
    raw_count = float(np.dot(rho * support, weights))
    if not np.isfinite(raw_count) or raw_count <= 0.0:
        raise FloatingPointError(f"invalid raw neural electron count {raw_count}")

    mode = str(model_mode).lower()
    dm_count = density_matrix_electron_count(mol, dm)
    effective_charges, removed_core = infer_ecp_consistent_nuclear_charges(
        system.qm_z, system.qm_charge, dm_count
    )
    if mode == "ecp_consistent":
        target = float(np.sum(effective_charges) - system.qm_charge)
    elif mode == "all_electron_reconstructed":
        target = float(np.sum(system.qm_z) - system.qm_charge)
    else:
        raise ValueError("unknown model mode")
    scale = target / raw_count
    electron_charges = rho * support * weights * scale
    if abs(float(np.sum(electron_charges)) - target) > 1.0e-8 * max(1.0, target):
        raise AssertionError("electron conservation failed after density rescaling")
    return DensityQuadrature(
        coords_bohr=coords_bohr,
        electron_source_charges=electron_charges,
        raw_rho_au=rho,
        weights_bohr3=weights,
        support_weight=support,
        raw_electron_count=raw_count,
        target_electron_count=target,
        conservation_scale=scale,
        grid_level=int(grid_level),
        grid_backend=str(grid_meta["grid_backend"]),
        grid_device=grid_meta["grid_device"],
        grid_visible_device_count=grid_meta["grid_visible_device_count"],
        grid_build_seconds=float(grid_meta["grid_build_seconds"]),
        grid_transfer_seconds=float(grid_meta["grid_transfer_seconds"]),
        grid_total_points=int(len(weights_all)),
        grid_kept_points=int(len(weights)),
        grid_alignment=int(grid_meta["grid_alignment"]),
        grid_sort_grids=bool(grid_meta["grid_sort_grids"]),
        model_mode=mode,
        cutoff_angs=density_model.cutoff,
        taper_width_angs=float(taper_width_angs),
        dm_reference_electron_count=dm_count,
        removed_ecp_core_electrons=float(removed_core),
        electron_count_source="chk_density_matrix",
        nuclear_charge_source="electron-count-inferred Def2-ECP effective charges",
    )


def neural_qm_polarized_potential(
    system: QMMMSystem,
    density_model: StrictDensityModel,
    points_angs: np.ndarray,
    *,
    model_mode: str,
    grid_level: int = 1,
    grid_backend: str = "cpu",
    grid_device: str | torch.device | None = None,
    taper_width_angs: float = 0.25,
    cpu_workers: int = 24,
    coulomb_backend: str = "cpu",
    coulomb_device: str | torch.device | None = None,
) -> NeuralQMPotential:
    """Reconstruct the polarized QM nuclear-minus-electron surface potential."""

    quadrature = build_density_quadrature(
        system,
        density_model,
        model_mode=model_mode,
        grid_level=grid_level,
        grid_backend=grid_backend,
        grid_device=grid_device,
        taper_width_angs=taper_width_angs,
        cpu_workers=cpu_workers,
    )
    mol, _ = load_chk_mol_dm(system.chk_path)
    mode = str(model_mode).lower()
    if mode == "ecp_consistent":
        nuclear_charges, _ = infer_ecp_consistent_nuclear_charges(
            system.qm_z,
            system.qm_charge,
            quadrature.dm_reference_electron_count,
        )
        nuclear_coords = system.qm_coords_angs * ANGS_TO_BOHR
    else:
        nuclear_charges = system.qm_z.astype(np.float64)
        nuclear_coords = system.qm_coords_angs * ANGS_TO_BOHR
    targets = np.asarray(points_angs, dtype=np.float64) * ANGS_TO_BOHR
    nuclear_started = time.perf_counter()
    nuclear = coulomb_potential(
        targets,
        nuclear_coords,
        nuclear_charges,
        workers=cpu_workers,
        target_chunk_size=128,
        backend=coulomb_backend,
        device=None if coulomb_device is None else str(coulomb_device),
    )
    nuclear_seconds = time.perf_counter() - nuclear_started
    electron_started = time.perf_counter()
    electron = coulomb_potential(
        targets,
        quadrature.coords_bohr,
        quadrature.electron_source_charges,
        workers=cpu_workers,
        target_chunk_size=16,
        backend=coulomb_backend,
        device=None if coulomb_device is None else str(coulomb_device),
    )
    electron_seconds = time.perf_counter() - electron_started
    values = nuclear - electron
    effective_nuclear = float(np.sum(nuclear_charges))
    return NeuralQMPotential(
        values_au=values,
        nuclear_au=nuclear,
        electron_au=electron,
        quadrature=quadrature,
        effective_nuclear_charge=effective_nuclear,
        net_qm_charge=effective_nuclear - quadrature.target_electron_count,
        coulomb_backend=str(coulomb_backend).strip().lower(),
        coulomb_device=(
            None
            if str(coulomb_backend).strip().lower() == "cpu"
            else "cuda:0"
        ),
        nuclear_coulomb_seconds=float(nuclear_seconds),
        electron_coulomb_seconds=float(electron_seconds),
        checkpoint_audit=density_model.audit,
    )
