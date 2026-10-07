"""Single-system SES electrostatic-potential workflow.

The public entry point accepts one explicit request object.  Deployment,
physical-state, and surface semantics are data in that request; they never
choose a directory hierarchy or a model-letter-specific execution branch.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from .contracts import SurfaceESPRequest
from .density_source import NeuralQMPotential, StrictDensityModel, neural_qm_polarized_potential
from .electrostatics import (
    ANGS_TO_BOHR,
    AU_TO_KCAL_MOL_PER_E,
    AU_TO_VOLT,
    compose_components,
    coulomb_potential,
    embedding_potential,
    exact_qm_polarized_potential,
    infer_ecp_consistent_nuclear_charges,
)
from .output import finite_metrics, write_json, write_sample_table, write_surface_mesh_npz
from .ses import SurfacePatch, build_binding_surface
from .system_loader import QMMMSystem, SurfaceAtomSet, load_qmmm_system


@dataclass(frozen=True)
class SurfaceESPResult:
    """Locations and provenance of one completed single-system calculation."""

    system_id: str
    output_dir: Path
    metadata: dict[str, Any]
    state_audit: dict[str, Any]


def _nuclear_treatment_semantics(treatment: str) -> str:
    if treatment == "ecp_consistent":
        return (
            "For ECP-treated elements, both nuclear charge and electron density "
            "follow the effective-core Hamiltonian. For ordinary non-ECP atoms "
            "this is the usual all-electron potential."
        )
    return (
        "Full nuclear Z plus a method-matched approximate iodine core-density "
        "add-back. This is an all-electron reconstruction, not an independently "
        "computed all-electron QM reference."
    )


def _component_semantics() -> dict[str, str]:
    return {
        "esp_qm_polarized": (
            "Potential of QM nuclei minus the neural electron density. The QM "
            "density was optimized/predicted in the MM plus charge-shift embedding "
            "field, so this is a polarized-QM contribution, not an unpolarized QM "
            "potential and not a potential of the MM region."
        ),
        "esp_embedding": (
            "Potential of the exact point-charge cloud seen by ORCA: real MM "
            "charges plus charge-shift virtual charges."
        ),
        "esp_qmmm_total": "Sum of esp_qm_polarized and esp_embedding.",
    }


_GRID_EQUIVALENCE_RATIONALE = (
    "alignment=1 disables backend-specific grid padding and sort_grids=False "
    "preserves the common pre-sort Becke-grid order. PySCF and GPU4PySCF "
    "therefore produce bitwise-identical coordinates; Becke-weight reduction "
    "can differ only by audited floating-point summation noise."
)


def _quadrature_metadata(neural: NeuralQMPotential) -> dict[str, Any]:
    """Return scalar quadrature provenance without copying large arrays."""

    metadata = {
        item.name: getattr(neural.quadrature, item.name)
        for item in fields(neural.quadrature)
        if not isinstance(getattr(neural.quadrature, item.name), np.ndarray)
    }
    metadata["grid_equivalence_rationale"] = _GRID_EQUIVALENCE_RATIONALE
    return metadata


def _unit_fields(prefix: str, values_au: np.ndarray) -> dict[str, np.ndarray]:
    return {
        f"{prefix}_au": values_au,
        f"{prefix}_volt": values_au * AU_TO_VOLT,
        f"{prefix}_kcal_mol_e": values_au * AU_TO_KCAL_MOL_PER_E,
    }


def _far_field_audit(
    system: QMMMSystem,
    neural: NeuralQMPotential,
    *,
    workers: int,
    coulomb_backend: str = "cpu",
    coulomb_device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Check the numerical far field against the conserved net charge Q/r."""

    charge = float(neural.net_qm_charge)
    backend = str(coulomb_backend).strip().lower()
    device = None if backend == "cpu" else "cuda:0"
    if abs(charge) < 1.0e-8:
        return {
            "net_qm_charge_e": charge,
            "test": "Q/r monopole test omitted for a neutral QM subsystem",
            "coulomb_backend": backend,
            "coulomb_device": device,
        }
    center_bohr = np.mean(system.qm_coords_angs, axis=0) * ANGS_TO_BOHR
    radius_angs = 60.0
    axes = np.vstack((np.eye(3), -np.eye(3)))
    targets = center_bohr + axes * radius_angs * ANGS_TO_BOHR
    if neural.quadrature.model_mode == "ecp_consistent":
        nuclear_charges, _ = infer_ecp_consistent_nuclear_charges(
            system.qm_z,
            system.qm_charge,
            neural.quadrature.dm_reference_electron_count,
        )
    else:
        nuclear_charges = system.qm_z.astype(np.float64)
    potential = coulomb_potential(
        targets,
        system.qm_coords_angs * ANGS_TO_BOHR,
        nuclear_charges,
        workers=workers,
        target_chunk_size=6,
        backend=coulomb_backend,
        device=None if coulomb_device is None else str(coulomb_device),
    ) - coulomb_potential(
        targets,
        neural.quadrature.coords_bohr,
        neural.quadrature.electron_source_charges,
        workers=workers,
        target_chunk_size=6,
        backend=coulomb_backend,
        device=None if coulomb_device is None else str(coulomb_device),
    )
    expected = charge / (radius_angs * ANGS_TO_BOHR)
    relative = (potential - expected) / expected
    return {
        "net_qm_charge_e": charge,
        "radius_angs": radius_angs,
        "expected_monopole_au": expected,
        "potential_au": potential.tolist(),
        "relative_error": relative.tolist(),
        "max_abs_relative_error": float(np.max(np.abs(relative))),
        "coulomb_backend": backend,
        "coulomb_device": device,
    }


def _reference_subset_indices(patches: list[SurfacePatch], maximum: int | None) -> np.ndarray:
    """Select deterministic core/context points from every supplied patch."""

    total = sum(len(patch.sample_points_angs) for patch in patches)
    if maximum is None or int(maximum) >= total:
        return np.arange(total, dtype=np.int64)
    maximum = int(maximum)
    if maximum <= 0:
        raise ValueError("exact_max_points must be positive")
    groups: list[np.ndarray] = []
    offset = 0
    for patch in patches:
        local = np.arange(len(patch.sample_points_angs), dtype=np.int64)
        core = local[patch.sample_core_mask] + offset
        outer = local[~patch.sample_core_mask] + offset
        if core.size:
            groups.append(core)
        if outer.size:
            groups.append(outer)
        offset += len(local)
    sizes = np.asarray([len(group) for group in groups], dtype=int)
    allocation = np.zeros(len(groups), dtype=int)
    if maximum < len(groups):
        allocation[np.argsort(-sizes)[:maximum]] = 1
    else:
        allocation[:] = 1
        remaining = maximum - len(groups)
        while remaining:
            progressed = False
            for chosen_group in range(len(groups)):
                if allocation[chosen_group] >= sizes[chosen_group]:
                    continue
                allocation[chosen_group] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
            if not progressed:
                break
    chosen = [
        group[np.linspace(0, len(group) - 1, int(count), dtype=int)]
        for group, count in zip(groups, allocation)
        if count
    ]
    return np.unique(np.concatenate(chosen)).astype(np.int64)


def _reference_rate_indices(
    patches: list[SurfacePatch], *, core_rate: float, ctx_rate: float
) -> np.ndarray:
    """Deterministically retain a requested fraction of each core/context stratum."""

    rates = {"core": float(core_rate), "context": float(ctx_rate)}
    if any(not 0.0 < value <= 1.0 for value in rates.values()):
        raise ValueError("exact core/context rates must lie in (0, 1]")
    chosen: list[np.ndarray] = []
    offset = 0
    for patch in patches:
        local = np.arange(len(patch.sample_points_angs), dtype=np.int64)
        for name, mask in (("core", patch.sample_core_mask), ("context", ~patch.sample_core_mask)):
            group = local[np.asarray(mask, dtype=bool)] + offset
            if not group.size:
                continue
            count = max(1, int(np.ceil(len(group) * rates[name])))
            chosen.append(
                group if count >= len(group) else group[np.linspace(0, len(group) - 1, count, dtype=int)]
            )
        offset += len(local)
    if not chosen:
        raise ValueError("surface has no core or context samples for exact reference")
    return np.unique(np.concatenate(chosen)).astype(np.int64)


def _reference_indices(patch: SurfacePatch, request: SurfaceESPRequest) -> tuple[np.ndarray, dict[str, Any]]:
    indices = _reference_rate_indices(
        [patch],
        core_rate=request.reference.core_rate,
        ctx_rate=request.reference.context_rate,
    )
    return indices, {
        "mode": "deterministic_core_context_rate",
        "core_rate": request.reference.core_rate,
        "context_rate": request.reference.context_rate,
    }


def _assert_density_model_deployment(model: StrictDensityModel, request: SurfaceESPRequest) -> None:
    """Reject a cached model whose density-critical artifacts differ from the request."""

    if model.config_path != request.deployment.model_config_path or model.checkpoint_path != request.deployment.checkpoint_path:
        raise ValueError("provided density_model does not match request deployment")


def _state_audit(system: QMMMSystem, atoms: SurfaceAtomSet, request: SurfaceESPRequest) -> dict[str, Any]:
    """Prove that the loaded system obeys the request's explicit state policy."""

    state = request.state
    if state.require_protein_system and not system.system_id.endswith("_protein"):
        raise ValueError(f"{system.system_id}: state requires a *_protein source system")
    qm_real_atoms = int(np.sum(~np.asarray(system.link_atom_mask, dtype=bool)))
    if state.qm_real_atoms_min is not None and not state.qm_real_atoms_min <= qm_real_atoms <= state.qm_real_atoms_max:
        raise ValueError(
            f"{system.system_id}: state requires {state.qm_real_atoms_min}–{state.qm_real_atoms_max} "
            f"QM real atoms, got {qm_real_atoms}"
        )
    qm_ligand_real_atoms = int(np.sum(system.ligand_local_mask))
    if state.require_no_qm_ligand and qm_ligand_real_atoms:
        raise ValueError(f"{system.system_id}: state forbids QM ligand atoms")
    if atoms.ligand_reference_source != state.ligand_anchor_source:
        raise ValueError(
            f"{system.system_id}: ligand anchor is {atoms.ligand_reference_source!r}, "
            f"expected {state.ligand_anchor_source!r}"
        )
    radius = state.ligand_charge_exclusion_radius_angs
    if len(system.mm_coords_angs):
        distance = cKDTree(atoms.ligand_coords_angs).query(
            system.mm_coords_angs, k=1, workers=max(1, int(request.numerics.cpu_workers))
        )[0]
        nearby = distance <= radius
        max_abs_charge = float(np.max(np.abs(system.mm_charges_e[nearby]))) if np.any(nearby) else 0.0
    else:
        nearby = np.zeros((0,), dtype=bool)
        max_abs_charge = 0.0
    if max_abs_charge > 1.0e-8:
        raise ValueError(
            f"{system.system_id}: nonzero MM/charge-shift source lies within {radius:.2f} Å "
            f"of the ligand anchor (max |q|={max_abs_charge:.3g} e)"
        )
    return {
        "state_name": state.name,
        "qm_real_atoms": qm_real_atoms,
        "qm_ligand_real_atoms": qm_ligand_real_atoms,
        "ligand_reference_source": atoms.ligand_reference_source,
        "ligand_anchor_atoms": int(len(atoms.ligand_z)),
        "ligand_charge_exclusion_radius_angs": radius,
        "mm_points_within_ligand_exclusion_radius": int(np.sum(nearby)),
        "max_abs_mm_charge_within_ligand_exclusion_radius_e": max_abs_charge,
        "result": "pass",
    }


def _output_surface_metadata(patch: SurfacePatch, request: SurfaceESPRequest) -> dict[str, Any]:
    return {
        "definition": "receptor solvent-excluded/Connolly surface",
        "receptor_selection": request.surface.receptor_selection,
        "semantics": patch.surface_semantics,
        "ligand_reference_source": patch.ligand_reference_source,
        "probe_radius_angs": patch.mesh.probe_radius_angs,
        "msms_density": patch.mesh.density,
        "sample_spacing_angs": patch.sample_spacing_angs,
        "core_cutoff_angs": request.surface.core_cutoff_angs,
        "context_cutoff_angs": request.surface.context_cutoff_angs,
        "full_vertices": len(patch.mesh.vertices_angs),
        "core_vertices": int(np.sum(patch.core_vertex_mask)),
        "context_vertices": int(np.sum(patch.context_vertex_mask)),
        "regular_samples": len(patch.sample_points_angs),
        "msms_binary": patch.mesh.msms_binary,
        "msms_sha256": patch.mesh.msms_sha256,
    }


def _write_result(
    *,
    request: SurfaceESPRequest,
    system: QMMMSystem,
    patch: SurfacePatch,
    qm: np.ndarray,
    embedding: np.ndarray,
    total: np.ndarray,
    exact: np.ndarray | None,
    exact_meta: dict[str, Any] | None,
    neural: NeuralQMPotential,
    embedding_seconds: float,
    far_field: dict[str, Any],
    state_audit: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    """Write a completed system atomically; partial directories never become results."""

    output_dir = request.output_dir
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing surface ESP output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{system.system_id}.partial-", dir=output_dir.parent))
    try:
        write_surface_mesh_npz(temporary / "receptor_ses_patch.npz", patch)
        fields: dict[str, np.ndarray] = {}
        fields.update(_unit_fields("esp_qm_polarized", qm))
        fields.update(_unit_fields("esp_embedding", embedding))
        fields.update(_unit_fields("esp_qmmm_total", total))
        validation = None
        if exact is not None:
            exact_total = exact + embedding
            fields.update(_unit_fields("reference_esp_qm_polarized", exact))
            fields.update(_unit_fields("reference_esp_qmmm_total", exact_total))
            fields.update(_unit_fields("error_esp_qm_polarized", qm - exact))
            validation = finite_metrics(qm, exact)
        write_sample_table(temporary, patch, fields)
        metadata: dict[str, Any] = {
            "schema": "plsurface-surface-esp-v2",
            "system_id": system.system_id,
            "source_dir": str(system.source_dir),
            "manifest_source": system.manifest_source,
            "deployment": request.deployment.as_metadata(),
            "nuclear_treatment_semantics": _nuclear_treatment_semantics(request.deployment.nuclear_treatment),
            "state": {
                "specification": request.state.as_metadata(),
                "audit": state_audit,
            },
            "surface": _output_surface_metadata(patch, request),
            "field_semantics": _component_semantics(),
            "embedding_sources": {
                "point_count": len(system.mm_charges_e),
                "net_charge_e": float(np.sum(system.mm_charges_e)),
                "definition": "real MM plus charge-shift virtual charges seen by ORCA",
                "potential_backend": str(request.numerics.coulomb_backend).strip().lower(),
                "potential_device": None if str(request.numerics.coulomb_backend).strip().lower() == "cpu" else "cuda:0",
                "potential_compute_seconds": float(embedding_seconds),
            },
            "units": {
                "au": "Hartree per elementary charge",
                "volt": "V",
                "kcal_mol_e": "kcal mol^-1 per +1 elementary test charge",
            },
            "density_quadrature": _quadrature_metadata(neural),
            "neural_coulomb": {
                "backend": neural.coulomb_backend,
                "device": neural.coulomb_device,
                "precision": "float64",
                "nuclear_compute_seconds": neural.nuclear_coulomb_seconds,
                "electron_compute_seconds": neural.electron_coulomb_seconds,
            },
            "checkpoint_audit": asdict(neural.checkpoint_audit),
            "far_field_audit": far_field,
            "reference": exact_meta,
            "validation": validation,
        }
        write_json(temporary / "metadata.json", metadata)
        temporary.replace(output_dir)
        return output_dir, metadata
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def run_surface_esp(
    request: SurfaceESPRequest,
    *,
    density_model: StrictDensityModel | None = None,
) -> SurfaceESPResult:
    """Compute and save one explicit system/state/surface request.

    This is the sole production calculation API.  It does not infer a model
    family, state, surface variant, or output path from any short identifier.
    """

    if request.numerics.cpu_workers <= 0:
        raise ValueError("numerics.cpu_workers must be positive")
    system = load_qmmm_system(request.system_dir)
    atoms = system.surface_atoms(request.surface.receptor_selection)
    state_audit = _state_audit(system, atoms, request)
    patch = build_binding_surface(
        atoms,
        msms_binary=request.numerics.msms_binary,
        probe_radius_angs=request.surface.probe_radius_angs,
        density=request.surface.msms_density,
        core_cutoff_angs=request.surface.core_cutoff_angs,
        context_cutoff_angs=request.surface.context_cutoff_angs,
        sample_spacing_angs=request.surface.sample_spacing_angs,
        workers=request.numerics.cpu_workers,
    )
    model = density_model or StrictDensityModel(
        request.deployment.model_config_path,
        request.deployment.checkpoint_path,
        device=torch.device(request.numerics.device),
        probe_batch_size=request.numerics.probe_batch_size,
    )
    _assert_density_model_deployment(model, request)
    grid_level = request.deployment.default_grid_level if request.numerics.grid_level is None else request.numerics.grid_level
    points = patch.sample_points_angs
    neural = neural_qm_polarized_potential(
        system,
        model,
        points,
        model_mode=request.deployment.nuclear_treatment,
        grid_level=grid_level,
        grid_backend=request.numerics.grid_backend,
        grid_device=request.numerics.grid_device,
        taper_width_angs=request.numerics.taper_width_angs,
        cpu_workers=request.numerics.cpu_workers,
        coulomb_backend=request.numerics.coulomb_backend,
        coulomb_device=request.numerics.coulomb_device,
    )
    started = time.perf_counter()
    embedding = embedding_potential(
        points,
        system.mm_coords_angs,
        system.mm_charges_e,
        workers=request.numerics.cpu_workers,
        backend=request.numerics.coulomb_backend,
        device=request.numerics.coulomb_device,
    )
    embedding_seconds = time.perf_counter() - started
    components = compose_components(neural.values_au, embedding)

    exact: np.ndarray | None = None
    exact_meta: dict[str, Any] | None = None
    if request.reference.enabled:
        if request.deployment.nuclear_treatment != "ecp_consistent":
            raise ValueError("an exact chk reference requires an ecp_consistent density deployment")
        reference_indices, selection = _reference_indices(patch, request)
        exact_values, exact_meta = exact_qm_polarized_potential(
            system.chk_path,
            points[reference_indices],
            workers=request.numerics.cpu_workers,
            atomic_numbers=system.qm_z,
            qm_charge=system.qm_charge,
            backend=request.reference.backend,
            device=request.reference.device,
            point_batch_size=request.reference.point_batch_size,
        )
        exact = np.full((len(points),), np.nan, dtype=np.float64)
        exact[reference_indices] = exact_values
        exact_meta["surface_reference_points"] = int(len(reference_indices))
        exact_meta["surface_total_points"] = int(len(points))
        exact_meta["surface_reference_selection"] = selection

    far_field = _far_field_audit(
        system,
        neural,
        workers=request.numerics.cpu_workers,
        coulomb_backend=request.numerics.coulomb_backend,
        coulomb_device=request.numerics.coulomb_device,
    )
    output_dir, metadata = _write_result(
        request=request,
        system=system,
        patch=patch,
        qm=components.esp_qm_polarized_au,
        embedding=components.esp_embedding_au,
        total=components.esp_qmmm_total_au,
        exact=exact,
        exact_meta=exact_meta,
        neural=neural,
        embedding_seconds=embedding_seconds,
        far_field=far_field,
        state_audit=state_audit,
    )
    return SurfaceESPResult(system.system_id, output_dir, metadata, state_audit)
