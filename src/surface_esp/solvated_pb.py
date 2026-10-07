"""NN density -> implicit-solvent PB -> receptor SES solvated ESP.

This backend is the checkpoint-free production path for SBDD electrostatic
complementarity.  It uses the uploaded QM/MM geometry/charge metadata
(``qmmm_region.json`` plus full-structure CIF), not an AO density matrix, to
build an NN electron-density source.  The resulting source cloud is solved in a
protein-defined implicit-solvent dielectric and sampled on a fixed protein-only
MSMS SES patch.
"""

from __future__ import annotations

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
from .density_source import DensityQuadrature, StrictDensityModel, build_geometry_density_quadrature
from .electrostatics import ANGS_TO_BOHR, audited_effective_nuclear_charges
from .output import write_json, write_sample_table, write_surface_mesh_npz
from .pb import PBFieldResult, PBSpecification, save_pb_field_npz, solve_pb_from_sources, surface_fields_from_pb
from .ses import SurfacePatch, build_binding_surface
from .system_loader import QMMMSystem, SurfaceAtomSet, load_qmmm_system


@dataclass(frozen=True)
class SolvatedPBRequest:
    """Complete checkpoint-free NN-density PB request for one receptor."""

    system_dir: Path
    output_dir: Path
    deployment: DensityDeployment
    state: StateSpecification
    surface: SurfaceSpecification
    numerics: NumericalSpecification
    pb: PBSpecification


@dataclass(frozen=True)
class SolvatedPBResult:
    """Locations and metadata from one completed solvated-PB calculation."""

    system_id: str
    output_dir: Path
    metadata: dict[str, Any]
    sample_count: int


@dataclass(frozen=True)
class PBSourceBundle:
    """Source cloud passed to the PB solver."""

    source_coords_bohr: np.ndarray
    source_charges_e: np.ndarray
    nuclear_coords_bohr: np.ndarray
    nuclear_charges_e: np.ndarray
    mm_coords_bohr: np.ndarray
    mm_charges_e: np.ndarray
    electron_coords_bohr: np.ndarray
    electron_charges_e: np.ndarray
    quadrature: DensityQuadrature
    nuclear_charge_source: str
    removed_ecp_core_electrons: float
    build_seconds: float

    def as_metadata(self) -> dict[str, Any]:
        return {
            "source_total_charge_e": float(np.sum(self.source_charges_e)),
            "source_count": int(len(self.source_charges_e)),
            "nuclear_source_count": int(len(self.nuclear_charges_e)),
            "nuclear_total_charge_e": float(np.sum(self.nuclear_charges_e)),
            "mm_source_count": int(len(self.mm_charges_e)),
            "mm_total_charge_e": float(np.sum(self.mm_charges_e)),
            "electron_quadrature_count": int(len(self.electron_charges_e)),
            "electron_total_charge_e": float(np.sum(self.electron_charges_e)),
            "removed_ecp_core_electrons": float(self.removed_ecp_core_electrons),
            "nuclear_charge_source": self.nuclear_charge_source,
            "build_seconds": float(self.build_seconds),
        }


def _state_audit(system: QMMMSystem, atoms: SurfaceAtomSet, state: StateSpecification, *, cpu_workers: int) -> dict[str, Any]:
    """Validate the protein-only holo-anchored state without requiring chk."""

    if state.require_protein_system and not (
        system.system_id.endswith("_protein")
        or system.system_id.endswith(":protein:protein")
        or system.source_dir.name == "protein"
    ):
        raise ValueError(f"{system.system_id}: state requires a protein endpoint source system")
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
    radius = float(state.ligand_charge_exclusion_radius_angs)
    if atoms.ligand_reference_source == "fixed_selection_pocket_atoms":
        nearby = np.zeros((0,), dtype=bool)
        max_abs_charge = 0.0
        exclusion_note = (
            "skipped: CASF source has no ligand coordinates; fixed_selection "
            "pocket atoms are a surface-anchor only, not a ligand-exclusion zone"
        )
    elif len(system.mm_coords_angs):
        distance = cKDTree(atoms.ligand_coords_angs).query(
            system.mm_coords_angs, k=1, workers=max(1, int(cpu_workers))
        )[0]
        nearby = distance <= radius
        max_abs_charge = float(np.max(np.abs(system.mm_charges_e[nearby]))) if np.any(nearby) else 0.0
        exclusion_note = "checked"
    else:
        nearby = np.zeros((0,), dtype=bool)
        max_abs_charge = 0.0
        exclusion_note = "checked_no_mm_sources"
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
        "ligand_charge_exclusion_audit": exclusion_note,
        "chk_required": False,
        "result": "pass",
    }


def _surface_atoms_for_solvated_pb(system: QMMMSystem, receptor_selection: str) -> SurfaceAtomSet:
    """Return receptor atoms plus a fixed pocket anchor for patch selection.

    Older PLSurfaceStage1 strict-unbound systems have a full-CIF holo ligand
    that ``QMMMSystem.surface_atoms()`` can use as the ligand-facing anchor.
    The CASF protein source archive supplied for this task intentionally omits
    ligand coordinates from the protein endpoint; it does, however, retain the
    fixed pocket atom selection used to build the QM/MM subsystem.  In that
    case we use those pocket atoms as a geometry-only anchor.  This keeps the
    receptor SES protein-only and fixed across docking poses.
    """

    try:
        return system.surface_atoms(receptor_selection)
    except ValueError as exc:
        text = str(exc).lower()
        if "no ligand atoms" not in text:
            raise

    receptor_selection = str(receptor_selection).strip().lower()
    if receptor_selection != "protein_only":
        raise ValueError("solvated PB surface receptor_selection must be protein_only")
    full = system.full_structure
    groups = np.char.upper(np.char.strip(full.group_pdb.astype(str)))
    receptor = groups == "ATOM"
    fixed = system.manifest.get("fixed_selection") if isinstance(system.manifest.get("fixed_selection"), dict) else {}
    pocket_ids = fixed.get("poc_heavy_global_idx") or fixed.get("poc_all_global_idx") or []
    pocket = np.asarray(pocket_ids, dtype=np.int64)
    if pocket.size == 0:
        raise ValueError(
            f"{system.system_id}: no ligand anchor and no fixed_selection pocket atoms are available"
        )
    if int(pocket.min()) < 0 or int(pocket.max()) >= len(full.coords_angs):
        raise ValueError(f"{system.system_id}: fixed_selection pocket atom index is outside the full structure")
    return SurfaceAtomSet(
        receptor_coords_angs=np.ascontiguousarray(full.coords_angs[receptor]),
        receptor_z=np.ascontiguousarray(full.atomic_numbers[receptor]),
        receptor_elements=np.ascontiguousarray(full.elements[receptor]),
        ligand_coords_angs=np.ascontiguousarray(full.coords_angs[pocket]),
        ligand_z=np.ascontiguousarray(full.atomic_numbers[pocket]),
        receptor_selection=receptor_selection,
        semantics=(
            "SES of protein atoms only; the ligand-facing patch is selected by "
            "the qmmm_region fixed_selection pocket atoms because the CASF "
            "protein source package intentionally omits holo ligand coordinates."
        ),
        ligand_reference_source="fixed_selection_pocket_atoms",
    )


def _surface_metadata(patch: SurfacePatch, surface: SurfaceSpecification) -> dict[str, Any]:
    return {
        "definition": "receptor solvent-excluded/Connolly surface",
        "receptor_selection": surface.receptor_selection,
        "semantics": patch.surface_semantics,
        "ligand_reference_source": patch.ligand_reference_source,
        "probe_radius_angs": patch.mesh.probe_radius_angs,
        "msms_density": patch.mesh.density,
        "sample_spacing_angs": patch.sample_spacing_angs,
        "core_cutoff_angs": surface.core_cutoff_angs,
        "context_cutoff_angs": surface.context_cutoff_angs,
        "full_vertices": int(len(patch.mesh.vertices_angs)),
        "core_vertices": int(np.sum(patch.core_vertex_mask)),
        "context_vertices": int(np.sum(patch.context_vertex_mask)),
        "regular_samples": int(len(patch.sample_points_angs)),
        "regular_core_samples": int(np.sum(patch.sample_core_mask)),
        "regular_context_samples": int(np.sum(patch.sample_context_mask)),
        "msms_binary": patch.mesh.msms_binary,
        "msms_sha256": patch.mesh.msms_sha256,
    }


def _quadrature_metadata(quadrature: DensityQuadrature) -> dict[str, Any]:
    fields = {
        key: value
        for key, value in asdict(quadrature).items()
        if not isinstance(value, np.ndarray)
    }
    fields["grid_equivalence_rationale"] = (
        "The checkpoint-free NN path uses the same PySCF/GPU4PySCF Becke-grid "
        "contract as the vacuum surface-ESP backend: alignment=1 and "
        "sort_grids=False, but no AO density matrix or chk file is read."
    )
    return fields


def build_nn_pb_sources(
    system: QMMMSystem,
    model: StrictDensityModel,
    deployment: DensityDeployment,
    numerics: NumericalSpecification,
) -> PBSourceBundle:
    """Assemble nuclei + MM charges - NN electron density for PB."""

    started = time.perf_counter()
    grid_level = deployment.default_grid_level if numerics.grid_level is None else int(numerics.grid_level)
    quadrature = build_geometry_density_quadrature(
        system,
        model,
        model_mode=deployment.nuclear_treatment,
        grid_level=grid_level,
        grid_backend=numerics.grid_backend,
        grid_device=numerics.grid_device,
        taper_width_angs=numerics.taper_width_angs,
        cpu_workers=numerics.cpu_workers,
    )
    nuclear_charges, removed_core, nuclear_source = audited_effective_nuclear_charges(
        system.qm_z,
        model_mode=deployment.nuclear_treatment,
    )
    nuclear_coords_bohr = np.asarray(system.qm_coords_angs, dtype=np.float64) * ANGS_TO_BOHR
    mm_coords_bohr = np.asarray(system.mm_coords_angs, dtype=np.float64) * ANGS_TO_BOHR
    mm_charges = np.asarray(system.mm_charges_e, dtype=np.float64)
    electron_charges = -np.asarray(quadrature.electron_source_charges, dtype=np.float64)
    source_coords = np.concatenate(
        (nuclear_coords_bohr, mm_coords_bohr, quadrature.coords_bohr),
        axis=0,
    )
    source_charges = np.concatenate(
        (np.asarray(nuclear_charges, dtype=np.float64), mm_charges, electron_charges),
        axis=0,
    )
    if not np.all(np.isfinite(source_coords)) or not np.all(np.isfinite(source_charges)):
        raise FloatingPointError(f"{system.system_id}: nonfinite PB source coordinates/charges")
    return PBSourceBundle(
        source_coords_bohr=np.ascontiguousarray(source_coords, dtype=np.float64),
        source_charges_e=np.ascontiguousarray(source_charges, dtype=np.float64),
        nuclear_coords_bohr=np.ascontiguousarray(nuclear_coords_bohr, dtype=np.float64),
        nuclear_charges_e=np.ascontiguousarray(nuclear_charges, dtype=np.float64),
        mm_coords_bohr=np.ascontiguousarray(mm_coords_bohr, dtype=np.float64),
        mm_charges_e=np.ascontiguousarray(mm_charges, dtype=np.float64),
        electron_coords_bohr=np.ascontiguousarray(quadrature.coords_bohr, dtype=np.float64),
        electron_charges_e=np.ascontiguousarray(electron_charges, dtype=np.float64),
        quadrature=quadrature,
        nuclear_charge_source=nuclear_source,
        removed_ecp_core_electrons=float(removed_core),
        build_seconds=float(time.perf_counter() - started),
    )


def run_solvated_pb_surface_esp(
    request: SolvatedPBRequest,
    *,
    density_model: StrictDensityModel | None = None,
) -> SolvatedPBResult:
    """Run checkpoint-free NN-density PB and sample total solvated SES ESP."""

    if request.numerics.cpu_workers <= 0:
        raise ValueError("numerics.cpu_workers must be positive")
    started = time.perf_counter()
    system = load_qmmm_system(request.system_dir, require_chk=False)
    atoms = _surface_atoms_for_solvated_pb(system, request.surface.receptor_selection)
    state_audit = _state_audit(system, atoms, request.state, cpu_workers=request.numerics.cpu_workers)
    surface_started = time.perf_counter()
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
    surface_seconds = time.perf_counter() - surface_started
    model = density_model or StrictDensityModel(
        request.deployment.model_config_path,
        request.deployment.checkpoint_path,
        device=torch.device(request.numerics.device),
        probe_batch_size=request.numerics.probe_batch_size,
    )
    if model.config_path != request.deployment.model_config_path or model.checkpoint_path != request.deployment.checkpoint_path:
        raise ValueError("provided density_model does not match request deployment")
    source = build_nn_pb_sources(system, model, request.deployment, request.numerics)
    field = solve_pb_from_sources(
        source_coords_bohr=source.source_coords_bohr,
        source_charges_e=source.source_charges_e,
        receptor_coords_angs=atoms.receptor_coords_angs,
        receptor_elements=atoms.receptor_elements,
        sample_points_angs=patch.sample_points_angs,
        probe_radius_angs=request.surface.probe_radius_angs,
        spec=request.pb,
        cpu_workers=request.numerics.cpu_workers,
    )
    field_sample_started = time.perf_counter()
    fields = surface_fields_from_pb(
        field,
        sample_points_angs=patch.sample_points_angs,
        source_coords_bohr=source.source_coords_bohr,
        source_charges_e=source.source_charges_e,
        fmm_eps=request.pb.fmm_eps,
        compute_free_surface_fields=request.pb.compute_free_surface_fields,
    )
    surface_field_seconds = time.perf_counter() - field_sample_started
    output_dir = request.output_dir
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing solvated PB output: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{system.system_id}.pb.partial-", dir=output_dir.parent))
    try:
        write_surface_mesh_npz(temporary / "receptor_ses_patch.npz", patch)
        write_sample_table(temporary, patch, fields)
        save_pb_field_npz(temporary / "pb_field.npz", field)
        np.savez_compressed(
            temporary / "surface_fields.npz",
            **{name: np.asarray(values, dtype=np.float32) for name, values in fields.items()},
        )
        total_seconds = time.perf_counter() - started
        metadata: dict[str, Any] = {
            "schema": "plsurface-nn-density-solvated-pb-surface-esp-v1",
            "system_id": system.system_id,
            "source_dir": str(system.source_dir),
            "manifest_source": system.manifest_source,
            "chk_required": False,
            "chk_path_present": system.chk_path is not None,
            "deployment": request.deployment.as_metadata(),
            "state": {
                "specification": request.state.as_metadata(),
                "audit": state_audit,
            },
            "surface": _surface_metadata(patch, request.surface),
            "pb": {
                "specification": request.pb.as_metadata(),
                "field": field.as_metadata(),
                "semantics": (
                    "Finite-difference Poisson/linear-PB solve of the total protein source cloud: "
                    "effective QM nuclei + ORCA MM/charge-shift point charges - conserved NN "
                    "electron-density quadrature."
                ),
            },
            "source_bundle": source.as_metadata(),
            "density_quadrature": _quadrature_metadata(source.quadrature),
            "model": {
                "config_path": str(model.config_path),
                "checkpoint_path": str(model.checkpoint_path),
                "checkpoint_audit": asdict(model.audit),
            },
            "receptor_atoms": {
                "count": int(len(atoms.receptor_z)),
                "ligand_anchor_atoms": int(len(atoms.ligand_z)),
            },
            "field_semantics": {
                "phi_free": (
                    "homogeneous-vacuum Coulomb potential of the same total source cloud; "
                    "written only when pb.specification.compute_free_surface_fields is true"
                ),
                "phi_reaction": (
                    "PB total potential minus homogeneous-vacuum Coulomb potential; "
                    "written only when pb.specification.compute_free_surface_fields is true"
                ),
                "phi_solvated_total": "implicit-solvent PB potential sampled on receptor SES",
            },
            "units": {
                "au": "Hartree per elementary charge",
                "volt": "V",
                "kcal_mol_e": "kcal mol^-1 per +1 elementary test charge",
            },
            "timing": {
                "total_seconds": float(total_seconds),
                "surface_build_seconds": float(surface_seconds),
                "source_build_seconds": float(source.build_seconds),
                "pb_total_seconds": float(field.field_build_seconds),
                "surface_field_sample_seconds": float(surface_field_seconds),
            },
        }
        write_json(temporary / "metadata.json", metadata)
        temporary.replace(output_dir)
        return SolvatedPBResult(system.system_id, output_dir, metadata, int(len(patch.sample_points_angs)))
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
