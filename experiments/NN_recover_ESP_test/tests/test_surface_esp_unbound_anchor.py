"""Contracts for ligand anchors in protein-only surface-ESP systems."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.surface_esp.system_loader import QMMMSystem, StructureAtoms
from src.surface_esp.contracts import (DensityDeployment, NumericalSpecification, ReferenceSpecification, StateSpecification, SurfaceESPRequest, SurfaceSpecification)
from src.surface_esp.pipeline import _reference_rate_indices, _state_audit


def _protein_only_system(*, ligand_residue_ids: tuple[str, ...] = ("215",)) -> QMMMSystem:
    protein_coords = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )
    ligand_coords = np.asarray(
        [[3.0 + i, 0.0, 0.0] for i in range(len(ligand_residue_ids))], dtype=np.float64
    )
    full = StructureAtoms(
        coords_angs=np.concatenate((protein_coords, ligand_coords), axis=0),
        atomic_numbers=np.asarray([6, 7, 8] + [6] * len(ligand_residue_ids), dtype=np.int16),
        elements=np.asarray(["C", "N", "O"] + ["C"] * len(ligand_residue_ids)),
        group_pdb=np.asarray(["ATOM", "ATOM", "ATOM"] + ["HETATM"] * len(ligand_residue_ids)),
        residue_names=np.asarray(["ALA", "ALA", "ALA"] + ["MOL"] * len(ligand_residue_ids)),
        residue_ids=np.asarray(["1", "1", "1"] + list(ligand_residue_ids)),
    )
    return QMMMSystem(
        system_id="synthetic_1_3_protein",
        source_dir=Path("/tmp/synthetic_1_3_protein"),
        manifest={},
        manifest_source="test",
        qm_coords_angs=protein_coords,
        qm_z=np.asarray([6, 7, 8], dtype=np.int16),
        fragment_mask=np.ones(3, dtype=np.uint8),
        link_atom_mask=np.zeros(3, dtype=np.uint8),
        atom_role=np.zeros(3, dtype=np.uint8),
        mm_coords_angs=np.empty((0, 3), dtype=np.float64),
        mm_charges_e=np.empty((0,), dtype=np.float64),
        qm_charge=0,
        multiplicity=1,
        chk_path=Path("/tmp/synthetic.chk"),
        full_structure=full,
        qm_real_global_idx=np.asarray([0, 1, 2], dtype=np.int64),
    )


def test_protein_only_surface_uses_cif_holo_ligand_as_geometry_anchor() -> None:
    system = _protein_only_system()
    atoms = system.surface_atoms("protein_only")

    assert atoms.ligand_reference_source == "cif_holo_reference_ligand"
    np.testing.assert_allclose(atoms.ligand_coords_angs, [[3.0, 0.0, 0.0]])
    np.testing.assert_array_equal(atoms.receptor_z, [6, 7, 8])
    assert "geometry-only reference" in atoms.semantics
    # The fallback must not mutate the protein QM role definition.
    assert not np.any(system.ligand_local_mask)


def test_protein_only_surface_rejects_ambiguous_cif_ligand_components() -> None:
    system = _protein_only_system(ligand_residue_ids=("215", "216"))
    with pytest.raises(ValueError, match="ambiguous CIF holo-ligand reference"):
        system.surface_atoms("protein_only")


def _strict_request(tmp_path: Path) -> SurfaceESPRequest:
    deployment = DensityDeployment(
        name="test", method="test", checkpoint_path=tmp_path / "model.pt",
        model_config_path=tmp_path / "config.yaml", nuclear_treatment="ecp_consistent",
        default_grid_level=1, source_path=tmp_path / "deployment.yaml",
    )
    return SurfaceESPRequest(
        system_dir=tmp_path, output_dir=tmp_path / "output", deployment=deployment,
        state=StateSpecification(
            "protein_only_holo_anchored", "test", True, True,
            "cif_holo_reference_ligand", 0.25, None, None,
        ),
        surface=SurfaceSpecification("protein_only", 1.5, 3.0, 5.0, 8.0, 1.0),
        numerics=NumericalSpecification(device="cpu", cpu_workers=1),
        reference=ReferenceSpecification(enabled=False),
    )


def test_state_audit_rejects_residual_ligand_charge(tmp_path: Path) -> None:
    system = _protein_only_system()
    request = _strict_request(tmp_path)
    assert _state_audit(system, system.surface_atoms("protein_only"), request)["result"] == "pass"
    charged = replace(system, mm_coords_angs=np.asarray([[3.0, 0.0, 0.0]]), mm_charges_e=np.asarray([0.1]))
    with pytest.raises(ValueError, match="nonzero MM/charge-shift source"):
        _state_audit(charged, charged.surface_atoms("protein_only"), request)


def test_reference_rate_indices_preserve_core_and_context_coverage() -> None:
    patch = type(
        "Patch",
        (),
        {
            "sample_points_angs": np.zeros((10, 3)),
            "sample_core_mask": np.asarray([True] * 4 + [False] * 6),
        },
    )()
    chosen = _reference_rate_indices([patch], core_rate=0.5, ctx_rate=0.2)
    assert sum(chosen < 4) == 2
    assert sum(chosen >= 4) == 2  # ceil(0.2 * 6)
    np.testing.assert_array_equal(
        _reference_rate_indices([patch], core_rate=1.0, ctx_rate=1.0), np.arange(10)
    )
