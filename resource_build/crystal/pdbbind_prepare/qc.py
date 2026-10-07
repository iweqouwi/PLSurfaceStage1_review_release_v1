"""Quality checks for prepared Stage 1 AMBER inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


PROTEIN_RESIDUES = {
    "ALA", "ARG", "ASN", "ASP", "ASH", "CYS", "CYX", "CYM", "GLN", "GLU",
    "GLH", "GLY", "HIS", "HID", "HIE", "HIP", "ILE", "LEU", "LYS", "LYN",
    "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}


def amber_input_qc(
    top_path: str | Path,
    rst_path: str | Path,
    *,
    ligand_indices: Sequence[int] | None = None,
    max_ligand_protein_heavy_dist: float = 12.0,
) -> dict:
    """Inspect atom counts, residue classes, charges, and heavy-atom clashes."""

    try:
        import parmed as pmd  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("ParmEd is required for QC") from exc

    struct = pmd.load_file(str(top_path), xyz=str(rst_path))
    coords = np.asarray([[a.xx, a.xy, a.xz] for a in struct.atoms], dtype=np.float64)
    z = np.asarray([int(getattr(a, "atomic_number", 0) or 0) for a in struct.atoms])
    resnames = np.asarray([a.residue.name.strip().upper() for a in struct.atoms], dtype=object)
    charges = np.asarray([float(a.charge) for a in struct.atoms], dtype=np.float64)
    if ligand_indices is not None:
        ligand = np.zeros(len(struct.atoms), dtype=bool)
        idx = np.asarray([int(i) for i in ligand_indices], dtype=np.int64)
        if len(idx) == 0:
            raise ValueError("Explicit ligand_indices is empty")
        if np.any(idx < 0) or np.any(idx >= len(struct.atoms)):
            raise ValueError(
                f"Explicit ligand_indices out of range for {top_path}: "
                f"min={idx.min()} max={idx.max()} natom={len(struct.atoms)}"
            )
        ligand[idx] = True
        selection_source = "explicit_ligand_indices"
    else:
        ligand = ~np.isin(resnames, sorted(PROTEIN_RESIDUES))
        selection_source = "fallback_nonprotein_residue"
    protein = np.isin(resnames, sorted(PROTEIN_RESIDUES)) & ~ligand
    heavy = z > 1

    clash_count = 0
    min_lig_prot_dist = None
    lig_idx = np.where(ligand & heavy)[0]
    prot_idx = np.where(protein & heavy)[0]
    if len(lig_idx) and len(prot_idx):
        lig_xyz = coords[lig_idx]
        prot_xyz = coords[prot_idx]
        for start in range(0, len(lig_xyz), 256):
            d = np.linalg.norm(lig_xyz[start:start + 256, None, :] - prot_xyz[None, :, :], axis=-1)
            local_min = float(d.min())
            min_lig_prot_dist = local_min if min_lig_prot_dist is None else min(min_lig_prot_dist, local_min)
            clash_count += int(np.sum(d < 1.2))

    status = "pass"
    warnings: list[str] = []
    if len(lig_idx) == 0:
        status = "fail"
        warnings.append("no_ligand_heavy_atoms")
    if len(prot_idx) == 0:
        status = "fail"
        warnings.append("no_protein_heavy_atoms")
    if min_lig_prot_dist is None and status == "pass":
        status = "fail"
        warnings.append("no_ligand_protein_heavy_atom_distance")
    if (
        min_lig_prot_dist is not None
        and min_lig_prot_dist > float(max_ligand_protein_heavy_dist)
        and status == "pass"
    ):
        status = "fail"
        warnings.append("ligand_too_far_from_protein")
    if clash_count > 0 and status == "pass":
        status = "warn"
        warnings.append("ligand_protein_heavy_atom_clashes")

    return {
        "status": status,
        "warnings": warnings,
        "ligand_selection_source": selection_source,
        "explicit_ligand_index_count": int(np.sum(ligand)) if ligand_indices is not None else 0,
        "num_atoms": len(struct.atoms),
        "num_protein_atoms": int(np.sum(protein)),
        "num_ligand_atoms": int(np.sum(ligand)),
        "num_protein_heavy_atoms": int(len(prot_idx)),
        "num_ligand_heavy_atoms": int(len(lig_idx)),
        "total_charge": float(charges.sum()),
        "protein_charge": float(charges[protein].sum()),
        "ligand_charge": float(charges[ligand].sum()),
        "min_ligand_protein_heavy_dist": min_lig_prot_dist,
        "ligand_protein_clash_count_lt_1p2A": int(clash_count),
    }
