"""QM/MM atom selection for prepared PDBbind AMBER systems."""

from __future__ import annotations

from typing import Dict, List, Set

import numpy as np

from .amber_topology import (
    AmberSystem,
    heavy_atom_mask,
    protein_mask,
    resolve_ligand_mask,
)

DISULFIDE_RESNAMES = {"CYS", "CYX", "CYM"}


def build_bond_neighbors(system: AmberSystem) -> List[Set[int]]:
    """Build AMBER bond-neighbor sets."""
    bonds = system.bonds
    if bonds is None or len(bonds) == 0:
        raise ValueError("AMBER bond topology is unavailable; cannot cut QM region safely")
    neighbors: List[Set[int]] = [set() for _ in range(system.num_atoms)]
    for a_raw, b_raw in np.asarray(bonds, dtype=np.int64):
        a = int(a_raw)
        b = int(b_raw)
        if 0 <= a < system.num_atoms and 0 <= b < system.num_atoms and a != b:
            neighbors[a].add(b)
            neighbors[b].add(a)
    return neighbors


def _atom_name(system: AmberSystem, idx: int) -> str:
    return str(system.atom_names[idx]).strip().upper()


def _res_name(system: AmberSystem, idx: int) -> str:
    return str(system.residue_names[idx]).strip().upper()


def _is_oxygen(system: AmberSystem, idx: int) -> bool:
    return int(system.atomic_numbers[idx]) == 8 or _atom_name(system, idx).startswith("O")


def _is_disulfide_sg_pair(system: AmberSystem, a: int, b: int) -> bool:
    return (
        _atom_name(system, a) == "SG"
        and _atom_name(system, b) == "SG"
        and _res_name(system, a) in DISULFIDE_RESNAMES
        and _res_name(system, b) in DISULFIDE_RESNAMES
    )


def choose_qm_mm(
    system: AmberSystem,
    pocket_cutoff: float,
    pocket_selection: str = "ca_c_cut",
    ligand_global_indices: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """Split AMBER atoms into ligand plus protein pocket QM and MM."""
    lig_mask, ligand_selection_source = resolve_ligand_mask(system, ligand_global_indices)
    prot_mask = protein_mask(system) & ~lig_mask
    heavy = heavy_atom_mask(system)
    if not np.any(lig_mask):
        raise ValueError("No ligand atoms detected")
    if not np.any(prot_mask):
        raise ValueError("No protein atoms detected")

    neighbors = build_bond_neighbors(system)
    lig_heavy_idx = np.where(lig_mask & heavy)[0]
    prot_heavy_idx = np.where(prot_mask & heavy)[0]
    lig_heavy_pos = system.coords[lig_heavy_idx]
    prot_heavy_pos = system.coords[prot_heavy_idx]

    pocket_heavy_global: list[int] = []
    for idx, pos in zip(prot_heavy_idx, prot_heavy_pos):
        if np.min(np.linalg.norm(lig_heavy_pos - pos[None, :], axis=1)) <= pocket_cutoff:
            pocket_heavy_global.append(int(idx))
    if not pocket_heavy_global:
        raise ValueError("No pocket heavy atoms detected")

    pocket_resids = set(int(system.residue_ids[i]) for i in pocket_heavy_global)
    prot_atom_indices = np.where(prot_mask)[0]
    pocket_atom_set = {
        int(i)
        for i in prot_atom_indices
        if int(system.residue_ids[int(i)]) in pocket_resids
    }
    selection_key = str(pocket_selection or "ca_c_cut").lower()

    if selection_key in {"ehign_byres", "byres", "ehign", "pymol_byres"}:
        pocket_atom_set = {i for i in pocket_atom_set if prot_mask[i]}
        selection_source = "ehign_byres_lig_around_5_heavy"
    else:
        while True:
            added = False
            for atom_idx in prot_atom_indices:
                atom_idx = int(atom_idx)
                if int(system.residue_ids[atom_idx]) not in pocket_resids:
                    continue
                if _atom_name(system, atom_idx) != "SG" or _res_name(system, atom_idx) not in DISULFIDE_RESNAMES:
                    continue
                for partner in neighbors[atom_idx]:
                    if (
                        prot_mask[partner]
                        and _is_disulfide_sg_pair(system, atom_idx, partner)
                        and int(system.residue_ids[partner]) not in pocket_resids
                    ):
                        pocket_resids.add(int(system.residue_ids[partner]))
                        added = True
            if not added:
                break

        pocket_atom_set = {
            int(i)
            for i in prot_atom_indices
            if int(system.residue_ids[int(i)]) in pocket_resids
        }
        atoms_to_remove: Set[int] = set()
        atoms_to_add: Set[int] = set()
        for atom_idx in list(pocket_atom_set):
            name = _atom_name(system, atom_idx)
            if name == "C":
                cuts_to_external_n = any(
                    _atom_name(system, partner) == "N" and partner not in pocket_atom_set
                    for partner in neighbors[atom_idx]
                )
                if cuts_to_external_n:
                    atoms_to_remove.add(atom_idx)
                    for partner in neighbors[atom_idx]:
                        if _is_oxygen(system, partner):
                            atoms_to_remove.add(partner)

            if name == "N":
                for partner in neighbors[atom_idx]:
                    if (
                        prot_mask[partner]
                        and _atom_name(system, partner) == "C"
                        and partner not in pocket_atom_set
                    ):
                        atoms_to_add.add(partner)
                        for c_partner in neighbors[partner]:
                            if prot_mask[c_partner] and _is_oxygen(system, c_partner):
                                atoms_to_add.add(c_partner)

        pocket_atom_set.update(int(i) for i in atoms_to_add if prot_mask[int(i)])
        pocket_atom_set.difference_update(atoms_to_remove)
        pocket_atom_set = {i for i in pocket_atom_set if prot_mask[i]}

        for atom_idx in pocket_atom_set:
            for partner in neighbors[atom_idx]:
                if partner not in pocket_atom_set and _is_disulfide_sg_pair(system, atom_idx, partner):
                    raise ValueError(
                        f"Disulfide bond would be cut between atoms {atom_idx} and {partner}"
                    )
        selection_source = "ca_c_boundary_cut"

    poc_mask = np.zeros(system.num_atoms, dtype=bool)
    if pocket_atom_set:
        poc_mask[np.fromiter(sorted(pocket_atom_set), dtype=np.int64)] = True
    qm_mask = lig_mask | poc_mask
    mm_mask = prot_mask & ~poc_mask

    if not np.any(poc_mask & heavy):
        raise ValueError("No pocket heavy atoms remain after CA-C boundary cut")

    return {
        "lig_all": np.where(lig_mask)[0],
        "poc_all": np.where(poc_mask)[0],
        "qm_all": np.where(qm_mask)[0],
        "mm_all": np.where(mm_mask)[0],
        "lig_heavy": np.where(lig_mask & heavy)[0],
        "poc_heavy": np.where(poc_mask & heavy)[0],
        "pocket_residue_ids": np.fromiter(sorted(pocket_resids), dtype=np.int32),
        "pocket_selection_source": selection_source,
        "ligand_selection_source": ligand_selection_source,
    }
