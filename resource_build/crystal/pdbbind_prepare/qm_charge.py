"""QM-region integer charge helpers for ORCA QMMM inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .amber_topology import AmberSystem


CAP_RESIDUES = {"ACE", "NME", "NHE"}


@dataclass(frozen=True)
class QMChargeReport:
    protein_formal_charge: int
    ligand_partial_charge_raw: float
    ligand_charge_rounded: int
    qm_total_charge: int
    multiplicity: int
    real_qm_nuclear_charge: int
    link_atom_count: int
    electron_count_without_links: int
    electron_count_with_links: int
    multiplicity_parity_ok_without_links: bool
    multiplicity_parity_ok_with_links: bool
    protein_formal_charge_records: list[dict]

    def to_dict(self) -> dict:
        return {
            "protein_formal_charge": self.protein_formal_charge,
            "ligand_partial_charge_raw": self.ligand_partial_charge_raw,
            "ligand_charge_rounded": self.ligand_charge_rounded,
            "qm_total_charge": self.qm_total_charge,
            "multiplicity": self.multiplicity,
            "real_qm_nuclear_charge": self.real_qm_nuclear_charge,
            "link_atom_count": self.link_atom_count,
            "electron_count_without_links": self.electron_count_without_links,
            "electron_count_with_links": self.electron_count_with_links,
            "multiplicity_parity_ok_without_links": self.multiplicity_parity_ok_without_links,
            "multiplicity_parity_ok_with_links": self.multiplicity_parity_ok_with_links,
            "protein_formal_charge_records": self.protein_formal_charge_records,
        }


def _atom_name(system: AmberSystem, idx: int) -> str:
    return str(system.atom_names[int(idx)]).strip().upper()


def _res_name(system: AmberSystem, idx: int) -> str:
    return str(system.residue_names[int(idx)]).strip().upper()


def _sibling_atom_names(system: AmberSystem, idx: int) -> set[str]:
    rid = int(system.residue_ids[int(idx)])
    same = np.where(system.residue_ids == rid)[0]
    return {_atom_name(system, int(i)) for i in same}


def amber_formal_charge_marker(system: AmberSystem, idx: int) -> int:
    """Return localized integer formal-charge marker for one protein atom.

    The marker model reproduces whole-residue AMBER template formal charges
    when a complete residue is selected, while avoiding side-chain overcounting
    for CA-C boundary fragments.
    """

    resn = _res_name(system, idx)
    name = _atom_name(system, idx)
    if name == "OXT":
        return -1
    if resn == "ASP" and name == "OD2":
        return -1
    if resn == "GLU" and name == "OE2":
        return -1
    if resn == "CYM" and name == "SG":
        return -1
    if resn == "LYS" and name == "NZ":
        return 1
    if resn == "ARG" and name == "NH2":
        return 1
    if resn == "HIP" and name == "ND1":
        return 1
    if name == "N" and resn not in CAP_RESIDUES:
        if "H3" in _sibling_atom_names(system, idx):
            return 1
    return 0


def protein_formal_charge_from_indices(
    system: AmberSystem,
    protein_qm_indices: Sequence[int],
) -> tuple[int, list[dict]]:
    total = 0
    records: list[dict] = []
    for raw_idx in sorted(int(i) for i in protein_qm_indices):
        charge = amber_formal_charge_marker(system, raw_idx)
        if charge == 0:
            continue
        total += charge
        records.append(
            {
                "atom_index": raw_idx,
                "atom_name": _atom_name(system, raw_idx),
                "residue_name": _res_name(system, raw_idx),
                "residue_id": int(system.residue_ids[raw_idx]),
                "formal_charge": int(charge),
            }
        )
    return int(total), records


def ligand_charge_from_partial_charges(
    system: AmberSystem,
    ligand_indices: Sequence[int],
) -> tuple[float, int]:
    idx = np.asarray([int(i) for i in ligand_indices], dtype=np.int64)
    if len(idx) == 0:
        return 0.0, 0
    if np.any(idx < 0) or np.any(idx >= system.num_atoms):
        raise ValueError(
            f"Ligand index out of range: min={idx.min()} max={idx.max()} natom={system.num_atoms}"
        )
    raw = float(np.asarray(system.charges, dtype=np.float64)[idx].sum())
    return raw, int(round(raw))


def multiplicity_parity_ok(electron_count: int, multiplicity: int) -> bool:
    return int(electron_count) % 2 == (int(multiplicity) - 1) % 2


def compute_qm_region_charge(
    system: AmberSystem,
    qm_indices: Sequence[int],
    ligand_indices: Sequence[int],
    *,
    multiplicity: int = 1,
    link_atom_count: int = 0,
) -> QMChargeReport:
    qm_set = {int(i) for i in qm_indices}
    ligand_set = {int(i) for i in ligand_indices}
    protein_indices = sorted(qm_set - ligand_set)

    protein_charge, records = protein_formal_charge_from_indices(system, protein_indices)
    ligand_raw, ligand_rounded = ligand_charge_from_partial_charges(system, sorted(qm_set & ligand_set))
    total_charge = int(protein_charge + ligand_rounded)
    real_nuclear_charge = int(np.asarray(system.atomic_numbers, dtype=np.int64)[sorted(qm_set)].sum())
    electrons_without_links = int(real_nuclear_charge - total_charge)
    electrons_with_links = int(real_nuclear_charge + int(link_atom_count) - total_charge)
    multiplicity = int(multiplicity)
    return QMChargeReport(
        protein_formal_charge=protein_charge,
        ligand_partial_charge_raw=ligand_raw,
        ligand_charge_rounded=ligand_rounded,
        qm_total_charge=total_charge,
        multiplicity=multiplicity,
        real_qm_nuclear_charge=real_nuclear_charge,
        link_atom_count=int(link_atom_count),
        electron_count_without_links=electrons_without_links,
        electron_count_with_links=electrons_with_links,
        multiplicity_parity_ok_without_links=multiplicity_parity_ok(
            electrons_without_links,
            multiplicity,
        ),
        multiplicity_parity_ok_with_links=multiplicity_parity_ok(
            electrons_with_links,
            multiplicity,
        ),
        protein_formal_charge_records=records,
    )

