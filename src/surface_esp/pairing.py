"""Pair two frozen-geometry receptor calculations for optional downstream analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .system_loader import QMMMSystem, load_qmmm_system


_SYSTEM_RE = re.compile(
    r"^(?P<pdb>[A-Za-z0-9]+)_(?P<frame>\d+)_(?P<nqm>\d+)_(?P<state>complex|protein)$"
)


@dataclass(frozen=True)
class FrozenGeometryPair:
    """Holo and protein-only wavefunctions on matching receptor geometry."""

    holo: QMMMSystem
    protein_only: QMMMSystem
    receptor_max_coordinate_delta_angs: float
    qm_receptor_max_coordinate_delta_angs: float


def _identity(system_id: str) -> tuple[str, str, int, str]:
    match = _SYSTEM_RE.fullmatch(system_id)
    if not match:
        raise ValueError(f"system id does not follow pdb_frame_nqm_state: {system_id}")
    return (
        match.group("pdb").lower(),
        match.group("frame"),
        int(match.group("nqm")),
        match.group("state"),
    )


def find_frozen_geometry_pair(
    bound_dir: str | Path,
    protein_root: str | Path,
) -> FrozenGeometryPair:
    """Find and validate the unique protein calculation matching one holo source."""

    bound = load_qmmm_system(bound_dir)
    pdb, frame, _, state = _identity(bound.system_id)
    if state != "complex":
        raise ValueError(f"{bound.system_id} is is not a holo complex")
    candidates = sorted(Path(protein_root).glob(f"{pdb}_{frame}_*_protein"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"{bound.system_id}: expected one protein pair under {protein_root}, "
            f"found {[path.name for path in candidates]}"
        )
    unbound = load_qmmm_system(candidates[0])

    bound_mask = (bound.atom_role == 0) & (bound.link_atom_mask == 0)
    unbound_mask = (unbound.atom_role == 0) & (unbound.link_atom_mask == 0)
    bound_coords = bound.qm_coords_angs[bound_mask]
    unbound_coords = unbound.qm_coords_angs[unbound_mask]
    bound_z = bound.qm_z[bound_mask]
    unbound_z = unbound.qm_z[unbound_mask]
    if not np.array_equal(bound_z, unbound_z) or bound_coords.shape != unbound_coords.shape:
        raise ValueError(
            f"{bound.system_id}/{unbound.system_id}: receptor QM atom identities differ"
        )
    qm_delta = float(np.max(np.linalg.norm(bound_coords - unbound_coords, axis=1)))
    if qm_delta > 0.02:
        raise ValueError(
            f"{bound.system_id}/{unbound.system_id}: QM receptor geometry differs "
            f"by {qm_delta:.4f} Å"
        )

    # ``unbound_in_place`` is a geometry claim about the whole receptor, not
    # only the QM subset.  The common SES is sampled from the bound structure,
    # so reject a nominal pair if any protein atom moved in the protein chk.
    bound_full_mask = np.char.upper(
        np.char.strip(bound.full_structure.group_pdb.astype(str))
    ) == "ATOM"
    unbound_full_mask = np.char.upper(
        np.char.strip(unbound.full_structure.group_pdb.astype(str))
    ) == "ATOM"
    bound_full_z = bound.full_structure.atomic_numbers[bound_full_mask]
    unbound_full_z = unbound.full_structure.atomic_numbers[unbound_full_mask]
    if not np.array_equal(bound_full_z, unbound_full_z):
        raise ValueError(
            f"{bound.system_id}/{unbound.system_id}: full receptor atom identities differ"
        )
    full_delta = float(
        np.max(
            np.linalg.norm(
                bound.full_structure.coords_angs[bound_full_mask]
                - unbound.full_structure.coords_angs[unbound_full_mask],
                axis=1,
            )
        )
    )
    if full_delta > 0.02:
        raise ValueError(
            f"{bound.system_id}/{unbound.system_id}: full receptor geometry differs "
            f"by {full_delta:.4f} Å"
        )
    return FrozenGeometryPair(bound, unbound, full_delta, qm_delta)
