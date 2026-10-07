"""Common ORCA-style QM/MM region construction.

This module is deliberately independent of DeepDFT training data, Stage 1
inference, and ORCA file parsing.  Callers provide atoms, bonds, charges, and
QM indices; this module reconstructs link atoms and the MM point-charge cloud.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

_PERIODIC_SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc "
    "Lv Ts Og"
).split()
ELEMENT_TO_Z = {symbol.upper(): z for z, symbol in enumerate(_PERIODIC_SYMBOLS, 1)}
Z_TO_ELEMENT = {v: k.title() for k, v in ELEMENT_TO_Z.items()}

ORCA_DEFAULT_LINK_BOND_ANGS = {
    "C": 1.09,
    "N": 0.99,
    "O": 0.98,
    "S": 1.34,
    "P": 1.42,
}

ORCA_CC_LINK_RATIO = ORCA_DEFAULT_LINK_BOND_ANGS["C"] / 1.522
ORCA_CHARGE_SHIFT_ALGORITHM = "orca_6_1_charge_shift"
ORCA_CHARGE_SHIFT_DIPOLE_FACTOR = 1.0

COVALENT_RADIUS_ANGS = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "P": 1.07,
    "S": 1.05,
    "CL": 1.02,
    "BR": 1.20,
    "I": 1.39,
}


def norm_element(raw: str) -> str:
    elem = "".join(ch for ch in str(raw).strip().upper() if ch.isalpha())
    if not elem:
        raise ValueError(f"Cannot infer an element from {raw!r}")
    if elem in ELEMENT_TO_Z:
        return elem
    raise ValueError(f"Unsupported element symbol: {raw!r} (normalised={elem!r})")


def z_to_element(z: int) -> str:
    atomic_number = int(z)
    try:
        return Z_TO_ELEMENT[atomic_number]
    except KeyError as exc:
        raise ValueError(f"Unsupported atomic number: {atomic_number}") from exc


def _neighbors(num_atoms: int, bonds: Sequence[tuple[int, int]]) -> dict[int, set[int]]:
    nbs: dict[int, set[int]] = {i: set() for i in range(num_atoms)}
    for a, b in bonds:
        if 0 <= a < num_atoms and 0 <= b < num_atoms:
            nbs[a].add(b)
            nbs[b].add(a)
    return nbs


def boundary_bonds_from_qm(
    qm_indices: Iterable[int],
    bonds: Sequence[tuple[int, int]],
) -> list[dict[str, int]]:
    qm = set(int(i) for i in qm_indices)
    out: list[dict[str, int]] = []
    for a, b in bonds:
        a_in = a in qm
        b_in = b in qm
        if a_in == b_in:
            continue
        out.append({"qm_index": int(a if a_in else b), "mm1_index": int(b if a_in else a)})
    return sorted(out, key=lambda x: (x["qm_index"], x["mm1_index"]))


def link_distance_for_element(element: str) -> float:
    elem = norm_element(element)
    if elem in ORCA_DEFAULT_LINK_BOND_ANGS:
        return ORCA_DEFAULT_LINK_BOND_ANGS[elem]
    return float(COVALENT_RADIUS_ANGS.get(elem, 0.76) + COVALENT_RADIUS_ANGS["H"])


def link_scale_for_boundary(qm_element: str, mm_element: str, qm_mm_distance: float) -> tuple[float, str]:
    qm_elem = norm_element(qm_element)
    mm_elem = norm_element(mm_element)
    if qm_elem == "C" and mm_elem == "C":
        return ORCA_CC_LINK_RATIO, "orca_fixed_cc_link_ratio"
    return link_distance_for_element(qm_elem) / qm_mm_distance, "orca_default_distance_ratio"


def compute_link_atoms(
    coords: np.ndarray,
    elements: Sequence[str],
    boundary_bonds: Sequence[dict[str, int]],
) -> list[dict[str, Any]]:
    links: list[dict[str, Any]] = []
    for i, pair in enumerate(boundary_bonds):
        qm_i = int(pair["qm_index"])
        mm_i = int(pair["mm1_index"])
        r_qm = coords[qm_i].astype(np.float64)
        r_mm = coords[mm_i].astype(np.float64)
        dist = float(np.linalg.norm(r_mm - r_qm))
        if not math.isfinite(dist) or dist <= 1e-8:
            raise ValueError(f"Invalid QM-MM boundary distance for {qm_i}-{mm_i}: {dist}")
        scale, method = link_scale_for_boundary(elements[qm_i], elements[mm_i], dist)
        qh = dist * scale
        xyz = r_qm + (r_mm - r_qm) * scale
        links.append(
            {
                "link_index": int(i),
                "element": "H",
                "z": 1,
                "coord": xyz.astype(float).tolist(),
                "anchor_qm_index": qm_i,
                "boundary_mm1_index": mm_i,
                "qm_mm_distance": dist,
                "qm_h_distance": qh,
                "scale": scale,
                "method": method,
            }
        )
    return links


def _charge_shift_scheme_name(raw: str | None) -> str:
    if raw is None:
        return "none"
    s = raw.strip().lower()
    if "shift" in s or s == "cs":
        return "cs"
    if s in {"none", "no", "off"}:
        return "none"
    return s.replace(" ", "_")


def build_mm_point_charges(
    coords: np.ndarray,
    charges: np.ndarray,
    bonds: Sequence[tuple[int, int]],
    qm_indices: Iterable[int],
    scheme: str | None = "cs",
    cs_scale: float = 0.06,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build the MM point-charge cloud used as neural-network input."""
    num_atoms = len(coords)
    qm = set(int(i) for i in qm_indices)
    mm_indices = [i for i in range(num_atoms) if i not in qm]
    nbs = _neighbors(num_atoms, bonds)
    boundary = boundary_bonds_from_qm(qm, bonds)
    scheme_key = _charge_shift_scheme_name(scheme)
    if scheme_key == "cs" and (not math.isfinite(float(cs_scale)) or float(cs_scale) <= 0.0):
        raise ValueError(f"Charge-shift scale must be positive and finite, got {cs_scale!r}")

    mm_q = charges.astype(np.float64).copy()
    virtual_coords: list[np.ndarray] = []
    virtual_charges: list[float] = []
    virtual_records: list[dict[str, Any]] = []

    if scheme_key == "cs":
        for pair in boundary:
            m1 = int(pair["mm1_index"])
            mm2_list = sorted(x for x in nbs.get(m1, set()) if x not in qm)
            if not mm2_list:
                continue
            q1 = float(mm_q[m1])
            mm_q[m1] = 0.0
            q_share = q1 / len(mm2_list)
            for m2 in mm2_list:
                r1 = coords[m1].astype(np.float64)
                r2 = coords[m2].astype(np.float64)
                v21 = r1 - r2
                positions_here = [
                    r2.copy(),
                    r2 + float(cs_scale) * v21,
                    r2 - float(cs_scale) * v21,
                ]
                # ORCA's charge-shift construction places the redistributed
                # MM1 share at MM2 and a +q/-q virtual-charge pair at the two
                # scaled sites.  The pair charges are the full share, not half
                # the share; using 0.5 here changes the external QM potential.
                charges_here = [
                    q_share,
                    ORCA_CHARGE_SHIFT_DIPOLE_FACTOR * q_share,
                    -ORCA_CHARGE_SHIFT_DIPOLE_FACTOR * q_share,
                ]
                labels = ["shifted_mm1_charge", "dipole_plus", "dipole_minus"]
                for label, pos, q in zip(labels, positions_here, charges_here):
                    virtual_coords.append(pos)
                    virtual_charges.append(float(q))
                    virtual_records.append(
                        {
                            "kind": label,
                            "boundary_mm1_index": m1,
                            "mm2_index": int(m2),
                            "charge": float(q),
                            "coord": pos.astype(float).tolist(),
                        }
                    )

    point_coords = [coords[i].astype(np.float64) for i in mm_indices]
    point_charges = [float(mm_q[i]) for i in mm_indices]
    if virtual_coords:
        point_coords.extend(virtual_coords)
        point_charges.extend(virtual_charges)

    meta = {
        "algorithm": ORCA_CHARGE_SHIFT_ALGORITHM,
        "dipole_charge_factor": ORCA_CHARGE_SHIFT_DIPOLE_FACTOR,
        "scheme": scheme_key,
        "cs_scale": float(cs_scale),
        "real_mm_count": len(mm_indices),
        "virtual_charge_count": len(virtual_charges),
        "zeroed_mm1_count": int(sum(1 for pair in boundary if pair["mm1_index"] in mm_indices)),
        "virtual_charge_records": virtual_records,
        "note": "ORCA 6.1 charge-shift reconstruction; validate ENN against the source ORCA output.",
    }
    return (
        np.asarray(point_coords, dtype=np.float32).reshape((-1, 3)),
        np.asarray(point_charges, dtype=np.float32),
        meta,
    )


def validate_manifest_counts(
    total_atoms: int,
    qm_real_count: int,
    mm_real_count: int,
    link_count: int,
    point_charge_count: int,
    out_info: dict[str, Any],
) -> dict[str, Any]:
    checks: dict[str, Any] = {
        "total_atoms": total_atoms,
        "qm_real_count": qm_real_count,
        "mm_real_count": mm_real_count,
        "link_count": link_count,
        "qm_model_count": qm_real_count + link_count,
        "point_charge_count": point_charge_count,
        "out_counts": out_info,
        "matches": {},
    }
    mapping = {
        "size_qmmm_system": total_atoms,
        "size_qm_subsystem": qm_real_count,
        "size_mm_subsystem": mm_real_count,
        "num_link_atoms": link_count,
        "size_qm_plus_link": qm_real_count + link_count,
        "point_charges_read": point_charge_count,
    }
    ok = True
    for key, actual in mapping.items():
        expected = out_info.get(key)
        if expected is None:
            checks["matches"][key] = None
            continue
        match = int(expected) == int(actual)
        checks["matches"][key] = match
        ok = ok and match
    checks["ok"] = bool(ok)
    return checks


def build_region_from_arrays(
    *,
    system_id: str,
    coords: np.ndarray,
    atomic_numbers: np.ndarray,
    charges: np.ndarray,
    bonds: Sequence[tuple[int, int]],
    qm_indices: Sequence[int],
    ligand_real_indices: Sequence[int] | None = None,
    charge_alteration_scheme: str | None = "cs",
    charge_shift_scale: float = 0.06,
    source_files: dict[str, str] | None = None,
    out_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    coords = np.asarray(coords, dtype=np.float32)
    atomic_numbers = np.asarray(atomic_numbers, dtype=np.int16)
    charges = np.asarray(charges, dtype=np.float32)
    qm_indices = sorted(int(i) for i in qm_indices)
    elements = [z_to_element(int(z)).upper() for z in atomic_numbers.tolist()]
    boundary = boundary_bonds_from_qm(qm_indices, bonds)
    link_atoms = compute_link_atoms(coords, elements, boundary)

    real_qm_coords = coords[qm_indices]
    real_qm_z = atomic_numbers[qm_indices]
    link_coords = np.asarray([x["coord"] for x in link_atoms], dtype=np.float32).reshape((-1, 3))
    link_z = np.ones((len(link_atoms),), dtype=np.int16)
    qm_model_coords = np.concatenate([real_qm_coords, link_coords], axis=0)
    qm_model_z = np.concatenate([real_qm_z, link_z], axis=0)

    ligand_set = set(int(i) for i in (ligand_real_indices or []))
    fragment_mask = np.ones((len(qm_model_z),), dtype=np.int8)
    for local_i, global_i in enumerate(qm_indices):
        if global_i in ligand_set:
            fragment_mask[local_i] = 0

    mm_point_coords, mm_point_charges, shift_meta = build_mm_point_charges(
        coords=coords,
        charges=charges,
        bonds=bonds,
        qm_indices=qm_indices,
        scheme=charge_alteration_scheme,
        cs_scale=charge_shift_scale,
    )

    mm_real_indices = [i for i in range(len(coords)) if i not in set(qm_indices)]
    return {
        "schema_version": 2,
        "system_id": system_id,
        "source_files": source_files or {},
        "qmmm_definition": {
            "qm_real_global_idx": qm_indices,
            "mm_real_global_idx": mm_real_indices,
            "boundary_bonds": boundary,
            "link_atoms": link_atoms,
            "charge_alteration_scheme": shift_meta["scheme"],
            "charge_shift_scale": shift_meta["cs_scale"],
            "mm_point_charge_source": "reconstructed_orca_charge_shift",
            "charge_shift": shift_meta,
        },
        "model_inputs": {
            "qm_model_coords": qm_model_coords,
            "qm_model_z": qm_model_z,
            "fragment_mask": fragment_mask,
            "mm_point_coords": mm_point_coords,
            "mm_point_charges": mm_point_charges,
            "link_atom_mask": np.concatenate(
                [np.zeros(len(real_qm_z), dtype=np.int8), np.ones(len(link_z), dtype=np.int8)]
            ),
        },
        "validation": validate_manifest_counts(
            len(coords),
            len(qm_indices),
            len(mm_real_indices),
            len(link_atoms),
            len(mm_point_charges),
            out_info or {},
        ),
    }
