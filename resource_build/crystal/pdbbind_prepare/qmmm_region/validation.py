"""Reference checks for reconstructed ORCA QM/MM electrostatic fields."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from .core import validate_manifest_counts


BOHR_TO_ANGSTROM = 0.529177210903
_ENN_RE = re.compile(r"\(\+Point charges\)\s+done.*?ENN=\s*([-+0-9.EeDd]+)", re.I)
_EFFECTIVE_Z_RE = re.compile(
    r"^\s*(\d+)\s+[A-Za-z]{1,3}\s+([-+]?\d+(?:\.\d+)?)\*?\s+\d+\s+",
    re.M,
)


def parse_orca_qmmm_reference(text: str) -> dict[str, Any]:
    """Parse subsystem counts and the point-charge-inclusive ENN from ORCA output."""

    label_map = {
        "size of qmmm system": "size_qmmm_system",
        "size of mm subsystem": "size_mm_subsystem",
        "size of qm subsystem": "size_qm_subsystem",
        "number of link atoms": "num_link_atoms",
        "size of qm subsystem plus link atoms": "size_qm_plus_link",
    }
    result: dict[str, Any] = {}
    for line in text.splitlines():
        match = re.match(r"\s*(.*?)\s*\.\.\.\s*(.*?)\s*$", line)
        if match:
            key = label_map.get(re.sub(r"\s+", " ", match.group(1).strip().lower()))
            number = re.search(r"[-+]?\d+(?:\.\d+)?", match.group(2))
            if key and number:
                result[key] = int(float(number.group(0)))
        read_pc = re.search(r"\((\d+)\s+point charges\)", line, re.I)
        if read_pc:
            result["point_charges_read"] = int(read_pc.group(1))
    enn_matches = _ENN_RE.findall(text)
    if enn_matches:
        result["point_charge_enn_eh"] = float(enn_matches[-1].replace("D", "E").replace("d", "e"))
    effective_z: list[float] = []
    for index_raw, charge_raw in _EFFECTIVE_Z_RE.findall(text):
        index = int(index_raw)
        if index == 0:
            effective_z = []
        if index != len(effective_z):
            if effective_z:
                break
            continue
        effective_z.append(float(charge_raw))
    if effective_z:
        result["effective_nuclear_charges"] = effective_z
    return result


def nuclear_point_charge_potential(
    qm_coords: Any,
    point_coords: Any,
    point_charges: Any,
    *,
    block_size: int = 256,
) -> np.ndarray:
    """Return the external point-charge potential at every QM nucleus in Eh/e."""

    qm = np.asarray(qm_coords, dtype=np.float64).reshape((-1, 3))
    pc = np.asarray(point_coords, dtype=np.float64).reshape((-1, 3))
    charges = np.asarray(point_charges, dtype=np.float64).reshape(-1)
    if len(pc) != len(charges):
        raise ValueError("Point-charge coordinates and values have different lengths")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if not (np.all(np.isfinite(qm)) and np.all(np.isfinite(pc)) and np.all(np.isfinite(charges))):
        raise ValueError("Electrostatic arrays contain non-finite values")
    potential = np.zeros(len(qm), dtype=np.float64)
    for start in range(0, len(pc), block_size):
        stop = min(start + block_size, len(pc))
        distances_angstrom = np.linalg.norm(qm[:, None, :] - pc[None, start:stop, :], axis=2)
        if np.any(distances_angstrom <= 1.0e-12):
            raise ValueError("A point charge coincides with a QM nucleus")
        potential += np.sum(
            charges[None, start:stop] * BOHR_TO_ANGSTROM / distances_angstrom,
            axis=1,
        )
    return potential


def reconstructed_orca_enn(
    qm_coords: Any,
    atomic_numbers: Any,
    point_coords: Any,
    point_charges: Any,
) -> dict[str, float]:
    """Compute ORCA's nuclear repulsion including external point charges."""

    qm = np.asarray(qm_coords, dtype=np.float64).reshape((-1, 3))
    z = np.asarray(atomic_numbers, dtype=np.float64).reshape(-1)
    if len(qm) != len(z) or not np.all(np.isfinite(z)):
        raise ValueError("QM coordinates and atomic numbers are inconsistent")
    nuclear_repulsion = 0.0
    for atom_i in range(len(qm) - 1):
        distances_angstrom = np.linalg.norm(qm[atom_i + 1 :] - qm[atom_i], axis=1)
        if np.any(distances_angstrom <= 1.0e-12):
            raise ValueError("Two QM nuclei occupy the same coordinate")
        nuclear_repulsion += float(
            np.sum(z[atom_i] * z[atom_i + 1 :] * BOHR_TO_ANGSTROM / distances_angstrom)
        )
    potential = nuclear_point_charge_potential(qm, point_coords, point_charges)
    nuclear_point_charge = float(np.dot(z, potential))
    return {
        "qm_nuclear_repulsion_eh": nuclear_repulsion,
        "nuclear_point_charge_eh": nuclear_point_charge,
        "total_enn_eh": nuclear_repulsion + nuclear_point_charge,
    }


def validate_orca_enn(
    manifest: dict[str, Any],
    reference_enn_eh: float,
    *,
    effective_atomic_numbers: Any | None = None,
    absolute_tolerance_eh: float = 0.01,
    relative_tolerance: float = 1.0e-6,
) -> dict[str, Any]:
    """Compare reconstructed ENN with the original ORCA QM/MM calculation."""

    model = manifest["model_inputs"]
    atomic_numbers = model["qm_model_z"] if effective_atomic_numbers is None else effective_atomic_numbers
    if len(atomic_numbers) != len(model["qm_model_z"]):
        raise ValueError(
            "ORCA effective-nuclear-charge count does not match the reconstructed QM model"
        )
    values = reconstructed_orca_enn(
        model["qm_model_coords"],
        atomic_numbers,
        model["mm_point_coords"],
        model["mm_point_charges"],
    )
    reference = float(reference_enn_eh)
    if not math.isfinite(reference):
        raise ValueError("ORCA ENN reference is non-finite")
    difference = float(values["total_enn_eh"] - reference)
    tolerance = max(float(absolute_tolerance_eh), abs(reference) * float(relative_tolerance))
    return {
        **values,
        "reference_enn_eh": reference,
        "difference_eh": difference,
        "absolute_tolerance_eh": tolerance,
        "effective_nuclear_charge_source": (
            "atomic_numbers" if effective_atomic_numbers is None else "source_orca_output"
        ),
        "ecp_adjusted_atom_count": sum(
            not math.isclose(float(actual), float(effective), abs_tol=1.0e-12)
            for actual, effective in zip(model["qm_model_z"], atomic_numbers)
        ),
        "passed": abs(difference) <= tolerance,
    }


def attach_orca_reference_validation(manifest: dict[str, Any], output_text: str) -> dict[str, Any]:
    """Attach count and ENN evidence from the source ORCA output to a manifest."""

    reference = parse_orca_qmmm_reference(output_text)
    effective_atomic_numbers = reference.pop("effective_nuclear_charges", None)
    definition = manifest["qmmm_definition"]
    model = manifest["model_inputs"]
    counts = validate_manifest_counts(
        len(definition["qm_real_global_idx"]) + len(definition["mm_real_global_idx"]),
        len(definition["qm_real_global_idx"]),
        len(definition["mm_real_global_idx"]),
        len(definition["link_atoms"]),
        len(model["mm_point_charges"]),
        reference,
    )
    enn_reference = reference.get("point_charge_enn_eh")
    if enn_reference is None:
        enn = {"passed": False, "reason": "source_orca_enn_not_found"}
    else:
        enn = validate_orca_enn(
            manifest,
            float(enn_reference),
            effective_atomic_numbers=effective_atomic_numbers,
        )
    validation = {**counts, "orca_enn": enn, "ok": bool(counts["ok"] and enn.get("passed"))}
    manifest["validation"] = validation
    return validation
