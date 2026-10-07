"""Idempotent upgrades and integrity checks for QM/MM manifests."""

from __future__ import annotations

import math
from typing import Any

from .core import ORCA_CHARGE_SHIFT_ALGORITHM, ORCA_CHARGE_SHIFT_DIPOLE_FACTOR


_VIRTUAL_LABELS = ("shifted_mm1_charge", "dipole_plus", "dipole_minus")


def regenerate_orca_charge_shift(manifest: dict[str, Any]) -> dict[str, Any]:
    """Regenerate the virtual-charge values stored in an existing manifest.

    Existing manifests retain every coordinate and the redistributed ``q_share``
    value, so the corrected ORCA charge-shift cloud can be rebuilt exactly
    without rerunning structure selection or changing the QM region.
    """

    definition = manifest.get("qmmm_definition") or {}
    scheme = str(definition.get("charge_alteration_scheme", "none")).strip().lower()
    if scheme not in {"cs", "charge shifting", "charge_shifting"}:
        return {"applicable": False, "changed": False, "virtual_charge_count": 0}
    manifest["schema_version"] = 2

    metadata = definition.get("charge_shift")
    model = manifest.get("model_inputs")
    if not isinstance(metadata, dict) or not isinstance(model, dict):
        raise ValueError("Charge-shift manifest is missing charge_shift/model_inputs data")
    records = metadata.get("virtual_charge_records")
    charges = model.get("mm_point_charges")
    coords = model.get("mm_point_coords")
    if not isinstance(records, list) or not isinstance(charges, list) or not isinstance(coords, list):
        raise ValueError("Charge-shift manifest arrays are not JSON lists")
    real_count = int(metadata.get("real_mm_count", -1))
    if real_count < 0 or len(charges) != len(coords) or len(charges) - real_count != len(records):
        raise ValueError("Charge-shift manifest point-charge/record counts are inconsistent")
    if len(records) % 3:
        raise ValueError("Charge-shift virtual-charge records are not grouped in triples")

    changed = False
    for offset in range(0, len(records), 3):
        group = records[offset : offset + 3]
        labels = tuple(str(record.get("kind")) for record in group)
        if labels != _VIRTUAL_LABELS:
            raise ValueError(f"Unexpected charge-shift record order at {offset}: {labels}")
        q_share = float(group[0]["charge"])
        expected = (q_share, q_share, -q_share)
        for local_i, (record, expected_charge) in enumerate(zip(group, expected)):
            if not math.isfinite(expected_charge):
                raise ValueError(f"Non-finite virtual charge at record {offset + local_i}")
            array_i = real_count + offset + local_i
            if not math.isclose(float(record["charge"]), expected_charge, abs_tol=1.0e-12):
                changed = True
            if not math.isclose(float(charges[array_i]), expected_charge, abs_tol=1.0e-7):
                changed = True
            record["charge"] = expected_charge
            charges[array_i] = expected_charge

    metadata.update(
        {
            "algorithm": ORCA_CHARGE_SHIFT_ALGORITHM,
            "dipole_charge_factor": ORCA_CHARGE_SHIFT_DIPOLE_FACTOR,
            "virtual_charge_count": len(records),
            "note": "ORCA 6.1 charge-shift reconstruction; validate ENN against the source ORCA output.",
        }
    )
    return {"applicable": True, "changed": changed, "virtual_charge_count": len(records)}


def validate_orca_charge_shift(manifest: dict[str, Any]) -> dict[str, Any]:
    """Return a strict integrity result for the stored ORCA charge-shift cloud."""

    try:
        definition = manifest.get("qmmm_definition") or {}
        scheme = str(definition.get("charge_alteration_scheme", "none")).strip().lower()
        if scheme not in {"cs", "charge shifting", "charge_shifting"}:
            return {"applicable": False, "ok": True, "issues": []}
        metadata = definition["charge_shift"]
        model = manifest["model_inputs"]
        records = metadata["virtual_charge_records"]
        charges = model["mm_point_charges"]
        real_count = int(metadata["real_mm_count"])
        issues: list[str] = []
        if metadata.get("algorithm") != ORCA_CHARGE_SHIFT_ALGORITHM:
            issues.append("missing_or_wrong_algorithm")
        if not math.isclose(
            float(metadata.get("dipole_charge_factor", math.nan)),
            ORCA_CHARGE_SHIFT_DIPOLE_FACTOR,
            abs_tol=1.0e-12,
        ):
            issues.append("wrong_dipole_charge_factor")
        if len(records) % 3 or len(charges) - real_count != len(records):
            issues.append("inconsistent_virtual_charge_counts")
        else:
            for offset in range(0, len(records), 3):
                group = records[offset : offset + 3]
                labels = tuple(str(record.get("kind")) for record in group)
                if labels != _VIRTUAL_LABELS:
                    issues.append(f"unexpected_record_order:{offset}")
                    continue
                q_share = float(group[0]["charge"])
                expected = (q_share, q_share, -q_share)
                for local_i, (record, expected_charge) in enumerate(zip(group, expected)):
                    array_i = real_count + offset + local_i
                    if not math.isclose(float(record["charge"]), expected_charge, abs_tol=1.0e-12):
                        issues.append(f"wrong_record_charge:{offset + local_i}")
                    if not math.isclose(float(charges[array_i]), expected_charge, abs_tol=1.0e-7):
                        issues.append(f"wrong_array_charge:{offset + local_i}")
        return {"applicable": True, "ok": not issues, "issues": issues}
    except Exception as exc:
        return {"applicable": True, "ok": False, "issues": [f"invalid_manifest:{exc!r}"]}
