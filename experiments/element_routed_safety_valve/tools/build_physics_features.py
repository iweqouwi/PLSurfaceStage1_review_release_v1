#!/usr/bin/env python3
"""Evaluate physical density priors on one controlled-shell manifest.

The output is a compact pointwise NPZ aligned with the controlled wavefunction
labels.  It contains no model selection.  Train outputs are used to fit the
calibrated promolecular prior; validation outputs are used to select methods
and trust radii; confirmation outputs remain evaluation-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


BOHR_TO_ANG = 0.529177210903


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_sto(path: Path, max_sto: int = 10) -> dict[str, np.ndarray]:
    max_z = 103
    coefficients = np.zeros((max_z + 1, max_sto), dtype=np.float64)
    exponents = np.zeros_like(coefficients)
    cutoff_sq = np.zeros(max_z + 1, dtype=np.float64)
    with h5py.File(path, "r") as handle:
        for key in handle:
            if not key.startswith("element_"):
                continue
            z = int(key.split("_")[1])
            group = handle[key]
            nsto = int(group.attrs["nSTO"])
            coefficients[z, :nsto] = group["coefficients"][:]
            exponents[z, :nsto] = group["exponents"][:]
            cutoff_sq[z] = float(group.attrs["cutoff_bohr"]) ** 2
    return {"coefficients": coefficients, "exponents": exponents, "cutoff_sq": cutoff_sq}


def promolecular_density_gradient(
    points_angs: np.ndarray,
    atom_xyz_angs: np.ndarray,
    atom_z: np.ndarray,
    sto: dict[str, np.ndarray],
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return full-molecule STO density/gradient in atomic units."""

    points = np.asarray(points_angs, dtype=np.float64) / BOHR_TO_ANG
    atoms = np.asarray(atom_xyz_angs, dtype=np.float64) / BOHR_TO_ANG
    numbers = np.asarray(atom_z, dtype=np.int64)
    coeff = sto["coefficients"][numbers]
    exponent = sto["exponents"][numbers]
    cutoff_sq = sto["cutoff_sq"][numbers]
    densities = []
    gradients = []
    for lo in range(0, len(points), chunk_size):
        block = points[lo : lo + chunk_size]
        dr = block[:, None, :] - atoms[None, :, :]
        r2 = np.einsum("pak,pak->pa", dr, dr)
        radius = np.sqrt(np.maximum(r2, 1e-300))
        active = r2 < cutoff_sq[None, :]
        terms = np.exp(-radius[:, :, None] * exponent[None, :, :])
        atom_rho = np.einsum("ak,pak->pa", coeff, terms)
        atom_rho *= active
        radial_numerator = np.einsum("ak,ak,pak->pa", coeff, exponent, terms)
        radial_factor = np.divide(
            radial_numerator,
            radius,
            out=np.zeros_like(radial_numerator),
            where=radius > 1e-20,
        )
        radial_factor *= active
        densities.append(atom_rho.sum(axis=1))
        gradients.append((-radial_factor[:, :, None] * dr).sum(axis=1))
    return np.concatenate(densities), np.concatenate(gradients)


def central_sto_density_gradient(
    radii_norm: np.ndarray,
    radial_unit: np.ndarray,
    elements: np.ndarray,
    vdw_by_z: dict[int, float],
    sto: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    density = np.zeros(len(radii_norm), dtype=np.float64)
    gradient = np.zeros((len(radii_norm), 3), dtype=np.float64)
    for z in np.unique(elements):
        mask = elements == z
        radius_bohr = radii_norm[mask] * vdw_by_z[int(z)] / BOHR_TO_ANG
        coeff = sto["coefficients"][int(z)]
        exponent = sto["exponents"][int(z)]
        terms = np.exp(-radius_bohr[:, None] * exponent[None, :])
        rho = terms @ coeff
        d_rho_d_bohr = -(terms @ (coeff * exponent))
        density[mask] = rho
        gradient[mask] = d_rho_d_bohr[:, None] * radial_unit[mask]
    return density, gradient


def chebyshev_reference(
    radii_norm: np.ndarray,
    radial_unit: np.ndarray,
    elements: np.ndarray,
    payload: dict,
) -> tuple[np.ndarray, np.ndarray]:
    density = np.full(len(radii_norm), np.nan, dtype=np.float64)
    gradient = np.full((len(radii_norm), 3), np.nan, dtype=np.float64)
    for z_text, specification in payload["elements"].items():
        z = int(z_text)
        mask = elements == z
        if not np.any(mask):
            continue
        fit_min = float(specification.get("fit_r_norm_min", payload["fit_r_norm_min"]))
        fit_max = float(specification.get("fit_r_norm_max", payload["fit_r_norm_max"]))
        radius = radii_norm[mask]
        fit_radius = np.clip(radius, fit_min, fit_max)
        scaled = (2.0 * fit_radius - (fit_min + fit_max)) / (fit_max - fit_min)
        coefficients = np.asarray(specification["coefficients"], dtype=np.float64)
        log_rho = np.polynomial.chebyshev.chebval(scaled, coefficients)
        derivative_coefficients = np.polynomial.chebyshev.chebder(coefficients)
        dlog_drnorm = np.polynomial.chebyshev.chebval(scaled, derivative_coefficients)
        dlog_drnorm *= 2.0 / (fit_max - fit_min)
        dlog_drnorm[(radius < fit_min) | (radius > fit_max)] = 0.0
        rho = np.exp(log_rho)
        density[mask] = rho
        gradient[mask] = (
            rho
            * dlog_drnorm
            * BOHR_TO_ANG
            / float(specification["vdw_radius_angs"])
        )[:, None] * radial_unit[mask]
    return density, gradient


def ppoly_value_derivative(x: np.ndarray, knots: np.ndarray, coefficients: np.ndarray):
    clipped = np.clip(x, knots[0], knots[-1])
    index = np.searchsorted(knots, clipped, side="right") - 1
    index = np.clip(index, 0, len(knots) - 2)
    dx = clipped - knots[index]
    c0, c1, c2, c3 = (coefficients[row, index] for row in range(4))
    value = ((c0 * dx + c1) * dx + c2) * dx + c3
    derivative = (3.0 * c0 * dx + 2.0 * c1) * dx + c2
    derivative[(x < knots[0]) | (x > knots[-1])] = 0.0
    return value, derivative


def method_matched_promolecular_density_gradient(
    points_angs: np.ndarray,
    atom_xyz_angs: np.ndarray,
    atom_z: np.ndarray,
    payload: dict,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the full sum of method-matched spherical pro-atom splines."""

    atoms = np.asarray(atom_xyz_angs, dtype=np.float64)
    numbers = np.asarray(atom_z, dtype=np.int64)
    densities = []
    gradients = []
    for lo in range(0, len(points_angs), chunk_size):
        block = np.asarray(points_angs[lo : lo + chunk_size], dtype=np.float64)
        dr_angs = block[:, None, :] - atoms[None, :, :]
        radius_angs = np.linalg.norm(dr_angs, axis=-1)
        unit = np.divide(
            dr_angs,
            radius_angs[:, :, None],
            out=np.zeros_like(dr_angs),
            where=radius_angs[:, :, None] > 1e-20,
        )
        rho_atoms = np.zeros_like(radius_angs)
        grad_atoms = np.zeros_like(dr_angs)
        for z in np.unique(numbers):
            atom_mask = numbers == z
            specification = payload["elements"][str(int(z))]
            vdw = float(specification["vdw_radius_angs"])
            radius_norm = radius_angs[:, atom_mask] / vdw
            knots = np.asarray(specification["spline"]["knots_r_norm"], dtype=np.float64)
            coefficients = np.asarray(
                specification["spline"]["coefficients_descending_power"], dtype=np.float64
            )
            log_rho, dlog_drnorm = ppoly_value_derivative(
                radius_norm, knots, coefficients
            )
            active = (radius_norm >= knots[0]) & (radius_norm <= knots[-1])
            rho = np.where(active, np.exp(log_rho), 0.0)
            radial_derivative_bohr = rho * dlog_drnorm * BOHR_TO_ANG / vdw
            rho_atoms[:, atom_mask] = rho
            grad_atoms[:, atom_mask, :] = (
                radial_derivative_bohr[:, :, None] * unit[:, atom_mask, :]
            )
        densities.append(rho_atoms.sum(axis=1))
        gradients.append(grad_atoms.sum(axis=1))
    return np.concatenate(densities), np.concatenate(gradients)


def central_method_matched_density_gradient(
    radii_norm: np.ndarray,
    radial_unit: np.ndarray,
    elements: np.ndarray,
    payload: dict,
) -> tuple[np.ndarray, np.ndarray]:
    density = np.full(len(radii_norm), np.nan, dtype=np.float64)
    gradient = np.full((len(radii_norm), 3), np.nan, dtype=np.float64)
    for z in np.unique(elements):
        mask = elements == z
        specification = payload["elements"][str(int(z))]
        knots = np.asarray(specification["spline"]["knots_r_norm"], dtype=np.float64)
        coefficients = np.asarray(
            specification["spline"]["coefficients_descending_power"], dtype=np.float64
        )
        log_rho, dlog_drnorm = ppoly_value_derivative(
            radii_norm[mask], knots, coefficients
        )
        active = (radii_norm[mask] >= knots[0]) & (radii_norm[mask] <= knots[-1])
        rho = np.where(active, np.exp(log_rho), 0.0)
        density[mask] = rho
        gradient[mask] = (
            rho
            * dlog_drnorm
            * BOHR_TO_ANG
            / float(specification["vdw_radius_angs"])
        )[:, None] * radial_unit[mask]
    return density, gradient


def iodine_ecp_reference(
    radii_norm: np.ndarray,
    radial_unit: np.ndarray,
    elements: np.ndarray,
    payload: dict,
) -> tuple[np.ndarray, np.ndarray]:
    density = np.full(len(radii_norm), np.nan, dtype=np.float64)
    gradient = np.full((len(radii_norm), 3), np.nan, dtype=np.float64)
    mask = elements == 53
    if not np.any(mask):
        return density, gradient
    knots = np.asarray(payload["spline"]["knots_r_norm"], dtype=np.float64)
    coefficients = np.asarray(
        payload["spline"]["coefficients_descending_power"], dtype=np.float64
    )
    log_rho, dlog_drnorm = ppoly_value_derivative(radii_norm[mask], knots, coefficients)
    rho = np.exp(log_rho)
    density[mask] = rho
    gradient[mask] = (
        rho * dlog_drnorm * BOHR_TO_ANG / float(payload["vdw_radius_angs"])
    )[:, None] * radial_unit[mask]
    return density, gradient


def align_raw(raw_path: Path, arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    with np.load(raw_path) as handle:
        raw = {key: handle[key] for key in handle.files}
    checks = {
        "dataset_index": np.array_equal(raw["dataset_index"], arrays["dataset_index"]),
        "element": np.array_equal(raw["element"], arrays["element"]),
        "atom_index": np.array_equal(raw["atom_index"], arrays["atom_index"]),
        "direction_id": np.array_equal(raw["direction_id"], arrays["direction_id"]),
        "r_norm_nominal": np.allclose(
            raw["r_norm_nominal"], arrays["r_norm_nominal"], rtol=0.0, atol=1e-7
        ),
        "target": np.allclose(raw["target"], arrays["target"], rtol=1e-6, atol=1e-7),
    }
    if not all(checks.values()):
        raise ValueError(f"raw pointwise file is not aligned with shell manifest: {checks}")
    return {
        "raw_log": raw["raw_log"].astype(np.float32),
        "raw_log_grad_angs": raw["raw_log_grad_angs"].astype(np.float32),
        "raw_rho_stable": raw["raw_rho"].astype(np.float32),
        "raw_grad_stable": raw["raw_grad"].astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sto-h5", type=Path, required=True)
    parser.add_argument("--radial-reference", type=Path, required=True)
    parser.add_argument("--i-ecp-reference", type=Path, required=True)
    parser.add_argument("--method-matched-proatoms", type=Path)
    parser.add_argument("--raw-pointwise", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument(
        "--require-center-nearest",
        action="store_true",
        help="Drop extended-shell probes whose selected center is not the nearest atom in normalized vdW distance.",
    )
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    radial_payload = json.loads(args.radial_reference.read_text(encoding="utf-8"))
    i_ecp_payload = json.loads(args.i_ecp_reference.read_text(encoding="utf-8"))
    matched_payload = (
        json.loads(args.method_matched_proatoms.read_text(encoding="utf-8"))
        if args.method_matched_proatoms else None
    )
    sto = load_sto(args.sto_h5)

    pieces: dict[str, list[np.ndarray]] = {
        key: []
        for key in (
            "dataset_index", "system_id", "pdb_group", "center_id", "element",
            "atom_index", "r_norm", "r_norm_nominal", "direction_id", "radial_unit",
            "vdw_radius_angs", "selection_reasons", "forced_anomaly_center",
            "target", "target_grad", "promol_rho", "promol_grad", "central_sto_rho",
            "central_sto_grad", "radial_ref_rho", "radial_ref_grad", "i_ecp_rho",
            "i_ecp_grad", "matched_promol_rho", "matched_promol_grad",
            "central_matched_rho", "central_matched_grad",
            "center_is_nearest",
        )
    }
    vdw_by_z = {
        int(z): float(specification["vdw_radius_angs"])
        for z, specification in radial_payload["elements"].items()
    }
    vdw_by_z[53] = float(i_ecp_payload["vdw_radius_angs"])

    for ordinal, record in enumerate(manifest["records"], 1):
        with np.load(record["npz"]) as shell:
            xyz = shell["probe_xyz"].astype(np.float64)
            target = shell["probe_target"].astype(np.float64)
            target_grad = shell["probe_grad_target"].astype(np.float64)
            element = shell["element"].astype(np.int64)
            atom_index = shell["atom_index"].astype(np.int64)
            center_id = shell["center_id"].astype(np.int64)
            r_norm = shell["r_norm"].astype(np.float64)
            r_nominal = shell["r_norm_nominal"].astype(np.float64)
            direction_id = shell["direction_id"].astype(np.int64)
            center_xyz = shell["center_xyz"].astype(np.float64)
            if "selection_reasons" in shell:
                selection_reasons = shell["selection_reasons"].astype(str)
            else:
                centers_by_id = {
                    int(center["center_id"]): center
                    for center in record.get("centers", [])
                    if "center_id" in center
                }
                selection_reasons = np.asarray(
                    [
                        json.dumps(
                            sorted(
                                {
                                    str(value)
                                    for value in centers_by_id.get(
                                        int(current_center), {}
                                    ).get("selection_reasons", ["stratified"])
                                }
                            ),
                            separators=(",", ":"),
                        )
                        for current_center in center_id
                    ],
                    dtype="U128",
                )
            if "forced_anomaly_center" in shell:
                forced_anomaly_center = shell["forced_anomaly_center"].astype(bool)
            else:
                forced_anomaly_center = np.asarray(
                    ["forced_anomaly" in value for value in selection_reasons],
                    dtype=bool,
                )
            if "pdb_group" in shell:
                point_pdb_group = shell["pdb_group"].astype(str)
            else:
                group_name = str(record["pdb_group"])
                point_pdb_group = np.full(
                    len(xyz), group_name, dtype=f"U{max(1, len(group_name))}"
                )
        difference = xyz - center_xyz
        radius = np.linalg.norm(difference, axis=1)
        radial_unit = np.divide(
            difference,
            radius[:, None],
            out=np.zeros_like(difference),
            where=radius[:, None] > 0,
        )
        with h5py.File(record["source_h5"], "r") as handle:
            group = handle[record["system_id"]]
            atoms = group["qm/positions_angs"][:].astype(np.float64)
            numbers = group["qm/atomic_numbers"][:].astype(np.int64)
        center_is_nearest_parts = []
        atom_vdw = np.asarray([vdw_by_z[int(z)] for z in numbers], dtype=np.float64)
        for lo in range(0, len(xyz), args.chunk_size):
            distance = np.linalg.norm(
                xyz[lo : lo + args.chunk_size, None, :] - atoms[None, :, :], axis=-1
            )
            nearest = np.argmin(distance / atom_vdw[None, :], axis=1)
            center_is_nearest_parts.append(nearest == atom_index[lo : lo + args.chunk_size])
        center_is_nearest = np.concatenate(center_is_nearest_parts)
        promol_rho, promol_grad = promolecular_density_gradient(
            xyz, atoms, numbers, sto, args.chunk_size
        )
        central_rho, central_grad = central_sto_density_gradient(
            r_norm, radial_unit, element, vdw_by_z, sto
        )
        radial_rho, radial_grad = chebyshev_reference(
            r_norm, radial_unit, element, radial_payload
        )
        iodine_rho, iodine_grad = iodine_ecp_reference(
            r_norm, radial_unit, element, i_ecp_payload
        )
        if matched_payload is not None:
            matched_rho, matched_grad = method_matched_promolecular_density_gradient(
                xyz, atoms, numbers, matched_payload, args.chunk_size
            )
            central_matched_rho, central_matched_grad = central_method_matched_density_gradient(
                r_norm, radial_unit, element, matched_payload
            )
        else:
            matched_rho = np.full(len(xyz), np.nan)
            matched_grad = np.full((len(xyz), 3), np.nan)
            central_matched_rho = np.full(len(xyz), np.nan)
            central_matched_grad = np.full((len(xyz), 3), np.nan)
        length = len(xyz)
        pieces["dataset_index"].append(np.full(length, record["dataset_index"], dtype=np.int32))
        pieces["system_id"].append(np.full(length, record["system_id"], dtype=f"U{len(record['system_id'])}"))
        pieces["pdb_group"].append(point_pdb_group.astype(str))
        pieces["center_id"].append(center_id.astype(np.int32))
        pieces["element"].append(element.astype(np.int16))
        pieces["atom_index"].append(atom_index.astype(np.int32))
        pieces["r_norm"].append(r_norm.astype(np.float32))
        pieces["r_norm_nominal"].append(r_nominal.astype(np.float32))
        pieces["direction_id"].append(direction_id.astype(np.int16))
        pieces["radial_unit"].append(radial_unit.astype(np.float32))
        pieces["vdw_radius_angs"].append(
            np.asarray([vdw_by_z[int(z)] for z in element], dtype=np.float32)
        )
        pieces["selection_reasons"].append(selection_reasons.astype(str))
        pieces["forced_anomaly_center"].append(forced_anomaly_center.astype(bool))
        pieces["target"].append(target.astype(np.float32))
        pieces["target_grad"].append(target_grad.astype(np.float32))
        pieces["promol_rho"].append(promol_rho.astype(np.float32))
        pieces["promol_grad"].append(promol_grad.astype(np.float32))
        pieces["central_sto_rho"].append(central_rho.astype(np.float32))
        pieces["central_sto_grad"].append(central_grad.astype(np.float32))
        pieces["radial_ref_rho"].append(radial_rho.astype(np.float32))
        pieces["radial_ref_grad"].append(radial_grad.astype(np.float32))
        pieces["i_ecp_rho"].append(iodine_rho.astype(np.float32))
        pieces["i_ecp_grad"].append(iodine_grad.astype(np.float32))
        pieces["matched_promol_rho"].append(matched_rho.astype(np.float32))
        pieces["matched_promol_grad"].append(matched_grad.astype(np.float32))
        pieces["central_matched_rho"].append(central_matched_rho.astype(np.float32))
        pieces["central_matched_grad"].append(central_matched_grad.astype(np.float32))
        pieces["center_is_nearest"].append(center_is_nearest.astype(bool))
        print(
            f"{ordinal}/{len(manifest['records'])} system={record['system_id']} "
            f"points={length}",
            flush=True,
        )

    arrays = {key: np.concatenate(value, axis=0) for key, value in pieces.items()}
    initial_points = len(arrays["target"])
    if args.raw_pointwise:
        arrays.update(align_raw(args.raw_pointwise, arrays))
    removed_noncentral = 0
    if args.require_center_nearest:
        keep = arrays["center_is_nearest"].astype(bool)
        removed_noncentral = int(np.sum(~keep))
        arrays = {key: value[keep] for key, value in arrays.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    metadata = {
        "schema": "controlled-shell-physics-features-v2",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest),
        "sto_h5": str(args.sto_h5.resolve()),
        "sto_h5_sha256": sha256(args.sto_h5),
        "radial_reference": str(args.radial_reference.resolve()),
        "radial_reference_sha256": sha256(args.radial_reference),
        "i_ecp_reference": str(args.i_ecp_reference.resolve()),
        "i_ecp_reference_sha256": sha256(args.i_ecp_reference),
        "method_matched_proatoms": (
            str(args.method_matched_proatoms.resolve()) if args.method_matched_proatoms else None
        ),
        "method_matched_proatoms_sha256": (
            sha256(args.method_matched_proatoms) if args.method_matched_proatoms else None
        ),
        "raw_pointwise": str(args.raw_pointwise.resolve()) if args.raw_pointwise else None,
        "raw_pointwise_sha256": sha256(args.raw_pointwise) if args.raw_pointwise else None,
        "output": str(args.output.resolve()),
        "output_sha256": sha256(args.output),
        "partition": manifest["partition"],
        "points": int(len(arrays["target"])),
        "initial_points": int(initial_points),
        "require_center_nearest": bool(args.require_center_nearest),
        "removed_noncentral_points": removed_noncentral,
        "forced_anomaly_points": int(np.sum(arrays["forced_anomaly_center"])),
        "selection_reason_field": "selection_reasons",
        "contains_raw_painn": bool(args.raw_pointwise),
    }
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
