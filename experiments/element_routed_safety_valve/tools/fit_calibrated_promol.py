#!/usr/bin/env python3
"""Fit train-only element calibrations on top of full promolecular density."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recalibration_common import (  # noqa: E402
    assert_disjoint_partitions,
    parse_int_csv,
    read_json,
    validate_feature_partition,
)


BOHR_TO_ANG = 0.529177210903


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_many(paths: list[Path]) -> dict[str, np.ndarray]:
    pieces: dict[str, list[np.ndarray]] = {}
    for path in paths:
        with np.load(path) as handle:
            for key in handle.files:
                pieces.setdefault(key, []).append(handle[key])
    common = {key: value for key, value in pieces.items() if len(value) == len(paths)}
    arrays = {key: np.concatenate(value, axis=0) for key, value in common.items()}
    # Standard and subcore sets share the r_norm=0.04 shell for H/C/N/O.
    keys = np.rec.fromarrays(
        [
            arrays["dataset_index"].astype(np.int64),
            arrays["atom_index"].astype(np.int64),
            np.rint(arrays["r_norm_nominal"].astype(np.float64) * 1e7).astype(np.int64),
            arrays["direction_id"].astype(np.int64),
            np.rint(arrays["radial_unit"][:, 0].astype(np.float64) * 1e6).astype(np.int64),
            np.rint(arrays["radial_unit"][:, 1].astype(np.float64) * 1e6).astype(np.int64),
            np.rint(arrays["radial_unit"][:, 2].astype(np.float64) * 1e6).astype(np.int64),
        ],
        names="dataset,atom,radius,direction,ux,uy,uz",
    )
    _, unique = np.unique(keys, return_index=True)
    unique.sort()
    return {key: value[unique] for key, value in arrays.items()}


def scale(radius: np.ndarray, lower: float, upper: float) -> np.ndarray:
    return (2.0 * radius - (lower + upper)) / (upper - lower)


def predict_calibrated(
    values: dict[str, np.ndarray],
    coefficients: np.ndarray,
    lower: float,
    upper: float,
    vdw_radius_angs: float,
    field_prefix: str = "promol",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = values["r_norm"].astype(np.float64)
    fit_radius = np.clip(radius, lower, upper)
    scaled = scale(fit_radius, lower, upper)
    correction = np.polynomial.chebyshev.chebval(scaled, coefficients)
    derivative_coefficients = np.polynomial.chebyshev.chebder(coefficients)
    derivative = np.polynomial.chebyshev.chebval(scaled, derivative_coefficients)
    derivative *= 2.0 / (upper - lower)
    derivative[(radius < lower) | (radius > upper)] = 0.0
    promol = np.maximum(values[f"{field_prefix}_rho"].astype(np.float64), 1e-30)
    promol_grad = values[f"{field_prefix}_grad"].astype(np.float64)
    radial_unit = values["radial_unit"].astype(np.float64)
    log_density = np.log(promol) + correction
    density = np.exp(log_density)
    gradient_log = promol_grad / promol[:, None]
    gradient_log += (
        derivative * BOHR_TO_ANG / vdw_radius_angs
    )[:, None] * radial_unit
    gradient = density[:, None] * gradient_log
    return log_density, density, gradient


def nmape(predicted: np.ndarray, target: np.ndarray) -> float:
    return 100.0 * float(np.abs(predicted - target).sum(dtype=np.float64)) / max(
        float(np.abs(target).sum(dtype=np.float64)), 1e-300
    )


def grad_nmae(predicted: np.ndarray, target: np.ndarray) -> float:
    return 100.0 * float(
        np.linalg.norm(predicted - target, axis=-1).sum(dtype=np.float64)
    ) / max(float(np.linalg.norm(target, axis=-1).sum(dtype=np.float64)), 1e-300)


def cluster_ids(values: dict[str, np.ndarray]) -> np.ndarray:
    """Stable physical-center ids independent of manifest-local numbering."""

    return (
        values["dataset_index"].astype(np.int64) * np.int64(100000)
        + values["atom_index"].astype(np.int64)
    )


def metrics(
    values: dict[str, np.ndarray],
    coefficients: np.ndarray,
    lower: float,
    upper: float,
    vdw_radius_angs: float,
    field_prefix: str,
) -> dict:
    log_density, density, gradient = predict_calibrated(
        values, coefficients, lower, upper, vdw_radius_angs, field_prefix
    )
    target = values["target"].astype(np.float64)
    target_grad = values["target_grad"].astype(np.float64)
    target_log = np.log(np.maximum(target, 1e-30))
    center_rmse = []
    clusters = cluster_ids(values)
    for center in np.unique(clusters):
        mask = clusters == center
        center_rmse.append(float(np.sqrt(np.mean((log_density[mask] - target_log[mask]) ** 2))))
    center_rmse_array = np.asarray(center_rmse, dtype=np.float64)
    center_std = float(center_rmse_array.std(ddof=1)) if len(center_rmse_array) > 1 else 0.0
    shell_density = {}
    shell_gradient = {}
    for radius in np.unique(values["r_norm_nominal"]):
        mask = np.isclose(values["r_norm_nominal"], radius, rtol=0.0, atol=1e-7)
        shell_density[f"{float(radius):.6f}"] = nmape(density[mask], target[mask])
        shell_gradient[f"{float(radius):.6f}"] = grad_nmae(gradient[mask], target_grad[mask])
    return {
        "points": int(len(target)),
        "centers": int(len(center_rmse_array)),
        "log_rmse": float(np.sqrt(np.mean((log_density - target_log) ** 2))),
        "log_mae": float(np.mean(np.abs(log_density - target_log))),
        "rho_nmape_pct": nmape(density, target),
        "grad_nmae_pct": grad_nmae(gradient, target_grad),
        "worst_shell_rho_nmape_pct": max(shell_density.values()),
        "worst_shell_grad_nmae_pct": max(shell_gradient.values()),
        "center_log_rmse_mean": float(center_rmse_array.mean()),
        "center_log_rmse_std": center_std,
        "center_log_rmse_se": center_std / np.sqrt(max(len(center_rmse_array), 1)),
        "shell_rho_nmape_pct": shell_density,
        "shell_grad_nmae_pct": shell_gradient,
    }


def subset(arrays: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {key: value[mask] for key, value in arrays.items()}


def fit_eligibility_mask(
    values: dict[str, np.ndarray], lower: float, upper: float, field_prefix: str
) -> np.ndarray:
    """Return the train-only points permitted in a physical-prior regression.

    The fitted correction is radial around the selected atom.  Letting a point
    switch to another atom as its closest normalized-vdW center would mix
    angular/multicenter effects into the one-dimensional correction, so this
    is deliberately an error rather than a soft preference.
    """

    if "center_is_nearest" not in values:
        raise ValueError(
            "physical-prior fitting requires center_is_nearest; regenerate features "
            "with build_physics_features.py"
        )
    required = ("r_norm", "target", f"{field_prefix}_rho")
    missing = [key for key in required if key not in values]
    if missing:
        raise ValueError(f"feature file is missing required fit fields: {missing}")
    radius = values["r_norm"].astype(np.float64)
    finite = (
        np.isfinite(radius)
        & np.isfinite(values["target"].astype(np.float64))
        & np.isfinite(values[f"{field_prefix}_rho"].astype(np.float64))
        & (values["target"].astype(np.float64) > 0.0)
        & (values[f"{field_prefix}_rho"].astype(np.float64) > 0.0)
    )
    return (
        values["center_is_nearest"].astype(bool)
        & finite
        & (radius >= lower - 1e-9)
        & (radius <= upper + 1e-9)
    )


def center_shell_fit_weights(values: dict[str, np.ndarray]) -> np.ndarray:
    """Give every (physical center, sampled shell) equal regression mass.

    Directional samples are replicated within each shell.  A conventional
    pointwise fit would therefore over-emphasize centers with more directions
    or with a denser adaptive radial grid.  Equal center-shell weights retain
    directional averaging while assigning the same total mass to every
    observed center/radius pair.
    """

    if "r_norm_nominal" not in values:
        raise ValueError("fit features require r_norm_nominal for center-shell weighting")
    keys = np.rec.fromarrays(
        [
            values["dataset_index"].astype(np.int64),
            values["atom_index"].astype(np.int64),
            np.rint(values["r_norm_nominal"].astype(np.float64) * 1e7).astype(np.int64),
        ],
        names="dataset,atom,shell",
    )
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    # ``chebfit`` minimizes sum((w_i * residual_i)^2), hence sqrt(total mass).
    weights = 1.0 / counts[inverse].astype(np.float64)
    weights /= weights.sum(dtype=np.float64)
    return np.sqrt(weights)


def _partition_source(manifest: dict, partition: str) -> str | None:
    entry = manifest.get("partitions", {}).get(partition, {})
    source = entry.get("source_partition")
    return None if source is None else str(source)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fit-features",
        "--train",
        dest="fit_features",
        type=Path,
        nargs="+",
        help="Feature NPZ files from prior_fit (the legacy --train spelling remains valid).",
    )
    parser.add_argument(
        "--degree-selection-features",
        "--validation",
        dest="degree_selection_features",
        type=Path,
        nargs="+",
        help="Feature NPZ files from prior_degree_select (legacy --validation spelling).",
    )
    parser.add_argument("--vdw-reference", type=Path, required=True)
    parser.add_argument("--degrees", default="0,2,4,6,8,10,12")
    parser.add_argument(
        "--field-prefix", choices=("promol", "matched_promol"), default="matched_promol"
    )
    parser.add_argument(
        "--elements",
        default="6,7,8,9,15,16,17,35",
        help="Atomic numbers eligible for calibrated routing (default: C,N,O,F,P,S,Cl,Br).",
    )
    parser.add_argument("--fit-r-min", type=float, default=0.01)
    parser.add_argument("--fit-r-max", type=float, default=0.20)
    parser.add_argument("--recalibration-manifest", type=Path)
    parser.add_argument("--fit-partition", default="prior_fit")
    parser.add_argument("--selection-partition", default="prior_degree_select")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not args.fit_features or not args.degree_selection_features:
        parser.error("--fit-features/--train and --degree-selection-features/--validation are required")
    if not 0.0 <= args.fit_r_min < args.fit_r_max:
        raise ValueError("require 0 <= --fit-r-min < --fit-r-max")

    fit = load_many(args.fit_features)
    degree_selection = load_many(args.degree_selection_features)
    manifest = None
    if args.recalibration_manifest:
        manifest = read_json(args.recalibration_manifest)
        assert_disjoint_partitions(manifest)
        validate_feature_partition(
            fit,
            manifest,
            args.fit_partition,
            purpose="physical-prior fitting",
        )
        validate_feature_partition(
            degree_selection,
            manifest,
            args.selection_partition,
            purpose="Chebyshev-degree selection",
        )
        if _partition_source(manifest, args.fit_partition) != "train":
            raise ValueError("physical-prior fitting must use a train-derived manifest partition")
        if _partition_source(manifest, args.selection_partition) != "train":
            raise ValueError("Chebyshev degree selection must use a train-derived manifest partition")
    references = json.loads(args.vdw_reference.read_text(encoding="utf-8"))
    vdw = {
        int(z): float(specification["vdw_radius_angs"])
        for z, specification in references["elements"].items()
    }
    degrees = sorted({int(value) for value in args.degrees.split(",")})
    if any(degree < 0 for degree in degrees):
        raise ValueError("Chebyshev degrees must be nonnegative")
    requested_elements = set(parse_int_csv(args.elements))
    available_elements = set(fit["element"].astype(int)) & set(
        degree_selection["element"].astype(int)
    )
    elements = sorted(requested_elements & available_elements & set(vdw))
    if not elements:
        raise ValueError("none of the requested calibration elements occur in both input cohorts")
    results = {}
    skipped = {}
    for z in elements:
        fit_element = subset(fit, fit["element"].astype(int) == z)
        selection_element = subset(
            degree_selection, degree_selection["element"].astype(int) == z
        )
        fit_mask = fit_eligibility_mask(
            fit_element, args.fit_r_min, args.fit_r_max, args.field_prefix
        )
        selection_mask = fit_eligibility_mask(
            selection_element, args.fit_r_min, args.fit_r_max, args.field_prefix
        )
        train_values = subset(fit_element, fit_mask)
        validation_values = subset(selection_element, selection_mask)
        if not len(train_values["target"]) or not len(validation_values["target"]):
            skipped[str(z)] = {
                "reason": "no eligible nearest-center points in the configured fit window",
                "fit_input_points": int(len(fit_element["target"])),
                "degree_selection_input_points": int(len(selection_element["target"])),
            }
            continue
        lower = float(args.fit_r_min)
        upper = float(args.fit_r_max)
        radius_train = train_values["r_norm"].astype(np.float64)
        target_correction = np.log(np.maximum(train_values["target"], 1e-30)) - np.log(
            np.maximum(train_values[f"{args.field_prefix}_rho"], 1e-30)
        )
        scaled_train = scale(radius_train, lower, upper)
        regression_weights = center_shell_fit_weights(train_values)
        candidates = {}
        coefficients_by_degree = {}
        for degree in degrees:
            if degree >= len(target_correction):
                continue
            coefficients = np.polynomial.chebyshev.chebfit(
                scaled_train,
                target_correction,
                deg=degree,
                w=regression_weights,
            )
            coefficients_by_degree[degree] = coefficients
            candidate = metrics(
                validation_values, coefficients, lower, upper, vdw[z], args.field_prefix
            )
            candidate["coefficients"] = coefficients.tolist()
            candidates[degree] = candidate
        if not candidates:
            skipped[str(z)] = {
                "reason": "insufficient eligible fit points for every requested polynomial degree",
                "fit_points": int(len(train_values["target"])),
            }
            continue
        candidate_degrees = sorted(candidates)
        best_degree = min(
            candidate_degrees, key=lambda degree: candidates[degree]["center_log_rmse_mean"]
        )
        threshold = (
            candidates[best_degree]["center_log_rmse_mean"]
            + candidates[best_degree]["center_log_rmse_se"]
        )
        chosen_degree = min(
            degree
            for degree in candidate_degrees
            if candidates[degree]["center_log_rmse_mean"] <= threshold
        )
        chosen = coefficients_by_degree[chosen_degree]
        results[str(z)] = {
            "atomic_number": z,
            "vdw_radius_angs": vdw[z],
            "fit_r_norm_min": lower,
            "fit_r_norm_max": upper,
            "below_fit_window": "excluded; r_norm < 0.01 is stability-diagnostic only",
            "train_points": int(len(train_values["target"])),
            "train_centers": int(len(np.unique(cluster_ids(train_values)))),
            "validation_points": int(len(validation_values["target"])),
            "validation_centers": int(len(np.unique(cluster_ids(validation_values)))),
            "fit_input_points": int(len(fit_element["target"])),
            "degree_selection_input_points": int(len(selection_element["target"])),
            "fit_non_nearest_or_outside_removed": int(len(fit_element["target"]) - len(train_values["target"])),
            "degree_selection_non_nearest_or_outside_removed": int(
                len(selection_element["target"]) - len(validation_values["target"])
            ),
            "regression_weighting": "equal total weight per (dataset_index, atom_index, r_norm_nominal) center-shell",
            "best_degree": best_degree,
            "one_se_threshold": threshold,
            "chosen_degree": chosen_degree,
            "coefficients": chosen.tolist(),
            "validation_metrics": candidates[chosen_degree],
            "validation_candidates": {str(k): value for k, value in candidates.items()},
        }
        print(
            f"Z={z} range=({lower:.6f},{upper:.6f}) best={best_degree} "
            f"chosen={chosen_degree} rho={candidates[chosen_degree]['rho_nmape_pct']:.6f}% "
            f"grad={candidates[chosen_degree]['grad_nmae_pct']:.6f}%",
            flush=True,
        )

    payload = {
        "schema": "element-calibrated-promolecular-log-correction-v2",
        "definition": (
            f"log(rho_calibrated)=log(rho_{args.field_prefix})+c_Z(r_norm)"
        ),
        "field_prefix": args.field_prefix,
        "fit_partition": args.fit_partition if manifest else "legacy train input (manifest absent)",
        "selection_partition": (
            args.selection_partition if manifest else "legacy validation input (manifest absent)"
        ),
        "selection_rule": "lowest Chebyshev degree within one center-clustered SE of best prior-degree-select center log-RMSE",
        "fit_radius_norm": [args.fit_r_min, args.fit_r_max],
        "nearest_center_requirement": True,
        "regression_weighting": "equal total mass per center-shell; directional points average within shell",
        "fit_files": [str(path.resolve()) for path in args.fit_features],
        "fit_sha256": [sha256(path) for path in args.fit_features],
        "degree_selection_files": [str(path.resolve()) for path in args.degree_selection_features],
        "degree_selection_sha256": [sha256(path) for path in args.degree_selection_features],
        "recalibration_manifest": (
            str(args.recalibration_manifest.resolve()) if args.recalibration_manifest else None
        ),
        "recalibration_manifest_sha256": (
            sha256(args.recalibration_manifest) if args.recalibration_manifest else None
        ),
        "candidate_degrees": degrees,
        "requested_elements": sorted(requested_elements),
        "elements": results,
        "skipped_elements": skipped,
    }
    if not results:
        raise ValueError("no requested element produced a valid calibrated physical prior")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
