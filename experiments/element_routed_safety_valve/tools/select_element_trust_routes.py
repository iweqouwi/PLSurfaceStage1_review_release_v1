#!/usr/bin/env python3
"""Select element-specific physics/NN trust radii on validation centers only."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_calibrated_promol import (  # noqa: E402
    grad_nmae,
    load_many,
    nmape,
    predict_calibrated,
    subset,
)
from recalibration_common import (  # noqa: E402
    assert_disjoint_partitions,
    read_json,
    validate_feature_partition,
)


BOHR_TO_ANG = 0.529177210903
SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}


def soft_bound(value: np.ndarray, lo: float = -20.0, hi: float = 20.0, tau: float = 0.25):
    upper = hi - tau * np.logaddexp(0.0, (hi - value) / tau)
    bounded = lo + tau * np.logaddexp(0.0, (upper - lo) / tau)
    def sigmoid(x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x, dtype=np.float64)
        positive = x >= 0
        out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
        exponential = np.exp(x[~positive])
        out[~positive] = exponential / (1.0 + exponential)
        return out
    derivative = sigmoid((hi - value) / tau) * sigmoid((upper - lo) / tau)
    return bounded, derivative


def radial_tangential_metrics(
    predicted: np.ndarray,
    target: np.ndarray,
    radial_unit: np.ndarray,
) -> tuple[float, float]:
    predicted_radial = np.einsum("ij,ij->i", predicted, radial_unit)
    target_radial = np.einsum("ij,ij->i", target, radial_unit)
    predicted_tangent = predicted - predicted_radial[:, None] * radial_unit
    target_tangent = target - target_radial[:, None] * radial_unit
    radial = 100.0 * float(np.abs(predicted_radial - target_radial).sum()) / max(
        float(np.abs(target_radial).sum()), 1e-300
    )
    tangent = 100.0 * float(
        np.linalg.norm(predicted_tangent - target_tangent, axis=-1).sum()
    ) / max(float(np.linalg.norm(target_tangent, axis=-1).sum()), 1e-300)
    return radial, tangent


def aggregate_metrics(
    values: dict[str, np.ndarray],
    density: np.ndarray,
    gradient: np.ndarray,
    mask: np.ndarray,
) -> dict:
    target = values["target"].astype(np.float64)[mask]
    target_grad = values["target_grad"].astype(np.float64)[mask]
    predicted = density[mask]
    predicted_grad = gradient[mask]
    radial, tangent = radial_tangential_metrics(
        predicted_grad, target_grad, values["radial_unit"].astype(np.float64)[mask]
    )
    return {
        "points": int(mask.sum()),
        "rho_nmape_pct": nmape(predicted, target),
        "grad_nmae_pct": grad_nmae(predicted_grad, target_grad),
        "radial_grad_nmae_pct": radial,
        "tangential_grad_nmae_pct": tangent,
    }


def method_report(
    values: dict[str, np.ndarray],
    density: np.ndarray,
    gradient: np.ndarray,
    accuracy_max: float | None = None,
) -> dict:
    if accuracy_max is None:
        accuracy_max = float(np.max(values["r_norm_nominal"]))
    primary = (values["r_norm_nominal"] >= 0.01 - 1e-7) & (
        values["r_norm_nominal"] <= accuracy_max + 1e-7
    )
    report = aggregate_metrics(values, density, gradient, primary)
    shells = {}
    for radius in np.unique(values["r_norm_nominal"]):
        mask = np.isclose(values["r_norm_nominal"], radius, rtol=0.0, atol=1e-7)
        shells[f"{float(radius):.6f}"] = aggregate_metrics(values, density, gradient, mask)
    report["shells"] = shells
    return report


def calibrated_prediction(values: dict[str, np.ndarray], payload: dict, z: int):
    specification = payload.get("elements", {}).get(str(z))
    if specification is None:
        return None
    return predict_calibrated(
        values,
        np.asarray(specification["coefficients"], dtype=np.float64),
        float(specification["fit_r_norm_min"]),
        float(specification["fit_r_norm_max"]),
        float(specification["vdw_radius_angs"]),
        payload.get("field_prefix", "promol"),
    )[1:]


def physical_methods(
    values: dict[str, np.ndarray],
    z: int,
    calibrated_sto: dict,
    calibrated_matched: dict,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    methods = {
        "legacy_sto_promolecular": (
            values["promol_rho"].astype(np.float64),
            values["promol_grad"].astype(np.float64),
        ),
        "current_radial_reference": (
            values["radial_ref_rho"].astype(np.float64),
            values["radial_ref_grad"].astype(np.float64),
        ),
        "method_matched_promolecular": (
            values["matched_promol_rho"].astype(np.float64),
            values["matched_promol_grad"].astype(np.float64),
        ),
        "central_method_matched_proatom": (
            values["central_matched_rho"].astype(np.float64),
            values["central_matched_grad"].astype(np.float64),
        ),
    }
    calibrated_legacy = calibrated_prediction(values, calibrated_sto, z)
    if calibrated_legacy is not None:
        methods["calibrated_legacy_sto_promolecular"] = calibrated_legacy
    calibrated_method_matched = calibrated_prediction(values, calibrated_matched, z)
    if calibrated_method_matched is not None:
        methods["calibrated_method_matched_promolecular"] = calibrated_method_matched
    if z == 53 and np.all(np.isfinite(values["i_ecp_rho"])):
        methods["iodine_ecp_proatom"] = (
            values["i_ecp_rho"].astype(np.float64),
            values["i_ecp_grad"].astype(np.float64),
        )
    # Missing method-matched artifacts are represented as NaNs in feature
    # tables.  Keep comparative methods only when they are actually defined.
    return {
        name: pair
        for name, pair in methods.items()
        if np.all(np.isfinite(pair[0])) and np.all(np.isfinite(pair[1]))
    }


def hybrid_prediction(
    values: dict[str, np.ndarray],
    physical_density: np.ndarray,
    physical_gradient: np.ndarray,
    vdw_radius_angs: float,
    inner: float,
    outer: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = values["r_norm"].astype(np.float64)
    raw_log = values["raw_log"].astype(np.float64)
    raw_log_grad_angs = values["raw_log_grad_angs"].astype(np.float64)
    radial_unit = values["radial_unit"].astype(np.float64)
    physical_log = np.log(np.maximum(physical_density, 1e-30))
    physical_log_grad_angs = (
        physical_gradient
        / np.maximum(physical_density[:, None], 1e-30)
        / BOHR_TO_ANG
    )
    transition = np.clip((radius - inner) / (outer - inner), 0.0, 1.0)
    gate = transition**3 * (transition * (transition * 6.0 - 15.0) + 10.0)
    derivative_gate = np.zeros_like(radius)
    between = (radius > inner) & (radius < outer)
    derivative_gate[between] = (
        30.0 * transition[between] ** 2 * (transition[between] - 1.0) ** 2
        / (outer - inner)
    )
    log_density = (1.0 - gate) * physical_log + gate * raw_log
    log_gradient_angs = (
        (1.0 - gate)[:, None] * physical_log_grad_angs
        + gate[:, None] * raw_log_grad_angs
        + ((raw_log - physical_log) * derivative_gate / vdw_radius_angs)[:, None]
        * radial_unit
    )
    bounded, bound_derivative = soft_bound(log_density)
    density = np.exp(bounded)
    gradient = (
        density * bound_derivative * BOHR_TO_ANG
    )[:, None] * log_gradient_angs

    inner_mask = radius <= inner
    outer_mask = radius >= outer
    density[inner_mask] = physical_density[inner_mask]
    gradient[inner_mask] = physical_gradient[inner_mask]
    density[outer_mask] = values["raw_rho_stable"].astype(np.float64)[outer_mask]
    gradient[outer_mask] = values["raw_grad_stable"].astype(np.float64)[outer_mask]
    effective_log = np.log(np.maximum(density, 1e-300))
    return density, gradient, effective_log


def hydrogen_outlier_prediction(
    values: dict[str, np.ndarray],
    *,
    vdw_radius_angs: float = 1.2,
    inner_radius_norm: float = 0.10,
    outer_radius_norm: float = 0.12,
    discrepancy_inner: float = 1.0,
    discrepancy_outer: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply the locked validation-outside H radial fallback in NumPy."""

    radius = values["r_norm"].astype(np.float64)
    radial_unit = values["radial_unit"].astype(np.float64)
    raw_log = values["raw_log"].astype(np.float64)
    raw_log_gradient = values["raw_log_grad_angs"].astype(np.float64)
    reference_density = np.maximum(
        values["radial_ref_rho"].astype(np.float64), 1e-30
    )
    reference_log = np.log(reference_density)
    reference_log_gradient = (
        values["radial_ref_grad"].astype(np.float64)
        / reference_density[:, None]
        / BOHR_TO_ANG
    )

    radial_t = np.clip(
        (radius - inner_radius_norm) / (outer_radius_norm - inner_radius_norm),
        0.0,
        1.0,
    )
    radial_weight = 1.0 - radial_t**3 * (
        radial_t * (radial_t * 6.0 - 15.0) + 10.0
    )
    radial_derivative = np.zeros_like(radius)
    radial_between = (radius > inner_radius_norm) & (radius < outer_radius_norm)
    radial_derivative[radial_between] = -(
        30.0
        * radial_t[radial_between] ** 2
        * (radial_t[radial_between] - 1.0) ** 2
        / (outer_radius_norm - inner_radius_norm)
        / vdw_radius_angs
    )
    radial_weight[radius >= outer_radius_norm] = 0.0

    delta = raw_log - reference_log
    discrepancy_t = np.clip(
        (np.abs(delta) - discrepancy_inner)
        / (discrepancy_outer - discrepancy_inner),
        0.0,
        1.0,
    )
    outlier_weight = discrepancy_t**3 * (
        discrepancy_t * (discrepancy_t * 6.0 - 15.0) + 10.0
    )
    outlier_derivative = np.zeros_like(radius)
    discrepancy_between = (np.abs(delta) > discrepancy_inner) & (
        np.abs(delta) < discrepancy_outer
    )
    outlier_slope = np.zeros_like(radius)
    outlier_slope[discrepancy_between] = (
        30.0
        * discrepancy_t[discrepancy_between] ** 2
        * (discrepancy_t[discrepancy_between] - 1.0) ** 2
        / (discrepancy_outer - discrepancy_inner)
    )
    delta_gradient = raw_log_gradient - reference_log_gradient
    outlier_gradient = (
        outlier_slope * np.sign(delta)
    )[:, None] * delta_gradient

    weight = radial_weight * outlier_weight
    weight_gradient = (
        outlier_weight * radial_derivative
    )[:, None] * radial_unit + radial_weight[:, None] * outlier_gradient
    log_density = raw_log + weight * (reference_log - raw_log)
    log_gradient = (
        raw_log_gradient
        + weight[:, None] * (reference_log_gradient - raw_log_gradient)
        + (reference_log - raw_log)[:, None] * weight_gradient
    )
    bounded, bound_derivative = soft_bound(log_density, lo=-20.0, hi=7.0, tau=0.25)
    density = np.exp(bounded)
    gradient = (
        density * bound_derivative * BOHR_TO_ANG
    )[:, None] * log_gradient
    identity = weight <= 0.0
    density[identity] = values["raw_rho_stable"].astype(np.float64)[identity]
    gradient[identity] = values["raw_grad_stable"].astype(np.float64)[identity]
    effective_log = np.log(np.maximum(density, 1e-300))
    return density, gradient, effective_log, weight


def select_prior_and_inner(
    values: dict[str, np.ndarray],
    methods: dict[str, tuple[np.ndarray, np.ndarray]],
    reports: dict[str, dict],
    *,
    max_inner_radius_norm: float = 0.20,
) -> tuple[str | None, float | None, list[dict]]:
    raw_report = reports["raw_painn_stable_bound"]
    radii = sorted(
        float(value)
        for value in np.unique(values["r_norm_nominal"])
        if 0.01 - 1e-7 <= float(value) <= max_inner_radius_norm + 1e-7
    )
    # Whether a particular a_Z leaves enough transition/outer shells is
    # evaluated by select_outer against the *full* radial plan.  Do not drop
    # the final physical-fit shell here: heavy elements need a_Z=0.20 while
    # their dense 0.20--0.25 tail supplies the connector evidence.
    # A selected prior must be constructible by ElementPhysicsTrustRouter.
    # Legacy STO/radial/ECP references remain in the report for comparison,
    # but selecting one here would create a route that cannot be reconstructed
    # at inference time from the portable method-matched pro-atom artifact.
    eligible_names = [
        name
        for name in (
            "calibrated_method_matched_promolecular",
            "method_matched_promolecular",
            "central_method_matched_proatom",
        )
        if name in methods
    ]
    candidates = []
    for name in eligible_names:
        density, gradient = methods[name]
        for index, inner in enumerate(radii):
            if index < 1:
                continue
            core = (values["r_norm_nominal"] >= 0.01 - 1e-7) & (
                values["r_norm_nominal"] <= inner + 1e-7
            )
            prior_core = aggregate_metrics(values, density, gradient, core)
            raw_core = aggregate_metrics(
                values,
                values["raw_rho_stable"].astype(np.float64),
                values["raw_grad_stable"].astype(np.float64),
                core,
            )
            boundary_radii = radii[max(0, index - 1) : index + 1]
            boundary_pass = True
            for radius in boundary_radii:
                prior_shell = reports[name]["shells"][f"{radius:.6f}"]
                raw_shell = raw_report["shells"][f"{radius:.6f}"]
                boundary_pass &= (
                    prior_shell["rho_nmape_pct"] < raw_shell["rho_nmape_pct"]
                    and prior_shell["grad_nmae_pct"]
                    <= raw_shell["grad_nmae_pct"] + 0.5
                )
            shell_subset = [
                reports[name]["shells"][f"{radius:.6f}"]
                for radius in radii[: index + 1]
            ]
            worst_density = max(item["rho_nmape_pct"] for item in shell_subset)
            worst_gradient = max(item["grad_nmae_pct"] for item in shell_subset)
            passes = bool(
                prior_core["rho_nmape_pct"] < raw_core["rho_nmape_pct"]
                and prior_core["rho_nmape_pct"] < 5.0
                and prior_core["grad_nmae_pct"] < 15.0
                and worst_density < 10.0
                and worst_gradient < 15.0
                and boundary_pass
            )
            candidates.append(
                {
                    "prior": name,
                    "inner_radius_norm": inner,
                    "passes": passes,
                    "core_prior": prior_core,
                    "core_raw": raw_core,
                    "worst_shell_rho_nmape_pct": worst_density,
                    "worst_shell_grad_nmae_pct": worst_gradient,
                    "boundary_two_shells_pass": bool(boundary_pass),
                    "score": prior_core["rho_nmape_pct"] / 5.0 + prior_core["grad_nmae_pct"] / 15.0,
                }
            )
    passing = [candidate for candidate in candidates if candidate["passes"]]
    if not passing:
        return None, None, candidates
    preference = {
        "calibrated_method_matched_promolecular": 0,
        "method_matched_promolecular": 1,
        "central_method_matched_proatom": 2,
    }
    selected = min(
        passing,
        key=lambda candidate: (
            -candidate["inner_radius_norm"],
            candidate["score"],
            preference[candidate["prior"]],
        ),
    )
    return selected["prior"], selected["inner_radius_norm"], candidates


def select_outer(
    values: dict[str, np.ndarray],
    physical_density: np.ndarray,
    physical_gradient: np.ndarray,
    vdw_radius: float,
    inner: float,
) -> tuple[float | None, dict | None, list[dict]]:
    radii = sorted(float(value) for value in np.unique(values["r_norm_nominal"]))
    accuracy_max = max(radii)
    outers = [radius for radius in radii if radius > inner + 1e-7]
    # Endpoint-only evaluation cannot test a C2 connector: at both endpoints
    # the route is exactly one of its inputs and the gate derivative is zero.
    # Require two genuinely interior shells whenever the frozen radial grid
    # permits it.  The coarse 0.16/0.18/0.20 tail permits only one, which is
    # recorded explicitly and audited later on a denser validation grid.
    max_transition_shells = max(
        (
            sum(inner + 1e-7 < radius < outer - 1e-7 for radius in radii)
            for outer in outers
        ),
        default=0,
    )
    required_transition_shells = min(2, max_transition_shells)
    candidates = []
    for outer in outers:
        density, gradient, effective_log = hybrid_prediction(
            values, physical_density, physical_gradient, vdw_radius, inner, outer
        )
        report = method_report(values, density, gradient, accuracy_max)
        primary_shells = [
            metrics for radius, metrics in report["shells"].items()
            if 0.01 - 1e-7 <= float(radius) <= accuracy_max + 1e-7
        ]
        worst_density = max(item["rho_nmape_pct"] for item in primary_shells)
        worst_gradient = max(item["grad_nmae_pct"] for item in primary_shells)
        transition_radii = [
            radius for radius in radii if inner + 1e-7 < radius < outer - 1e-7
        ]
        transition_mask = (values["r_norm"] > inner) & (values["r_norm"] < outer)
        transition_metrics = (
            aggregate_metrics(values, density, gradient, transition_mask)
            if np.any(transition_mask)
            else None
        )
        # b_Z is an evidence boundary, not merely the end of a predeclared
        # plotting window.  Require raw PaiNN to Pareto-dominate the physical
        # prior in both density and total-gradient error at b_Z and the next
        # available shell.  This makes the outer trust claim visible in the
        # final one-figure comparison.
        outer_index = radii.index(outer)
        dominance_radii = radii[outer_index : outer_index + 2]
        raw_density = values["raw_rho_stable"].astype(np.float64)
        raw_gradient = values["raw_grad_stable"].astype(np.float64)
        dominance_shells = []
        for radius in dominance_radii:
            shell = np.isclose(
                values["r_norm_nominal"], radius, rtol=0.0, atol=1e-7
            )
            physical_shell = aggregate_metrics(
                values, physical_density, physical_gradient, shell
            )
            raw_shell = aggregate_metrics(values, raw_density, raw_gradient, shell)
            dominance_shells.append(
                {
                    "r_norm": radius,
                    "raw_rho_nmape_pct": raw_shell["rho_nmape_pct"],
                    "physical_rho_nmape_pct": physical_shell["rho_nmape_pct"],
                    "raw_grad_nmae_pct": raw_shell["grad_nmae_pct"],
                    "physical_grad_nmae_pct": physical_shell["grad_nmae_pct"],
                    "raw_pareto_dominates": bool(
                        raw_shell["rho_nmape_pct"] < physical_shell["rho_nmape_pct"]
                        and raw_shell["grad_nmae_pct"] < physical_shell["grad_nmae_pct"]
                    ),
                }
            )
        outer_dominance_pass = bool(
            len(dominance_shells) == 2
            and all(item["raw_pareto_dominates"] for item in dominance_shells)
        )
        passes = bool(
            report["rho_nmape_pct"] < 5.0
            and worst_density < 10.0
            and worst_gradient < 15.0
            and len(transition_radii) >= required_transition_shells
            and outer_dominance_pass
            and (
                transition_metrics is None
                or transition_metrics["grad_nmae_pct"] < 15.0
            )
            and np.all(np.isfinite(density))
            and np.all(np.isfinite(gradient))
            and int(np.sum(effective_log > 88.7)) == 0
        )
        candidates.append(
            {
                "outer_radius_norm": outer,
                "passes": passes,
                "required_transition_shells": required_transition_shells,
                "transition_shells": len(transition_radii),
                "transition_radii_norm": transition_radii,
                "transition_metrics": transition_metrics,
                "outer_dominance_pass": outer_dominance_pass,
                "outer_dominance_shells": dominance_shells,
                "rho_nmape_pct": report["rho_nmape_pct"],
                "grad_nmae_pct": report["grad_nmae_pct"],
                "worst_shell_rho_nmape_pct": worst_density,
                "worst_shell_grad_nmae_pct": worst_gradient,
                "report": report,
            }
        )
    passing = [candidate for candidate in candidates if candidate["passes"]]
    if not passing:
        # A nearest-looking candidate is not a validated connector.  Returning
        # None forces the caller to deploy exact identity rather than silently
        # turning a failed validation candidate into a production route.
        return None, None, candidates
    selected = min(passing, key=lambda candidate: candidate["outer_radius_norm"])
    return selected["outer_radius_norm"], selected, candidates


def forced_anomaly_safety(
    values: dict[str, np.ndarray],
    density: np.ndarray,
    gradient: np.ndarray,
    effective_log: np.ndarray,
) -> dict:
    """Report whether forced validation anomaly centers are finite after routing."""

    mask = values.get("forced_anomaly_center")
    if mask is None:
        return {"forced_points": 0, "safe": True, "reason": "no forced-anomaly field"}
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return {"forced_points": 0, "safe": True, "reason": "no forced anomaly centers"}
    finite_density = np.isfinite(density[mask]) & (density[mask] >= 0.0)
    finite_gradient = np.all(np.isfinite(gradient[mask]), axis=1)
    finite_log = np.isfinite(effective_log[mask]) & (effective_log[mask] <= 88.7)
    safe = finite_density & finite_gradient & finite_log
    return {
        "forced_points": int(mask.sum()),
        "safe_points": int(safe.sum()),
        "safe": bool(np.all(safe)),
        "max_effective_log": float(np.max(effective_log[mask])),
        "nonfinite_density_points": int(np.sum(~finite_density)),
        "nonfinite_gradient_points": int(np.sum(~finite_gradient)),
        "overflow_log_points": int(np.sum(~finite_log)),
    }


def vdw_radius_for_values(
    values: dict[str, np.ndarray],
    z: int,
    *artifacts: dict,
) -> float:
    """Recover VdW radius without assuming every calibration contains Z."""

    if "vdw_radius_angs" in values:
        radius = np.asarray(values["vdw_radius_angs"], dtype=np.float64)
        if len(radius) and np.all(np.isfinite(radius)) and float(radius[0]) > 0.0:
            return float(radius[0])
    for artifact in artifacts:
        specification = artifact.get("elements", {}).get(str(z))
        if specification and "vdw_radius_angs" in specification:
            return float(specification["vdw_radius_angs"])
    raise ValueError(f"no VdW radius is available for Z={z}")


def environment_residual_metrics(
    values: dict[str, np.ndarray],
    predicted_density: np.ndarray,
    mask: np.ndarray,
) -> dict:
    target_log = np.log(np.maximum(values["target"].astype(np.float64), 1e-30))
    predicted_log = np.log(np.maximum(predicted_density, 1e-30))
    # Remove the mean separately for every physical center and radius.  A
    # radius-only mean mixes molecules and mistakes between-center offsets for
    # angular/environmental response.
    center = (
        values["dataset_index"].astype(np.int64) * np.int64(100000)
        + values["atom_index"].astype(np.int64)
    )
    target_parts = []
    predicted_parts = []
    for center_id in np.unique(center[mask]):
        center_mask = mask & (center == center_id)
        for radius in np.unique(values["r_norm_nominal"][center_mask]):
            group = center_mask & np.isclose(
                values["r_norm_nominal"], radius, rtol=0.0, atol=1e-7
            )
            target_parts.append(target_log[group] - target_log[group].mean())
            predicted_parts.append(predicted_log[group] - predicted_log[group].mean())
    target_residual = np.concatenate(target_parts)
    predicted_residual = np.concatenate(predicted_parts)
    ss_res = float(np.sum((predicted_residual - target_residual) ** 2))
    ss_tot = float(np.sum(target_residual**2))
    correlation = float(np.corrcoef(predicted_residual, target_residual)[0, 1]) if ss_tot > 0 else None
    return {
        "points": int(mask.sum()),
        "residual_rmse": float(np.sqrt(np.mean((predicted_residual - target_residual) ** 2))),
        "residual_r2": 1.0 - ss_res / max(ss_tot, 1e-300),
        "residual_pearson_r": correlation,
        "target_residual_rms": float(np.sqrt(np.mean(target_residual**2))),
        "predicted_residual_rms": float(np.sqrt(np.mean(predicted_residual**2))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--route-selection-features",
        "--validation",
        dest="route_selection_features",
        type=Path,
        nargs="+",
        required=True,
    )
    parser.add_argument("--calibrated-sto", type=Path, required=True)
    parser.add_argument("--calibrated-matched", type=Path, required=True)
    parser.add_argument("--recalibration-manifest", type=Path)
    parser.add_argument("--selection-partition", default="route_selection")
    parser.add_argument(
        "--max-inner-radius-norm",
        type=float,
        default=0.35,
        help=(
            "Largest validation-supported physical-core radius considered for a_Z. "
            "The frozen production table uses 0.320 for iodine, so the default "
            "window extends to 0.35 to reproduce it exactly."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        help="Optional compact full-domain comparison of all candidate priors.",
    )
    args = parser.parse_args()
    if not 0.01 <= args.max_inner_radius_norm <= 0.40:
        raise ValueError("--max-inner-radius-norm must lie in the calibrated [0.01, 0.40] window")

    arrays = load_many(args.route_selection_features)
    manifest = None
    if args.recalibration_manifest:
        manifest = read_json(args.recalibration_manifest)
        assert_disjoint_partitions(manifest)
        validate_feature_partition(
            arrays,
            manifest,
            args.selection_partition,
            purpose="element trust-route selection",
        )
        source = manifest["partitions"][args.selection_partition].get("source_partition")
        if source != "validation":
            raise ValueError("route selection must use the original validation partition")
    # ``center_is_nearest`` was added to the feature contract after the frozen
    # production validation features were generated.  Those frozen shells were
    # already nearest-center filtered by construction, so a missing field is
    # treated as all-True rather than rejected.
    if "center_is_nearest" not in arrays:
        arrays["center_is_nearest"] = np.ones(len(arrays["r_norm"]), dtype=bool)
    calibrated_sto = json.loads(args.calibrated_sto.read_text(encoding="utf-8"))
    calibrated_matched = json.loads(args.calibrated_matched.read_text(encoding="utf-8"))
    selections = {}
    comparison_rows = []
    for z in sorted(int(value) for value in np.unique(arrays["element"])):
        values = subset(
            arrays,
            (arrays["element"].astype(int) == z)
            & arrays["center_is_nearest"].astype(bool),
        )
        if not len(values["target"]):
            selections[str(z)] = {
                "atomic_number": z,
                "symbol": SYMBOLS.get(z, str(z)),
                "choice": "identity",
                "reason": "no selected-center point remained nearest after normalized-vdW filtering",
                "runtime_public_boundary_audit_required": False,
            }
            continue
        raw_density = values["raw_rho_stable"].astype(np.float64)
        raw_gradient = values["raw_grad_stable"].astype(np.float64)
        methods = physical_methods(values, z, calibrated_sto, calibrated_matched)
        accuracy_max = float(np.max(values["r_norm_nominal"]))
        reports = {
            "raw_painn_stable_bound": method_report(
                values, raw_density, raw_gradient, accuracy_max
            )
        }
        reports.update(
            {
                name: method_report(values, density, gradient, accuracy_max)
                for name, (density, gradient) in methods.items()
            }
        )
        for method, report in reports.items():
            comparison_rows.append(
                {
                    "atomic_number": z,
                    "symbol": SYMBOLS.get(z, str(z)),
                    "method": method,
                    "rho_nmape_pct": report["rho_nmape_pct"],
                    "grad_nmae_pct": report["grad_nmae_pct"],
                    "radial_grad_nmae_pct": report["radial_grad_nmae_pct"],
                    "tangential_grad_nmae_pct": report["tangential_grad_nmae_pct"],
                }
            )
        raw_primary = reports["raw_painn_stable_bound"]
        prior, inner, prior_candidates = select_prior_and_inner(
            values,
            methods,
            reports,
            max_inner_radius_norm=args.max_inner_radius_norm,
        )
        if prior is None:
            selections[str(z)] = {
                "atomic_number": z,
                "symbol": SYMBOLS.get(z, str(z)),
                "choice": "identity_with_validation_outside_outlier_fallback" if z == 1 else "identity",
                "reason": "no physical prior has a validated contiguous dominance interval",
                "validation_r_norm_max": accuracy_max,
                "nearest_center_points": int(len(values["target"])),
                "forced_anomaly_safety": forced_anomaly_safety(
                    values, raw_density, raw_gradient, values["raw_log"].astype(np.float64)
                ),
                "runtime_public_boundary_audit_required": False,
                "raw_metrics": {
                    key: value for key, value in raw_primary.items() if key != "shells"
                },
            }
            print(f"Z={z} {SYMBOLS.get(z, str(z))} identity", flush=True)
            continue
        vdw_radius = vdw_radius_for_values(values, z, calibrated_matched, calibrated_sto)
        physical_density, physical_gradient = methods[prior]
        outer, selected_outer, outer_candidates = select_outer(
            values, physical_density, physical_gradient, vdw_radius, inner
        )
        if outer is None or selected_outer is None:
            selections[str(z)] = {
                "atomic_number": z,
                "symbol": SYMBOLS.get(z, str(z)),
                "choice": "identity",
                "reason": "no outer C2 connector candidate passed validation; failed candidates are never deployed",
                "prior_that_passed_core_only": prior,
                "inner_radius_norm": inner,
                "validation_r_norm_max": accuracy_max,
                "nearest_center_points": int(len(values["target"])),
                "outer_candidates": outer_candidates,
                "runtime_public_boundary_audit_required": False,
                "raw_metrics": {
                    key: value for key, value in raw_primary.items() if key != "shells"
                },
            }
            print(
                f"Z={z} {SYMBOLS.get(z, str(z))} identity (no passing outer candidate)",
                flush=True,
            )
            continue
        hybrid_density, hybrid_gradient, effective_log = hybrid_prediction(
            values, physical_density, physical_gradient, vdw_radius, inner, outer
        )
        anomaly_safety = forced_anomaly_safety(
            values, hybrid_density, hybrid_gradient, effective_log
        )
        if not anomaly_safety["safe"]:
            selections[str(z)] = {
                "atomic_number": z,
                "symbol": SYMBOLS.get(z, str(z)),
                "choice": "identity",
                "reason": "forced validation anomaly center is not finite/safe under this candidate route",
                "prior_that_passed_core_and_outer": prior,
                "inner_radius_norm": inner,
                "outer_radius_norm": outer,
                "forced_anomaly_safety": anomaly_safety,
                "runtime_public_boundary_audit_required": False,
            }
            print(
                f"Z={z} {SYMBOLS.get(z, str(z))} identity (forced anomaly unsafe)",
                flush=True,
            )
            continue
        transition_mask = (values["r_norm"] > inner) & (values["r_norm"] < outer)
        outside = values["r_norm"] >= outer
        outside_difference = float(
            np.max(np.abs(hybrid_density[outside] - raw_density[outside]))
        ) if np.any(outside) else 0.0
        selected_prior = next(
            candidate
            for candidate in prior_candidates
            if candidate["prior"] == prior
            and abs(candidate["inner_radius_norm"] - inner) < 1e-7
        )
        selections[str(z)] = {
            "atomic_number": z,
            "symbol": SYMBOLS.get(z, str(z)),
            "choice": "C2_physics_data_trust_route",
            "prior": prior,
            "inner_radius_norm": inner,
            "outer_radius_norm": outer,
            "vdw_radius_angs": vdw_radius,
            "selection_partition": "route_selection",
            "validation_r_norm_max": accuracy_max,
            "nearest_center_points": int(len(values["target"])),
            "forced_anomaly_safety": anomaly_safety,
            "runtime_public_boundary_audit_required": True,
            "hybrid_metrics": {
                key: value
                for key, value in selected_outer["report"].items()
                if key != "shells"
            },
            "worst_shell_rho_nmape_pct": selected_outer["worst_shell_rho_nmape_pct"],
            "worst_shell_grad_nmae_pct": selected_outer["worst_shell_grad_nmae_pct"],
            "effective_log_gt_88p7": int(np.sum(effective_log > 88.7)),
            "outside_points": int(outside.sum()),
            "outside_max_abs_density_difference": outside_difference,
            "environment_transition": environment_residual_metrics(
                values, hybrid_density, transition_mask
            ) if np.any(transition_mask) else None,
            "core_selection_evidence": {
                key: selected_prior[key]
                for key in (
                    "passes",
                    "core_prior",
                    "core_raw",
                    "worst_shell_rho_nmape_pct",
                    "worst_shell_grad_nmae_pct",
                    "boundary_two_shells_pass",
                    "score",
                )
            },
            "outer_selection_evidence": {
                key: selected_outer[key]
                for key in (
                    "passes",
                    "required_transition_shells",
                    "transition_shells",
                    "transition_radii_norm",
                    "transition_metrics",
                    "outer_dominance_pass",
                    "outer_dominance_shells",
                )
            },
        }
        print(
            f"Z={z} {SYMBOLS.get(z, str(z))} prior={prior} a={inner:.4f} b={outer:.4f} "
            f"rho={selected_outer['report']['rho_nmape_pct']:.6f}% "
            f"grad={selected_outer['report']['grad_nmae_pct']:.6f}% pass={selected_outer['passes']}",
            flush=True,
        )

    payload = {
        "schema": "element-physics-data-trust-route-validation-selection-v3",
        "selection_partition": "route_selection",
        "route_selection_files": [str(path) for path in args.route_selection_features],
        "recalibration_manifest": (
            str(args.recalibration_manifest.resolve()) if args.recalibration_manifest else None
        ),
        "calibrated_sto": str(args.calibrated_sto),
        "calibrated_method_matched": str(args.calibrated_matched),
        "primary_accuracy_range": "element-specific observed validation range beginning at r_norm=0.01; r_norm<0.01 stability-only",
        "max_inner_radius_norm": args.max_inner_radius_norm,
        "acceptance": {
            "overall_rho_nmape_pct_lt": 5.0,
            "worst_shell_rho_nmape_pct_lt": 10.0,
            "worst_shell_grad_nmae_pct_lt": 15.0,
            "effective_log_gt_88p7": 0,
            "outside_identity": "exact",
        },
        "runtime_public_boundary_audit_required": True,
        "deployable_before_runtime_public_boundary_audit": False,
        "elements": selections,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output.resolve()}")
    if args.comparison_csv:
        selected_by_element = {
            int(key): value.get("prior") for key, value in selections.items()
        }
        for row in comparison_rows:
            row["selected_prior"] = (
                row["method"] == selected_by_element[row["atomic_number"]]
            )
        args.comparison_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.comparison_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0]))
            writer.writeheader()
            writer.writerows(comparison_rows)
        print(f"wrote {args.comparison_csv.resolve()}")


if __name__ == "__main__":
    main()
