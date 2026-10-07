#!/usr/bin/env python3
"""Retrospectively audit conservative pointwise safety on every routed element.

This does not pretend that finite transition explosions were observed for all
elements.  It asks the narrower deployment question: would the oxygen-selected
detector spuriously activate on the frozen cross-element controlled validation
table, and does every supported element have a defined catastrophic fallback?
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_element_trust_routes import physical_methods  # noqa: E402


SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}


def smootherstep(value: np.ndarray) -> np.ndarray:
    return value**3 * (value * (value * 6.0 - 15.0) + 10.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--router", type=Path, required=True)
    parser.add_argument("--calibrated-sto", type=Path, required=True)
    parser.add_argument("--calibrated-matched", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = np.load(args.validation, allow_pickle=False)
    values = {key: source[key] for key in source.files}
    router = json.loads(args.router.read_text(encoding="utf-8"))
    calibrated_sto = json.loads(args.calibrated_sto.read_text(encoding="utf-8"))
    calibrated_matched = json.loads(
        args.calibrated_matched.read_text(encoding="utf-8")
    )

    ordinary = {}
    total_transition = 0
    total_triggered = 0
    total_raw_gt7 = 0
    total_raw_gt7_outside_core = 0
    pointwise = router["pointwise_safety"]
    safety_elements = pointwise.get("elements", {})
    apply_to_all = bool(pointwise.get("apply_to_all_routed_elements", False))
    global_safety = {
        "log_residual_inner": float(pointwise.get("log_residual_inner", 0.5)),
        "log_residual_outer": float(pointwise.get("log_residual_outer", 3.0)),
        "raw_log_density_inner": float(pointwise.get("raw_log_density_inner", 6.0)),
        "raw_log_density_outer": float(pointwise.get("raw_log_density_outer", 7.0)),
        "fade_width_radius_norm": float(
            pointwise.get("fade_width_radius_norm", 0.005)
        ),
    }
    active_ordinary_elements = set()

    for z_text, route in router["elements"].items():
        z = int(z_text)
        mask = values["element"] == z
        subset = {key: value[mask] for key, value in values.items()}
        radius = subset["r_norm"].astype(np.float64)
        raw = subset["raw_log"].astype(np.float64)
        inner = float(route["inner_radius_norm"])
        outer = float(route["outer_radius_norm"])
        transition = (radius > inner) & (radius < outer)
        raw_gt7 = raw > 7.0
        total_raw_gt7 += int(raw_gt7.sum())
        total_raw_gt7_outside_core += int((raw_gt7 & (radius > inner)).sum())

        if z == 1:
            physical_log = np.log(
                np.maximum(subset["radial_ref_rho"].astype(np.float64), 1e-30)
            )
            residual = np.abs(raw - physical_log)
            activation = smootherstep(
                np.clip((residual - 1.0) / (2.0 - 1.0), 0.0, 1.0)
            )
            ordinary[z_text] = {
                "symbol": SYMBOLS[z],
                "coverage_mode": "existing_outlier_radial_reference",
                "transition_points": int(transition.sum()),
                "transition_max_abs_log_residual": float(residual[transition].max()),
                "transition_max_raw_log_density": float(raw[transition].max()),
                "transition_triggered_points": int((activation[transition] > 0).sum()),
                "finite_thresholds": {"log_residual_inner": 1.0, "log_residual_outer": 2.0},
                "nonfinite_fallback": "unconditional physical fallback for supported element",
            }
            continue

        methods = physical_methods(subset, z, calibrated_sto, calibrated_matched)
        physical_density = np.maximum(methods[route["prior"]][0], 1e-30)
        physical_log = np.log(physical_density)
        residual = np.abs(raw - physical_log)
        if not apply_to_all and z_text not in safety_elements:
            raise RuntimeError(f"ordinary routed element Z={z} lacks pointwise safety")
        safety = dict(global_safety)
        safety.update(safety_elements.get(z_text, {}))
        if not bool(safety.pop("enabled", True)):
            raise RuntimeError(f"ordinary routed element Z={z} disables pointwise safety")
        fade_width = float(safety.pop("fade_width_radius_norm", 0.005))
        safety.setdefault(
            "fade_start_radius_norm", max(inner, outer - fade_width)
        )
        active_ordinary_elements.add(z_text)
        residual_t = np.clip(
            (residual - float(safety["log_residual_inner"]))
            / (
                float(safety["log_residual_outer"])
                - float(safety["log_residual_inner"])
            ),
            0.0,
            1.0,
        )
        raw_t = np.clip(
            (raw - float(safety["raw_log_density_inner"]))
            / (
                float(safety["raw_log_density_outer"])
                - float(safety["raw_log_density_inner"])
            ),
            0.0,
            1.0,
        )
        residual_activation = smootherstep(residual_t)
        raw_activation = smootherstep(raw_t)
        activation = 1.0 - (
            (1.0 - residual_activation) * (1.0 - raw_activation)
        )
        triggered = transition & (activation > 0.0)
        total_transition += int(transition.sum())
        total_triggered += int(triggered.sum())
        ordinary[z_text] = {
            "symbol": SYMBOLS[z],
            "coverage_mode": "ordinary_pointwise_safety",
            "transition_points": int(transition.sum()),
            "transition_max_abs_log_residual": float(residual[transition].max()),
            "transition_p99_abs_log_residual": float(
                np.quantile(residual[transition], 0.99)
            ),
            "transition_max_raw_log_density": float(raw[transition].max()),
            "transition_triggered_points": int(triggered.sum()),
            "transition_raw_gt7_points": int((transition & raw_gt7).sum()),
            "finite_thresholds": safety,
            "nonfinite_fallback": "unconditional physical fallback for supported element",
        }

    expected = {str(z) for z in SYMBOLS if z != 1}
    actual = active_ordinary_elements
    payload = {
        "schema": "all-element-pointwise-safety-retrospective-assessment-v1",
        "assessment_date": "2026-07-22",
        "validation_source": str(args.validation),
        "scope": (
            "Retrospective false-trigger and coverage audit. O is the only element "
            "with empirically observed finite transition explosions; other elements "
            "are enabled as conservative extrapolation defense, not as a claim of "
            "observed failures or proven accuracy improvement."
        ),
        "design": {
            "ordinary_pointwise_elements": sorted(int(z) for z in actual),
            "hydrogen_policy": "existing outlier_radial_reference (do not stack ordinary valve)",
            "all_supported_nonfinite_fallback": True,
            "exact_finite_raw_identity_at_and_beyond_outer_boundary": True,
            "ordinary_element_set_complete": actual == expected,
        },
        "aggregate": {
            "ordinary_transition_points": total_transition,
            "ordinary_transition_triggered_points": total_triggered,
            "ordinary_transition_false_trigger_rate": (
                total_triggered / total_transition if total_transition else 0.0
            ),
            "controlled_raw_gt7_points_all_regions": total_raw_gt7,
            "controlled_raw_gt7_points_outside_physical_core": total_raw_gt7_outside_core,
        },
        "elements": ordinary,
        "decision": {
            "reasonable_for_defense_in_depth": (
                actual == expected and total_triggered == 0
            ),
            "finite_failure_confirmed_elements": [8],
            "unconfirmed_elements_must_not_be_described_as_observed_failures": [
                1, 6, 7, 9, 15, 16, 17, 35, 53
            ],
            "requires_future_element_specific_enriched_sampling": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
