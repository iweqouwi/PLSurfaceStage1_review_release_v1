#!/usr/bin/env python3
"""Materialize a post-training router without mutating a source YAML.

The generated JSON and fully expanded runtime YAML are intentionally separate
from the trained model configuration.  That makes the source weight/config
pair immutable and lets the same calibration machinery wrap any supported
PaiNN or Charge3Net checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from recalibration_common import portable, require_within, write_json_atomic  # noqa: E402
from src.train_qmmm import load_config_file, prepare_training_config  # noqa: E402


ROUTER_PRIORS = {
    "calibrated_method_matched_promolecular",
    "method_matched_promolecular",
    "central_method_matched_proatom",
    "c2_calibrated_central_method_matched_proatom",
}


def router_slot(config: dict) -> dict:
    """Return the active decoder mapping without hard-coding PaiNN paths."""

    model = config.get("model")
    if not isinstance(model, dict):
        raise ValueError("runtime config has no model mapping")
    backend = str(model.get("backbone", "")).lower()
    preferred = {
        "painn": ("painn", "deepdft_painn"),
        "charge3net": ("charge3net", "deepdft_charge3net"),
    }.get(backend, ())
    candidates = [*preferred, "painn", "deepdft_painn", "charge3net", "deepdft_charge3net"]
    for key in dict.fromkeys(candidates):
        branch = model.get(key)
        if isinstance(branch, dict) and isinstance(branch.get("probe_decoder"), dict):
            return branch["probe_decoder"]
    raise ValueError(
        "could not locate model.<backend>.probe_decoder in the expanded runtime config"
    )


def optional_hydrogen_fallback(selection: dict, radial: dict) -> dict | None:
    """Preserve the separately validated H discrepancy fallback when selected."""

    hydrogen_choice = selection.get("elements", {}).get("1", {})
    if hydrogen_choice.get("choice") != "identity_with_validation_outside_outlier_fallback":
        return None
    specification = radial.get("elements", {}).get("1")
    if specification is None:
        raise ValueError("H fallback was selected but the radial reference has no Z=1 entry")
    return {
        "prior": "outlier_radial_reference",
        "inner_radius_norm": 0.10,
        "outer_radius_norm": 0.12,
        "fit_r_norm_min": float(specification["fit_r_norm_min"]),
        "fit_r_norm_max": float(specification["fit_r_norm_max"]),
        "coefficients": specification["coefficients"],
        "outlier_log_residual_inner": 1.0,
        "outlier_log_residual_outer": 2.0,
        "claim": "identity unless validation-outside discrepancy triggers fallback",
    }


def build_router_payload(
    selection: dict,
    calibrated: dict,
    radial: dict,
    proatom_reference: Path,
) -> dict:
    """Build the portable router JSON from only validated, deployable routes."""

    elements: dict[str, dict] = {}
    hydrogen = optional_hydrogen_fallback(selection, radial)
    if hydrogen is not None:
        elements["1"] = hydrogen
    for z_text, chosen in sorted(
        selection.get("elements", {}).items(), key=lambda item: int(item[0])
    ):
        if chosen.get("choice") == "identity":
            # Identity is represented by the router's natural unsupported
            # branch.  Do not allocate a fake route or stale buffer for it.
            continue
        if chosen.get("choice") != "C2_physics_data_trust_route":
            continue
        prior = str(chosen["prior"])
        if prior not in ROUTER_PRIORS:
            raise ValueError(
                f"Z={z_text} selected unsupported deployment prior {prior!r}; "
                "rerun route selection with a router-constructible prior"
            )
        specification = {
            "prior": prior,
            "inner_radius_norm": float(chosen["inner_radius_norm"]),
            "outer_radius_norm": float(chosen["outer_radius_norm"]),
        }
        if prior == "calibrated_method_matched_promolecular":
            fitted = calibrated.get("elements", {}).get(z_text)
            if fitted is None:
                raise ValueError(
                    f"Z={z_text} selected a calibrated route but is absent from the calibration artifact"
                )
            specification.update(
                {
                    "fit_r_norm_min": float(fitted["fit_r_norm_min"]),
                    "fit_r_norm_max": float(fitted["fit_r_norm_max"]),
                    "coefficients": fitted["coefficients"],
                }
            )
        else:
            specification.update(
                {
                    "fit_r_norm_min": 0.0,
                    "fit_r_norm_max": 1.0,
                    "coefficients": [0.0],
                }
            )
        elements[z_text] = specification
    if not elements:
        raise ValueError("route selection contains no deployable non-identity elements")
    return {
        "schema": "element-physics-trust-router-recalibrated-v1",
        "enabled": True,
        "deployment_status": "requires_frozen_validation_selection_and_test_boundary_audit",
        "proatom_reference": portable(proatom_reference),
        "pointwise_safety": {
            "enabled": True,
            "apply_to_all_routed_elements": True,
            "log_residual_inner": 0.5,
            "log_residual_outer": 3.0,
            "raw_log_density_inner": 6.0,
            "raw_log_density_outer": 7.0,
            "fade_width_radius_norm": 0.005,
            "elements": {},
        },
        "elements": elements,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--calibrated-matched", type=Path, required=True)
    parser.add_argument("--radial-reference", type=Path, required=True)
    parser.add_argument("--proatom-reference", type=Path, required=True)
    parser.add_argument("--template-runtime-config", type=Path, required=True)
    parser.add_argument("--output-router-json", type=Path, required=True)
    parser.add_argument("--output-runtime-config", type=Path, required=True)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Run directory; both generated files must be located inside it.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory does not exist: {run_dir}")
    output_router = require_within(args.output_router_json, run_dir, label="router JSON")
    output_runtime = require_within(
        args.output_runtime_config, run_dir, label="runtime config"
    )
    if output_runtime.resolve() == args.template_runtime_config.expanduser().resolve():
        raise ValueError("--output-runtime-config must not overwrite --template-runtime-config")

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    calibrated = json.loads(args.calibrated_matched.read_text(encoding="utf-8"))
    radial = json.loads(args.radial_reference.read_text(encoding="utf-8"))
    router = build_router_payload(
        selection,
        calibrated,
        radial,
        args.proatom_reference.expanduser().resolve(),
    )
    router["selection"] = portable(args.selection)
    write_json_atomic(output_router, router)

    # load_config_file resolves extends before we inject the router.  The
    # template remains byte-for-byte untouched, while the output is a complete
    # portable runtime configuration that build_model can reconstruct.
    runtime_config = prepare_training_config(load_config_file(args.template_runtime_config))
    slot = router_slot(runtime_config)
    model_router = dict(router)
    for metadata_key in ("schema", "selection", "deployment_status"):
        model_router.pop(metadata_key, None)
    slot["element_physics_trust_router"] = model_router
    output_runtime.parent.mkdir(parents=True, exist_ok=True)
    output_runtime.write_text(
        yaml.safe_dump(runtime_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"wrote {output_router}")
    print(f"wrote {output_runtime}")


if __name__ == "__main__":
    main()
