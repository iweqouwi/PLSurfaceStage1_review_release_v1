#!/usr/bin/env python3
"""Write one lock for the radial router and all-element safety coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[3]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def portable(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--router", type=Path, required=True)
    parser.add_argument("--bootstrap", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path, required=True)
    parser.add_argument("--calibrated-matched", type=Path, required=True)
    parser.add_argument("--proatoms", type=Path, required=True)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--oxygen-split", type=Path, required=True)
    parser.add_argument("--oxygen-centers", type=Path, required=True)
    parser.add_argument("--safety-evidence", type=Path, required=True)
    parser.add_argument("--all-element-assessment", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--router-implementation", type=Path, required=True)
    parser.add_argument("--painn-integration", type=Path, required=True)
    parser.add_argument("--e3-probe-integration", type=Path, required=True)
    parser.add_argument("--charge3net-integration", type=Path, required=True)
    parser.add_argument("--painn-config", type=Path, required=True)
    parser.add_argument("--charge3net-config", type=Path, required=True)
    parser.add_argument("--tip3p-release-config", type=Path, required=True)
    parser.add_argument("--wb97xd4-release-config", type=Path, required=True)
    parser.add_argument("--cross-backbone-test", type=Path, required=True)
    parser.add_argument("--iodine-core-proxy", type=Path, required=True)
    parser.add_argument(
        "--iodine-calibration-manifest",
        type=Path,
        help=(
            "Optional ORCA/Molden calibration bundle manifest.  The release may "
            "exclude the raw calibration inputs, in which case the lock simply "
            "does not record them."
        ),
    )
    parser.add_argument("--iodine-core-builder", type=Path, required=True)
    parser.add_argument("--iodine-runtime-verifier", type=Path, required=True)
    parser.add_argument("--iodine-radial-csv", type=Path, required=True)
    parser.add_argument("--iodine-sensitivity-csv", type=Path, required=True)
    parser.add_argument("--iodine-sensitivity-json", type=Path, required=True)
    parser.add_argument("--iodine-ch3i-csv", type=Path, required=True)
    parser.add_argument("--iodine-ch3i-json", type=Path, required=True)
    parser.add_argument("--iodine-deploy-a", type=Path, required=True)
    parser.add_argument("--iodine-deploy-b", type=Path, required=True)
    parser.add_argument("--iodine-deploy-c", type=Path, required=True)
    parser.add_argument("--iodine-artifact-test", type=Path, required=True)
    parser.add_argument("--iodine-runtime-test", type=Path, required=True)
    parser.add_argument("--iodine-deployment-test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    bootstrap = json.loads(args.bootstrap.read_text(encoding="utf-8"))
    router = json.loads(args.router.read_text(encoding="utf-8"))
    iodine_core = json.loads(args.iodine_core_proxy.read_text(encoding="utf-8"))
    safety_evidence = json.loads(args.safety_evidence.read_text(encoding="utf-8"))
    boundaries = {
        specification["symbol"]: {
            "prior": specification.get("prior"),
            "a_Z": specification.get("inner_radius_norm"),
            "b_Z": specification.get("outer_radius_norm"),
            "validation_r_norm_max": specification.get(
                "validation_r_norm_max",
                bootstrap["elements"][z_text]["validation_r_norm_max"],
            ),
            "choice": specification["choice"],
        }
        for z_text, specification in selection["elements"].items()
    }
    nonsignificant_core_tests = []
    for element in bootstrap["elements"].values():
        for metric, test in element.get("physical_core_vs_raw", {}).items():
            if not test["holm_reject_at_0p05"]:
                nonsignificant_core_tests.append(
                    {
                        "element": element["symbol"],
                        "metric": metric,
                        "holm_adjusted_p": test["holm_adjusted_p"],
                        "physical_pct": test["first_pct"],
                        "raw_pct": test["second_pct"],
                    }
                )
    files = {}
    for name, path in (
        ("checkpoint", args.checkpoint),
        ("config", args.config),
        ("router", args.router),
        ("validation_selection", args.selection),
        ("validation_cluster_bootstrap", args.bootstrap),
        ("merged_validation_data", args.validation_data),
        ("calibrated_method_matched_prior", args.calibrated_matched),
        ("method_matched_proatoms", args.proatoms),
        ("source_checkpoint", args.source_checkpoint),
        ("fixed_split", args.split),
        ("oxygen_fixed_split", args.oxygen_split),
        ("oxygen_centers", args.oxygen_centers),
        ("oxygen_safety_evidence", args.safety_evidence),
        ("all_element_safety_assessment", args.all_element_assessment),
        ("source_inventory", args.source_inventory),
        ("router_implementation", args.router_implementation),
        ("painn_integration", args.painn_integration),
        ("e3_probe_integration", args.e3_probe_integration),
        ("charge3net_integration", args.charge3net_integration),
        ("native_painn_config", args.painn_config),
        ("native_charge3net_config", args.charge3net_config),
        ("tip3p_release_deployment", args.tip3p_release_config),
        ("wb97xd4_release_deployment", args.wb97xd4_release_config),
        ("cross_backbone_router_test", args.cross_backbone_test),
        ("iodine_core_proxy", args.iodine_core_proxy),
        ("iodine_core_builder", args.iodine_core_builder),
        ("iodine_runtime_verifier", args.iodine_runtime_verifier),
        ("iodine_radial_csv", args.iodine_radial_csv),
        ("iodine_sensitivity_csv", args.iodine_sensitivity_csv),
        ("iodine_sensitivity_json", args.iodine_sensitivity_json),
        ("iodine_ch3i_csv", args.iodine_ch3i_csv),
        ("iodine_ch3i_json", args.iodine_ch3i_json),
        ("iodine_deploy_A", args.iodine_deploy_a),
        ("iodine_deploy_B", args.iodine_deploy_b),
        ("iodine_deploy_C", args.iodine_deploy_c),
        ("iodine_artifact_test", args.iodine_artifact_test),
        ("iodine_runtime_test", args.iodine_runtime_test),
        ("iodine_deployment_test", args.iodine_deployment_test),
    ):
        files[name] = {"path": portable(path), "sha256": sha256(path)}
    if args.iodine_calibration_manifest is not None:
        files["iodine_calibration_manifest"] = {
            "path": portable(args.iodine_calibration_manifest),
            "sha256": sha256(args.iodine_calibration_manifest),
        }
    payload = {
        "schema": "element-routed-pointwise-safety-model-lock-v6",
        "status": (
            "method_matched_router_locked_with_optional_iodine_core_proxy"
        ),
        "locked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "task": "electron density and electron-density gradient prediction only",
        "method": (
            "Element-specific physical/data trust route: physical prior through a_Z, "
            "quintic C2 log-density transition from a_Z to b_Z, and exact raw PaiNN "
            "log field at and beyond b_Z. The oxygen-selected conservative smooth "
            "detector guards every ordinary routed element; H retains its validated "
            "outlier radial fallback, and all supported elements fall back on NaN/Inf. "
            "The shared module is integrated after both PaiNN-native and Charge3Net-E3 "
            "raw density readouts; physical tables remain method-specific. An optional "
            "finite-nucleus scalar-X2C neutral-atom AE-minus-ECP correction then restores "
            "iodine's 28 removed core electrons inside a compact absolute-radius gate."
        ),
        "pointwise_safety": router["pointwise_safety"],
        "pointwise_safety_decision": safety_evidence["decision"],
        "boundaries": boundaries,
        "hydrogen_exception": (
            "No fixed physical region is claimed. PaiNN is identity unless a log-density "
            "discrepancy outside the validation envelope activates the locked radial fallback."
        ),
        "iodine_core_reconstruction": {
            "status": "optional_deployment_overlay_not_a_learned_checkpoint_tensor",
            "schema": iodine_core["schema"],
            "definition": iodine_core["definition"],
            "recommended_profile": iodine_core["recommended_profile"],
            "gate": iodine_core["gate"],
            "methods": sorted(iodine_core["methods"]),
            "model_mapping": {
                "A_r2scan3c": "r2scan3c_def2_mtzvpp",
                "B_wb97xd4": "wb97xd4_def2_tzvp",
                "C_tip3p_r2scan3c": "r2scan3c_def2_mtzvpp",
            },
            "claim_boundary": (
                "Approximate core-restored AE density only. The source is a "
                "finite-nucleus scalar-X2C exported-orbital density proxy, not a "
                "picture-change-corrected four-component molecular AE density."
            ),
        },
        "boundary_selection": (
            "Validation only. Heavy-element outer validation was extended to r_norm=0.60; "
            "b_Z requires raw PaiNN to Pareto-dominate the selected physical prior in both "
            "density and total-gradient error at b_Z and the next observed shell."
        ),
        "statistical_disclosure": {
            "test": bootstrap["main_test"],
            "multiplicity": bootstrap["multiplicity"],
            "nonsignificant_after_holm": nonsignificant_core_tests,
        },
        "accuracy_domain": (
            "Element-specific observed validation range beginning at r_norm=0.01: "
            "H/C/N/O/F through 0.20 and P/S/Cl/Br/I through 0.60; "
            "r_norm<0.01 is stability-only."
        ),
        "test_status": (
            "The all-element valve is locked as defense-in-depth coverage. "
            "Element-specific enriched sampling and a new disjoint ten-element test "
            "are still required before claiming observed-failure correction. "
            "The iodine core proxy has paired atomic calibration and one CH3I transfer "
            "sanity check; the independent A/B model test sets are not available locally, "
            "so no molecular all-electron test-set accuracy is claimed."
        ),
        "files": files,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
