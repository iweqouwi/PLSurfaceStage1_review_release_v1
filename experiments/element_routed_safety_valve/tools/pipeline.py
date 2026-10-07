#!/usr/bin/env python3
"""Rebuild and verify the unified element-routed safety-valve package.

Run this entry point from anywhere. Trust-route analysis needs NumPy, SciPy,
and matplotlib. Strict checkpoint verification additionally needs the project
PyTorch environment. Generated rank shards and verbose run logs deliberately
live outside this package; only frozen inputs and merged evidence are canonical.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path


EXPERIMENT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
TOOLS = EXPERIMENT / "tools"
DATA = EXPERIMENT / "data" / "validation_features.npz"
SELECTION = EXPERIMENT / "manifests" / "route_selection.json"
METRICS = EXPERIMENT / "results" / "validation_metrics.json"
CURVES = EXPERIMENT / "results" / "radial_error_curves.csv"
PRIOR_COMPARISON = EXPERIMENT / "results" / "prior_comparison.csv"
SAFETY = EXPERIMENT / "results" / "safety_evidence.json"
ALL_ELEMENT_ASSESSMENT = (
    EXPERIMENT / "results" / "all_element_safety_assessment.json"
)
CALIBRATED_STO = EXPERIMENT / "artifacts" / "calibrated_promolecular_references.json"
CALIBRATED_MATCHED = (
    EXPERIMENT / "artifacts" / "calibrated_method_matched_promolecular_references.json"
)
PROATOMS = EXPERIMENT / "artifacts" / "method_matched_proatoms.json"
RADIAL_REFERENCE = EXPERIMENT / "artifacts" / "hydrogen_radial_reference.json"
ROUTER = EXPERIMENT / "manifests" / "router_config.json"
CONFIG = EXPERIMENT / "configs" / "router_safety.yaml"
CHECKPOINT = EXPERIMENT / "artifacts" / "router_checkpoint.pt"
SOURCE_CHECKPOINT = ROOT / "models" / "r2scan3c_painn_paper_archive" / "checkpoint.pt"
SPLIT = EXPERIMENT / "data" / "qmfield_pdb_group_split_seed42.json"
LOCK = EXPERIMENT / "manifests" / "model_lock.json"
SOURCE_INVENTORY = EXPERIMENT / "manifests" / "source_inventory.json"
FIGURE = EXPERIMENT / "figures" / "element_routed_trust"
IODINE_CORE = EXPERIMENT / "artifacts" / "iodine_delta_sad_core_proxy_v1.json"
IODINE_INPUTS = (
    EXPERIMENT / "artifacts" / "iodine_delta_sad_calibration_inputs_v1"
)
IODINE_RADIAL = (
    EXPERIMENT / "results" / "iodine_delta_sad_core_proxy_radial_v1.csv"
)
IODINE_SENSITIVITY_CSV = (
    EXPERIMENT / "results" / "iodine_delta_sad_radius_sensitivity_v1.csv"
)
IODINE_SENSITIVITY_JSON = (
    EXPERIMENT / "results" / "iodine_delta_sad_radius_sensitivity_v1.json"
)
IODINE_CH3I_CSV = (
    EXPERIMENT / "results" / "iodine_delta_sad_ch3i_sanity_v1.csv"
)
IODINE_CH3I_JSON = (
    EXPERIMENT / "results" / "iodine_delta_sad_ch3i_sanity_v1.json"
)
IODINE_BUILDER = TOOLS / "build_iodine_delta_sad_core_proxy.py"
IODINE_RUNTIME_VERIFIER = TOOLS / "verify_iodine_core_runtime.py"
IODINE_DEPLOYMENTS = {
    "A": EXPERIMENT / "configs" / "deploy_A_r2scan3c_iodine_core.yaml",
    "B": EXPERIMENT / "configs" / "deploy_B_wb97xd4_iodine_core.yaml",
    "C": EXPERIMENT / "configs" / "deploy_C_tip3p_r2scan3c_iodine_core.yaml",
}
IODINE_ARTIFACT_TEST = (
    EXPERIMENT / "tests" / "test_iodine_delta_sad_artifact.py"
)
IODINE_RUNTIME_TEST = (
    EXPERIMENT / "tests" / "test_iodine_ae_core_reconstruction.py"
)
IODINE_DEPLOYMENT_TEST = (
    EXPERIMENT / "tests" / "test_iodine_core_deployment_configs.py"
)


def rel(path: Path) -> str:
    """Return a repository-relative path for portable command arguments."""

    return str(path.resolve().relative_to(ROOT))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(script: str, *arguments: str) -> None:
    command = [sys.executable, str(TOOLS / script), *arguments]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def select() -> None:
    run(
        "select_element_trust_routes.py",
        "--validation", rel(DATA),
        "--calibrated-sto", rel(CALIBRATED_STO),
        "--calibrated-matched", rel(CALIBRATED_MATCHED),
        "--output", rel(SELECTION),
        "--comparison-csv", rel(PRIOR_COMPARISON),
    )


def build_router() -> None:
    run(
        "build_router_config.py",
        "--selection", rel(SELECTION),
        "--calibrated-matched", rel(CALIBRATED_MATCHED),
        "--radial-reference", rel(RADIAL_REFERENCE),
        "--proatom-reference", rel(PROATOMS),
        "--output-router-json", rel(ROUTER),
        "--runtime-config", rel(CONFIG),
    )


def assess_all_elements() -> None:
    run(
        "assess_all_element_pointwise_safety.py",
        "--validation", rel(DATA),
        "--router", rel(ROUTER),
        "--calibrated-sto", rel(CALIBRATED_STO),
        "--calibrated-matched", rel(CALIBRATED_MATCHED),
        "--output", rel(ALL_ELEMENT_ASSESSMENT),
    )


def build_iodine_core() -> None:
    """Rebuild the frozen radial proxy from the checked-in Molden orbitals."""
    run("build_iodine_delta_sad_core_proxy.py", "--overwrite")


def bootstrap() -> None:
    run(
        "bootstrap_router_checkpoint.py",
        "--config", rel(CONFIG),
        "--source-checkpoint", rel(SOURCE_CHECKPOINT),
        "--output", rel(CHECKPOINT),
    )


def lock() -> None:
    run(
        "write_model_lock.py",
        "--selection", rel(SELECTION),
        "--checkpoint", rel(CHECKPOINT),
        "--config", rel(CONFIG),
        "--router", rel(ROUTER),
        "--bootstrap", rel(METRICS),
        "--validation-data", rel(DATA),
        "--calibrated-matched", rel(CALIBRATED_MATCHED),
        "--proatoms", rel(PROATOMS),
        "--source-checkpoint", rel(SOURCE_CHECKPOINT),
        "--split", rel(SPLIT),
        "--oxygen-split", rel(
            EXPERIMENT / "data" / "tip3p_r2scan3c_pdb_group_seed42_80_10_10.json"
        ),
        "--oxygen-centers", rel(
            EXPERIMENT / "data" / "oxygen_centers_seed20260721.json"
        ),
        "--safety-evidence", rel(SAFETY),
        "--all-element-assessment", rel(ALL_ELEMENT_ASSESSMENT),
        "--source-inventory", rel(SOURCE_INVENTORY),
        "--router-implementation", rel(ROOT / "src" / "models" / "physics_trust_router.py"),
        "--painn-integration", rel(ROOT / "src" / "models" / "deepdft_painn.py"),
        "--e3-probe-integration", rel(ROOT / "src" / "models" / "e3_probe_decoder.py"),
        "--charge3net-integration", rel(ROOT / "src" / "models" / "charge3net_adapter.py"),
        "--painn-config", rel(ROOT / "experiments/r2scan3c_base_train_eval/configs/painn_r2scan3c_base_train.yaml"),
        "--charge3net-config", rel(ROOT / "experiments/r2scan3c_base_train_eval/configs/charge3net_r2scan3c_base_train.yaml"),
        "--tip3p-release-config", rel(
            ROOT / "configs" / "release" / "tip3p_r2scan3c" / "painn_density.yaml"
        ),
        "--wb97xd4-release-config", rel(
            ROOT / "configs" / "release" / "wb97xd4" / "painn_density.yaml"
        ),
        "--cross-backbone-test", rel(
            ROOT / "tests" / "test_universal_router_integration.py"
        ),
        "--iodine-core-proxy", rel(IODINE_CORE),
        "--iodine-core-builder", rel(IODINE_BUILDER),
        "--iodine-runtime-verifier", rel(IODINE_RUNTIME_VERIFIER),
        "--iodine-radial-csv", rel(IODINE_RADIAL),
        "--iodine-sensitivity-csv", rel(IODINE_SENSITIVITY_CSV),
        "--iodine-sensitivity-json", rel(IODINE_SENSITIVITY_JSON),
        "--iodine-ch3i-csv", rel(IODINE_CH3I_CSV),
        "--iodine-ch3i-json", rel(IODINE_CH3I_JSON),
        "--iodine-deploy-a", rel(IODINE_DEPLOYMENTS["A"]),
        "--iodine-deploy-b", rel(IODINE_DEPLOYMENTS["B"]),
        "--iodine-deploy-c", rel(IODINE_DEPLOYMENTS["C"]),
        "--iodine-artifact-test", rel(IODINE_ARTIFACT_TEST),
        "--iodine-runtime-test", rel(IODINE_RUNTIME_TEST),
        "--iodine-deployment-test", rel(IODINE_DEPLOYMENT_TEST),
        "--output", rel(LOCK),
    )


def verify_hashes() -> None:
    payload = json.loads(LOCK.read_text(encoding="utf-8"))
    for name, record in payload["files"].items():
        path = Path(record["path"])
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            raise FileNotFoundError(f"lock file {name} is missing: {path}")
        actual = sha256(path)
        if actual != record["sha256"]:
            raise RuntimeError(
                f"lock hash mismatch for {name}: {actual} != {record['sha256']}"
            )
        print(f"PASS hash {name}: {actual[:12]}")


def verify_iodine_core_science() -> None:
    """Audit the optional core proxy without trusting its builder outputs."""
    import numpy as np

    artifact = json.loads(IODINE_CORE.read_text(encoding="utf-8"))
    if artifact.get("schema") != "iodine-delta-sad-core-proxy-v1":
        raise RuntimeError("unexpected iodine core artifact schema")
    if artifact.get("recommended_profile") != "compact_0p35_0p50":
        raise RuntimeError("the locked iodine profile must remain compact_0p35_0p50")
    expected_methods = {
        "r2scan3c_def2_mtzvpp": PROATOMS,
        "wb97xd4_def2_tzvp": (
            ROOT / "models/shared/wb97xd4_element_physics_proatoms.json"
        ),
    }
    if set(artifact.get("methods", {})) != set(expected_methods):
        raise RuntimeError("iodine core artifact method coverage mismatch")

    provenance = artifact["provenance"]
    if provenance["generator_sha256"] != sha256(IODINE_BUILDER):
        raise RuntimeError("iodine builder hash does not match the artifact")
    manifest_path = IODINE_INPUTS / "manifest.json"
    if manifest_path.is_file():
        if provenance["calibration_input_manifest_sha256"] != sha256(manifest_path):
            raise RuntimeError("iodine calibration manifest hash mismatch")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, calculation in manifest["calculations"].items():
            for field, hash_field in (
                ("packaged_input", "packaged_input_sha256"),
                ("packaged_clean_molden", "packaged_clean_molden_sha256"),
            ):
                path = IODINE_INPUTS / calculation[field]
                if calculation[hash_field] != sha256(path):
                    raise RuntimeError(f"iodine calibration input hash mismatch: {path}")
            if "_ae_" in name:
                input_text = (IODINE_INPUTS / calculation["packaged_input"]).read_text(
                    encoding="utf-8"
                )
                if "finitenuc" not in input_text.lower():
                    raise RuntimeError(f"finite nucleus is not enabled for {name}")
    else:
        # The ORCA/Molden calibration bundle is deliberately excluded from the
        # release.  Its absence is not an integrity failure: the artifact
        # records the bundle hashes, and the artifact itself is hash-locked.
        print("SKIP iodine calibration-bundle hashes (bundle not shipped in release)")

    bohr_to_ang = 0.529177210903
    for method_name, proatom_path in expected_methods.items():
        method = artifact["methods"][method_name]
        counts = (
            float(method["ae_explicit_electrons"]),
            float(method["ecp_explicit_electrons"]),
            float(method["removed_core_electrons"]),
        )
        if counts != (53.0, 25.0, 28.0):
            raise RuntimeError(f"{method_name}: expected a 53-25=28 electron pair")
        if method["compatible_proatom_reference_sha256"] != sha256(proatom_path):
            raise RuntimeError(f"{method_name}: pro-atom compatibility hash mismatch")
        raw_integral = method["radial_electron_integrals_to_15_angs"]["raw_delta"]
        if abs(float(raw_integral) - 28.0) > 5.0e-4:
            raise RuntimeError(f"{method_name}: raw AE-ECP integral is not 28 e")

        spline = method["delta_density_spline"]
        knots = np.asarray(spline["knots_radius_angs"], dtype=np.float64)
        coefficients = np.asarray(
            spline["coefficients_descending_power"], dtype=np.float64
        )
        if coefficients.shape != (4, len(knots) - 1):
            raise RuntimeError(f"{method_name}: invalid cubic PPoly shape")
        if not np.all(np.isfinite(coefficients)) or not np.all(np.diff(knots) > 0):
            raise RuntimeError(f"{method_name}: invalid cubic PPoly values")

        for profile_name, profile in method["profiles"].items():
            inner = float(profile["inner_radius_angs"])
            outer = float(profile["outer_radius_angs"])
            scale = float(profile["scale_to_28"])
            if profile_name == "compact_0p35_0p50" and (inner, outer) != (0.35, 0.50):
                raise RuntimeError("compact iodine profile radii changed")
            if profile_name == "wide_0p40_0p60" and (inner, outer) != (0.40, 0.60):
                raise RuntimeError("wide iodine profile radii changed")

            # A cubic PPoly times the quintic gate and r^2 has degree ten.
            # Twelve-point Gauss-Legendre integration on every spline interval
            # is an independent, round-off-limited check of the stored scale.
            breaks = np.unique(
                np.concatenate(
                    ([0.0, inner, outer], knots[(knots > 0.0) & (knots < outer)])
                )
            )
            nodes, weights = np.polynomial.legendre.leggauss(12)
            integral = 0.0
            minimum = float("inf")
            for left, right in zip(breaks[:-1], breaks[1:]):
                radius = 0.5 * (right - left) * nodes + 0.5 * (right + left)
                interval = np.searchsorted(knots, radius, side="right") - 1
                interval = np.clip(interval, 0, len(knots) - 2)
                dx = radius - knots[interval]
                delta = (
                    (coefficients[0, interval] * dx + coefficients[1, interval])
                    * dx
                    + coefficients[2, interval]
                ) * dx + coefficients[3, interval]
                minimum = min(minimum, float(np.min(delta)))
                t = np.clip((radius - inner) / (outer - inner), 0.0, 1.0)
                gate = 1.0 - (6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3)
                values = scale * gate * delta * radius**2
                integral += 0.5 * (right - left) * float(np.dot(weights, values))
            integral *= 4.0 * np.pi / bohr_to_ang**3
            if minimum < -1.0e-9 or abs(integral - 28.0) > 2.0e-6:
                raise RuntimeError(
                    f"{method_name}/{profile_name}: invalid nonnegative 28-e correction"
                )
        print(
            f"PASS iodine core {method_name}: raw_delta={raw_integral:.6f} e, "
            "all profiles independently integrate to 28 e"
        )

    sanity = json.loads(IODINE_CH3I_JSON.read_text(encoding="utf-8"))
    shell_limits = {
        "0p00_0p20_angs": 0.01,
        "0p20_0p30_angs": 0.02,
        "0p30_0p40_angs": 0.5,
        "0p40_0p50_angs": 2.0,
    }
    shells = sanity["unscaled_neutral_atom_transfer"]["shells"]
    for name, upper_pct in shell_limits.items():
        observed = shells[name]["neutral_atom_vs_molecular_delta_radial_nmae_pct"]
        if float(observed) >= upper_pct:
            raise RuntimeError(f"CH3I atomic-delta transfer regression in {name}")
    compact = sanity["profiles"]["compact_0p35_0p50"]
    if abs(float(compact["proxy_integral_electrons_on_sample_grid"]) - 28.0) > 5e-5:
        raise RuntimeError("CH3I compact proxy does not integrate to 28 e")
    if float(compact["proxy_vs_molecular_delta_radial_nmae_pct"]) >= 0.6:
        raise RuntimeError("CH3I compact proxy radial NMAE exceeds 0.6%")
    print("PASS iodine CH3I transfer sanity and compact-gate acceptance")


def verify_science() -> None:
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))["elements"]
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))["elements"]
    for z_text, route in selection.items():
        if route["choice"] != "C2_physics_data_trust_route":
            continue
        evidence = route["outer_selection_evidence"]
        if not evidence["passes"] or not evidence["outer_dominance_pass"]:
            raise RuntimeError(f"Z={z_text} has an unaccepted outer boundary")
        if evidence["transition_shells"] < 2:
            raise RuntimeError(f"Z={z_text} has fewer than two transition shells")
        if len(evidence["outer_dominance_shells"]) != 2 or not all(
            row["raw_pareto_dominates"] for row in evidence["outer_dominance_shells"]
        ):
            raise RuntimeError(f"Z={z_text} lacks two-shell PaiNN dominance")
        outside = metrics[z_text]["outside_exact_identity"]
        if not outside["array_equal_density"] or not outside["array_equal_gradient"]:
            raise RuntimeError(f"Z={z_text} fails outside exact identity")
        print(
            f"PASS route {route['symbol']}: "
            f"a={route['inner_radius_norm']:.3f}, "
            f"b={route['outer_radius_norm']:.3f}"
        )

    safety = json.loads(SAFETY.read_text(encoding="utf-8"))
    selected = safety["selected_pointwise_safety"]
    if selected["element"] != 8 or selected["global_oxygen_boundaries_changed"]:
        raise RuntimeError("the empirically selected finite valve must remain O with fixed boundaries")
    fixed = safety["fixed_zero_shot_summary"]
    if fixed["test"]["after"]["rho_nmape_pct"] >= 1.0:
        raise RuntimeError("fixed-test safety regression: density NMAPE is not <1%")
    controlled = safety["selected_controlled_shell_evaluation"]["evaluations"]
    if controlled["train"]["center_pointwise_safety_transition"]["triggered_centers"]:
        raise RuntimeError("selected valve unexpectedly triggers a train center")
    for partition in ("validation", "test"):
        transition = controlled[partition]["by_route_region"]["c2_transition"]
        if transition["pointwise_safety"]["fully_physical"] < transition["raw_gt7"]:
            raise RuntimeError(f"{partition}: not every raw_log>7 point is protected")
    if not safety["source_log_audit"]["all_without_runtime_error"]:
        raise RuntimeError("historical source log audit contains a runtime error")
    assessment = json.loads(ALL_ELEMENT_ASSESSMENT.read_text(encoding="utf-8"))
    expected = {6, 7, 8, 9, 15, 16, 17, 35, 53}
    configured = set(assessment["design"]["ordinary_pointwise_elements"])
    if configured != expected:
        raise RuntimeError(f"ordinary all-element safety coverage mismatch: {configured}")
    if assessment["aggregate"]["ordinary_transition_triggered_points"] != 0:
        raise RuntimeError("all-element retrospective validation has false triggers")
    if not assessment["design"]["all_supported_nonfinite_fallback"]:
        raise RuntimeError("universal supported-element nonfinite fallback is disabled")
    print("PASS oxygen empirical evidence plus conservative all-element coverage audit")
    verify_iodine_core_science()


def verify_layout() -> None:
    allowed_markdown = {
        EXPERIMENT / "REPORT.md",
        EXPERIMENT / "TUTORIAL.md",
        EXPERIMENT / "tools" / "RECALIBRATION_WORKFLOW.md",
    }
    markdown = [path for path in EXPERIMENT.rglob("*.md")]
    unexpected = sorted(set(markdown) - allowed_markdown)
    if unexpected:
        raise RuntimeError(f"unexpected Markdown files: {unexpected}")
    required = [
        DATA, SELECTION, METRICS, CURVES, PRIOR_COMPARISON, SAFETY,
        ALL_ELEMENT_ASSESSMENT, ROUTER,
        CONFIG, CHECKPOINT, LOCK, SOURCE_INVENTORY, FIGURE.with_suffix(".pdf"),
        IODINE_CORE, IODINE_BUILDER,
        IODINE_RUNTIME_VERIFIER,
        IODINE_RADIAL, IODINE_SENSITIVITY_CSV, IODINE_SENSITIVITY_JSON,
        IODINE_CH3I_CSV, IODINE_CH3I_JSON, *IODINE_DEPLOYMENTS.values(),
        IODINE_ARTIFACT_TEST, IODINE_RUNTIME_TEST, IODINE_DEPLOYMENT_TEST,
    ]
    # The ORCA/Molden calibration bundle is optional in the release: the
    # artifact records its hashes, and the artifact itself is hash-locked.
    if (IODINE_INPUTS / "manifest.json").is_file():
        required.append(IODINE_INPUTS / "manifest.json")
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    forbidden = [
        path for path in EXPERIMENT.rglob("*")
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".log"}
        or path.name.startswith("rank") or "_shard" in path.stem
    ]
    if forbidden:
        raise RuntimeError(f"non-canonical cache/log/shard files found: {forbidden[:5]}")
    print("PASS compact layout, allowed Markdown docs, and no logs/caches/shards")


def verify_checkpoint_and_tests() -> None:
    # Verification must not dirty the canonical experiment with import caches.
    sys.dont_write_bytecode = True
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "strict verification requires the project PyTorch environment"
        ) from error
    sys.path.insert(0, str(ROOT))
    from src.train_qmmm import build_model, load_config_file, prepare_training_config

    cfg = prepare_training_config(load_config_file(CONFIG))
    model = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"], strict=True)
    route = model.probe_readout.element_physics_trust_router
    router_payload = json.loads(ROUTER.read_text(encoding="utf-8"))
    portable_router = router_payload["elements"]
    if route.route_atomic_numbers.tolist() != [int(z) for z in portable_router]:
        raise RuntimeError("checkpoint route atomic-number buffers do not match config")
    for index, z in enumerate(route.route_atomic_numbers.tolist()):
        expected = portable_router[str(z)]
        if abs(float(route.inner_radii_norm[index]) - expected["inner_radius_norm"]) > 1e-7:
            raise RuntimeError(f"Z={z} inner boundary mismatch")
        if abs(float(route.outer_radii_norm[index]) - expected["outer_radius_norm"]) > 1e-7:
            raise RuntimeError(f"Z={z} outer boundary mismatch")
        coefficients = route.route_coefficients[index, :len(expected["coefficients"])]
        expected_coefficients = torch.tensor(
            expected["coefficients"], dtype=coefficients.dtype
        )
        if not torch.equal(coefficients.cpu(), expected_coefficients):
            raise RuntimeError(f"Z={z} checkpoint/config coefficient mismatch")
    ordinary = {6, 7, 8, 9, 15, 16, 17, 35, 53}
    enabled = {
        z for index, z in enumerate(route.route_atomic_numbers.tolist())
        if bool(route.pointwise_safety_enabled[index])
    }
    if enabled != ordinary:
        raise RuntimeError(f"strict reload all-element safety mismatch: {enabled}")
    print("PASS strict checkpoint reload, coefficients, and all-element safety buffers")

    deployment_checkpoints = {
        "A": CHECKPOINT,
        "B": ROOT / "models/wb97xd4_painn_density_archive/checkpoint.pt",
        "C": ROOT / "models/tip3p_painn_nci_density_base_archive/checkpoint.pt",
    }
    expected_methods = {
        "A": "r2scan3c_def2_mtzvpp",
        "B": "wb97xd4_def2_tzvp",
        "C": "r2scan3c_def2_mtzvpp",
    }
    for label, deployment_config in IODINE_DEPLOYMENTS.items():
        deployment_cfg = prepare_training_config(load_config_file(deployment_config))
        deployment_model = build_model(
            deployment_cfg, cutoff=float(deployment_cfg["graph"]["cutoff"])
        )
        deployment_saved = torch.load(
            deployment_checkpoints[label], map_location="cpu", weights_only=False
        )
        deployment_state = deployment_saved.get("model", deployment_saved)
        deployment_state = {
            key.removeprefix("module."): value
            for key, value in deployment_state.items()
        }
        deployment_model.load_state_dict(deployment_state, strict=True)
        core_router = deployment_model.probe_readout.element_physics_trust_router
        if not bool(core_router.core_reconstruction_enabled):
            raise RuntimeError(f"deployment {label} did not enable iodine reconstruction")
        if core_router.core_reconstruction_method != expected_methods[label]:
            raise RuntimeError(f"deployment {label} selected the wrong iodine method")
        if core_router.core_reconstruction_profile != "compact_0p35_0p50":
            raise RuntimeError(f"deployment {label} selected the wrong radial profile")
        if any(
            key.startswith("core_reconstruction_")
            for key in core_router.state_dict()
        ):
            raise RuntimeError(f"deployment {label} persisted a calibration buffer")

        atoms = torch.zeros((1, 3), dtype=torch.float64)
        numbers = torch.tensor([53])
        probes = torch.tensor(
            [[0.20, 0.0, 0.0], [0.50, 0.0, 0.0], [0.70, 0.0, 0.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        raw = 0.2 + 0.1 * probes[:, 0]
        core_router = core_router.double()
        rebuilt_log, rebuilt_public = core_router.forward_with_public_density(
            raw, atoms, numbers, probes, [1], [3]
        )
        if not torch.all(torch.isfinite(rebuilt_log)) or not torch.all(
            torch.isfinite(rebuilt_public)
        ):
            raise RuntimeError(f"deployment {label} produced a non-finite core density")
        gradient = torch.autograd.grad(rebuilt_public.sum(), probes)[0]
        if not torch.all(torch.isfinite(gradient)):
            raise RuntimeError(f"deployment {label} produced a non-finite gradient")
        print(
            f"PASS deployment {label}: strict checkpoint reload, "
            f"method={expected_methods[label]}, finite core/gradient"
        )
        del deployment_model, deployment_saved, deployment_state, core_router

    test_count = 0
    test_paths = [
        EXPERIMENT / "tests" / "test_physics_trust_router.py",
        EXPERIMENT / "tests" / "test_pointwise_safety_valve.py",
        ROOT / "tests" / "test_universal_router_integration.py",
    ]
    for test_path in test_paths:
        specification = importlib.util.spec_from_file_location(test_path.stem, test_path)
        module = importlib.util.module_from_spec(specification)
        assert specification.loader is not None
        specification.loader.exec_module(module)
        tests = [
            (name, getattr(module, name))
            for name in sorted(dir(module))
            if name.startswith("test_") and callable(getattr(module, name))
        ]
        for name, function in tests:
            function()
            test_count += 1
            print(f"PASS {name}")
    print(f"PASS {test_count} implementation and cross-backbone tests")

    iodine_runtime_path = IODINE_RUNTIME_VERIFIER
    iodine_specification = importlib.util.spec_from_file_location(
        iodine_runtime_path.stem, iodine_runtime_path
    )
    iodine_module = importlib.util.module_from_spec(iodine_specification)
    assert iodine_specification.loader is not None
    iodine_specification.loader.exec_module(iodine_module)
    iodine_module.verify_runtime()
    print("PASS formal A/B iodine core runtime verification")


def verify(strict: bool) -> None:
    verify_layout()
    verify_hashes()
    verify_science()
    if strict:
        verify_checkpoint_and_tests()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in (
        "select", "build-router", "assess-all-elements", "rebuild-router",
        "build-iodine-core", "bootstrap", "lock",
    ):
        sub.add_parser(name)
    verify_parser = sub.add_parser("verify")
    verify_parser.add_argument("--strict-checkpoint", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "select":
        select()
    elif args.command == "build-router":
        build_router()
    elif args.command == "assess-all-elements":
        assess_all_elements()
    elif args.command == "rebuild-router":
        select()
        build_router()
        assess_all_elements()
    elif args.command == "build-iodine-core":
        build_iodine_core()
    elif args.command == "bootstrap":
        bootstrap()
    elif args.command == "lock":
        lock()
    elif args.command == "verify":
        verify(args.strict_checkpoint)


if __name__ == "__main__":
    main()
