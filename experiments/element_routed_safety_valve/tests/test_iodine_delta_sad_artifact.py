"""Independent contracts for the checked-in iodine delta-SAD artifact."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.interpolate import PPoly


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = EXPERIMENT / "artifacts/iodine_delta_sad_core_proxy_v1.json"
INPUT_DIR = EXPERIMENT / "artifacts/iodine_delta_sad_calibration_inputs_v1"
SENSITIVITY_JSON = (
    EXPERIMENT / "results/iodine_delta_sad_radius_sensitivity_v1.json"
)
SENSITIVITY_CSV = (
    EXPERIMENT / "results/iodine_delta_sad_radius_sensitivity_v1.csv"
)
RADIAL_CSV = EXPERIMENT / "results/iodine_delta_sad_core_proxy_radial_v1.csv"
CH3I_JSON = EXPERIMENT / "results/iodine_delta_sad_ch3i_sanity_v1.json"
CH3I_CSV = EXPERIMENT / "results/iodine_delta_sad_ch3i_sanity_v1.csv"
BOHR_TO_ANG = 0.529177210903


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _radial_integral(radius_angs: np.ndarray, density: np.ndarray) -> float:
    radius_bohr = np.asarray(radius_angs, dtype=np.float64) / BOHR_TO_ANG
    return float(
        4.0
        * np.pi
        * simpson(np.asarray(density) * radius_bohr**2, x=radius_bohr)
    )


def _core_weight(radius_angs: np.ndarray, inner: float, outer: float) -> np.ndarray:
    t = np.clip((radius_angs - inner) / (outer - inner), 0.0, 1.0)
    return 1.0 - (6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3)


def test_provenance_hashes_and_electron_counts_are_locked():
    artifact = _json(ARTIFACT_PATH)
    if not (INPUT_DIR / "manifest.json").is_file():
        pytest.skip(
            "Original ORCA/Molden iodine calibration bundle is not included in the release"
        )
    manifest = _json(INPUT_DIR / "manifest.json")

    assert artifact["schema"] == "iodine-delta-sad-core-proxy-v1"
    assert artifact["coordinate_unit"] == "angstrom"
    assert artifact["density_unit"] == "electron/bohr^3"
    assert artifact["recommended_profile"] == "compact_0p35_0p50"
    assert artifact["proxy_scope"] == {
        "nuclear_model": "ORCA Gaussian finite nucleus (FiniteNuc)",
        "relativistic_hamiltonian": "scalar X2C",
        "density_representation": "spin-summed Molden orbital density",
        "picture_change_correction": "not applied or claimed",
        "claim": "cheap finite-nucleus scalar-X2C orbital-density core proxy",
        "recommended_output_name": "approximate core-restored AE density",
    }
    assert set(artifact["methods"]) == {
        "r2scan3c_def2_mtzvpp",
        "wb97xd4_def2_tzvp",
    }

    provenance = artifact["provenance"]
    assert provenance["generator_sha256"] == _sha256(
        EXPERIMENT / provenance["generator"]
    )
    manifest_path = ARTIFACT_PATH.parent / provenance["calibration_input_manifest"]
    assert manifest_path.resolve() == (INPUT_DIR / "manifest.json").resolve()
    assert provenance["calibration_input_manifest_sha256"] == _sha256(manifest_path)
    assert provenance["calibration_inputs"] == manifest

    assert "%rel FiniteNuc true end" in manifest["nuclear_model_policy"][
        "scalar_x2c_all_electron"
    ]
    assert "not claimed" in manifest["ae_proxy_scope"]
    for calculation_name, calculation in manifest["calculations"].items():
        assert calculation["terminated_normally"] is True
        packaged_input = INPUT_DIR / calculation["packaged_input"]
        assert calculation["packaged_input_sha256"] == _sha256(packaged_input)
        assert calculation["packaged_clean_molden_sha256"] == _sha256(
            INPUT_DIR / calculation["packaged_clean_molden"]
        )
        input_text = packaged_input.read_text(encoding="utf-8")
        if "_ae_" in calculation_name:
            assert "%rel FiniteNuc true end" in input_text
            assert calculation["finite_nucleus_model"] == "Gaussian"
            assert calculation["finite_nucleus_output_status"] == "ACTIVE"
        else:
            assert "FiniteNuc" not in input_text

    expected_proatoms = {
        "r2scan3c_def2_mtzvpp": (
            EXPERIMENT / "artifacts/method_matched_proatoms.json"
        ),
        "wb97xd4_def2_tzvp": (
            ROOT / "models/shared/wb97xd4_element_physics_proatoms.json"
        ),
    }
    for method_name, method in artifact["methods"].items():
        assert method["atomic_number"] == 53
        assert method["ae_explicit_electrons"] == 53.0
        assert method["ecp_explicit_electrons"] == 25.0
        assert method["removed_core_electrons"] == 28.0
        assert method["ae_proxy_calculation"]["nuclear_model"] == (
            "ORCA Gaussian finite nucleus (FiniteNuc)"
        )
        assert "no exact relativistic picture-change correction" in method[
            "ae_proxy_calculation"
        ]["density_scope"]
        assert method["compatible_proatom_reference_sha256"] == _sha256(
            expected_proatoms[method_name]
        )

        for role, expected in (("ae", 53.0), ("ecp", 25.0)):
            diagnostics = method["density_diagnostics"][role]
            assert diagnostics["occupied_electrons"] == pytest.approx(expected, abs=1e-12)
            assert diagnostics["trace_density_overlap_electrons"] == pytest.approx(
                expected, abs=2e-8
            )
            radial = method["radial_electron_integrals_to_15_angs"][role]
            assert radial == pytest.approx(expected, abs=4e-4)
        raw_delta = method["radial_electron_integrals_to_15_angs"]["raw_delta"]
        assert raw_delta == pytest.approx(28.0, abs=4e-4)


def test_spline_and_every_radius_profile_restore_28_electrons():
    artifact = _json(ARTIFACT_PATH)
    sensitivity = _json(SENSITIVITY_JSON)
    sensitivity_rows = _csv_rows(SENSITIVITY_CSV)
    assert sensitivity["schema"] == "iodine-delta-sad-radius-sensitivity-v1"
    assert len(sensitivity_rows) == 18

    csv_profiles = {
        (row["method"], row["profile"]): row for row in sensitivity_rows
    }
    for method_name, method in artifact["methods"].items():
        spline_payload = method["delta_density_spline"]
        knots = np.asarray(spline_payload["knots_radius_angs"], dtype=np.float64)
        coefficients = np.asarray(
            spline_payload["coefficients_descending_power"], dtype=np.float64
        )
        assert coefficients.shape == (4, len(knots) - 1)
        assert np.all(np.isfinite(coefficients))
        assert np.all(np.diff(knots) > 0.0)
        assert knots[0] == 0.0
        assert knots[-1] >= 0.60
        spline = PPoly(coefficients, knots, extrapolate=False)
        assert np.min(spline(np.linspace(0.0, 0.60, 20001))) >= -1e-10

        profiles = method["profiles"]
        assert len(profiles) == 9
        assert (
            profiles["compact_0p35_0p50"]["inner_radius_angs"],
            profiles["compact_0p35_0p50"]["outer_radius_angs"],
        ) == (0.35, 0.50)
        assert (
            profiles["wide_0p40_0p60"]["inner_radius_angs"],
            profiles["wide_0p40_0p60"]["outer_radius_angs"],
        ) == (0.40, 0.60)

        for profile_name, profile in profiles.items():
            inner = float(profile["inner_radius_angs"])
            outer = float(profile["outer_radius_angs"])
            scale = float(profile["scale_to_28"])
            assert profile["lambda"] == scale
            assert 1.0 < scale < 1.02
            assert scale * profile["unscaled_gated_electrons"] == pytest.approx(
                28.0, abs=1e-12
            )
            assert profile["normalized_integral_electrons"] == pytest.approx(
                28.0, abs=1e-12
            )

            # This dense Simpson audit is intentionally separate from the
            # builder's interval-wise Gauss-Legendre normalization.
            radius = np.unique(
                np.concatenate(
                    (
                        np.asarray([0.0, inner, outer]),
                        np.geomspace(1e-10, 0.02, 2000),
                        np.linspace(0.02, outer, 12001),
                    )
                )
            )
            correction = scale * _core_weight(radius, inner, outer) * spline(radius)
            assert _radial_integral(radius, correction) == pytest.approx(
                28.0, abs=2e-6
            )

            sensitivity_profile = sensitivity["methods"][method_name][profile_name]
            for field in (
                "inner_radius_angs",
                "outer_radius_angs",
                "unscaled_gated_electrons",
                "scale_to_28",
                "normalized_integral_electrons",
                "compatible_proatom_reference_sha256",
            ):
                assert sensitivity_profile[field] == profile[field]
            csv_row = csv_profiles[(method_name, profile_name)]
            assert float(csv_row["normalized_integral_electrons"]) == pytest.approx(
                28.0, abs=1e-12
            )

    # The smootherstep itself has zero first and second derivatives at both
    # endpoints; this is the C2 gate contract used by the runtime router.
    for t in (0.0, 1.0):
        first = -(30.0 * t**4 - 60.0 * t**3 + 30.0 * t**2)
        second = -(120.0 * t**3 - 180.0 * t**2 + 60.0 * t)
        assert first == 0.0
        assert second == 0.0


def test_radial_csv_reproduces_integrals_and_has_exact_outer_zero():
    artifact = _json(ARTIFACT_PATH)
    rows = _csv_rows(RADIAL_CSV)
    grouped = {
        method: [row for row in rows if row["method"] == method]
        for method in artifact["methods"]
    }
    assert sum(map(len, grouped.values())) == len(rows)

    for method_name, method_rows in grouped.items():
        method = artifact["methods"][method_name]
        assert len(method_rows) == artifact["provenance"]["radial_grid_points"]
        radius = np.asarray([float(row["radius_angs"]) for row in method_rows])
        rho_ae = np.asarray([float(row["rho_ae_e_per_bohr3"]) for row in method_rows])
        rho_ecp = np.asarray(
            [float(row["rho_ecp_e_per_bohr3"]) for row in method_rows]
        )
        raw_delta = np.asarray(
            [float(row["raw_delta_e_per_bohr3"]) for row in method_rows]
        )
        assert np.all(np.diff(radius) > 0.0)
        np.testing.assert_allclose(raw_delta, rho_ae - rho_ecp, rtol=0.0, atol=1e-12)
        integrals = method["radial_electron_integrals_to_15_angs"]
        assert _radial_integral(radius, rho_ae) == pytest.approx(integrals["ae"], abs=1e-11)
        assert _radial_integral(radius, rho_ecp) == pytest.approx(
            integrals["ecp"], abs=1e-11
        )
        assert _radial_integral(radius, raw_delta) == pytest.approx(
            integrals["raw_delta"], abs=1e-11
        )

        for profile_name in ("compact_0p35_0p50", "wide_0p40_0p60"):
            profile = method["profiles"][profile_name]
            outer = float(profile["outer_radius_angs"])
            weight = np.asarray(
                [float(row[f"{profile_name}_weight"]) for row in method_rows]
            )
            correction = np.asarray(
                [
                    float(row[f"{profile_name}_normalized_delta_e_per_bohr3"])
                    for row in method_rows
                ]
            )
            expected = float(profile["scale_to_28"]) * weight * raw_delta
            np.testing.assert_allclose(correction, expected, rtol=2e-15, atol=1e-12)
            assert np.all(weight[radius >= outer] == 0.0)
            assert np.all(correction[radius >= outer] == 0.0)


def test_ch3i_transfer_sanity_supports_a_compact_core_gate():
    artifact = _json(ARTIFACT_PATH)
    sanity = _json(CH3I_JSON)
    rows = _csv_rows(CH3I_CSV)
    assert sanity["schema"] == "iodine-delta-sad-ch3i-transfer-sanity-v1"
    assert sanity["recommended_profile"] == "compact_0p35_0p50"
    assert sanity["profiles"] == artifact["molecular_transfer_sanity"]["profiles"]
    assert sanity["unscaled_neutral_atom_transfer"]["shells"] == artifact[
        "molecular_transfer_sanity"
    ]["unscaled_neutral_atom_transfer_shells"]

    for role, expected in (("ae_ch3i", 62.0), ("ecp_ch3i", 34.0)):
        diagnostics = sanity["density_diagnostics"][role]
        assert diagnostics["occupied_electrons"] == expected
        assert diagnostics["trace_density_overlap_electrons"] == pytest.approx(
            expected, abs=3e-8
        )

    radius = np.asarray([float(row["radius_angs"]) for row in rows])
    molecular_delta = np.asarray(
        [float(row["molecular_delta_e_per_bohr3"]) for row in rows]
    )
    atom_delta = np.asarray(
        [float(row["neutral_atom_delta_e_per_bohr3"]) for row in rows]
    )
    assert radius[0] == 0.0
    assert radius[-1] == 0.80

    for profile_name, column in (
        ("compact_0p35_0p50", "compact_0p35_0p50_proxy_e_per_bohr3"),
        ("wide_0p40_0p60", "wide_0p40_0p60_proxy_e_per_bohr3"),
    ):
        profile = sanity["profiles"][profile_name]
        assert profile["comparison_kind"] == (
            "gated_normalized_proxy_vs_molecular_AE_minus_ECP_delta"
        )
        assert profile["gate_applied"] is True
        assert profile["electron_count_normalization_applied"] is True
        outer = float(profile["outer_radius_angs"])
        mask = radius <= outer
        proxy = np.asarray([float(row[column]) for row in rows])
        molecular_integral = _radial_integral(radius[mask], molecular_delta[mask])
        proxy_integral = _radial_integral(radius[mask], proxy[mask])
        radial_l1 = _radial_integral(
            radius[mask], np.abs(proxy[mask] - molecular_delta[mask])
        )
        molecular_l1 = _radial_integral(
            radius[mask], np.abs(molecular_delta[mask])
        )
        assert molecular_integral == pytest.approx(
            profile["molecular_ae_minus_ecp_integral_electrons"], abs=1e-11
        )
        assert proxy_integral == pytest.approx(
            profile["proxy_integral_electrons_on_sample_grid"], abs=1e-11
        )
        assert proxy_integral == pytest.approx(28.0, abs=5e-5)
        assert 27.8 < molecular_integral < 28.0
        assert 100.0 * radial_l1 / molecular_l1 == pytest.approx(
            profile["proxy_vs_molecular_delta_radial_nmae_pct"], abs=1e-11
        )
        assert profile["proxy_vs_molecular_delta_radial_nmae_pct"] < 0.6

    # Before electron-count normalization and gating, the atomic delta itself
    # is highly transferable in the chemically relevant CH3I check.  The
    # degradation by the 0.4--0.5 A shell supports ending the patch at 0.50 A.
    shell_limits = (
        ("0p00_0p20_angs", 0.00, 0.20, 0.01),
        ("0p20_0p30_angs", 0.20, 0.30, 0.02),
        ("0p30_0p40_angs", 0.30, 0.40, 0.5),
        ("0p40_0p50_angs", 0.40, 0.50, 2.0),
    )
    shell_payloads = sanity["unscaled_neutral_atom_transfer"]["shells"]
    assert set(shell_payloads) == {item[0] for item in shell_limits}
    for shell_name, inner, outer, max_nmae_pct in shell_limits:
        mask = (radius >= inner) & (radius <= outer)
        atom_integral = _radial_integral(radius[mask], atom_delta[mask])
        molecular_integral = _radial_integral(radius[mask], molecular_delta[mask])
        numerator = _radial_integral(
            radius[mask], np.abs(atom_delta[mask] - molecular_delta[mask])
        )
        denominator = _radial_integral(
            radius[mask], np.abs(molecular_delta[mask])
        )
        nmae_pct = 100.0 * numerator / denominator
        shell = shell_payloads[shell_name]
        assert shell["comparison_kind"] == (
            "unscaled_neutral_atom_delta_vs_molecular_AE_minus_ECP_delta"
        )
        assert shell["gate_applied"] is False
        assert shell["electron_count_normalization_applied"] is False
        assert shell["molecular_ae_minus_ecp_integral_electrons"] == pytest.approx(
            molecular_integral, abs=1e-11
        )
        assert shell["unscaled_neutral_atom_delta_integral_electrons"] == pytest.approx(
            atom_integral, abs=1e-11
        )
        assert shell["radial_l1_error_electrons"] == pytest.approx(
            numerator, abs=1e-11
        )
        assert shell["neutral_atom_vs_molecular_delta_radial_nmae_pct"] == pytest.approx(
            nmae_pct, abs=1e-11
        )
        assert nmae_pct < max_nmae_pct
