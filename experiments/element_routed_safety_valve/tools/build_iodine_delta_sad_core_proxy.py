#!/usr/bin/env python3
"""Build a cheap, method-specific iodine finite-nucleus core proxy.

The model targets generated with a def2 ECP contain only iodine's 25 explicit
electrons.  This utility constructs a *delta-SAD* add-back from paired neutral
iodine atoms,

    rho_corrected(x) = rho_model_or_ECP(x)
        + scale * w_C2(r_I; a, b) * [rho_AE_atom(r_I) - rho_ECP_atom(r_I)].

``w_C2`` is one through ``a``, zero from ``b`` onwards, and a quintic
smootherstep between them.  The scale makes the gated correction integrate to
the 28 electrons removed by Def2-ECP.  This is deliberately an inexpensive
SAD-like proxy.  Its AE term is an ORCA ``FiniteNuc`` scalar-X2C Molden
orbital density, not an exact picture-change-corrected relativistic density or
an exact molecular all-electron reconstruction.

The checked-in, PySCF-readable Molden files are sufficient to reproduce every
runtime table.  Regenerating those files from ORCA is intentionally kept out
of this builder: the adjacent ``*.inp`` files document the ORCA 6.1.1 jobs and
the input manifest locks all source hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np


BOHR_TO_ANG = 0.529177210903
ATOMIC_NUMBER = 53
AE_ELECTRONS = 53.0
ECP_ELECTRONS = 25.0
MISSING_ELECTRONS = AE_ELECTRONS - ECP_ELECTRONS
RECOMMENDED_PROFILE = (0.35, 0.50)
WIDE_PROFILE = (0.40, 0.60)
CH3I_TRANSFER_SHELLS = (
    (0.00, 0.20),
    (0.20, 0.30),
    (0.30, 0.40),
    (0.40, 0.50),
)

METHODS = {
    "r2scan3c_def2_mtzvpp": {
        "label": (
            "r2SCAN-3c/def2-mTZVPP ECP target with r2SCAN/FiniteNuc-X2C/"
            "x2c-TZVPall orbital-density AE proxy"
        ),
        "ae_stem": "r2scan3c_ae_x2c_x2c-tzvpall",
        "ecp_stem": "r2scan3c_ecp_def2-mtzvpp",
        "target_method": "r2SCAN-3c",
        "target_basis": "def2-mTZVPP",
        "target_ecp": "Def2-ECP (28 core electrons)",
        "proxy_method": "r2SCAN",
        "proxy_hamiltonian": "X2C",
        "proxy_basis": "x2c-TZVPall",
        "compatible_proatom_reference_sha256": (
            "88db66c0b9997d70f915aa69f588b3863f1841aac42b453cb97d6363a69c7a9a"
        ),
    },
    "wb97xd4_def2_tzvp": {
        "label": (
            "wB97X-D4/def2-TZVP ECP target with wB97X-D4/FiniteNuc-X2C/"
            "x2c-TZVPall orbital-density AE proxy"
        ),
        "ae_stem": "wb97xd4_ae_x2c_x2c-tzvpall",
        "ecp_stem": "wb97xd4_ecp_def2-tzvp",
        "target_method": "wB97X-D4",
        "target_basis": "def2-TZVP",
        "target_ecp": "Def2-ECP (28 core electrons)",
        "proxy_method": "wB97X-D4",
        "proxy_hamiltonian": "X2C",
        "proxy_basis": "x2c-TZVPall",
        "compatible_proatom_reference_sha256": (
            "04021ea6c855feb6babfd3db9320e2d6cabd4a53754411860bc65dea02122e98"
        ),
    },
}


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest for a provenance file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fibonacci_sphere(count: int) -> np.ndarray:
    """Deterministic, nearly uniform unit directions for spherical averaging."""
    if count < 16:
        raise ValueError("at least 16 angular directions are required")
    index = np.arange(count, dtype=np.float64)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    z = 1.0 - 2.0 * (index + 0.5) / count
    radial = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.column_stack(
        (radial * np.cos(golden_angle * index),
         radial * np.sin(golden_angle * index), z)
    )


def radial_grid() -> np.ndarray:
    """Grid resolving the iodine cusp, gate, and electron-count tail."""
    required = np.array(
        [
            0.20,
            0.30,
            0.35,
            0.40,
            0.45,
            0.50,
            0.55,
            0.60,
            0.80,
            1.0,
            1.2,
            15.0,
        ],
        dtype=np.float64,
    )
    return np.unique(
        np.concatenate(
            (
                np.array([0.0]),
                np.geomspace(1.0e-7, 0.02, 320),
                np.linspace(0.0201, 0.80, 800),
                np.geomspace(0.801, 15.0, 360),
                required,
            )
        )
    )


def quintic_core_weight(radius_angs: np.ndarray | float, inner: float, outer: float):
    """C2 core weight: one below inner, zero at and above outer."""
    if not 0.0 <= inner < outer:
        raise ValueError("gate radii require 0 <= inner < outer")
    radius = np.asarray(radius_angs, dtype=np.float64)
    t = np.clip((radius - inner) / (outer - inner), 0.0, 1.0)
    smootherstep = 6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3
    weight = 1.0 - smootherstep
    if np.ndim(radius_angs) == 0:
        return float(weight)
    return weight


def _load_density_matrix(molden_path: Path):
    """Load a standardized Molden orbital set and form spin-summed density."""
    from pyscf import scf
    from pyscf.tools import molden

    mol, _energy, mo_coeff, mo_occ, *_ = molden.load(str(molden_path))
    if isinstance(mo_coeff, tuple):
        dm = np.asarray(scf.uhf.make_rdm1(mo_coeff, mo_occ), dtype=np.float64).sum(axis=0)
        occupied_electrons = float(sum(np.asarray(item).sum() for item in mo_occ))
    else:
        dm = np.asarray(scf.hf.make_rdm1(mo_coeff, mo_occ), dtype=np.float64)
        occupied_electrons = float(np.asarray(mo_occ).sum())
    trace_ds = float(np.einsum("ij,ji", dm, mol.intor("int1e_ovlp")))
    return mol, dm, occupied_electrons, trace_ds


def spherical_density(
    molden_path: Path,
    radii_angs: np.ndarray,
    directions: np.ndarray,
    batch_radii: int = 24,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Evaluate the spin-summed density and average it over angular directions."""
    from pyscf import dft

    mol, dm, occupied_electrons, trace_ds = _load_density_matrix(molden_path)
    values: list[np.ndarray] = []
    angular_std: list[np.ndarray] = []
    for start in range(0, len(radii_angs), batch_radii):
        radii = radii_angs[start : start + batch_radii]
        points_angs = np.concatenate([directions * float(radius) for radius in radii])
        ao = dft.numint.eval_ao(mol, points_angs / BOHR_TO_ANG, deriv=0)
        rho = np.asarray(
            dft.numint.eval_rho(mol, ao, dm, xctype="LDA", hermi=1),
            dtype=np.float64,
        ).reshape(len(radii), len(directions))
        values.append(rho.mean(axis=1))
        angular_std.append(rho.std(axis=1, ddof=1))
    mean_density = np.concatenate(values)
    density_std = np.concatenate(angular_std)
    active = mean_density > 1.0e-12
    diagnostics: dict[str, float | int] = {
        "occupied_electrons": occupied_electrons,
        "trace_density_overlap_electrons": trace_ds,
        "basis_functions": int(mol.nao_nr()),
        "max_angular_cv_rho_gt_1e-12": float(
            np.max(density_std[active] / mean_density[active])
        ),
    }
    return mean_density, diagnostics


def integrate_radial_samples(radii_angs: np.ndarray, density: np.ndarray) -> float:
    """Integrate a spherical density in e/Bohr^3 over an Angstrom radius grid."""
    from scipy.integrate import simpson

    radii_bohr = np.asarray(radii_angs, dtype=np.float64) / BOHR_TO_ANG
    return float(4.0 * np.pi * simpson(density * radii_bohr**2, x=radii_bohr))


def integrate_gated_spline(delta_spline, inner: float, outer: float) -> float:
    """Integrate exactly the spline-and-gate representation used at runtime."""
    conversion = 4.0 * np.pi / BOHR_TO_ANG**3
    breaks = np.unique(
        np.concatenate(
            (
                np.asarray([0.0, inner, outer]),
                delta_spline.x[
                    (delta_spline.x > 0.0) & (delta_spline.x < outer)
                ],
            )
        )
    )

    def gauss_legendre(order: int) -> float:
        # On each interval the integrand is at most degree 10: cubic PCHIP,
        # quintic gate, and r^2 volume Jacobian.  Six nodes are theoretically
        # exact; using 12 and checking against 16 makes round-off observable.
        nodes, weights = np.polynomial.legendre.leggauss(order)
        total = 0.0
        for left, right in zip(breaks[:-1], breaks[1:]):
            half = 0.5 * (right - left)
            midpoint = 0.5 * (right + left)
            radius = midpoint + half * nodes
            values = (
                delta_spline(radius)
                * quintic_core_weight(radius, inner, outer)
                * radius**2
            )
            total += half * float(np.dot(weights, values))
        return conversion * total

    value = gauss_legendre(12)
    check = gauss_legendre(16)
    if abs(value - check) > 1.0e-9:
        raise RuntimeError(
            f"gated spline quadrature mismatch: order12={value}, order16={check}"
        )
    return float(check)


def profile_payload(delta_spline, inner: float, outer: float) -> dict[str, float | str]:
    """Create normalization metadata for one C2 gate."""
    unscaled = integrate_gated_spline(delta_spline, inner, outer)
    scale = MISSING_ELECTRONS / unscaled
    return {
        "gate_kind": "quintic_smootherstep_C2",
        "inner_radius_angs": inner,
        "outer_radius_angs": outer,
        "target_missing_electrons": MISSING_ELECTRONS,
        "unscaled_gated_electrons": unscaled,
        "scale_to_28": scale,
        "lambda": scale,
        "normalized_integral_electrons": scale * unscaled,
    }


def sensitivity_pairs() -> list[tuple[float, float]]:
    """Compact radius sensitivity grid containing both named profiles."""
    pairs = {
        (inner, outer)
        for inner in (0.35, 0.40, 0.45)
        for outer in (0.50, 0.55, 0.60)
        if inner < outer
    }
    pairs.update((RECOMMENDED_PROFILE, WIDE_PROFILE))
    return sorted(pairs)


def _profile_name(inner: float, outer: float) -> str:
    def token(value: float) -> str:
        return f"{value:.2f}".replace(".", "p")

    if (inner, outer) == RECOMMENDED_PROFILE:
        return "compact_0p35_0p50"
    if (inner, outer) == WIDE_PROFILE:
        return "wide_0p40_0p60"
    return f"sensitivity_{token(inner)}_{token(outer)}"


def _validate_input_manifest(input_dir: Path) -> dict[str, Any]:
    manifest_path = input_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "iodine-delta-sad-calibration-inputs-v1":
        raise ValueError(f"unexpected calibration input schema: {manifest_path}")
    for entry in manifest["calculations"].values():
        for field, hash_field in (
            ("packaged_input", "packaged_input_sha256"),
            ("packaged_clean_molden", "packaged_clean_molden_sha256"),
        ):
            path = input_dir / entry[field]
            actual = sha256(path)
            if actual != entry[hash_field]:
                raise ValueError(f"SHA-256 mismatch for {path}: {actual}")
    return manifest


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build(args: argparse.Namespace) -> None:
    from scipy import __version__ as scipy_version
    from scipy.interpolate import PchipInterpolator
    from pyscf import __version__ as pyscf_version

    output_paths = (
        args.output_json,
        args.radial_csv,
        args.sensitivity_csv,
        args.sensitivity_json,
        args.ch3i_csv,
        args.ch3i_json,
    )
    existing = [path for path in output_paths if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "refusing to overwrite existing outputs (pass --overwrite): "
            + ", ".join(str(path) for path in existing)
        )

    input_manifest = _validate_input_manifest(args.input_dir)
    radii = radial_grid()
    directions = fibonacci_sphere(args.directions)
    methods_payload: dict[str, Any] = {}
    runtime_splines: dict[str, Any] = {}
    radial_rows: list[dict[str, Any]] = []
    sensitivity_rows: list[dict[str, Any]] = []

    max_outer = max(outer for _, outer in sensitivity_pairs())
    spline_mask = radii <= max(0.80, max_outer)
    spline_radii = radii[spline_mask]

    for method_key, method_spec in METHODS.items():
        ae_path = args.input_dir / f"{method_spec['ae_stem']}.clean.sym.molden"
        ecp_path = args.input_dir / f"{method_spec['ecp_stem']}.clean.sym.molden"
        rho_ae, ae_diagnostics = spherical_density(ae_path, radii, directions)
        rho_ecp, ecp_diagnostics = spherical_density(ecp_path, radii, directions)

        for role, diagnostics, expected in (
            ("AE", ae_diagnostics, AE_ELECTRONS),
            ("ECP", ecp_diagnostics, ECP_ELECTRONS),
        ):
            for electron_field in (
                "occupied_electrons",
                "trace_density_overlap_electrons",
            ):
                observed = float(diagnostics[electron_field])
                if abs(observed - expected) > 1.0e-7:
                    raise ValueError(
                        f"{method_key} {role}: expected {expected:g} electrons in "
                        f"{electron_field}, got {observed:.12g}"
                    )

        delta = rho_ae - rho_ecp
        core_delta = delta[spline_mask & (radii <= max_outer)]
        if float(np.min(core_delta)) < -1.0e-10:
            raise ValueError(
                f"{method_key}: AE-ECP correction is negative inside {max_outer} Angstrom"
            )
        delta_spline = PchipInterpolator(spline_radii, delta[spline_mask], extrapolate=False)
        probe = np.linspace(0.0, max_outer, 20001)
        if float(np.min(delta_spline(probe))) < -1.0e-10:
            raise ValueError(f"{method_key}: PCHIP correction is negative inside gate support")

        profiles: dict[str, dict[str, float | str]] = {}
        for inner, outer in sensitivity_pairs():
            name = _profile_name(inner, outer)
            profile = profile_payload(delta_spline, inner, outer)
            profile["compatible_proatom_reference_sha256"] = method_spec[
                "compatible_proatom_reference_sha256"
            ]
            profiles[name] = profile
            sensitivity_rows.append(
                {
                    "method": method_key,
                    "profile": name,
                    "is_recommended": name == "compact_0p35_0p50",
                    **profile,
                    "unscaled_fraction_of_28": float(profile["unscaled_gated_electrons"])
                    / MISSING_ELECTRONS,
                }
            )

        ae_integral = integrate_radial_samples(radii, rho_ae)
        ecp_integral = integrate_radial_samples(radii, rho_ecp)
        raw_delta_integral = integrate_radial_samples(radii, delta)
        for role, observed, expected in (
            ("AE", ae_integral, AE_ELECTRONS),
            ("ECP", ecp_integral, ECP_ELECTRONS),
            ("AE-ECP delta", raw_delta_integral, MISSING_ELECTRONS),
        ):
            if abs(observed - expected) > 1.0e-3:
                raise ValueError(
                    f"{method_key} {role}: radial integral to {radii[-1]:g} "
                    f"Angstrom is {observed:.12g}, expected {expected:g}"
                )
        recommended_profile = profiles["compact_0p35_0p50"]
        wide_profile = profiles["wide_0p40_0p60"]

        methods_payload[method_key] = {
            "label": method_spec["label"],
            "atomic_number": ATOMIC_NUMBER,
            "symbol": "I",
            "charge": 0,
            "multiplicity": 2,
            "ae_explicit_electrons": AE_ELECTRONS,
            "ecp_explicit_electrons": ECP_ELECTRONS,
            "removed_core_electrons": MISSING_ELECTRONS,
            "compatible_proatom_reference_sha256": method_spec[
                "compatible_proatom_reference_sha256"
            ],
            "target_calculation": {
                "method": method_spec["target_method"],
                "basis": method_spec["target_basis"],
                "ecp": method_spec["target_ecp"],
            },
            "ae_proxy_calculation": {
                "method": method_spec["proxy_method"],
                "hamiltonian": method_spec["proxy_hamiltonian"],
                "basis": method_spec["proxy_basis"],
                "nuclear_model": "ORCA Gaussian finite nucleus (FiniteNuc)",
                "density_scope": (
                    "Molden orbital density; no exact relativistic picture-change "
                    "correction is claimed"
                ),
            },
            "radial_electron_integrals_to_15_angs": {
                "ae": ae_integral,
                "ecp": ecp_integral,
                "raw_delta": raw_delta_integral,
                "raw_delta_error_vs_28": raw_delta_integral - MISSING_ELECTRONS,
            },
            "profiles": profiles,
            # Duplicated at method level so a strict runtime loader need not know
            # which profile name is the production recommendation.
            "recommended_profile": "compact_0p35_0p50",
            "target_missing_electrons": recommended_profile["target_missing_electrons"],
            "unscaled_gated_electrons": recommended_profile["unscaled_gated_electrons"],
            "scale_to_28": recommended_profile["scale_to_28"],
            "lambda": recommended_profile["lambda"],
            "delta_density_spline": {
                "kind": "PchipInterpolator-PPoly",
                # Keep this stable runtime contract; ``proxy_scope`` and
                # ``ae_proxy_calculation`` carry the FiniteNuc/X2C caveats.
                "quantity": "rho_AE_neutral_atom_minus_rho_ECP_neutral_atom",
                "knots_radius_angs": delta_spline.x.tolist(),
                "coefficients_descending_power": delta_spline.c.tolist(),
                "coefficient_convention": (
                    "interval i: sum_k c[k,i]*(r_angs-x[i])**(3-k), k=0..3"
                ),
                "outside_support": "zero",
                "support_radius_angs": [float(delta_spline.x[0]), float(delta_spline.x[-1])],
            },
            "nonnegativity_check": {
                "checked_radius_angs": [0.0, max_outer],
                "minimum_sampled_delta_density": float(np.min(core_delta)),
                "minimum_dense_spline_delta_density": float(np.min(delta_spline(probe))),
            },
            "density_diagnostics": {
                "ae": ae_diagnostics,
                "ecp": ecp_diagnostics,
            },
            "provenance": {
                "ae_input_key": method_spec["ae_stem"],
                "ecp_input_key": method_spec["ecp_stem"],
                "ae_molden_sha256": sha256(ae_path),
                "ecp_molden_sha256": sha256(ecp_path),
            },
        }
        runtime_splines[method_key] = delta_spline

        recommended_weight = quintic_core_weight(radii, *RECOMMENDED_PROFILE)
        wide_weight = quintic_core_weight(radii, *WIDE_PROFILE)
        for index, radius in enumerate(radii):
            radial_rows.append(
                {
                    "method": method_key,
                    "radius_angs": float(radius),
                    "rho_ae_e_per_bohr3": float(rho_ae[index]),
                    "rho_ecp_e_per_bohr3": float(rho_ecp[index]),
                    "raw_delta_e_per_bohr3": float(delta[index]),
                    "compact_0p35_0p50_weight": float(recommended_weight[index]),
                    "compact_0p35_0p50_normalized_delta_e_per_bohr3": float(
                        float(recommended_profile["scale_to_28"])
                        * recommended_weight[index]
                        * delta[index]
                    ),
                    "wide_0p40_0p60_weight": float(wide_weight[index]),
                    "wide_0p40_0p60_normalized_delta_e_per_bohr3": float(
                        float(wide_profile["scale_to_28"])
                        * wide_weight[index]
                        * delta[index]
                    ),
                }
            )

    # A single CH3I pair tests whether the neutral-atom delta transfers into a
    # simple covalent environment.  It is a sanity check for the chosen radius,
    # not a general molecular benchmark or a source of fitted parameters.
    sanity_radii = radii[radii <= 0.80]
    ch3i_ae_path = args.input_dir / "r2scan3c_ch3i_ae_x2c_x2c-tzvpall.clean.sym.molden"
    ch3i_ecp_path = args.input_dir / "r2scan3c_ch3i_ecp_def2-mtzvpp.clean.sym.molden"
    ch3i_ae, ch3i_ae_diagnostics = spherical_density(
        ch3i_ae_path, sanity_radii, directions
    )
    ch3i_ecp, ch3i_ecp_diagnostics = spherical_density(
        ch3i_ecp_path, sanity_radii, directions
    )
    for role, diagnostics, expected in (
        ("AE CH3I", ch3i_ae_diagnostics, 62.0),
        ("ECP CH3I", ch3i_ecp_diagnostics, 34.0),
    ):
        for electron_field in (
            "occupied_electrons",
            "trace_density_overlap_electrons",
        ):
            observed = float(diagnostics[electron_field])
            if abs(observed - expected) > 1.0e-7:
                raise ValueError(
                    f"{role}: expected {expected:g} electrons in {electron_field}, "
                    f"got {observed}"
                )

    ch3i_delta = ch3i_ae - ch3i_ecp
    atom_delta = np.asarray(
        runtime_splines["r2scan3c_def2_mtzvpp"](sanity_radii), dtype=np.float64
    )

    # Report raw atomic-delta transfer separately from the deployed proxy.
    # These shell metrics apply neither the C2 gate nor the 28-electron scale,
    # so they answer only whether the neutral-atom delta shape transfers to a
    # simple covalent iodine environment.  In contrast, ``ch3i_profiles``
    # below evaluates the actual gated and normalized deployment correction.
    ch3i_unscaled_shells: dict[str, Any] = {}
    for inner, outer in CH3I_TRANSFER_SHELLS:
        mask = (sanity_radii >= inner) & (sanity_radii <= outer)
        shell_radii = sanity_radii[mask]
        molecular_shell = ch3i_delta[mask]
        atom_shell = atom_delta[mask]
        molecular_integral = integrate_radial_samples(shell_radii, molecular_shell)
        atom_integral = integrate_radial_samples(shell_radii, atom_shell)
        radial_l1 = integrate_radial_samples(
            shell_radii, np.abs(atom_shell - molecular_shell)
        )
        molecular_l1 = integrate_radial_samples(
            shell_radii, np.abs(molecular_shell)
        )
        shell_name = f"{inner:.2f}_{outer:.2f}_angs".replace(".", "p")
        ch3i_unscaled_shells[shell_name] = {
            "inner_radius_angs": inner,
            "outer_radius_angs": outer,
            "comparison_kind": (
                "unscaled_neutral_atom_delta_vs_molecular_AE_minus_ECP_delta"
            ),
            "gate_applied": False,
            "electron_count_normalization_applied": False,
            "molecular_ae_minus_ecp_integral_electrons": molecular_integral,
            "unscaled_neutral_atom_delta_integral_electrons": atom_integral,
            "signed_integral_error_electrons": atom_integral - molecular_integral,
            "radial_l1_error_electrons": radial_l1,
            "neutral_atom_vs_molecular_delta_radial_nmae_pct": (
                100.0 * radial_l1 / molecular_l1
            ),
        }

    ch3i_profiles: dict[str, Any] = {}
    ch3i_rows: list[dict[str, Any]] = []
    profile_predictions: dict[str, np.ndarray] = {}
    for profile_name in ("compact_0p35_0p50", "wide_0p40_0p60"):
        profile = methods_payload["r2scan3c_def2_mtzvpp"]["profiles"][profile_name]
        inner = float(profile["inner_radius_angs"])
        outer = float(profile["outer_radius_angs"])
        correction = (
            float(profile["scale_to_28"])
            * quintic_core_weight(sanity_radii, inner, outer)
            * atom_delta
        )
        profile_predictions[profile_name] = correction
        mask = sanity_radii <= outer
        r_local = sanity_radii[mask]
        molecular_local = ch3i_delta[mask]
        correction_local = correction[mask]
        molecular_integral = integrate_radial_samples(r_local, molecular_local)
        correction_integral = integrate_radial_samples(r_local, correction_local)
        radial_l1 = integrate_radial_samples(
            r_local, np.abs(correction_local - molecular_local)
        )
        molecular_l1 = integrate_radial_samples(r_local, np.abs(molecular_local))
        ch3i_profiles[profile_name] = {
            "inner_radius_angs": inner,
            "outer_radius_angs": outer,
            "comparison_kind": (
                "gated_normalized_proxy_vs_molecular_AE_minus_ECP_delta"
            ),
            "gate_applied": True,
            "electron_count_normalization_applied": True,
            "molecular_ae_minus_ecp_integral_electrons": molecular_integral,
            "proxy_integral_electrons_on_sample_grid": correction_integral,
            "signed_integral_error_electrons": correction_integral - molecular_integral,
            "proxy_vs_molecular_delta_radial_nmae_pct": 100.0 * radial_l1 / molecular_l1,
        }

    for index, radius in enumerate(sanity_radii):
        ch3i_rows.append(
            {
                "radius_angs": float(radius),
                "rho_ae_ch3i_e_per_bohr3": float(ch3i_ae[index]),
                "rho_ecp_ch3i_e_per_bohr3": float(ch3i_ecp[index]),
                "molecular_delta_e_per_bohr3": float(ch3i_delta[index]),
                "neutral_atom_delta_e_per_bohr3": float(atom_delta[index]),
                "compact_0p35_0p50_proxy_e_per_bohr3": float(
                    profile_predictions["compact_0p35_0p50"][index]
                ),
                "wide_0p40_0p60_proxy_e_per_bohr3": float(
                    profile_predictions["wide_0p40_0p60"][index]
                ),
            }
        )

    ch3i_sanity = {
        "schema": "iodine-delta-sad-ch3i-transfer-sanity-v1",
        "definition": (
            "Spherical-average comparison around iodine in one fixed CH3I geometry. "
            "The AE side is a FiniteNuc scalar-X2C Molden orbital density. This checks "
            "neutral-atom delta transfer and supports a compact gate; it is not a "
            "picture-change-corrected density, fitted training set, or general "
            "molecular accuracy claim."
        ),
        "method": "r2scan3c_def2_mtzvpp",
        "coordinate_unit": "angstrom",
        "density_unit": "electron/bohr^3",
        "recommended_profile": "compact_0p35_0p50",
        "unscaled_neutral_atom_transfer": {
            "definition": (
                "Shell-wise comparison of the unscaled neutral-I atomic delta with "
                "the molecular CH3I AE-minus-ECP delta. No gate and no 28-electron "
                "normalization are applied in these metrics."
            ),
            "shells": ch3i_unscaled_shells,
        },
        "gated_normalized_proxy": {
            "definition": (
                "Comparison of the deployable C2-gated, electron-count-normalized "
                "proxy with the molecular CH3I AE-minus-ECP delta."
            )
        },
        "profiles": ch3i_profiles,
        "density_diagnostics": {
            "ae_ch3i": ch3i_ae_diagnostics,
            "ecp_ch3i": ch3i_ecp_diagnostics,
        },
        "provenance": {
            "ae_molden_sha256": sha256(ch3i_ae_path),
            "ecp_molden_sha256": sha256(ch3i_ecp_path),
            "angular_directions": args.directions,
            "geometry": "fixed geometry recorded in packaged ORCA inputs",
        },
    }

    artifact = {
        "schema": "iodine-delta-sad-core-proxy-v1",
        "definition": (
            "Method-specific finite-nucleus scalar-X2C orbital-density neutral-atom "
            "delta-SAD add-back for the 28 iodine core electrons absent from Def2-ECP "
            "targets. This is a cheap core-completeness proxy, not an exact "
            "picture-change-corrected or molecular all-electron density."
        ),
        "formula": (
            "rho_corrected=rho_model_or_ECP+scale_to_28*w_C2(r_I;a,b)*"
            "(rho_AE_neutral_I-rho_ECP_neutral_I)"
        ),
        "proxy_scope": {
            "nuclear_model": "ORCA Gaussian finite nucleus (FiniteNuc)",
            "relativistic_hamiltonian": "scalar X2C",
            "density_representation": "spin-summed Molden orbital density",
            "picture_change_correction": "not applied or claimed",
            "claim": "cheap finite-nucleus scalar-X2C orbital-density core proxy",
            "recommended_output_name": "approximate core-restored AE density",
        },
        "coordinate_unit": "angstrom",
        "density_unit": "electron/bohr^3",
        "electron_integral_measure": "4*pi*r_bohr^2*dr_bohr",
        "recommended_profile": "compact_0p35_0p50",
        "gate": {
            "kind": "quintic_smootherstep_C2",
            "definition": (
                "w=1 for r<=a; w=1-(6t^5-15t^4+10t^3), t=(r-a)/(b-a), "
                "for a<r<b; w=0 for r>=b"
            ),
            "recommended_profile": "compact_0p35_0p50",
            "recommended_inner_radius_angs": RECOMMENDED_PROFILE[0],
            "recommended_outer_radius_angs": RECOMMENDED_PROFILE[1],
            "wide_sensitivity_profile": "wide_0p40_0p60",
        },
        "method_aliases": {
            "r2scan3c": "r2scan3c_def2_mtzvpp",
            "native_r2scan3c": "r2scan3c_def2_mtzvpp",
            "tip3p_r2scan3c": "r2scan3c_def2_mtzvpp",
            "wb97xd4": "wb97xd4_def2_tzvp",
            "wb97xd4_tzvp": "wb97xd4_def2_tzvp",
        },
        "methods": methods_payload,
        "molecular_transfer_sanity": {
            "result": "results/iodine_delta_sad_ch3i_sanity_v1.json",
            "method": "r2scan3c_def2_mtzvpp",
            "unscaled_neutral_atom_transfer_shells": ch3i_unscaled_shells,
            "profiles": ch3i_profiles,
        },
        "provenance": {
            "calibration_input_manifest": "iodine_delta_sad_calibration_inputs_v1/manifest.json",
            "calibration_input_manifest_sha256": sha256(args.input_dir / "manifest.json"),
            "calibration_inputs": input_manifest,
            "angular_directions": args.directions,
            "radial_grid_points": len(radii),
            "radial_grid_max_angs": float(radii[-1]),
            "generator": "tools/build_iodine_delta_sad_core_proxy.py",
            "generator_sha256": sha256(Path(__file__).resolve()),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy_version,
            "pyscf": pyscf_version,
        },
    }

    sensitivity = {
        "schema": "iodine-delta-sad-radius-sensitivity-v1",
        "definition": (
            "Electron-count normalization sensitivity for C2 absolute-radius gates. "
            "The compact 0.35-0.50 Angstrom profile is the deployment recommendation "
            "because it minimizes valence-region intervention; 0.40-0.60 Angstrom is "
            "retained as the named wide sensitivity case."
        ),
        "coordinate_unit": "angstrom",
        "methods": {
            method: {
                row["profile"]: {
                    key: value
                    for key, value in row.items()
                    if key not in {"method", "profile"}
                }
                for row in sensitivity_rows
                if row["method"] == method
            }
            for method in METHODS
        },
    }

    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.output_json, artifact)
    _write_json(args.sensitivity_json, sensitivity)
    _write_json(args.ch3i_json, ch3i_sanity)

    with args.radial_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(radial_rows[0]))
        writer.writeheader()
        writer.writerows(radial_rows)
    with args.sensitivity_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sensitivity_rows[0]))
        writer.writeheader()
        writer.writerows(sensitivity_rows)
    with args.ch3i_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ch3i_rows[0]))
        writer.writeheader()
        writer.writerows(ch3i_rows)

    print(f"wrote {args.output_json}")
    for method, payload in methods_payload.items():
        profile = payload["profiles"]["compact_0p35_0p50"]
        print(
            f"{method}: raw_delta={payload['radial_electron_integrals_to_15_angs']['raw_delta']:.9f} e; "
            f"gated={profile['unscaled_gated_electrons']:.9f} e; "
            f"scale_to_28={profile['scale_to_28']:.9f}"
        )


def parse_args() -> argparse.Namespace:
    experiment = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=experiment / "artifacts/iodine_delta_sad_calibration_inputs_v1",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=experiment / "artifacts/iodine_delta_sad_core_proxy_v1.json",
    )
    parser.add_argument(
        "--radial-csv",
        type=Path,
        default=experiment / "results/iodine_delta_sad_core_proxy_radial_v1.csv",
    )
    parser.add_argument(
        "--sensitivity-csv",
        type=Path,
        default=experiment / "results/iodine_delta_sad_radius_sensitivity_v1.csv",
    )
    parser.add_argument(
        "--sensitivity-json",
        type=Path,
        default=experiment / "results/iodine_delta_sad_radius_sensitivity_v1.json",
    )
    parser.add_argument(
        "--ch3i-csv",
        type=Path,
        default=experiment / "results/iodine_delta_sad_ch3i_sanity_v1.csv",
    )
    parser.add_argument(
        "--ch3i-json",
        type=Path,
        default=experiment / "results/iodine_delta_sad_ch3i_sanity_v1.json",
    )
    parser.add_argument("--directions", type=int, default=256)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    build(parse_args())
