"""Element-specific physical-prior/data trust routing for log electron density."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import List

import torch
from torch import nn


class ElementPhysicsTrustRouter(nn.Module):
    """Route near-nuclear probes through spherical pro-atom density priors.

    The module operates on log density so that the quintic connector is C2.
    Its physical field is differentiable with respect to probe coordinates;
    therefore autograd includes pro-atom, calibration, and gate derivatives.
    At and beyond every ordinary route's outer radius, an explicit
    ``torch.where`` returns the unmodified neural-network tensor.
    """

    BOHR_TO_ANG = 0.529177210903
    MODE = {
        "calibrated_method_matched_promolecular": 0,
        "method_matched_promolecular": 1,
        "central_method_matched_proatom": 2,
        "outlier_radial_reference": 3,
        "c2_calibrated_central_method_matched_proatom": 4,
    }

    DEFAULT_POINTWISE_SAFETY = {
        "log_residual_inner": 0.5,
        "log_residual_outer": 3.0,
        "raw_log_density_inner": 6.0,
        "raw_log_density_outer": 7.0,
        "fade_width_radius_norm": 0.005,
    }

    CORE_RECONSTRUCTION_METHOD_ALIASES = {
        "r2scan3c": "r2scan3c_def2_mtzvpp",
        "r2scan-3c": "r2scan3c_def2_mtzvpp",
        "tip3p_r2scan3c": "r2scan3c_def2_mtzvpp",
        "tip3p-r2scan3c": "r2scan3c_def2_mtzvpp",
        "wb97xd4": "wb97xd4_def2_tzvp",
        "wb97x-d4": "wb97xd4_def2_tzvp",
        "wb97x_d4": "wb97xd4_def2_tzvp",
    }
    CORE_RECONSTRUCTION_SCHEMA = "iodine-delta-sad-core-proxy-v1"

    @staticmethod
    def _deep_update(base: dict, override: dict) -> dict:
        """Recursively merge a portable router config with local overrides."""
        merged = dict(base)
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = ElementPhysicsTrustRouter._deep_update(
                    merged[key], value
                )
            else:
                merged[key] = value
        return merged

    @staticmethod
    def _resolve_project_path(value: str | Path) -> Path:
        configured = Path(value).expanduser()
        resolved = configured.resolve()
        if not resolved.is_file() and not configured.is_absolute():
            project_root = Path(__file__).resolve().parents[2]
            resolved = (project_root / configured).resolve()
        return resolved

    @classmethod
    def _load_configuration(cls, config: dict) -> tuple[dict, str | None]:
        """Load an optional shared JSON router, then apply local overrides.

        Physical priors are method-specific, so architecture configs may point
        at a locked r2SCAN-3c or wB97X-D4 router instead of duplicating large
        element tables.  The neural backbone remains irrelevant to this layer.

        The PaiNN and ChargeE3Net constructors consume the deployment YAML's
        local ``enabled`` flag before calling this method.  Consequently the
        JSON ``enabled`` field is metadata, not an activation fallback.  Active
        release YAMLs keep only ``config_path`` plus a genuinely model-specific
        override such as ChargeE3Net iodine core reconstruction.
        """
        local = dict(config)
        config_ref = local.pop("config_path", None)
        if config_ref is None:
            return local, None
        path = cls._resolve_project_path(config_ref)
        if not path.is_file():
            raise FileNotFoundError(f"physics trust router config not found: {config_ref}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("physics trust router config must contain a JSON mapping")
        for metadata_key in ("schema", "enabled", "selection"):
            payload.pop(metadata_key, None)
        return cls._deep_update(payload, local), str(config_ref)

    def __init__(self, config: dict):
        super().__init__()
        configuration, shared_config_path = self._load_configuration(dict(config))
        self.shared_config_path = shared_config_path
        configured_reference = Path(configuration["proatom_reference"]).expanduser()
        reference_path = self._resolve_project_path(configured_reference)
        if not reference_path.is_file():
            raise FileNotFoundError(
                f"method-matched pro-atom reference not found: {configured_reference}"
            )
        payload = json.loads(reference_path.read_text(encoding="utf-8"))
        table = []
        shared_knots = None
        for z_text, specification in sorted(
            payload["elements"].items(), key=lambda item: int(item[0])
        ):
            knots = torch.tensor(
                specification["spline"]["knots_r_norm"], dtype=torch.float64
            )
            coefficients = torch.tensor(
                specification["spline"]["coefficients_descending_power"],
                dtype=torch.float64,
            )
            if coefficients.shape != (4, len(knots) - 1):
                raise ValueError(f"invalid pro-atom PPoly table for Z={z_text}")
            if shared_knots is None:
                shared_knots = knots
            elif not torch.equal(shared_knots, knots):
                raise ValueError("all method-matched pro-atoms must use common knots")
            table.append(
                (
                    int(z_text),
                    float(specification["vdw_radius_angs"]),
                    coefficients,
                )
            )
        if shared_knots is None or not table:
            raise ValueError("empty method-matched pro-atom reference")
        self.proatom_reference = str(configured_reference)
        self.register_buffer(
            "proatom_atomic_numbers",
            torch.tensor([item[0] for item in table], dtype=torch.long),
        )
        self.register_buffer(
            "proatom_vdw_radii_angs",
            torch.tensor([item[1] for item in table], dtype=torch.float32),
        )
        self.register_buffer("proatom_knots", shared_knots.to(dtype=torch.float32))
        self.register_buffer(
            "proatom_coefficients",
            torch.stack([item[2] for item in table]).to(dtype=torch.float32),
        )

        raw_elements = configuration.get("elements")
        if not isinstance(raw_elements, dict) or not raw_elements:
            raise ValueError("physics trust router requires an elements mapping")
        parsed = []
        for z_text, raw_specification in raw_elements.items():
            z = int(z_text)
            specification = dict(raw_specification)
            mode = str(specification["prior"])
            if mode not in self.MODE:
                raise ValueError(f"unsupported physics trust prior {mode!r} for Z={z}")
            inner = float(specification["inner_radius_norm"])
            outer = float(specification["outer_radius_norm"])
            if not 0.0 <= inner < outer:
                raise ValueError(f"Z={z} requires 0 <= inner < outer")
            fit_min = float(specification.get("fit_r_norm_min", 0.0))
            fit_max = float(specification.get("fit_r_norm_max", 1.0))
            coefficients = tuple(
                float(value) for value in specification.get("coefficients", (0.0,))
            )
            if not fit_min < fit_max or not coefficients:
                raise ValueError(f"invalid radial/calibration coefficients for Z={z}")
            trigger_inner = float(
                specification.get("outlier_log_residual_inner", 0.0)
            )
            trigger_outer = float(
                specification.get("outlier_log_residual_outer", 1.0)
            )
            correction_fade_outer = float(
                specification.get("correction_fade_outer_radius_norm", fit_max)
            )
            if self.MODE[mode] == self.MODE["c2_calibrated_central_method_matched_proatom"]:
                if len(coefficients) != 2 or correction_fade_outer <= fit_max:
                    raise ValueError(
                        f"Z={z} C2 calibrated central prior requires two plateau "
                        "coefficients and correction_fade_outer_radius_norm > fit_r_norm_max"
                    )
            if self.MODE[mode] == self.MODE["outlier_radial_reference"]:
                if not 0.0 <= trigger_inner < trigger_outer:
                    raise ValueError(f"invalid outlier thresholds for Z={z}")
            parsed.append(
                (
                    z,
                    self.MODE[mode],
                    inner,
                    outer,
                    fit_min,
                    fit_max,
                    trigger_inner,
                    trigger_outer,
                    correction_fade_outer,
                    coefficients,
                )
            )
        parsed.sort(key=lambda item: item[0])
        max_coefficients = max(len(item[-1]) for item in parsed)
        padded = [
            list(item[-1]) + [0.0] * (max_coefficients - len(item[-1]))
            for item in parsed
        ]
        self.register_buffer(
            "route_atomic_numbers",
            torch.tensor([item[0] for item in parsed], dtype=torch.long),
        )
        self.register_buffer(
            "route_mode_codes",
            torch.tensor([item[1] for item in parsed], dtype=torch.long),
        )
        self.register_buffer(
            "inner_radii_norm",
            torch.tensor([item[2] for item in parsed], dtype=torch.float32),
        )
        self.register_buffer(
            "outer_radii_norm",
            torch.tensor([item[3] for item in parsed], dtype=torch.float32),
        )
        self.register_buffer(
            "fit_radii_norm_min",
            torch.tensor([item[4] for item in parsed], dtype=torch.float32),
        )
        self.register_buffer(
            "fit_radii_norm_max",
            torch.tensor([item[5] for item in parsed], dtype=torch.float32),
        )
        self.register_buffer(
            "outlier_log_residual_inner",
            torch.tensor([item[6] for item in parsed], dtype=torch.float32),
        )
        self.register_buffer(
            "outlier_log_residual_outer",
            torch.tensor([item[7] for item in parsed], dtype=torch.float32),
        )
        self.register_buffer(
            "correction_fade_outer_radii_norm",
            torch.tensor([item[8] for item in parsed], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "route_coefficients", torch.tensor(padded, dtype=torch.float32)
        )

        # Optional per-probe safety valves.  These tensors are derived entirely
        # from configuration and are deliberately non-persistent so that a
        # router-enabled historical checkpoint still loads with strict=True.
        safety = dict(configuration.get("pointwise_safety", {}) or {})
        safety_enabled = bool(safety.pop("enabled", False))
        apply_to_all = bool(safety.pop("apply_to_all_routed_elements", False))
        default_safety = dict(self.DEFAULT_POINTWISE_SAFETY)
        for key in tuple(default_safety):
            if key in safety:
                default_safety[key] = float(safety.pop(key))
        raw_safety_elements = safety.pop("elements", {})
        if safety:
            raise ValueError(
                f"unsupported pointwise_safety keys: {sorted(safety)}"
            )
        if not isinstance(raw_safety_elements, dict):
            raise ValueError("pointwise_safety.elements must be a mapping")
        route_numbers = {item[0] for item in parsed}
        unknown_safety_elements = {
            int(z_text) for z_text in raw_safety_elements
        } - route_numbers
        if unknown_safety_elements:
            raise ValueError(
                "pointwise safety configured for unrouted elements: "
                f"{sorted(unknown_safety_elements)}"
            )

        safety_rows = []
        for item in parsed:
            z, mode_code, route_inner, route_outer = item[:4]
            raw_specification = raw_safety_elements.get(
                str(z), raw_safety_elements.get(z)
            )
            automatically_enabled = (
                apply_to_all
                and mode_code != self.MODE["outlier_radial_reference"]
            )
            element_enabled = safety_enabled and (
                raw_specification is not None or automatically_enabled
            )
            if not element_enabled:
                safety_rows.append(
                    (False, 0.0, 1.0, 0.0, 1.0, route_outer)
                )
                continue
            overrides = dict(raw_specification or {})
            if not bool(overrides.pop("enabled", True)):
                safety_rows.append(
                    (False, 0.0, 1.0, 0.0, 1.0, route_outer)
                )
                if overrides:
                    raise ValueError(
                        f"disabled pointwise safety for Z={z} has unused keys"
                    )
                continue
            specification = dict(default_safety)
            specification.update(overrides)
            if mode_code == self.MODE["outlier_radial_reference"]:
                raise ValueError(
                    f"Z={z} already uses outlier_radial_reference; pointwise "
                    "safety must not be stacked on that route"
                )
            residual_inner = float(specification.pop("log_residual_inner"))
            residual_outer = float(specification.pop("log_residual_outer"))
            raw_log_inner = float(specification.pop("raw_log_density_inner"))
            raw_log_outer = float(specification.pop("raw_log_density_outer"))
            fade_width = float(specification.pop("fade_width_radius_norm", 0.005))
            if fade_width <= 0.0:
                raise ValueError(f"Z={z} safety fade width must be positive")
            fade_start = float(
                specification.pop(
                    "fade_start_radius_norm",
                    max(route_inner, route_outer - fade_width),
                )
            )
            if specification:
                raise ValueError(
                    f"unsupported pointwise safety keys for Z={z}: "
                    f"{sorted(specification)}"
                )
            if not 0.0 <= residual_inner < residual_outer:
                raise ValueError(
                    f"Z={z} requires 0 <= safety residual inner < outer"
                )
            if not raw_log_inner < raw_log_outer:
                raise ValueError(
                    f"Z={z} requires safety raw-log inner < outer"
                )
            if not route_inner <= fade_start < route_outer:
                raise ValueError(
                    f"Z={z} safety fade start must lie in [inner, outer)"
                )
            safety_rows.append(
                (
                    True,
                    residual_inner,
                    residual_outer,
                    raw_log_inner,
                    raw_log_outer,
                    fade_start,
                )
            )
        self.register_buffer(
            "pointwise_safety_enabled",
            torch.tensor([row[0] for row in safety_rows], dtype=torch.bool),
            persistent=False,
        )
        self.register_buffer(
            "pointwise_safety_log_residual_inner",
            torch.tensor([row[1] for row in safety_rows], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "pointwise_safety_log_residual_outer",
            torch.tensor([row[2] for row in safety_rows], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "pointwise_safety_raw_log_inner",
            torch.tensor([row[3] for row in safety_rows], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "pointwise_safety_raw_log_outer",
            torch.tensor([row[4] for row in safety_rows], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "pointwise_safety_fade_start_radii_norm",
            torch.tensor([row[5] for row in safety_rows], dtype=torch.float32),
            persistent=False,
        )

        self._configure_core_reconstruction(
            configuration.get("core_reconstruction")
        )

    @staticmethod
    def _parse_density_ppoly(
        specification: dict, *, label: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Parse one radial cubic PPoly in Angstrom and e/Bohr^3."""
        if not isinstance(specification, dict):
            raise ValueError(f"{label} must be a mapping")
        kind = str(specification.get("kind", ""))
        if kind and "PPoly" not in kind:
            raise ValueError(f"{label} must use a PPoly representation")
        raw_knots = specification.get(
            "knots_radius_angs", specification.get("knots_angs")
        )
        raw_coefficients = specification.get("coefficients_descending_power")
        if raw_knots is None or raw_coefficients is None:
            raise ValueError(
                f"{label} requires knots_radius_angs and "
                "coefficients_descending_power"
            )
        knots = torch.tensor(raw_knots, dtype=torch.float64)
        coefficients = torch.tensor(raw_coefficients, dtype=torch.float64)
        if knots.ndim != 1 or len(knots) < 2:
            raise ValueError(f"{label} requires at least two one-dimensional knots")
        if coefficients.shape != (4, len(knots) - 1):
            raise ValueError(
                f"{label} cubic coefficients must have shape "
                f"(4, {len(knots) - 1})"
            )
        if not bool(torch.all(torch.isfinite(knots))) or not bool(
            torch.all(torch.isfinite(coefficients))
        ):
            raise ValueError(f"{label} contains non-finite values")
        if not bool(torch.all(knots[1:] > knots[:-1])):
            raise ValueError(f"{label} knots must be strictly increasing")
        outside_support = specification.get("outside_support")
        if outside_support is not None and str(outside_support).lower() != "zero":
            raise ValueError(f"{label} must be zero outside its declared support")
        return knots, coefficients

    @staticmethod
    def _ppoly_bounds(
        knots: torch.Tensor,
        coefficients: torch.Tensor,
        *,
        radius_min_angs: float,
        radius_max_angs: float,
    ) -> tuple[float, float]:
        """Return exact cubic extrema over a finite radial interval.

        The calibration table is configuration, not learned output.  Checking
        each cubic endpoint and stationary point once at load time prevents a
        malformed or sign-reversed delta table from producing a negative
        public density at inference time.
        """
        minimum = math.inf
        maximum = -math.inf
        for interval in range(len(knots) - 1):
            knot_left = float(knots[interval])
            knot_right = float(knots[interval + 1])
            left = max(radius_min_angs, knot_left)
            right = min(radius_max_angs, knot_right)
            if left > right:
                continue

            a, b, c, d = (
                float(value) for value in coefficients[:, interval]
            )
            dx_left = left - knot_left
            dx_right = right - knot_left
            candidates = [dx_left, dx_right]

            # Stationary points solve 3*a*x^2 + 2*b*x + c = 0.
            derivative_scale = max(abs(3.0 * a), abs(2.0 * b), abs(c))
            if not math.isfinite(derivative_scale):
                raise ValueError("core reconstruction PPoly overflows float64")
            if derivative_scale > 0.0:
                quadratic = 3.0 * a / derivative_scale
                linear = 2.0 * b / derivative_scale
                constant = c / derivative_scale
                if quadratic == 0.0:
                    if linear != 0.0:
                        root = -constant / linear
                        if dx_left <= root <= dx_right:
                            candidates.append(root)
                else:
                    discriminant = linear * linear - 4.0 * quadratic * constant
                    if discriminant >= 0.0:
                        root_term = math.sqrt(discriminant)
                        for root in (
                            (-linear - root_term) / (2.0 * quadratic),
                            (-linear + root_term) / (2.0 * quadratic),
                        ):
                            if dx_left <= root <= dx_right:
                                candidates.append(root)

            for dx in candidates:
                value = ((a * dx + b) * dx + c) * dx + d
                if not math.isfinite(value):
                    raise ValueError(
                        "core reconstruction PPoly has a non-finite value"
                    )
                minimum = min(minimum, value)
                maximum = max(maximum, value)

        if not math.isfinite(minimum) or not math.isfinite(maximum):
            raise ValueError(
                "core reconstruction PPoly does not cover the requested interval"
            )
        return minimum, maximum

    @classmethod
    def _parse_core_delta_ppoly(
        cls, method_specification: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load either a direct delta spline or matching AE/ECP splines."""
        direct = method_specification.get("delta_density_spline")
        if direct is not None:
            quantity = str(direct.get("quantity", "")).replace(" ", "")
            signed_delta_quantities = {
                "rho_AE_atom-rho_ECP_atom",
                "rho_AE_neutral_atom_minus_rho_ECP_neutral_atom",
            }
            if quantity not in signed_delta_quantities:
                raise ValueError(
                    "core reconstruction delta_density_spline must be signed "
                    "rho_AE-neutral-atom minus rho_ECP-neutral-atom"
                )
            return cls._parse_density_ppoly(
                direct, label="core reconstruction delta_density_spline"
            )

        ae_specification = method_specification.get("ae_density_spline")
        ecp_specification = method_specification.get("ecp_density_spline")
        grouped = method_specification.get("density_splines")
        if isinstance(grouped, dict):
            ae_specification = grouped.get("ae", ae_specification)
            ecp_specification = grouped.get("ecp", ecp_specification)

        # Also accept a compact representation with one shared knot vector.
        if ae_specification is None and ecp_specification is None:
            shared_knots = method_specification.get(
                "knots_radius_angs",
                method_specification.get("radial_knots_angs"),
            )
            ae_coefficients = method_specification.get(
                "ae_coefficients_descending_power"
            )
            ecp_coefficients = method_specification.get(
                "ecp_coefficients_descending_power"
            )
            if (
                shared_knots is not None
                and ae_coefficients is not None
                and ecp_coefficients is not None
            ):
                ae_specification = {
                    "knots_radius_angs": shared_knots,
                    "coefficients_descending_power": ae_coefficients,
                }
                ecp_specification = {
                    "knots_radius_angs": shared_knots,
                    "coefficients_descending_power": ecp_coefficients,
                }

        if ae_specification is None or ecp_specification is None:
            raise ValueError(
                "core reconstruction method requires delta_density_spline or "
                "matching AE and ECP density splines"
            )
        ae_knots, ae_coefficients = cls._parse_density_ppoly(
            ae_specification, label="core reconstruction AE density spline"
        )
        ecp_knots, ecp_coefficients = cls._parse_density_ppoly(
            ecp_specification, label="core reconstruction ECP density spline"
        )
        if not torch.equal(ae_knots, ecp_knots):
            raise ValueError("core reconstruction AE/ECP splines need identical knots")
        return ae_knots, ae_coefficients - ecp_coefficients

    @staticmethod
    def _artifact_normalization_scale(
        method_specification: dict,
        inner_radius_angs: float,
        outer_radius_angs: float,
    ) -> float:
        """Select the artifact normalization calibrated for this exact gate."""
        profiles = method_specification.get("profiles")
        if not isinstance(profiles, dict) or not profiles:
            raise ValueError(
                "normalization='artifact' requires calibrated method profiles"
            )
        matches = []
        for name, raw_profile in profiles.items():
            if not isinstance(raw_profile, dict):
                continue
            profile_inner = raw_profile.get("inner_radius_angs")
            profile_outer = raw_profile.get("outer_radius_angs")
            if profile_inner is None or profile_outer is None:
                continue
            if math.isclose(
                float(profile_inner), inner_radius_angs, rel_tol=0.0, abs_tol=1e-9
            ) and math.isclose(
                float(profile_outer), outer_radius_angs, rel_tol=0.0, abs_tol=1e-9
            ):
                matches.append((str(name), raw_profile))
        if not matches:
            available = sorted(
                (
                    float(profile["inner_radius_angs"]),
                    float(profile["outer_radius_angs"]),
                )
                for profile in profiles.values()
                if isinstance(profile, dict)
                and "inner_radius_angs" in profile
                and "outer_radius_angs" in profile
            )
            raise ValueError(
                "normalization='artifact' has no profile for gate "
                f"({inner_radius_angs}, {outer_radius_angs}) Angstrom; "
                f"available gates: {available}"
            )
        if len(matches) > 1:
            raise ValueError(
                "core reconstruction artifact has duplicate profiles for gate "
                f"({inner_radius_angs}, {outer_radius_angs}) Angstrom"
            )
        profile_name, profile = matches[0]
        scale = profile.get("scale_to_28", profile.get("lambda"))
        if scale is None:
            raise ValueError(
                f"core reconstruction profile {profile_name!r} has no scale_to_28"
            )
        target = profile.get(
            "target_missing_electrons",
            profile.get("normalization_target_electrons"),
        )
        if target is None or not math.isclose(
            float(target), 28.0, rel_tol=0.0, abs_tol=1e-8
        ):
            raise ValueError(
                f"core reconstruction profile {profile_name!r} targets "
                f"{target} electrons rather than iodine's 28 removed core electrons"
            )
        scale = float(scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                f"core reconstruction profile {profile_name!r} has invalid scale"
            )
        return scale

    def _configure_core_reconstruction(self, raw_configuration: dict | None) -> None:
        """Load the optional, frozen iodine AE-minus-ECP radial correction."""
        configuration = dict(raw_configuration or {})
        enabled = bool(configuration.pop("enabled", False))
        self.core_reconstruction_reference = None
        self.core_reconstruction_method = None
        self.core_reconstruction_normalization = None
        self.core_reconstruction_profile = None

        knots = torch.empty(0, dtype=torch.float32)
        coefficients = torch.empty((4, 0), dtype=torch.float32)
        inner_radius_angs = 0.0
        outer_radius_angs = 1.0
        normalization_scale = 1.0

        if enabled:
            reference = configuration.pop("reference", None)
            method = configuration.pop("method", None)
            if reference is None or method is None:
                raise ValueError(
                    "enabled core_reconstruction requires reference and method"
                )
            raw_inner_radius_angs = configuration.pop("inner_radius_angs", None)
            raw_outer_radius_angs = configuration.pop("outer_radius_angs", None)
            requested_profile = configuration.pop("profile", None)
            normalization = configuration.pop("normalization", "artifact")
            if configuration:
                raise ValueError(
                    f"unsupported core_reconstruction keys: {sorted(configuration)}"
                )
            reference_path = self._resolve_project_path(reference)
            if not reference_path.is_file():
                raise FileNotFoundError(
                    f"core reconstruction reference not found: {reference}"
                )
            payload = json.loads(reference_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("core reconstruction reference must be a JSON mapping")
            if payload.get("schema") != self.CORE_RECONSTRUCTION_SCHEMA:
                raise ValueError(
                    "core reconstruction reference must use schema "
                    f"{self.CORE_RECONSTRUCTION_SCHEMA!r}"
                )
            coordinate_unit = str(payload.get("coordinate_unit", "")).lower()
            density_unit = str(payload.get("density_unit", "")).lower()
            if coordinate_unit not in {"angstrom", "angstroms", "ang", "a"}:
                raise ValueError(
                    "core reconstruction coordinate_unit must be angstrom"
                )
            if density_unit.replace(" ", "") not in {
                "electron/bohr^3",
                "electrons/bohr^3",
                "e/bohr^3",
            }:
                raise ValueError(
                    "core reconstruction density_unit must be electron/bohr^3"
                )
            methods = payload.get("methods")
            if not isinstance(methods, dict) or not methods:
                raise ValueError("core reconstruction reference has no methods mapping")
            configured_method = str(method)
            canonical_method = self.CORE_RECONSTRUCTION_METHOD_ALIASES.get(
                configured_method.lower(), configured_method
            )
            method_specification = methods.get(canonical_method)
            if not isinstance(method_specification, dict):
                raise ValueError(
                    f"core reconstruction method {configured_method!r} is unavailable; "
                    f"available methods: {sorted(methods)}"
                )
            profiles = method_specification.get("profiles")
            if not isinstance(profiles, dict):
                profiles = {}
            selected_profile_name = None
            selected_profile = None
            if requested_profile is not None:
                selected_profile_name = str(requested_profile)
                selected_profile = profiles.get(selected_profile_name)
                if not isinstance(selected_profile, dict):
                    raise ValueError(
                        f"core reconstruction profile {selected_profile_name!r} "
                        f"is unavailable; available profiles: {sorted(profiles)}"
                    )
            elif raw_inner_radius_angs is None and raw_outer_radius_angs is None:
                recommended_profile = method_specification.get(
                    "recommended_profile", payload.get("recommended_profile")
                )
                if isinstance(recommended_profile, dict):
                    recommended_profile = recommended_profile.get(canonical_method)
                if recommended_profile is None:
                    raise ValueError(
                        "core reconstruction needs profile or explicit inner/outer "
                        "radii because the artifact has no recommended_profile"
                    )
                selected_profile_name = str(recommended_profile)
                selected_profile = profiles.get(selected_profile_name)
                if not isinstance(selected_profile, dict):
                    raise ValueError(
                        f"artifact recommended_profile {selected_profile_name!r} "
                        f"is unavailable; available profiles: {sorted(profiles)}"
                    )

            if (raw_inner_radius_angs is None) != (raw_outer_radius_angs is None):
                raise ValueError(
                    "core_reconstruction inner_radius_angs and outer_radius_angs "
                    "must be provided together"
                )
            if raw_inner_radius_angs is None:
                if selected_profile is None:
                    raise ValueError(
                        "core reconstruction could not determine a radial profile"
                    )
                inner_radius_angs = float(selected_profile["inner_radius_angs"])
                outer_radius_angs = float(selected_profile["outer_radius_angs"])
            else:
                inner_radius_angs = float(raw_inner_radius_angs)
                outer_radius_angs = float(raw_outer_radius_angs)
                if selected_profile is not None and (
                    not math.isclose(
                        float(selected_profile["inner_radius_angs"]),
                        inner_radius_angs,
                        rel_tol=0.0,
                        abs_tol=1e-9,
                    )
                    or not math.isclose(
                        float(selected_profile["outer_radius_angs"]),
                        outer_radius_angs,
                        rel_tol=0.0,
                        abs_tol=1e-9,
                    )
                ):
                    raise ValueError(
                        f"explicit core radii do not match profile "
                        f"{selected_profile_name!r}"
                    )
            if not 0.0 <= inner_radius_angs < outer_radius_angs:
                raise ValueError(
                    "core_reconstruction requires 0 <= inner_radius_angs "
                    "< outer_radius_angs"
                )

            if selected_profile is None:
                matching_profiles = [
                    (str(name), profile)
                    for name, profile in profiles.items()
                    if isinstance(profile, dict)
                    and "inner_radius_angs" in profile
                    and "outer_radius_angs" in profile
                    and math.isclose(
                        float(profile["inner_radius_angs"]),
                        inner_radius_angs,
                        rel_tol=0.0,
                        abs_tol=1e-9,
                    )
                    and math.isclose(
                        float(profile["outer_radius_angs"]),
                        outer_radius_angs,
                        rel_tol=0.0,
                        abs_tol=1e-9,
                    )
                ]
                if len(matching_profiles) == 1:
                    selected_profile_name, selected_profile = matching_profiles[0]
            if int(method_specification.get("atomic_number", -1)) != 53:
                raise ValueError("core reconstruction method must describe iodine (Z=53)")
            electron_contract = {
                "ae_explicit_electrons": 53.0,
                "ecp_explicit_electrons": 25.0,
                "removed_core_electrons": 28.0,
            }
            for field, expected in electron_contract.items():
                value = method_specification.get(field)
                if value is None or not math.isclose(
                    float(value), expected, rel_tol=0.0, abs_tol=1e-8
                ):
                    raise ValueError(
                        "core reconstruction method requires neutral iodine "
                        f"{field}={expected:g}"
                    )
            parsed_knots, parsed_coefficients = self._parse_core_delta_ppoly(
                method_specification
            )
            if float(parsed_knots[0]) > 0.0 or float(parsed_knots[-1]) < outer_radius_angs:
                raise ValueError(
                    "core reconstruction spline support must span radius 0 through "
                    "outer_radius_angs"
                )
            minimum_delta, _ = self._ppoly_bounds(
                parsed_knots,
                parsed_coefficients,
                radius_min_angs=0.0,
                radius_max_angs=outer_radius_angs,
            )
            if minimum_delta < 0.0:
                raise ValueError(
                    "core reconstruction AE-minus-ECP density must be "
                    "non-negative throughout the enabled core radius"
                )

            if selected_profile is not None:
                gate_kind = selected_profile.get("gate_kind")
                if gate_kind != "quintic_smootherstep_C2":
                    raise ValueError(
                        "core reconstruction profile must use the "
                        "quintic_smootherstep_C2 gate"
                    )

            compatible_hashes = None
            if selected_profile is not None:
                compatible_hashes = selected_profile.get(
                    "compatible_proatom_reference_sha256"
                )
            if compatible_hashes is None:
                compatible_hashes = method_specification.get(
                    "compatible_proatom_reference_sha256"
                )
            if compatible_hashes is None:
                raise ValueError(
                    "core reconstruction artifact must lock a compatible "
                    "pro-atom reference SHA256"
                )
            if isinstance(compatible_hashes, str):
                compatible_hashes = [compatible_hashes]
            if not isinstance(compatible_hashes, (list, tuple)) or not all(
                isinstance(value, str) for value in compatible_hashes
            ):
                raise ValueError(
                    "compatible_proatom_reference_sha256 must be a hash or list"
                )
            proatom_path = self._resolve_project_path(self.proatom_reference)
            proatom_digest = hashlib.sha256(proatom_path.read_bytes()).hexdigest()
            if proatom_digest not in compatible_hashes:
                raise ValueError(
                    f"core reconstruction method {canonical_method!r} is not "
                    "compatible with the configured pro-atom reference "
                    f"(sha256={proatom_digest})"
                )

            if isinstance(normalization, str):
                normalization_name = normalization.lower()
                if normalization_name == "artifact":
                    normalization_scale = self._artifact_normalization_scale(
                        method_specification,
                        inner_radius_angs,
                        outer_radius_angs,
                    )
                elif normalization_name == "none":
                    normalization_scale = 1.0
                else:
                    raise ValueError(
                        "core_reconstruction.normalization must be 'artifact', "
                        "'none', or a positive numeric scale"
                    )
                self.core_reconstruction_normalization = normalization_name
            elif isinstance(normalization, (int, float)) and not isinstance(
                normalization, bool
            ):
                normalization_scale = float(normalization)
                if not math.isfinite(normalization_scale) or normalization_scale <= 0.0:
                    raise ValueError(
                        "numeric core_reconstruction.normalization must be positive"
                    )
                self.core_reconstruction_normalization = "explicit_scale"
            else:
                raise ValueError(
                    "core_reconstruction.normalization must be 'artifact', "
                    "'none', or a positive numeric scale"
                )

            iodine_route = torch.nonzero(self.route_atomic_numbers == 53).reshape(-1)
            iodine_table = torch.nonzero(self.proatom_atomic_numbers == 53).reshape(-1)
            if iodine_route.numel() != 1 or iodine_table.numel() != 1:
                raise ValueError(
                    "core reconstruction requires exactly one routed iodine pro-atom"
                )
            physical_core_outer = float(
                self.inner_radii_norm[int(iodine_route[0])]
                * self.proatom_vdw_radii_angs[int(iodine_table[0])]
            )
            if outer_radius_angs > physical_core_outer + 1e-7:
                raise ValueError(
                    "core_reconstruction.outer_radius_angs must remain inside the "
                    f"existing iodine physical-core route ({physical_core_outer:.6g} A)"
                )

            knots = parsed_knots.to(dtype=torch.float32)
            coefficients = parsed_coefficients.to(dtype=torch.float32)
            if not bool(torch.all(torch.isfinite(knots))) or not bool(
                torch.all(torch.isfinite(coefficients))
            ):
                raise ValueError(
                    "core reconstruction spline is not representable in float32"
                )
            if not bool(torch.all(knots[1:] > knots[:-1])):
                raise ValueError(
                    "core reconstruction knots are not distinct in float32"
                )
            if not math.isfinite(
                float(torch.tensor(normalization_scale, dtype=torch.float32))
            ):
                raise ValueError(
                    "core reconstruction normalization is not representable "
                    "in float32"
                )
            self.core_reconstruction_reference = str(reference)
            self.core_reconstruction_method = canonical_method
            self.core_reconstruction_profile = selected_profile_name
        elif configuration:
            raise ValueError(
                "disabled core_reconstruction has unused keys: "
                f"{sorted(configuration)}"
            )

        # These values are configuration-derived, never learned parameters.
        # Non-persistent buffers preserve the strict state-dict schema of all
        # historical A/B/C checkpoints while still following .to()/.double().
        self.register_buffer(
            "core_reconstruction_enabled",
            torch.tensor(enabled, dtype=torch.bool),
            persistent=False,
        )
        self.register_buffer(
            "core_reconstruction_knots_angs", knots, persistent=False
        )
        self.register_buffer(
            "core_reconstruction_coefficients", coefficients, persistent=False
        )
        self.register_buffer(
            "core_reconstruction_inner_radius_angs",
            torch.tensor(inner_radius_angs, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "core_reconstruction_outer_radius_angs",
            torch.tensor(outer_radius_angs, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "core_reconstruction_normalization_scale",
            torch.tensor(normalization_scale, dtype=torch.float32),
            persistent=False,
        )

    @staticmethod
    def smootherstep(value: torch.Tensor) -> torch.Tensor:
        return value**3 * (value * (value * 6.0 - 15.0) + 10.0)

    @staticmethod
    def _soft_bounded_density(
        log_density: torch.Tensor,
        *,
        lower: float = -20.0,
        upper: float,
        tau: float = 0.25,
    ) -> torch.Tensor:
        bounded_upper = upper - tau * torch.nn.functional.softplus(
            (upper - log_density) / tau
        )
        bounded = lower + tau * torch.nn.functional.softplus(
            (bounded_upper - lower) / tau
        )
        return torch.exp(bounded)

    def _table_indices(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        indices = torch.full_like(atomic_numbers, -1, dtype=torch.long)
        for index, z in enumerate(self.proatom_atomic_numbers):
            indices = torch.where(atomic_numbers == z, index, indices)
        if bool(torch.any(indices < 0)):
            unsupported = torch.unique(atomic_numbers[indices < 0]).detach().cpu().tolist()
            raise ValueError(f"no method-matched pro-atom table for Z={unsupported}")
        return indices

    def _route_indices(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        indices = torch.full_like(atomic_numbers, -1, dtype=torch.long)
        for index, z in enumerate(self.route_atomic_numbers):
            indices = torch.where(atomic_numbers == z, index, indices)
        return indices

    def _pair_proatom_density(
        self,
        difference_angs: torch.Tensor,
        atom_table_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        distance_angs = torch.linalg.vector_norm(difference_angs, dim=-1)
        vdw = self.proatom_vdw_radii_angs[atom_table_indices].to(
            device=distance_angs.device, dtype=distance_angs.dtype
        )
        radius_norm = distance_angs / vdw.unsqueeze(0)
        knots = self.proatom_knots.to(
            device=radius_norm.device, dtype=radius_norm.dtype
        )
        # Evaluate the polynomial only on its declared support.  Computing a
        # far-distance extrapolation and masking it afterwards is unsafe:
        # ``torch.where`` still evaluates exp(extrapolated_log), so an inactive
        # atom can create inf/NaN gradients through a branch whose public value
        # is zero.
        evaluation_radius = radius_norm.clamp(min=knots[0], max=knots[-1])
        interval = torch.searchsorted(
            knots, evaluation_radius.contiguous(), right=True
        ) - 1
        interval = interval.clamp(0, len(knots) - 2)
        atom_grid = atom_table_indices.unsqueeze(0).expand_as(interval).reshape(-1)
        interval_flat = interval.reshape(-1)
        coefficients = self.proatom_coefficients.to(
            device=radius_norm.device, dtype=radius_norm.dtype
        )[atom_grid, :, interval_flat].reshape(*radius_norm.shape, 4)
        dx = evaluation_radius - knots[interval]
        log_density = (
            (coefficients[..., 0] * dx + coefficients[..., 1]) * dx
            + coefficients[..., 2]
        ) * dx + coefficients[..., 3]
        active = (radius_norm >= knots[0]) & (radius_norm <= knots[-1])
        density = torch.where(active, torch.exp(log_density), torch.zeros_like(log_density))
        return density, radius_norm

    def _iodine_core_delta_density(
        self, distance_angs: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate the configured iodine rho_AE_atom-rho_ECP_atom PPoly."""
        knots = self.core_reconstruction_knots_angs.to(
            device=distance_angs.device, dtype=distance_angs.dtype
        )
        evaluation_radius = distance_angs.clamp(min=knots[0], max=knots[-1])
        interval = torch.searchsorted(
            knots, evaluation_radius.contiguous(), right=True
        ) - 1
        interval = interval.clamp(0, len(knots) - 2)
        coefficients = self.core_reconstruction_coefficients.to(
            device=distance_angs.device, dtype=distance_angs.dtype
        )
        selected = coefficients[:, interval.reshape(-1)].transpose(0, 1)
        selected = selected.reshape(*distance_angs.shape, 4)
        dx = evaluation_radius - knots[interval]
        delta_density = (
            (selected[..., 0] * dx + selected[..., 1]) * dx
            + selected[..., 2]
        ) * dx + selected[..., 3]
        active = (distance_angs >= knots[0]) & (distance_angs <= knots[-1])
        return torch.where(active, delta_density, torch.zeros_like(delta_density))

    def _apply_iodine_core_reconstruction(
        self,
        base_log_density: torch.Tensor,
        base_public_density: torch.Tensor,
        probes: torch.Tensor,
        atoms: torch.Tensor,
        atom_numbers: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add a C2-gated frozen-atom iodine core correction in linear density."""
        if not bool(self.core_reconstruction_enabled):
            return base_log_density, base_public_density
        iodine = atom_numbers == 53
        if not bool(torch.any(iodine)):
            return base_log_density, base_public_density

        iodine_atoms = atoms[iodine]
        distance_angs = torch.linalg.vector_norm(
            probes[:, None, :] - iodine_atoms[None, :, :], dim=-1
        )
        inner = self.core_reconstruction_inner_radius_angs.to(
            device=distance_angs.device, dtype=distance_angs.dtype
        )
        outer = self.core_reconstruction_outer_radius_angs.to(
            device=distance_angs.device, dtype=distance_angs.dtype
        )
        transition = ((distance_angs - inner) / (outer - inner)).clamp(0.0, 1.0)
        blended_gate = 1.0 - self.smootherstep(transition)
        gate = torch.where(
            distance_angs <= inner,
            torch.ones_like(blended_gate),
            torch.where(
                distance_angs >= outer,
                torch.zeros_like(blended_gate),
                blended_gate,
            ),
        )
        # The v1 artifact is load-time validated as a non-negative add-back.
        # Clamp only protects against a sub-ulp negative introduced when its
        # coefficients follow a float32 model to the inference device.
        delta_density = self._iodine_core_delta_density(distance_angs).clamp_min(0.0)
        scale = self.core_reconstruction_normalization_scale.to(
            device=distance_angs.device, dtype=distance_angs.dtype
        )
        correction = (scale * gate * delta_density).sum(dim=1)

        # The configured gate is constrained to the existing iodine physical
        # route, where base_log and base_public are already exp/log-consistent.
        # Work directly in linear density so the missing frozen core is added,
        # rather than blended in log space or subjected to the legacy exp(7)
        # soft cap. The explicit outer torch.where preserves exact identity.
        reconstructed_public = base_public_density + correction
        reconstructed_log = torch.log(
            reconstructed_public.clamp_min(
                torch.finfo(reconstructed_public.dtype).tiny
            )
        )
        inside_any_core = torch.any(distance_angs < outer, dim=1)
        return (
            torch.where(inside_any_core, reconstructed_log, base_log_density),
            torch.where(
                inside_any_core, reconstructed_public, base_public_density
            ),
        )

    def _chebyshev(self, radius: torch.Tensor, route_index: torch.Tensor) -> torch.Tensor:
        fit_min = self.fit_radii_norm_min[route_index].to(dtype=radius.dtype)
        fit_max = self.fit_radii_norm_max[route_index].to(dtype=radius.dtype)
        fit_radius = torch.maximum(torch.minimum(radius, fit_max), fit_min)
        scaled = (2.0 * fit_radius - fit_min - fit_max) / (fit_max - fit_min)
        coefficients = self.route_coefficients[route_index].to(dtype=radius.dtype)
        output = coefficients[:, 0]
        if coefficients.shape[1] > 1:
            previous = torch.ones_like(scaled)
            current = scaled
            output = output + coefficients[:, 1] * current
            for order in range(2, coefficients.shape[1]):
                following = 2.0 * scaled * current - previous
                output = output + coefficients[:, order] * following
                previous, current = current, following
        return output

    def _c2_central_correction(
        self, radius: torch.Tensor, route_index: torch.Tensor
    ) -> torch.Tensor:
        """Return a two-plateau correction with C2 joins and a C2 fade to zero."""
        fit_min = self.fit_radii_norm_min[route_index].to(dtype=radius.dtype)
        fit_max = self.fit_radii_norm_max[route_index].to(dtype=radius.dtype)
        fade_outer = self.correction_fade_outer_radii_norm[route_index].to(
            dtype=radius.dtype
        )
        coefficients = self.route_coefficients[route_index].to(dtype=radius.dtype)
        fit_t = ((radius - fit_min) / (fit_max - fit_min)).clamp(0.0, 1.0)
        fit_weight = self.smootherstep(fit_t)
        correction = (
            (1.0 - fit_weight) * coefficients[:, 0]
            + fit_weight * coefficients[:, 1]
        )
        fade_width = (fade_outer - fit_max).clamp_min(
            torch.finfo(radius.dtype).eps
        )
        fade_t = ((radius - fit_max) / fade_width).clamp(0.0, 1.0)
        return correction * (1.0 - self.smootherstep(fade_t))

    def _apply_pointwise_safety(
        self,
        raw_log_density: torch.Tensor,
        physical_log: torch.Tensor,
        nearest_radius: torch.Tensor,
        safe_route: torch.Tensor,
        supported: torch.Tensor,
        outer: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a guarded neural candidate and its physical fallback weight.

        The discrepancy and raw-log triggers use quintic ramps.  A second
        quintic ramp removes the valve before the route's outer boundary, so
        finite normal predictions remain exactly raw at and beyond that
        boundary and the radial connector retains C2 endpoint matching.
        Non-finite configured predictions are sanitized to the physical prior
        regardless of radius; preserving NaN/Inf is never a useful identity.
        """
        configured = self.pointwise_safety_enabled[safe_route] & supported
        finite = torch.isfinite(raw_log_density)
        sanitized_raw = torch.where(
            configured & ~finite, physical_log, raw_log_density
        )

        residual_inner = self.pointwise_safety_log_residual_inner[safe_route].to(
            dtype=raw_log_density.dtype
        )
        residual_outer = self.pointwise_safety_log_residual_outer[safe_route].to(
            dtype=raw_log_density.dtype
        )
        residual_t = (
            (torch.abs(sanitized_raw - physical_log) - residual_inner)
            / (residual_outer - residual_inner).clamp_min(
                torch.finfo(raw_log_density.dtype).eps
            )
        ).clamp(0.0, 1.0)
        residual_activation = self.smootherstep(residual_t)

        raw_inner = self.pointwise_safety_raw_log_inner[safe_route].to(
            dtype=raw_log_density.dtype
        )
        raw_outer = self.pointwise_safety_raw_log_outer[safe_route].to(
            dtype=raw_log_density.dtype
        )
        raw_t = (
            (sanitized_raw - raw_inner)
            / (raw_outer - raw_inner).clamp_min(
                torch.finfo(raw_log_density.dtype).eps
            )
        ).clamp(0.0, 1.0)
        raw_activation = self.smootherstep(raw_t)

        # Smooth union of the two independent finite-value triggers.
        activation = 1.0 - (
            (1.0 - residual_activation) * (1.0 - raw_activation)
        )
        activation = torch.where(finite, activation, torch.ones_like(activation))

        fade_start = self.pointwise_safety_fade_start_radii_norm[safe_route].to(
            dtype=nearest_radius.dtype
        )
        fade_t = (
            (nearest_radius - fade_start)
            / (outer - fade_start).clamp_min(
                torch.finfo(nearest_radius.dtype).eps
            )
        ).clamp(0.0, 1.0)
        radial_availability = 1.0 - self.smootherstep(fade_t)
        safety_weight = torch.where(
            configured,
            activation * radial_availability,
            torch.zeros_like(activation),
        )
        guarded_raw = (
            (1.0 - safety_weight) * sanitized_raw
            + safety_weight * physical_log
        )
        return guarded_raw, safety_weight

    def _route_one_system(
        self,
        raw_log_density: torch.Tensor,
        probes: torch.Tensor,
        atoms: torch.Tensor,
        atom_numbers: torch.Tensor,
        *,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[
        torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
    ]:
        """Route one unpadded system and optionally expose audit diagnostics.

        ``forward`` and ``forward_with_public_density`` deliberately retain
        their historical output contracts.  The optional third return value is
        used only by post-training audit tools, where seeing the *runtime*
        nearest atom, route and safety weight is essential for establishing
        that an observed shell point is actually outside a route boundary.
        """
        if raw_log_density.numel() == 0:
            if not return_diagnostics:
                return raw_log_density, raw_log_density
            empty_long = torch.empty(0, dtype=torch.long, device=raw_log_density.device)
            empty_bool = torch.empty(0, dtype=torch.bool, device=raw_log_density.device)
            diagnostics = {
                "nearest_atom_index": empty_long,
                "nearest_atomic_number": empty_long,
                "nearest_radius_norm": raw_log_density,
                "route_index": empty_long,
                "route_supported": empty_bool,
                "inner_radius_norm": raw_log_density,
                "outer_radius_norm": raw_log_density,
                "neural_weight": raw_log_density,
                "safety_weight": raw_log_density,
                "physical_log_rho": raw_log_density,
                "physical_rho": raw_log_density,
                "guarded_raw_log_rho": raw_log_density,
                "routed_log_rho": raw_log_density,
                "public_rho": raw_log_density,
            }
            return raw_log_density, raw_log_density, diagnostics
        atom_table_indices = self._table_indices(atom_numbers)
        difference = probes[:, None, :] - atoms[None, :, :]
        pair_density, pair_radius_norm = self._pair_proatom_density(
            difference, atom_table_indices
        )
        nearest_radius, nearest_atom = pair_radius_norm.min(dim=1)
        nearest_atomic_number = atom_numbers[nearest_atom]
        route_index = self._route_indices(nearest_atomic_number)
        supported = route_index >= 0
        safe_route = route_index.clamp_min(0)
        mode = self.route_mode_codes[safe_route]

        full_promolecular = pair_density.sum(dim=1).clamp_min(1e-30)
        central_density = pair_density.gather(1, nearest_atom[:, None]).squeeze(1)
        central_density = central_density.clamp_min(1e-30)
        correction_or_reference = self._chebyshev(nearest_radius, safe_route)
        c2_central_correction = self._c2_central_correction(nearest_radius, safe_route)
        physical_log = torch.where(
            mode == self.MODE["calibrated_method_matched_promolecular"],
            torch.log(full_promolecular) + correction_or_reference,
            torch.where(
                mode == self.MODE["method_matched_promolecular"],
                torch.log(full_promolecular),
                torch.where(
                    mode == self.MODE["central_method_matched_proatom"],
                    torch.log(central_density),
                    torch.where(
                        mode
                        == self.MODE["c2_calibrated_central_method_matched_proatom"],
                        torch.log(central_density) + c2_central_correction,
                        correction_or_reference,
                    ),
                ),
            ),
        )
        inner = self.inner_radii_norm[safe_route].to(dtype=nearest_radius.dtype)
        outer = self.outer_radii_norm[safe_route].to(dtype=nearest_radius.dtype)
        guarded_raw, safety_weight = self._apply_pointwise_safety(
            raw_log_density,
            physical_log,
            nearest_radius,
            safe_route,
            supported,
            outer,
        )
        # NaN/Inf is never a meaningful neural identity.  Every element with a
        # validated physical route gets an unconditional non-finite fallback,
        # including H whose finite outliers use the separate radial-reference
        # policy below.  Unsupported elements still retain their raw value
        # because no validated physical replacement exists for them.
        finite_or_fallback_raw = torch.where(
            supported & ~torch.isfinite(raw_log_density),
            physical_log,
            raw_log_density,
        )
        transition = ((nearest_radius - inner) / (outer - inner)).clamp(0.0, 1.0)
        # ``smootherstep(1)`` can round a few ulps above one in FP32.  Clamp
        # the public blend weight so the density-space connector remains a
        # true convex combination at the outer endpoint.
        neural_weight = self.smootherstep(transition).clamp(0.0, 1.0)
        blended = (1.0 - neural_weight) * physical_log + neural_weight * guarded_raw
        ordinary = torch.where(
            nearest_radius <= inner,
            physical_log,
            torch.where(nearest_radius >= outer, finite_or_fallback_raw, blended),
        )

        # Hydrogen normally remains exactly neural.  The radial reference is
        # activated only by a discrepancy outside the validation envelope.
        trigger_inner = self.outlier_log_residual_inner[safe_route].to(
            dtype=raw_log_density.dtype
        )
        trigger_outer = self.outlier_log_residual_outer[safe_route].to(
            dtype=raw_log_density.dtype
        )
        discrepancy_t = (
            (torch.abs(finite_or_fallback_raw - physical_log) - trigger_inner)
            / (trigger_outer - trigger_inner).clamp_min(
                torch.finfo(raw_log_density.dtype).eps
            )
        ).clamp(0.0, 1.0)
        physical_weight = (1.0 - neural_weight) * self.smootherstep(discrepancy_t)
        outlier_blend = (
            (1.0 - physical_weight) * finite_or_fallback_raw
            + physical_weight * physical_log
        )
        outlier = torch.where(
            physical_weight <= 0.0,
            finite_or_fallback_raw,
            torch.where(physical_weight >= 1.0, physical_log, outlier_blend),
        )
        corrected = torch.where(
            mode == self.MODE["outlier_radial_reference"], outlier, ordinary
        )
        corrected = torch.where(supported, corrected, finite_or_fallback_raw)

        # Public density deliberately uses a region-aware numerical transform.
        # Heavy all-electron physical cores can exceed exp(7), whereas the
        # legacy PaiNN public field uses the historical upper soft bound of 7.
        # Keep the public field in density space through the radial connector:
        # applying a looser upper bound to ``ordinary`` only inside ``outer``
        # would create a discontinuity when the outer branch resumes the
        # historical ``raw_public`` bound.  In particular, an extreme neural
        # log density must never be exposed as exp(20) immediately inside b_Z.
        raw_public = self._soft_bounded_density(finite_or_fallback_raw, upper=7.0)
        physical_public = torch.exp(physical_log)
        guarded_public = (
            (1.0 - safety_weight) * raw_public
            + safety_weight * physical_public
        )
        transition_public = (
            (1.0 - neural_weight) * physical_public
            + neural_weight * guarded_public
        )
        ordinary_public = torch.where(
            nearest_radius <= inner,
            physical_public,
            torch.where(nearest_radius >= outer, raw_public, transition_public),
        )
        outlier_public = self._soft_bounded_density(outlier, upper=7.0)
        outlier_public = torch.where(physical_weight <= 0.0, raw_public, outlier_public)
        public = torch.where(
            mode == self.MODE["outlier_radial_reference"],
            outlier_public,
            ordinary_public,
        )
        public = torch.where(supported, public, raw_public)
        routed_log, public = self._apply_iodine_core_reconstruction(
            corrected,
            public,
            probes,
            atoms,
            atom_numbers,
        )
        if not return_diagnostics:
            return routed_log, public
        diagnostics = {
            # ``nearest_atom_index`` is local to this system.  The public
            # diagnostic method additionally returns ``system_index`` so a
            # caller can construct a unique (system, atom) key.
            "nearest_atom_index": nearest_atom,
            "nearest_atomic_number": nearest_atomic_number,
            "nearest_radius_norm": nearest_radius,
            "route_index": route_index,
            "route_supported": supported,
            "inner_radius_norm": inner,
            "outer_radius_norm": outer,
            "neural_weight": neural_weight,
            "safety_weight": safety_weight,
            "physical_log_rho": physical_log,
            "physical_rho": physical_public,
            "guarded_raw_log_rho": guarded_raw,
            "routed_log_rho": routed_log,
            "public_rho": public,
        }
        return routed_log, public, diagnostics

    def forward(
        self,
        raw_log_density: torch.Tensor,
        atom_xyz: torch.Tensor,
        atom_numbers: torch.Tensor,
        probe_xyz: torch.Tensor,
        atom_counts: List[int],
        probe_counts: List[int],
    ) -> torch.Tensor:
        atom_chunks = torch.split(atom_xyz, atom_counts, dim=0)
        number_chunks = torch.split(atom_numbers, atom_counts, dim=0)
        probe_chunks = torch.split(probe_xyz, probe_counts, dim=0)
        raw_chunks = torch.split(raw_log_density, probe_counts, dim=0)
        return torch.cat(
            [
                self._route_one_system(raw, probes, atoms, numbers)[0]
                for raw, probes, atoms, numbers in zip(
                    raw_chunks, probe_chunks, atom_chunks, number_chunks
                )
            ],
            dim=0,
        )

    def forward_with_public_density(
        self,
        raw_log_density: torch.Tensor,
        atom_xyz: torch.Tensor,
        atom_numbers: torch.Tensor,
        probe_xyz: torch.Tensor,
        atom_counts: List[int],
        probe_counts: List[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        atom_chunks = torch.split(atom_xyz, atom_counts, dim=0)
        number_chunks = torch.split(atom_numbers, atom_counts, dim=0)
        probe_chunks = torch.split(probe_xyz, probe_counts, dim=0)
        raw_chunks = torch.split(raw_log_density, probe_counts, dim=0)
        routed = [
            self._route_one_system(raw, probes, atoms, numbers)
            for raw, probes, atoms, numbers in zip(
                raw_chunks, probe_chunks, atom_chunks, number_chunks
            )
        ]
        return (
            torch.cat([item[0] for item in routed], dim=0),
            torch.cat([item[1] for item in routed], dim=0),
        )

    def routing_diagnostics(
        self,
        raw_log_density: torch.Tensor,
        atom_xyz: torch.Tensor,
        atom_numbers: torch.Tensor,
        probe_xyz: torch.Tensor,
        atom_counts: List[int],
        probe_counts: List[int],
    ) -> dict[str, torch.Tensor]:
        """Return opt-in per-probe routing information for audit tooling.

        This method is intentionally separate from the model output mapping:
        exposing diagnostics during ordinary inference would change memory
        use and downstream serialization contracts.  All fields are runtime
        tensors, so the caller may differentiate ``public_rho`` when it needs
        to audit the deployed density gradient.
        """

        atom_chunks = torch.split(atom_xyz, atom_counts, dim=0)
        number_chunks = torch.split(atom_numbers, atom_counts, dim=0)
        probe_chunks = torch.split(probe_xyz, probe_counts, dim=0)
        raw_chunks = torch.split(raw_log_density, probe_counts, dim=0)
        routed = [
            self._route_one_system(
                raw,
                probes,
                atoms,
                numbers,
                return_diagnostics=True,
            )
            for raw, probes, atoms, numbers in zip(
                raw_chunks, probe_chunks, atom_chunks, number_chunks
            )
        ]
        diagnostics = [item[2] for item in routed]
        if not diagnostics:
            return {
                "system_index": torch.empty(
                    0, dtype=torch.long, device=raw_log_density.device
                )
            }
        output = {
            key: torch.cat([item[key] for item in diagnostics], dim=0)
            for key in diagnostics[0]
        }
        output["system_index"] = torch.cat(
            [
                torch.full(
                    (count,),
                    system_index,
                    dtype=torch.long,
                    device=raw_log_density.device,
                )
                for system_index, count in enumerate(probe_counts)
            ],
            dim=0,
        )
        return output
