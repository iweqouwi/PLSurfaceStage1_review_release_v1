"""Contracts for the optional iodine approximate-AE delta-SAD core patch."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import yaml


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
FORMAL_ARTIFACT = EXPERIMENT / "artifacts/iodine_delta_sad_core_proxy_v1.json"
sys.path.insert(0, str(ROOT))

from src.models.physics_trust_router import ElementPhysicsTrustRouter  # noqa: E402


def router_payload() -> dict:
    payload = json.loads(
        (EXPERIMENT / "manifests/router_config.json").read_text(encoding="utf-8")
    )
    for key in ("schema", "enabled", "selection"):
        payload.pop(key, None)
    return payload


def write_constant_delta_artifact(
    tmp_path: Path, *, delta_density: float = 5000.0, scale: float = 2.0
) -> Path:
    payload = router_payload()
    proatom_path = ROOT / payload["proatom_reference"]
    proatom_sha256 = hashlib.sha256(proatom_path.read_bytes()).hexdigest()
    artifact = {
        "schema": "iodine-delta-sad-core-proxy-v1",
        "coordinate_unit": "angstrom",
        "density_unit": "electron/bohr^3",
        "recommended_profile": "compact_0p35_0p50",
        "methods": {
            "r2scan3c_def2_mtzvpp": {
                "atomic_number": 53,
                "ae_explicit_electrons": 53,
                "ecp_explicit_electrons": 25,
                "removed_core_electrons": 28,
                "compatible_proatom_reference_sha256": proatom_sha256,
                "profiles": {
                    "compact_0p35_0p50": {
                        "gate_kind": "quintic_smootherstep_C2",
                        "inner_radius_angs": 0.35,
                        "outer_radius_angs": 0.50,
                        "target_missing_electrons": 28,
                        "unscaled_gated_electrons": 14.0,
                        "scale_to_28": scale,
                        "compatible_proatom_reference_sha256": proatom_sha256,
                    },
                    "sensitivity_0p40_0p60": {
                        "gate_kind": "quintic_smootherstep_C2",
                        "inner_radius_angs": 0.40,
                        "outer_radius_angs": 0.60,
                        "target_missing_electrons": 28,
                        "unscaled_gated_electrons": 14.0,
                        "scale_to_28": scale,
                        "compatible_proatom_reference_sha256": proatom_sha256,
                    },
                },
                "delta_density_spline": {
                    "kind": "PchipInterpolator-PPoly",
                    "quantity": "rho_AE_atom-rho_ECP_atom",
                    "knots_radius_angs": [0.0, 0.25, 0.70],
                    # A constant cubic PPoly makes the expected additive
                    # correction transparent without relying on calibration.
                    "coefficients_descending_power": [
                        [0.0, 0.0],
                        [0.0, 0.0],
                        [0.0, 0.0],
                        [delta_density, delta_density],
                    ],
                    "outside_support": "zero",
                },
            }
        },
    }
    path = tmp_path / "iodine_delta.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def make_router(
    *, reference: Path | None = None, normalization: str | float = "artifact"
) -> ElementPhysicsTrustRouter:
    payload = router_payload()
    if reference is not None:
        payload["core_reconstruction"] = {
            "enabled": True,
            "reference": str(reference),
            "method": "r2scan3c",
            "profile": "compact_0p35_0p50",
            "normalization": normalization,
        }
    return ElementPhysicsTrustRouter(payload).double()


def make_formal_router(method: str) -> ElementPhysicsTrustRouter:
    if method == "r2scan3c_def2_mtzvpp":
        payload = router_payload()
    elif method == "wb97xd4_def2_tzvp":
        wb97x_config = yaml.safe_load(
            (
                ROOT
                / "configs/release/wb97xd4/painn_density.yaml"
            ).read_text(encoding="utf-8")
        )
        payload = dict(
            wb97x_config["model"]["painn"]["probe_decoder"]
            ["element_physics_trust_router"]
        )
        payload.pop("enabled", None)
    else:  # pragma: no cover - protects accidental extension of parametrization.
        raise ValueError(method)
    payload["core_reconstruction"] = {
        "enabled": True,
        "reference": str(FORMAL_ARTIFACT),
        "method": method,
        "profile": "compact_0p35_0p50",
        "normalization": "artifact",
    }
    return ElementPhysicsTrustRouter(payload).double()


def route(
    router: ElementPhysicsTrustRouter,
    raw: torch.Tensor,
    atoms: torch.Tensor,
    numbers: torch.Tensor,
    probes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return router.forward_with_public_density(
        raw, atoms, numbers, probes, [len(atoms)], [len(probes)]
    )


def test_disabled_is_bitwise_identity_and_checkpoint_schema_is_unchanged(
    tmp_path: Path,
):
    base = make_router()
    artifact = write_constant_delta_artifact(tmp_path)
    reconstructed = make_router(reference=artifact)
    assert set(base.state_dict()) == set(reconstructed.state_dict())
    reconstructed.load_state_dict(base.state_dict(), strict=True)

    atoms = torch.zeros((1, 3), dtype=torch.float64)
    numbers = torch.tensor([53])
    probes = torch.tensor(
        [[0.10, 0.0, 0.0], [0.50, 0.0, 0.0], [0.80, 0.0, 0.0]],
        dtype=torch.float64,
    )
    raw = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float64)
    explicitly_disabled_payload = router_payload()
    explicitly_disabled_payload["core_reconstruction"] = {"enabled": False}
    explicitly_disabled = ElementPhysicsTrustRouter(explicitly_disabled_payload).double()
    first = route(base, raw, atoms, numbers, probes)
    second = route(explicitly_disabled, raw, atoms, numbers, probes)
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])

    # The disabled helper itself returns the original tensor objects, so it
    # cannot introduce even a round-trip exp/log change into the legacy route.
    direct = base._apply_iodine_core_reconstruction(
        first[0], first[1], probes, atoms, numbers
    )
    assert direct[0] is first[0]
    assert direct[1] is first[1]


def test_delta_is_added_in_linear_density_and_summed_over_all_iodines(
    tmp_path: Path,
):
    delta_density = 5000.0
    scale = 2.0
    artifact = write_constant_delta_artifact(
        tmp_path, delta_density=delta_density, scale=scale
    )
    base = make_router()
    reconstructed = make_router(reference=artifact)
    atoms = torch.tensor(
        [[0.0, 0.0, 0.0], [0.40, 0.0, 0.0]], dtype=torch.float64
    )
    numbers = torch.tensor([53, 53])
    probes = torch.tensor(
        [[0.20, 0.0, 0.0], [0.45, 0.0, 0.0], [1.20, 0.0, 0.0]],
        dtype=torch.float64,
    )
    raw = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float64)
    base_log, base_public = route(base, raw, atoms, numbers, probes)
    rebuilt_log, rebuilt_public = route(
        reconstructed, raw, atoms, numbers, probes
    )

    distances = torch.linalg.vector_norm(
        probes[:, None, :] - atoms[None, :, :], dim=-1
    )
    t = ((distances - 0.35) / (0.50 - 0.35)).clamp(0.0, 1.0)
    gate = 1.0 - reconstructed.smootherstep(t)
    gate = torch.where(distances <= 0.35, 1.0, gate)
    gate = torch.where(distances >= 0.50, 0.0, gate)
    expected = base_public + scale * delta_density * gate.sum(dim=1)
    torch.testing.assert_close(rebuilt_public[:2], expected[:2])
    torch.testing.assert_close(rebuilt_log[:2], torch.log(expected[:2]))

    # Every iodine outside b=0.50 A is an explicit torch.where identity.
    assert torch.equal(rebuilt_public[2], base_public[2])
    assert torch.equal(rebuilt_log[2], base_log[2])
    assert float(rebuilt_public[0]) > float(torch.exp(torch.tensor(7.0)))


def test_gate_is_c2_and_outer_boundary_is_exact_identity(tmp_path: Path):
    artifact = write_constant_delta_artifact(tmp_path, delta_density=100.0)
    base = make_router()
    reconstructed = make_router(reference=artifact)
    atoms = torch.zeros((1, 3), dtype=torch.float64)
    numbers = torch.tensor([53])

    def evaluate(router: ElementPhysicsTrustRouter, x_value: float):
        x = torch.tensor(x_value, dtype=torch.float64, requires_grad=True)
        probes = torch.stack((x, x * 0.0, x * 0.0)).reshape(1, 3)
        raw = (0.2 + 0.3 * x + 0.1 * x * x).reshape(1)
        log_density, public = route(router, raw, atoms, numbers, probes)
        first = torch.autograd.grad(public[0], x, create_graph=True)[0]
        second = torch.autograd.grad(first, x)[0]
        return log_density[0].detach(), public[0].detach(), first.detach(), second.detach()

    base_at_outer = evaluate(base, 0.50)
    rebuilt_at_outer = evaluate(reconstructed, 0.50)
    for actual, expected in zip(rebuilt_at_outer, base_at_outer):
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    # Check the adjacent branch against the analytic derivatives of the
    # constant-delta quintic gate.  Its second derivative decays linearly in
    # epsilon near b; using the formula avoids disguising a scale error behind
    # an arbitrary finite-difference tolerance.
    epsilon = 1e-8
    x_left = 0.50 - epsilon
    left = evaluate(reconstructed, x_left)
    base_left = evaluate(base, x_left)
    inner = float(reconstructed.core_reconstruction_inner_radius_angs)
    outer = float(reconstructed.core_reconstruction_outer_radius_angs)
    width = outer - inner
    t = (x_left - inner) / width
    gate = 1.0 - (6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3)
    gate_first = -(30.0 * t**4 - 60.0 * t**3 + 30.0 * t**2) / width
    gate_second = -(120.0 * t**3 - 180.0 * t**2 + 60.0 * t) / width**2
    amplitude = 2.0 * 100.0
    torch.testing.assert_close(
        left[1] - base_left[1],
        torch.tensor(amplitude * gate, dtype=torch.float64),
        rtol=2e-7,
        atol=2e-12,
    )
    torch.testing.assert_close(
        left[2] - base_left[2],
        torch.tensor(amplitude * gate_first, dtype=torch.float64),
        rtol=2e-7,
        atol=2e-10,
    )
    torch.testing.assert_close(
        left[3] - base_left[3],
        torch.tensor(amplitude * gate_second, dtype=torch.float64),
        rtol=2e-7,
        atol=2e-8,
    )
    expected_second_scale = abs(amplitude * gate_second)
    assert expected_second_scale < 0.04
    assert abs(float(left[3] - rebuilt_at_outer[3])) < (
        expected_second_scale
        + abs(float(base_left[3] - base_at_outer[3]))
        + 2e-8
    )


def test_recommended_profile_and_artifact_normalization_are_enforced(
    tmp_path: Path,
):
    artifact = write_constant_delta_artifact(tmp_path)
    payload = router_payload()
    payload["core_reconstruction"] = {
        "enabled": True,
        "reference": str(artifact),
        "method": "tip3p_r2scan3c",
        "normalization": "artifact",
    }
    router = ElementPhysicsTrustRouter(payload)
    assert router.core_reconstruction_profile == "compact_0p35_0p50"
    assert float(router.core_reconstruction_inner_radius_angs) == pytest.approx(0.35)
    assert float(router.core_reconstruction_outer_radius_angs) == pytest.approx(0.50)

    payload["core_reconstruction"].update(
        {"inner_radius_angs": 0.36, "outer_radius_angs": 0.50}
    )
    with pytest.raises(ValueError, match="no profile for gate"):
        ElementPhysicsTrustRouter(payload)


def test_incompatible_proatom_reference_fails_fast(tmp_path: Path):
    artifact = write_constant_delta_artifact(tmp_path)
    contents = json.loads(artifact.read_text(encoding="utf-8"))
    contents["methods"]["r2scan3c_def2_mtzvpp"]["profiles"][
        "compact_0p35_0p50"
    ]["compatible_proatom_reference_sha256"] = "0" * 64
    artifact.write_text(json.dumps(contents), encoding="utf-8")
    with pytest.raises(ValueError, match="not compatible"):
        make_router(reference=artifact)


def test_schema_sign_gate_and_nonnegative_core_are_enforced(tmp_path: Path):
    artifact = write_constant_delta_artifact(tmp_path)
    contents = json.loads(artifact.read_text(encoding="utf-8"))
    contents["schema"] = "wrong-schema"
    artifact.write_text(json.dumps(contents), encoding="utf-8")
    with pytest.raises(ValueError, match="must use schema"):
        make_router(reference=artifact)

    artifact = write_constant_delta_artifact(tmp_path)
    contents = json.loads(artifact.read_text(encoding="utf-8"))
    contents["methods"]["r2scan3c_def2_mtzvpp"]["delta_density_spline"][
        "quantity"
    ] = "rho_ECP_atom-rho_AE_atom"
    artifact.write_text(json.dumps(contents), encoding="utf-8")
    with pytest.raises(ValueError, match="must be signed"):
        make_router(reference=artifact)

    artifact = write_constant_delta_artifact(tmp_path, delta_density=-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        make_router(reference=artifact)

    artifact = write_constant_delta_artifact(tmp_path)
    contents = json.loads(artifact.read_text(encoding="utf-8"))
    contents["methods"]["r2scan3c_def2_mtzvpp"]["profiles"][
        "compact_0p35_0p50"
    ]["gate_kind"] = "linear"
    artifact.write_text(json.dumps(contents), encoding="utf-8")
    with pytest.raises(ValueError, match="quintic_smootherstep_C2"):
        make_router(reference=artifact)


@pytest.mark.parametrize(
    "method", ("r2scan3c_def2_mtzvpp", "wb97xd4_def2_tzvp")
)
def test_formal_artifact_runtime_restores_28_electrons_and_locks_sha(method: str):
    router = make_formal_router(method)
    artifact = json.loads(FORMAL_ARTIFACT.read_text(encoding="utf-8"))
    profile = artifact["methods"][method]["profiles"]["compact_0p35_0p50"]
    proatom_path = router._resolve_project_path(router.proatom_reference)
    assert hashlib.sha256(proatom_path.read_bytes()).hexdigest() == profile[
        "compatible_proatom_reference_sha256"
    ]

    radius_angs = torch.linspace(0.0, 0.50, 200001, dtype=torch.float64)
    inner = router.core_reconstruction_inner_radius_angs
    outer = router.core_reconstruction_outer_radius_angs
    transition = ((radius_angs - inner) / (outer - inner)).clamp(0.0, 1.0)
    gate = torch.where(
        radius_angs <= inner,
        torch.ones_like(radius_angs),
        torch.where(
            radius_angs >= outer,
            torch.zeros_like(radius_angs),
            1.0 - router.smootherstep(transition),
        ),
    )
    correction = (
        router.core_reconstruction_normalization_scale
        * gate
        * router._iodine_core_delta_density(radius_angs).clamp_min(0.0)
    )
    radius_bohr = radius_angs / router.BOHR_TO_ANG
    electrons = 4.0 * math.pi * torch.trapezoid(
        correction * radius_bohr**2, radius_bohr
    )
    assert float(electrons) == pytest.approx(28.0, abs=3e-6)
    assert torch.all(torch.isfinite(correction))
    assert torch.all(correction >= 0.0)
    assert float(gate[0]) == 1.0
    assert float(gate[-1]) == 0.0
    assert float(correction[-1]) == 0.0


@pytest.mark.parametrize(
    "method", ("r2scan3c_def2_mtzvpp", "wb97xd4_def2_tzvp")
)
def test_formal_artifact_outer_identity_log_consistency_and_finite_gradients(
    method: str,
):
    base_payload = (
        router_payload()
        if method == "r2scan3c_def2_mtzvpp"
        else dict(
            yaml.safe_load(
                (
                    ROOT
                    / "configs/release/wb97xd4/painn_density.yaml"
                ).read_text(encoding="utf-8")
            )["model"]["painn"]["probe_decoder"]
            ["element_physics_trust_router"]
        )
    )
    base_payload.pop("enabled", None)
    base = ElementPhysicsTrustRouter(base_payload).double()
    reconstructed = make_formal_router(method)
    atoms = torch.zeros((1, 3), dtype=torch.float64, requires_grad=True)
    numbers = torch.tensor([53])
    probes = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.10, 0.0, 0.0],
            [0.35, 0.0, 0.0],
            [0.45, 0.0, 0.0],
            [0.50, 0.0, 0.0],
            [0.500001, 0.0, 0.0],
            [0.70, 0.0, 0.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    raw = (0.2 + 0.1 * probes[:, 0]).requires_grad_(True)
    base_log, base_public = route(base, raw, atoms, numbers, probes)
    rebuilt_log, rebuilt_public = route(
        reconstructed, raw, atoms, numbers, probes
    )

    inside = probes[:, 0] < 0.50
    outside = ~inside
    assert torch.equal(rebuilt_log[inside], torch.log(rebuilt_public[inside]))
    assert torch.all(rebuilt_public[inside] >= base_public[inside])
    assert torch.equal(rebuilt_log[outside], base_log[outside])
    assert torch.equal(rebuilt_public[outside], base_public[outside])
    assert torch.all(torch.isfinite(rebuilt_log))
    assert torch.all(torch.isfinite(rebuilt_public))
    gradients = torch.autograd.grad(
        rebuilt_log.sum() + rebuilt_public.sum(), (probes, atoms), allow_unused=False
    )
    assert all(torch.all(torch.isfinite(gradient)) for gradient in gradients)

    # The existing non-finite neural fallback remains finite under add-back.
    nonfinite_raw = torch.tensor(
        [float("nan"), float("inf")], dtype=torch.float64
    )
    nonfinite_probes = torch.tensor(
        [[0.10, 0.0, 0.0], [0.45, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    fallback_log, fallback_public = route(
        reconstructed,
        nonfinite_raw,
        atoms.detach(),
        numbers,
        nonfinite_probes,
    )
    assert torch.all(torch.isfinite(fallback_log))
    assert torch.all(torch.isfinite(fallback_public))
    fallback_gradient = torch.autograd.grad(
        fallback_public.sum(), nonfinite_probes
    )[0]
    assert torch.all(torch.isfinite(fallback_gradient))
