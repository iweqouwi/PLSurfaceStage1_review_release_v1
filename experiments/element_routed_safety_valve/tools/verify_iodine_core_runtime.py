#!/usr/bin/env python3
"""Verify the checked-in iodine core proxy through the production router.

This is deliberately a plain Python entry point rather than a pytest-only
contract.  It is reusable by ``pipeline.py verify --strict-checkpoint`` and can
also be run directly in the project PyTorch environment.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import torch


EXPERIMENT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
ARTIFACT = EXPERIMENT / "artifacts/iodine_delta_sad_core_proxy_v1.json"
A_ROUTER = ROOT / "configs/release/policies/r2scan3c.json"
B_ROUTER = ROOT / "configs/release/policies/wb97xd4.json"
METHODS = ("r2scan3c_def2_mtzvpp", "wb97xd4_def2_tzvp")

sys.path.insert(0, str(ROOT))

from src.models.physics_trust_router import ElementPhysicsTrustRouter  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_payload(method: str) -> dict:
    if method == "r2scan3c_def2_mtzvpp":
        payload = json.loads(A_ROUTER.read_text(encoding="utf-8"))
        for key in ("schema", "enabled", "selection"):
            payload.pop(key, None)
        return payload
    if method == "wb97xd4_def2_tzvp":
        payload = json.loads(B_ROUTER.read_text(encoding="utf-8"))
        for key in ("schema", "enabled", "selection"):
            payload.pop(key, None)
        return payload
    raise ValueError(f"unsupported verification method: {method}")


def _routers(method: str) -> tuple[ElementPhysicsTrustRouter, ElementPhysicsTrustRouter]:
    payload = _base_payload(method)
    base = ElementPhysicsTrustRouter(payload).double()
    enabled_payload = dict(payload)
    enabled_payload["core_reconstruction"] = {
        "enabled": True,
        "reference": str(ARTIFACT),
        "method": method,
        "profile": "compact_0p35_0p50",
        "normalization": "artifact",
    }
    reconstructed = ElementPhysicsTrustRouter(enabled_payload).double()
    return base, reconstructed


def _route(
    router: ElementPhysicsTrustRouter,
    raw: torch.Tensor,
    atoms: torch.Tensor,
    numbers: torch.Tensor,
    probes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return router.forward_with_public_density(
        raw, atoms, numbers, probes, [len(atoms)], [len(probes)]
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _verify_gate_endpoints() -> None:
    for endpoint, expected in ((0.0, 1.0), (1.0, 0.0)):
        value = torch.tensor(endpoint, dtype=torch.float64, requires_grad=True)
        gate = 1.0 - ElementPhysicsTrustRouter.smootherstep(value)
        first = torch.autograd.grad(gate, value, create_graph=True)[0]
        second = torch.autograd.grad(first, value)[0]
        _require(float(gate) == expected, f"gate value mismatch at t={endpoint}")
        _require(float(first) == 0.0, f"gate first derivative mismatch at t={endpoint}")
        _require(float(second) == 0.0, f"gate second derivative mismatch at t={endpoint}")


def _verify_method(method: str, artifact: dict) -> None:
    base, reconstructed = _routers(method)
    _require(
        list(base.state_dict()) == list(reconstructed.state_dict()),
        f"{method}: optional buffers changed checkpoint state-dict keys",
    )
    reconstructed.load_state_dict(base.state_dict(), strict=True)

    specification = artifact["methods"][method]
    profile = specification["profiles"]["compact_0p35_0p50"]
    proatom_path = reconstructed._resolve_project_path(
        reconstructed.proatom_reference
    )
    _require(
        _sha256(proatom_path) == profile["compatible_proatom_reference_sha256"],
        f"{method}: configured pro-atom SHA is not calibration-compatible",
    )

    # Integrate the actual float32-buffer/float64-runtime correction rather
    # than reusing the builder's normalization quadrature.
    radius_angs = torch.linspace(0.0, 0.50, 200001, dtype=torch.float64)
    inner = reconstructed.core_reconstruction_inner_radius_angs
    outer = reconstructed.core_reconstruction_outer_radius_angs
    transition = ((radius_angs - inner) / (outer - inner)).clamp(0.0, 1.0)
    gate = torch.where(
        radius_angs <= inner,
        torch.ones_like(radius_angs),
        torch.where(
            radius_angs >= outer,
            torch.zeros_like(radius_angs),
            1.0 - reconstructed.smootherstep(transition),
        ),
    )
    delta = reconstructed._iodine_core_delta_density(radius_angs).clamp_min(0.0)
    correction = (
        reconstructed.core_reconstruction_normalization_scale * gate * delta
    )
    radius_bohr = radius_angs / reconstructed.BOHR_TO_ANG
    electrons = 4.0 * math.pi * torch.trapezoid(
        correction * radius_bohr**2, radius_bohr
    )
    _require(
        abs(float(electrons) - 28.0) <= 3e-6,
        f"{method}: runtime correction integrates to {float(electrons):.12g}, not 28 e",
    )
    _require(
        bool(torch.all(torch.isfinite(correction)))
        and bool(torch.all(correction >= 0.0)),
        f"{method}: correction contains a non-finite or negative density",
    )
    _require(float(correction[-1]) == 0.0, f"{method}: correction is nonzero at 0.50 A")

    atoms = torch.zeros((1, 3), dtype=torch.float64)
    numbers = torch.tensor([53])

    def evaluate(router: ElementPhysicsTrustRouter, x_value: float):
        x = torch.tensor(x_value, dtype=torch.float64, requires_grad=True)
        probes = torch.stack((x, x * 0.0, x * 0.0)).reshape(1, 3)
        raw = (0.2 + 0.3 * x + 0.1 * x * x).reshape(1)
        routed_log, public = _route(router, raw, atoms, numbers, probes)
        first = torch.autograd.grad(public[0], x, create_graph=True)[0]
        second = torch.autograd.grad(first, x)[0]
        return routed_log[0].detach(), public[0].detach(), first.detach(), second.detach()

    # The PCHIP delta is C1; this checks only the quintic connector's C2 join
    # to the unmodified base at/outside 0.50 A, not global C2 smoothness.
    for radius in (0.50, 0.500001, 0.70):
        expected = evaluate(base, radius)
        actual = evaluate(reconstructed, radius)
        _require(
            all(torch.equal(a, b) for a, b in zip(actual, expected)),
            f"{method}: value/derivative identity failed at r={radius} A",
        )

    probes = torch.tensor(
        [[0.0, 0.0, 0.0], [0.10, 0.0, 0.0], [0.35, 0.0, 0.0], [0.45, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    differentiable_atoms = atoms.detach().clone().requires_grad_(True)
    raw = 0.2 + 0.1 * probes[:, 0]
    rebuilt_log, rebuilt_public = _route(
        reconstructed, raw, differentiable_atoms, numbers, probes
    )
    _require(
        torch.equal(rebuilt_log, torch.log(rebuilt_public)),
        f"{method}: reconstructed log and public linear density disagree",
    )
    gradients = torch.autograd.grad(
        rebuilt_log.sum() + rebuilt_public.sum(),
        (probes, differentiable_atoms),
    )
    _require(
        all(bool(torch.all(torch.isfinite(gradient))) for gradient in gradients),
        f"{method}: core-coordinate gradient is non-finite",
    )

    nonfinite_probes = torch.tensor(
        [[0.10, 0.0, 0.0], [0.45, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    fallback_log, fallback_public = _route(
        reconstructed,
        torch.tensor([float("nan"), float("inf")], dtype=torch.float64),
        atoms,
        numbers,
        nonfinite_probes,
    )
    fallback_gradient = torch.autograd.grad(
        fallback_public.sum(), nonfinite_probes
    )[0]
    _require(
        bool(torch.all(torch.isfinite(fallback_log)))
        and bool(torch.all(torch.isfinite(fallback_public)))
        and bool(torch.all(torch.isfinite(fallback_gradient))),
        f"{method}: non-finite neural fallback was not safely reconstructed",
    )

    # Two overlapping iodine corrections are summed, never nearest-atom or
    # Voronoi-normalized.  Recompute the declared formula independently.
    multi_atoms = torch.tensor(
        [[0.0, 0.0, 0.0], [0.40, 0.0, 0.0]], dtype=torch.float64
    )
    multi_numbers = torch.tensor([53, 53])
    multi_probes = torch.tensor(
        [[0.20, 0.0, 0.0], [0.45, 0.0, 0.0], [1.20, 0.0, 0.0]],
        dtype=torch.float64,
    )
    multi_raw = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float64)
    base_log, base_public = _route(
        base, multi_raw, multi_atoms, multi_numbers, multi_probes
    )
    rebuilt_log, rebuilt_public = _route(
        reconstructed, multi_raw, multi_atoms, multi_numbers, multi_probes
    )
    distances = torch.linalg.vector_norm(
        multi_probes[:, None, :] - multi_atoms[None, :, :], dim=-1
    )
    t = ((distances - inner) / (outer - inner)).clamp(0.0, 1.0)
    pair_gate = torch.where(
        distances <= inner,
        torch.ones_like(distances),
        torch.where(
            distances >= outer,
            torch.zeros_like(distances),
            1.0 - reconstructed.smootherstep(t),
        ),
    )
    expected_public = base_public + (
        reconstructed.core_reconstruction_normalization_scale
        * pair_gate
        * reconstructed._iodine_core_delta_density(distances).clamp_min(0.0)
    ).sum(dim=1)
    inside = torch.any(distances < outer, dim=1)
    _require(
        torch.equal(rebuilt_public[inside], expected_public[inside])
        and torch.equal(rebuilt_log[inside], torch.log(expected_public[inside])),
        f"{method}: multi-iodine linear-density sum is incorrect",
    )
    _require(
        torch.equal(rebuilt_public[~inside], base_public[~inside])
        and torch.equal(rebuilt_log[~inside], base_log[~inside]),
        f"{method}: multi-iodine outer identity failed",
    )

    print(
        f"PASS iodine runtime {method}: integral={float(electrons):.9f} e, "
        "C2 gate endpoints, outer identity, finite gradients, multi-I sum"
    )


def verify_runtime() -> None:
    artifact = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    _require(
        artifact.get("schema") == ElementPhysicsTrustRouter.CORE_RECONSTRUCTION_SCHEMA,
        "iodine artifact schema mismatch",
    )
    _require(set(artifact.get("methods", {})) == set(METHODS), "iodine method set mismatch")
    _verify_gate_endpoints()
    for method in METHODS:
        _verify_method(method, artifact)


if __name__ == "__main__":
    verify_runtime()
