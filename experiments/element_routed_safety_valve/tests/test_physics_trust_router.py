from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXPERIMENT / "tools"))

from build_physics_features import (  # noqa: E402
    central_method_matched_density_gradient,
)
from src.models.physics_trust_router import ElementPhysicsTrustRouter  # noqa: E402


def make_router() -> ElementPhysicsTrustRouter:
    payload = json.loads(
        (EXPERIMENT / "manifests/router_config.json").read_text()
    )
    for key in ("schema", "enabled", "selection"):
        payload.pop(key, None)
    return ElementPhysicsTrustRouter(payload).double()


def test_central_f_proatom_matches_numpy_density_and_gradient():
    router = make_router()
    artifact = json.loads(
        (EXPERIMENT / "artifacts/method_matched_proatoms.json").read_text()
    )
    radii_norm = np.asarray([0.01, 0.03, 0.05, 0.069], dtype=np.float64)
    probes = torch.tensor(
        np.column_stack((radii_norm * 1.47, np.zeros((len(radii_norm), 2)))),
        dtype=torch.float64,
        requires_grad=True,
    )
    raw = 0.3 + 0.1 * probes[:, 0]
    output = router(
        raw,
        torch.zeros((1, 3), dtype=torch.float64),
        torch.tensor([9]),
        probes,
        [1],
        [len(probes)],
    )
    density = torch.exp(output)
    gradient_angs = torch.autograd.grad(density.sum(), probes)[0]
    expected_density, expected_gradient_bohr = central_method_matched_density_gradient(
        radii_norm,
        np.tile(np.asarray([[1.0, 0.0, 0.0]]), (len(radii_norm), 1)),
        np.full(len(radii_norm), 9),
        artifact,
    )
    np.testing.assert_allclose(
        density.detach().numpy(), expected_density, rtol=2e-6, atol=2e-7
    )
    np.testing.assert_allclose(
        gradient_angs.detach().numpy() * router.BOHR_TO_ANG,
        expected_gradient_bohr,
        rtol=3e-5,
        atol=2e-5,
    )


def test_outer_region_is_bitwise_raw_and_has_raw_derivative():
    router = make_router()
    probes = torch.tensor(
        [[0.20, 0.0, 0.0], [0.30, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    raw = 1.0 + 2.0 * probes[:, 0] + 0.5 * probes[:, 1]
    output = router(
        raw,
        torch.zeros((1, 3), dtype=torch.float64),
        torch.tensor([6]),
        probes,
        [1],
        [2],
    )
    assert torch.equal(output, raw)
    gradient = torch.autograd.grad(output.sum(), probes)[0]
    torch.testing.assert_close(
        gradient,
        torch.tensor([[2.0, 0.5, 0.0], [2.0, 0.5, 0.0]], dtype=torch.float64),
        rtol=0.0,
        atol=0.0,
    )


def test_public_density_preserves_heavy_core_and_baseline_outer_bound():
    router = make_router()
    proatom_index = int(torch.nonzero(router.proatom_atomic_numbers == 35)[0, 0])
    route_index = int(torch.nonzero(router.route_atomic_numbers == 35)[0, 0])
    vdw = float(router.proatom_vdw_radii_angs[proatom_index])  # Br
    outer_norm = float(router.outer_radii_norm[route_index])
    probes = torch.tensor(
        [[0.001 * vdw, 0.0, 0.0], [(outer_norm + 0.05) * vdw, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    raw = 9.0 + 0.2 * probes[:, 0]
    routed_log, public = router.forward_with_public_density(
        raw,
        torch.zeros((1, 3), dtype=torch.float64),
        torch.tensor([35]),
        probes,
        [1],
        [2],
    )
    assert float(public[0]) > float(torch.exp(torch.tensor(7.0)))
    torch.testing.assert_close(public[0], torch.exp(routed_log[0]))
    expected_outer = router._soft_bounded_density(raw[1:], upper=7.0)[0]
    assert torch.equal(public[1], expected_outer)
    gradient = torch.autograd.grad(public.sum(), probes)[0]
    assert torch.all(torch.isfinite(gradient))


def test_hydrogen_is_identity_inside_radial_window_when_not_outlier():
    router = make_router()
    probes = torch.tensor(
        [[0.06, 0.0, 0.0], [0.12, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    radius_norm = torch.linalg.vector_norm(probes, dim=-1) / 1.2
    route = torch.zeros(len(probes), dtype=torch.long)
    reference = router._chebyshev(radius_norm, route)
    raw = reference + 0.5
    output = router(
        raw,
        torch.zeros((1, 3), dtype=torch.float64),
        torch.tensor([1]),
        probes,
        [1],
        [2],
    )
    assert torch.equal(output, raw)


def test_far_inactive_proatoms_cannot_create_nonfinite_gradients():
    router = make_router()
    probes = torch.tensor(
        [[0.05, 0.0, 0.0]], dtype=torch.float64, requires_grad=True
    )
    atoms = torch.tensor(
        [[0.0, 0.0, 0.0], [100.0, -80.0, 60.0]], dtype=torch.float64
    )
    raw = 1.0 + probes[:, 0]
    output = router(raw, atoms, torch.tensor([6, 35]), probes, [2], [1])
    first = torch.autograd.grad(output.sum(), probes)[0]
    assert torch.all(torch.isfinite(output))
    assert torch.all(torch.isfinite(first))


def test_quintic_endpoints_match_value_first_and_second_derivatives():
    router = make_router()
    atoms = torch.zeros((1, 3), dtype=torch.float64)
    numbers = torch.tensor([6])
    vdw = float(router.proatom_vdw_radii_angs[1])
    inner = float(router.inner_radii_norm[1]) * vdw
    outer = float(router.outer_radii_norm[1]) * vdw

    def value(x_value: float):
        x = torch.tensor(x_value, dtype=torch.float64, requires_grad=True)
        probes = torch.stack((x, x * 0.0, x * 0.0)).reshape(1, 3)
        raw = 1.3 + 0.7 * x + 0.2 * x * x
        output = router(raw.reshape(1), atoms, numbers, probes, [1], [1])[0]
        first = torch.autograd.grad(output, x, create_graph=True)[0]
        second = torch.autograd.grad(first, x)[0]
        return output.detach(), first.detach(), second.detach()

    # Endpoint tensors explicitly choose the physical and raw branches.  C2
    # smootherstep makes the adjacent blended limit share both derivatives.
    at_outer = value(outer)
    x = torch.tensor(outer, dtype=torch.float64, requires_grad=True)
    raw = 1.3 + 0.7 * x + 0.2 * x * x
    raw_first = torch.autograd.grad(raw, x, create_graph=True)[0]
    raw_second = torch.autograd.grad(raw_first, x)[0]
    torch.testing.assert_close(at_outer[0], raw.detach(), rtol=0.0, atol=0.0)
    torch.testing.assert_close(at_outer[1], raw_first.detach(), rtol=0.0, atol=0.0)
    torch.testing.assert_close(at_outer[2], raw_second.detach(), rtol=0.0, atol=0.0)

    # Finite offsets show no derivative jump as the boundary is approached.
    epsilon = 1e-8
    left = value(outer - epsilon)
    assert abs(float(left[0] - at_outer[0])) < 2e-8
    assert abs(float(left[1] - at_outer[1])) < 2e-7
    assert abs(float(left[2] - at_outer[2])) < 3e-2
    assert all(torch.isfinite(item) for item in value(inner))


def test_opt_in_routing_diagnostics_exposes_runtime_route_without_changing_forward():
    router = make_router()
    probes = torch.tensor(
        [[0.03, 0.0, 0.0], [0.30, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    atoms = torch.zeros((1, 3), dtype=torch.float64)
    numbers = torch.tensor([6])
    raw = 0.4 + probes[:, 0]
    routed, public = router.forward_with_public_density(
        raw, atoms, numbers, probes, [1], [2]
    )
    diagnostics = router.routing_diagnostics(
        raw, atoms, numbers, probes, [1], [2]
    )
    required = {
        "nearest_atom_index",
        "nearest_atomic_number",
        "nearest_radius_norm",
        "route_index",
        "route_supported",
        "safety_weight",
        "neural_weight",
        "physical_log_rho",
        "physical_rho",
        "routed_log_rho",
        "public_rho",
        "system_index",
    }
    assert required <= set(diagnostics)
    assert diagnostics["nearest_atom_index"].tolist() == [0, 0]
    assert diagnostics["nearest_atomic_number"].tolist() == [6, 6]
    assert diagnostics["route_supported"].tolist() == [True, True]
    torch.testing.assert_close(diagnostics["routed_log_rho"], routed)
    torch.testing.assert_close(diagnostics["public_rho"], public)
