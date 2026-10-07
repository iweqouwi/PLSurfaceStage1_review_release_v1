"""Contracts for empirical O safety and conservative all-element coverage."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = ROOT / "experiments/element_routed_safety_valve"
sys.path.insert(0, str(ROOT))

from src.models.physics_trust_router import ElementPhysicsTrustRouter  # noqa: E402


ORDINARY_ELEMENTS = (6, 7, 8, 9, 15, 16, 17, 35, 53)


def make_router(*, safety: bool) -> ElementPhysicsTrustRouter:
    payload = json.loads(
        (BENCHMARK / "manifests/router_config.json").read_text(encoding="utf-8")
    )
    for key in ("schema", "enabled", "selection"):
        payload.pop(key, None)
    # The portable manifest carries production all-element coverage. Remove it
    # only when constructing a true no-valve finite-value control.
    if not safety:
        payload.pop("pointwise_safety", None)
    return ElementPhysicsTrustRouter(payload).double()


def physical_log(
    router: ElementPhysicsTrustRouter,
    probes: torch.Tensor,
    atoms: torch.Tensor,
    numbers: torch.Tensor,
) -> torch.Tensor:
    table_indices = router._table_indices(numbers)
    pair_density, pair_radius = router._pair_proatom_density(
        probes[:, None, :] - atoms[None, :, :], table_indices
    )
    nearest_radius, nearest_atom = pair_radius.min(dim=1)
    route_index = router._route_indices(numbers[nearest_atom])
    promolecular = pair_density.sum(dim=1).clamp_min(1e-30)
    central = pair_density.gather(1, nearest_atom[:, None]).squeeze(1).clamp_min(1e-30)
    mode = router.route_mode_codes[route_index]
    correction = router._chebyshev(nearest_radius, route_index)
    return torch.where(
        mode == router.MODE["calibrated_method_matched_promolecular"],
        torch.log(promolecular) + correction,
        torch.where(
            mode == router.MODE["method_matched_promolecular"],
            torch.log(promolecular),
            torch.where(
                mode == router.MODE["central_method_matched_proatom"],
                torch.log(central),
                correction,
            ),
        ),
    )


def test_exploding_oxygen_transition_falls_back_to_physical_prior():
    router = make_router(safety=True)
    atoms = torch.zeros((1, 3), dtype=torch.float64)
    numbers = torch.tensor([8])
    table_index = int(torch.nonzero(router.proatom_atomic_numbers == 8)[0, 0])
    vdw = float(router.proatom_vdw_radii_angs[table_index])
    probes = torch.tensor(
        [[0.075 * vdw, 0.0, 0.0]], dtype=torch.float64, requires_grad=True
    )
    raw = 128.0 + 0.1 * probes[:, 0]
    routed_log, public = router.forward_with_public_density(
        raw, atoms, numbers, probes, [1], [1]
    )
    physical = physical_log(router, probes, atoms, numbers)
    torch.testing.assert_close(routed_log, physical, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(public, torch.exp(physical), rtol=2e-8, atol=2e-8)
    gradient = torch.autograd.grad(public.sum(), probes)[0]
    assert torch.all(torch.isfinite(gradient))


def test_regular_oxygen_transition_remains_bitwise_original():
    base = make_router(safety=False)
    guarded = make_router(safety=True)
    atoms = torch.zeros((1, 3), dtype=torch.float64)
    numbers = torch.tensor([8])
    table_index = int(torch.nonzero(base.proatom_atomic_numbers == 8)[0, 0])
    vdw = float(base.proatom_vdw_radii_angs[table_index])
    probes = torch.tensor(
        [[radius * vdw, 0.0, 0.0] for radius in (0.060, 0.075, 0.0825)],
        dtype=torch.float64,
    )
    physical = physical_log(base, probes, atoms, numbers)
    raw = physical + torch.tensor([0.2, -0.2, 0.1], dtype=torch.float64)
    base_log, base_public = base.forward_with_public_density(
        raw, atoms, numbers, probes, [1], [len(probes)]
    )
    guarded_log, guarded_public = guarded.forward_with_public_density(
        raw, atoms, numbers, probes, [1], [len(probes)]
    )
    assert torch.equal(guarded_log, base_log)
    assert torch.equal(guarded_public, base_public)


def test_safety_fade_matches_raw_value_and_derivatives_at_outer_boundary():
    router = make_router(safety=True)
    atoms = torch.zeros((1, 3), dtype=torch.float64)
    numbers = torch.tensor([8])
    table_index = int(torch.nonzero(router.proatom_atomic_numbers == 8)[0, 0])
    route_index = int(torch.nonzero(router.route_atomic_numbers == 8)[0, 0])
    vdw = float(router.proatom_vdw_radii_angs[table_index])
    outer = float(router.outer_radii_norm[route_index]) * vdw

    def value(x_value: float):
        x = torch.tensor(x_value, dtype=torch.float64, requires_grad=True)
        probes = torch.stack((x, x * 0.0, x * 0.0)).reshape(1, 3)
        raw = 8.0 + 0.7 * x + 0.2 * x * x
        output = router(raw.reshape(1), atoms, numbers, probes, [1], [1])[0]
        first = torch.autograd.grad(output, x, create_graph=True)[0]
        second = torch.autograd.grad(first, x)[0]
        return output.detach(), first.detach(), second.detach()

    at_outer = value(outer)
    x = torch.tensor(outer, dtype=torch.float64, requires_grad=True)
    raw = 8.0 + 0.7 * x + 0.2 * x * x
    raw_first = torch.autograd.grad(raw, x, create_graph=True)[0]
    raw_second = torch.autograd.grad(raw_first, x)[0]
    torch.testing.assert_close(at_outer[0], raw.detach(), rtol=0.0, atol=0.0)
    torch.testing.assert_close(at_outer[1], raw_first.detach(), rtol=0.0, atol=0.0)
    torch.testing.assert_close(at_outer[2], raw_second.detach(), rtol=0.0, atol=0.0)

    # The safety fade is intentionally narrow, so inspect the mathematical
    # endpoint limit at a correspondingly small double-precision offset.
    left = value(outer - 1e-11)
    assert abs(float(left[0] - at_outer[0])) < 2e-11
    assert abs(float(left[1] - at_outer[1])) < 2e-9
    assert abs(float(left[2] - at_outer[2])) < 3e-2


def test_public_density_is_c2_at_outer_boundary_without_exp20_spike():
    router = make_router(safety=True)
    atoms = torch.zeros((1, 3), dtype=torch.float64)
    numbers = torch.tensor([15])
    table_index = int(torch.nonzero(router.proatom_atomic_numbers == 15)[0, 0])
    route_index = int(torch.nonzero(router.route_atomic_numbers == 15)[0, 0])
    vdw = float(router.proatom_vdw_radii_angs[table_index])
    outer = float(router.outer_radii_norm[route_index]) * vdw

    def value(x_value: float):
        x = torch.tensor(x_value, dtype=torch.float64, requires_grad=True)
        probes = torch.stack((x, x * 0.0, x * 0.0)).reshape(1, 3)
        raw = 8.0 + 0.7 * x + 0.2 * x * x
        _, public = router.forward_with_public_density(
            raw.reshape(1), atoms, numbers, probes, [1], [1]
        )
        public = public[0]
        first = torch.autograd.grad(public, x, create_graph=True)[0]
        second = torch.autograd.grad(first, x)[0]
        return public.detach(), first.detach(), second.detach()

    at_outer = value(outer)
    x = torch.tensor(outer, dtype=torch.float64, requires_grad=True)
    raw = 8.0 + 0.7 * x + 0.2 * x * x
    expected = router._soft_bounded_density(raw.reshape(1), upper=7.0)[0]
    expected_first = torch.autograd.grad(expected, x, create_graph=True)[0]
    expected_second = torch.autograd.grad(expected_first, x)[0]
    torch.testing.assert_close(at_outer[0], expected.detach(), rtol=0.0, atol=0.0)
    torch.testing.assert_close(at_outer[1], expected_first.detach(), rtol=0.0, atol=0.0)
    torch.testing.assert_close(at_outer[2], expected_second.detach(), rtol=0.0, atol=0.0)

    left = value(outer - 1e-13)
    assert abs(float(left[0] - at_outer[0])) < 2e-8
    assert abs(float(left[1] - at_outer[1])) < 2e-7
    assert abs(float(left[2] - at_outer[2])) < 3e-2


def test_phosphorus_outer_transition_does_not_expose_exp20():
    router = make_router(safety=True)
    atoms = torch.zeros((1, 3), dtype=torch.float64)
    numbers = torch.tensor([15])
    table_index = int(torch.nonzero(router.proatom_atomic_numbers == 15)[0, 0])
    vdw = float(router.proatom_vdw_radii_angs[table_index])
    # Frozen epoch-165 validation outlier: r_norm=0.219987245, just inside
    # the P outer boundary r_norm=0.22, with raw log density 24.940466.
    probes = torch.tensor(
        [[0.2199872453 * vdw, 0.0, 0.0]], dtype=torch.float64
    )
    raw = torch.tensor([24.94046593], dtype=torch.float64)
    physical = physical_log(router, probes, atoms, numbers)
    _, public = router.forward_with_public_density(
        raw, atoms, numbers, probes, [1], [1]
    )
    raw_public = router._soft_bounded_density(raw, upper=7.0)
    lower = torch.minimum(raw_public, torch.exp(physical))
    upper = torch.maximum(raw_public, torch.exp(physical))
    assert bool(torch.all(public >= lower))
    assert bool(torch.all(public <= upper))
    assert float(public[0]) < 1200.0


def test_nonfinite_configured_oxygen_uses_finite_physical_fallback():
    router = make_router(safety=True)
    atoms = torch.zeros((1, 3), dtype=torch.float64)
    numbers = torch.tensor([8])
    table_index = int(torch.nonzero(router.proatom_atomic_numbers == 8)[0, 0])
    vdw = float(router.proatom_vdw_radii_angs[table_index])
    probes = torch.tensor(
        [[0.075 * vdw, 0.0, 0.0], [0.12 * vdw, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    raw = torch.tensor([float("nan"), float("inf")], dtype=torch.float64)
    routed_log, public = router.forward_with_public_density(
        raw, atoms, numbers, probes, [1], [2]
    )
    assert torch.all(torch.isfinite(routed_log))
    assert torch.all(torch.isfinite(public))
    gradient = torch.autograd.grad(public.sum(), probes)[0]
    assert torch.all(torch.isfinite(gradient))


def test_safety_configuration_does_not_change_checkpoint_schema():
    base = make_router(safety=False)
    guarded = make_router(safety=True)
    assert set(base.state_dict()) == set(guarded.state_dict())
    guarded.load_state_dict(base.state_dict(), strict=True)


def test_every_ordinary_element_explosion_falls_back_and_normal_value_is_identity():
    base = make_router(safety=False)
    guarded = make_router(safety=True)
    enabled = {
        z
        for index, z in enumerate(guarded.route_atomic_numbers.tolist())
        if bool(guarded.pointwise_safety_enabled[index])
    }
    assert enabled == set(ORDINARY_ELEMENTS)

    for z in ORDINARY_ELEMENTS:
        route_index = guarded.route_atomic_numbers.tolist().index(z)
        table_index = guarded.proatom_atomic_numbers.tolist().index(z)
        inner = float(guarded.inner_radii_norm[route_index])
        fade = float(guarded.pointwise_safety_fade_start_radii_norm[route_index])
        radius = inner + 0.5 * (fade - inner)
        vdw = float(guarded.proatom_vdw_radii_angs[table_index])
        atoms = torch.zeros((1, 3), dtype=torch.float64)
        numbers = torch.tensor([z])
        probes = torch.tensor([[radius * vdw, 0.0, 0.0]], dtype=torch.float64)
        physical = physical_log(guarded, probes, atoms, numbers)

        exploded, _ = guarded.forward_with_public_density(
            torch.tensor([128.0], dtype=torch.float64),
            atoms,
            numbers,
            probes,
            [1],
            [1],
        )
        torch.testing.assert_close(exploded, physical, rtol=1e-12, atol=1e-12)

        normal_raw = physical + 0.1
        base_log, base_public = base.forward_with_public_density(
            normal_raw, atoms, numbers, probes, [1], [1]
        )
        guarded_log, guarded_public = guarded.forward_with_public_density(
            normal_raw, atoms, numbers, probes, [1], [1]
        )
        assert torch.equal(guarded_log, base_log), z
        assert torch.equal(guarded_public, base_public), z


def test_all_supported_elements_have_finite_nonfinite_fallback():
    router = make_router(safety=True)
    for z in router.route_atomic_numbers.tolist():
        route_index = router.route_atomic_numbers.tolist().index(z)
        table_index = router.proatom_atomic_numbers.tolist().index(z)
        outer = float(router.outer_radii_norm[route_index])
        vdw = float(router.proatom_vdw_radii_angs[table_index])
        atoms = torch.zeros((1, 3), dtype=torch.float64)
        numbers = torch.tensor([z])
        probes = torch.tensor(
            [[(outer + 0.02) * vdw, 0.0, 0.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        routed, public = router.forward_with_public_density(
            torch.tensor([float("nan")], dtype=torch.float64),
            atoms,
            numbers,
            probes,
            [1],
            [1],
        )
        assert torch.all(torch.isfinite(routed)), z
        assert torch.all(torch.isfinite(public)), z
        gradient = torch.autograd.grad(public.sum(), probes)[0]
        assert torch.all(torch.isfinite(gradient)), z


def test_hydrogen_keeps_its_existing_finite_outlier_fallback():
    router = make_router(safety=True)
    z = 1
    table_index = router.proatom_atomic_numbers.tolist().index(z)
    vdw = float(router.proatom_vdw_radii_angs[table_index])
    atoms = torch.zeros((1, 3), dtype=torch.float64)
    numbers = torch.tensor([z])
    probes = torch.tensor([[0.08 * vdw, 0.0, 0.0]], dtype=torch.float64)
    physical = physical_log(router, probes, atoms, numbers)
    routed, _ = router.forward_with_public_density(
        physical + 3.0, atoms, numbers, probes, [1], [1]
    )
    torch.testing.assert_close(routed, physical, rtol=1e-12, atol=1e-12)
