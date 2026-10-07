"""Small numerical gates for the implicit-solvent PB backend.

These tests intentionally exercise only the finite-volume assembly and the
source-singularity-free reaction formulation.  They do not claim that the
smooth union-of-spheres cavity is an exact Connolly dielectric boundary.
"""

from __future__ import annotations

import numpy as np

from src.surface_esp.pb import (
    PBSpecification,
    assemble_pb_operator,
    build_pb_reaction_geometry,
    cic_deposit,
    solve_pb_reaction_field,
)


def test_dirichlet_elimination_keeps_pb_operator_symmetric_positive_definite() -> None:
    shape = (4, 5, 6)
    n = int(np.prod(shape))
    rng = np.random.default_rng(20260801)
    eps = 2.0 + 70.0 * rng.random(n)
    kappa = 0.02 * rng.random(n)
    rho = rng.normal(scale=1.0e-4, size=n)
    boundary_count = 2 * (shape[1] * shape[2] + shape[0] * shape[2] + shape[0] * shape[1]) - 4 * (shape[0] + shape[1] + shape[2]) + 8
    boundary_values = rng.normal(size=boundary_count)

    matrix, rhs, boundary = assemble_pb_operator(
        eps_flat=eps,
        kappa_flat=kappa,
        grid_shape=shape,
        spacing_bohr=1.5,
        rho_e_per_bohr3=rho,
        boundary_values_au=boundary_values,
    )

    # The old row-replacement implementation was nonsymmetric.  This is a
    # hard regression gate because CG/AMG below assumes an SPD operator.
    assert (matrix - matrix.T).nnz == 0
    assert np.all(np.isfinite(rhs))
    assert int(np.sum(boundary)) == boundary_count
    # The boundary identity rows plus positive interior finite-volume stencil
    # make the small test matrix strictly positive definite.
    eigenvalues = np.linalg.eigvalsh(matrix.toarray())
    assert float(np.min(eigenvalues)) > 0.0


def test_cic_deposition_preserves_total_charge() -> None:
    points = np.asarray([[0.2, 0.4, 0.6], [1.1, 1.3, 1.5], [2.0, 0.5, 1.0]])
    charges = np.asarray([1.25, -0.75, 0.125])
    deposited = cic_deposit(
        np.zeros(3),
        0.5,
        (7, 7, 7),
        points,
        charges,
    )
    np.testing.assert_allclose(np.sum(deposited), np.sum(charges), rtol=0.0, atol=1.0e-12)


def test_uniform_dielectric_reaction_geometry_has_no_interface_source() -> None:
    spec = PBSpecification(
        grid_spacing_angs=1.0,
        grid_padding_angs=3.0,
        eps_in=2.0,
        eps_out=2.0,
        smooth_width_angs=0.75,
        cg_rtol=1.0e-8,
        cg_maxiter=100,
    )
    geometry = build_pb_reaction_geometry(
        grid_origin_angs=np.asarray([-2.0, -2.0, -2.0]),
        grid_shape=(5, 5, 5),
        spec=spec,
        receptor_coords_angs=np.asarray([[0.0, 0.0, 0.0]]),
        receptor_elements=np.asarray(["C"]),
        probe_radius_angs=1.5,
    )
    assert geometry.interface_left.size == 0
    values = np.linspace(-0.2, 0.3, len(geometry.required_node_indices))
    result = solve_pb_reaction_field(geometry, values, spec=spec)
    np.testing.assert_allclose(result.phi_reaction_au, 0.0, rtol=0.0, atol=1.0e-12)
    assert result.interface_edge_count == 0
    assert result.solve_residual < 1.0e-10

