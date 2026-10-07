"""Numerical invariants for the surface electrostatic-potential pipeline."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.surface_esp.density_source import _compact_support
from src.surface_esp.electrostatics import (
    compose_components,
    coulomb_potential,
    infer_ecp_consistent_nuclear_charges,
)
from src.surface_esp import ses
from src.surface_esp.ses import _regular_surface_samples
from src.surface_esp.system_loader import SurfaceAtomSet
from src.surface_esp.contracts import DensityDeployment, NumericalSpecification, ReferenceSpecification, StateSpecification, SurfaceESPRequest, SurfaceSpecification
from src.surface_esp.pipeline import _assert_density_model_deployment, _reference_subset_indices
from src.surface_esp.paired_solvated_pb import _cic_compress_electron_sources
from src.surface_esp.pb import (
    PBSpecification,
    assemble_pb_operator,
    build_pb_reaction_geometry,
    grid_points_bohr,
    sample_pb_grid,
    solve_pb_reaction_field,
    solve_pb_field,
)
from src.surface_esp.electrostatics import ANGS_TO_BOHR


def _write_msms_component(
    root: Path,
    component: int | None,
    vertices: np.ndarray,
    faces: np.ndarray,
    atom_serials: np.ndarray,
) -> None:
    """Write the small MSMS subset parsed by the SES loader."""

    suffix = "" if component is None else f"_{component}"
    vertex_path = root.parent / f"{root.name}{suffix}.vert"
    face_path = root.parent / f"{root.name}{suffix}.face"
    vertex_lines = ["# MSMS", "# test", f"{len(vertices)} 0 0 0"]
    for point, serial in zip(vertices, atom_serials):
        vertex_lines.append(
            f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
            f"0.0 0.0 1.0 0 {int(serial)} 0"
        )
    vertex_path.write_text("\n".join(vertex_lines) + "\n", encoding="utf-8")

    face_lines = ["# MSMS", "# test", f"{len(faces)} 0 0 0"]
    face_lines.extend(" ".join(str(int(index)) for index in face) for face in faces)
    face_path.write_text("\n".join(face_lines) + "\n", encoding="utf-8")


def _surface_atoms_for_msms_test(atom_count: int) -> SurfaceAtomSet:
    return SurfaceAtomSet(
        receptor_coords_angs=np.column_stack(
            (np.arange(atom_count, dtype=np.float64), np.zeros((atom_count, 2)))
        ),
        receptor_z=np.ones(atom_count, dtype=np.int16),
        receptor_elements=np.full(atom_count, "H"),
        ligand_coords_angs=np.asarray([[0.0, 0.0, 0.0]]),
        ligand_z=np.asarray([1], dtype=np.int16),
        receptor_selection="protein_only",
        semantics="test receptor SES",
    )


def test_coulomb_potential_matches_two_point_analytic_result() -> None:
    sources = np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    charges = np.asarray([1.0, -0.5])
    targets = np.asarray([[1.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    result = coulomb_potential(targets, sources, charges, workers=2, target_chunk_size=1)
    expected = np.asarray([0.5, 1.0 / 3.0 - 0.5 / np.sqrt(13.0)])
    np.testing.assert_allclose(result, expected, rtol=1.0e-13, atol=1.0e-13)


def test_component_sum_is_exactly_named_qm_plus_embedding() -> None:
    qm = np.asarray([-0.2, 0.5, 1.0])
    embedding = np.asarray([0.1, -0.4, 0.3])
    components = compose_components(qm, embedding)
    np.testing.assert_allclose(components.esp_qmmm_total_au, qm + embedding)


def test_ecp_effective_charge_is_inferred_from_dm_electron_count() -> None:
    charges, removed = infer_ecp_consistent_nuclear_charges(
        np.asarray([6, 53, 1]), qm_charge=0, dm_electron_count=32.0
    )
    np.testing.assert_allclose(charges, [6.0, 25.0, 1.0])
    assert removed == 28.0

    ordinary, removed = infer_ecp_consistent_nuclear_charges(
        np.asarray([6, 8, 1]), qm_charge=-1, dm_electron_count=16.0
    )
    np.testing.assert_allclose(ordinary, [6.0, 8.0, 1.0])
    assert removed == 0.0

    with np.testing.assert_raises(ValueError):
        infer_ecp_consistent_nuclear_charges(
            np.asarray([6, 8]), qm_charge=0, dm_electron_count=10.0
        )


def test_density_cutoff_envelope_is_compact_and_c2_at_boundaries() -> None:
    distance = np.asarray([0.0, 3.75, 3.80, 3.90, 4.00, 4.10])
    support = _compact_support(distance, cutoff_angs=4.0, taper_angs=0.25)
    np.testing.assert_allclose(support[:2], 1.0)
    np.testing.assert_allclose(support[-2:], 0.0)
    assert 1.0 > support[2] > support[3] > 0.0

    eps = 1.0e-5
    for boundary in (3.75, 4.0):
        values = _compact_support(
            np.asarray([boundary - eps, boundary, boundary + eps]), 4.0, 0.25
        )
        left_slope = (values[1] - values[0]) / eps
        right_slope = (values[2] - values[1]) / eps
        assert abs(left_slope) < 1.0e-5
        assert abs(right_slope) < 1.0e-5


def test_regular_surface_sampling_keeps_real_vertices() -> None:
    vertices = np.asarray(
        [[0.0, 0.0, 0.0], [0.2, 0.1, 0.0], [1.2, 0.0, 0.0], [1.3, 0.1, 0.0]]
    )
    normals = np.tile(np.asarray([[0.0, 0.0, 1.0]]), (4, 1))
    points, point_normals, source = _regular_surface_samples(
        vertices, normals, np.ones(4, dtype=bool), spacing_angs=1.0
    )
    assert len(points) == 2
    np.testing.assert_allclose(points, vertices[source])
    np.testing.assert_allclose(point_normals, normals[source])


def test_run_msms_merges_all_components_in_numeric_order(monkeypatch) -> None:
    """``-all_components`` meshes retain every face after local reindexing."""

    calls: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        calls.append(command)
        root = Path(command[command.index("-of") + 1])
        triangle = np.asarray([[1, 2, 3]], dtype=np.int32)
        _write_msms_component(
            root,
            None,
            np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            triangle,
            np.asarray([1, 2, 3]),
        )
        # Write 10 before 2 to ensure file-system creation order and lexical
        # ordering cannot decide the resulting mesh order.
        _write_msms_component(
            root,
            10,
            np.asarray([[100.0, 0.0, 0.0], [101.0, 0.0, 0.0], [100.0, 1.0, 0.0]]),
            triangle,
            np.asarray([7, 8, 9]),
        )
        _write_msms_component(
            root,
            2,
            np.asarray([[20.0, 0.0, 0.0], [21.0, 0.0, 0.0], [20.0, 1.0, 0.0]]),
            triangle,
            np.asarray([4, 5, 6]),
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ses, "resolve_msms_binary", lambda _explicit=None: Path("/test/msms"))
    monkeypatch.setattr(ses, "_file_sha256", lambda _path: "test-msms-sha256")
    monkeypatch.setattr(ses.subprocess, "run", fake_run)

    mesh = ses.run_msms(_surface_atoms_for_msms_test(9), msms_binary="ignored")

    assert "-all_components" in calls[0]
    np.testing.assert_allclose(mesh.vertices_angs[[0, 3, 6], 0], [0.0, 20.0, 100.0])
    np.testing.assert_array_equal(
        mesh.faces,
        np.asarray([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.int32),
    )
    np.testing.assert_array_equal(mesh.nearest_atom_serial, np.arange(9, dtype=np.int32))


def test_run_msms_rejects_component_face_outside_its_local_vertices(monkeypatch) -> None:
    """A local bad face cannot become valid merely after concatenation."""

    def fake_run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        root = Path(command[command.index("-of") + 1])
        vertices = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        triangle = np.asarray([[1, 2, 3]], dtype=np.int32)
        _write_msms_component(root, None, vertices, triangle, np.asarray([1, 2, 3]))
        # These one-based indices are invalid for this three-vertex component.
        # After a global offset, they would happen to fit within the later
        # merged mesh, which is why validation must occur before offsetting.
        _write_msms_component(
            root,
            1,
            vertices + 10.0,
            np.asarray([[4, 5, 6]], dtype=np.int32),
            np.asarray([4, 5, 6]),
        )
        _write_msms_component(root, 2, vertices + 20.0, triangle, np.asarray([7, 8, 9]))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ses, "resolve_msms_binary", lambda _explicit=None: Path("/test/msms"))
    monkeypatch.setattr(ses, "_file_sha256", lambda _path: "test-msms-sha256")
    monkeypatch.setattr(ses.subprocess, "run", fake_run)

    with np.testing.assert_raises_regex(ValueError, "outside its MSMS component"):
        ses.run_msms(_surface_atoms_for_msms_test(9), msms_binary="ignored")


def test_reference_subset_balances_surfaces_and_core_context() -> None:
    patches = [
        SimpleNamespace(
            sample_points_angs=np.zeros((100, 3)),
            sample_core_mask=np.asarray([True] * 50 + [False] * 50),
        ),
        SimpleNamespace(
            sample_points_angs=np.zeros((100, 3)),
            sample_core_mask=np.asarray([True] * 50 + [False] * 50),
        ),
    ]
    chosen = _reference_subset_indices(patches, 64)
    groups = (
        np.sum((chosen >= 0) & (chosen < 50)),
        np.sum((chosen >= 50) & (chosen < 100)),
        np.sum((chosen >= 100) & (chosen < 150)),
        np.sum((chosen >= 150) & (chosen < 200)),
    )
    assert groups == (16, 16, 16, 16)


def test_cached_density_model_cannot_cross_explicit_deployments(tmp_path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    ecp_config = tmp_path / "ecp.yaml"
    reconstructed_config = tmp_path / "reconstructed.yaml"
    for path in (checkpoint, ecp_config, reconstructed_config):
        path.touch()
    deployment = DensityDeployment(
        name="test_ecp", method="test", checkpoint_path=checkpoint,
        model_config_path=ecp_config, nuclear_treatment="ecp_consistent",
        default_grid_level=1, source_path=tmp_path / "deployment.yaml",
    )
    request = SurfaceESPRequest(
        system_dir=tmp_path, output_dir=tmp_path / "output", deployment=deployment,
        state=StateSpecification("test", "test", False, False, "anchor", 0.25),
        surface=SurfaceSpecification("protein_only", 1.5, 3.0, 5.0, 8.0, 1.0),
        numerics=NumericalSpecification(device="cpu"), reference=ReferenceSpecification(enabled=False),
    )
    model = SimpleNamespace(config_path=ecp_config, checkpoint_path=checkpoint)
    _assert_density_model_deployment(model, request)
    bad = SurfaceESPRequest(
        system_dir=request.system_dir, output_dir=request.output_dir,
        deployment=DensityDeployment(
            name="test_reconstructed", method="test", checkpoint_path=checkpoint,
            model_config_path=reconstructed_config, nuclear_treatment="all_electron_reconstructed",
            default_grid_level=1, source_path=tmp_path / "other.yaml",
        ),
        state=request.state, surface=request.surface, numerics=request.numerics, reference=request.reference,
    )
    with np.testing.assert_raises(ValueError):
        _assert_density_model_deployment(model, bad)


def test_pb_dirichlet_elimination_produces_symmetric_spd_operator() -> None:
    """PB must not give CG the nonsymmetric row-replacement operator."""

    shape = (5, 4, 6)
    n = int(np.prod(shape))
    eps = np.linspace(1.0, 78.5, n)
    kappa = np.linspace(0.0, 0.2, n)
    rho = np.linspace(-0.01, 0.02, n)
    boundary_values = np.linspace(-0.3, 0.4, 2 * (shape[0] * shape[1] + shape[0] * shape[2] + shape[1] * shape[2]) - 4 * sum(shape) + 8)
    matrix, rhs, boundary = assemble_pb_operator(
        eps_flat=eps,
        kappa_flat=kappa,
        grid_shape=shape,
        spacing_bohr=1.4,
        rho_e_per_bohr3=rho,
        boundary_values_au=boundary_values,
    )
    asymmetry = matrix - matrix.T
    assert asymmetry.nnz == 0 or float(np.max(np.abs(asymmetry.data))) < 1.0e-13
    assert np.all(np.isfinite(rhs))
    # The complete matrix includes boundary identity rows, so positive
    # definiteness can be checked directly on this intentionally tiny mesh.
    assert float(np.min(np.linalg.eigvalsh(matrix.toarray()))) > 0.0
    np.testing.assert_allclose(rhs[boundary], boundary_values)


def _homogeneous_pb_single_charge(spacing_angs: float):
    extent = 6.0
    count = int(round(2.0 * extent / spacing_angs)) + 1
    spec = PBSpecification(
        grid_spacing_angs=spacing_angs,
        grid_padding_angs=extent,
        eps_in=1.0,
        eps_out=1.0,
        smooth_width_angs=0.5,
        cg_rtol=1.0e-10,
        cg_maxiter=1000,
    )
    field = solve_pb_field(
        grid_origin_angs=np.asarray([-extent, -extent, -extent]),
        grid_shape=(count, count, count),
        spec=spec,
        source_coords_bohr=np.asarray([[0.0, 0.0, 0.0]]),
        source_charges_e=np.asarray([1.0]),
        receptor_coords_angs=np.asarray([[0.0, 0.0, 0.0]]),
        receptor_elements=np.asarray(["H"]),
        probe_radius_angs=1.5,
        cpu_workers=1,
    )
    point = np.asarray([[3.0, 0.0, 0.0]])
    value = float(sample_pb_grid(field, point)[0])
    exact = 1.0 / (3.0 * ANGS_TO_BOHR)
    return value, exact, field


def test_pb_homogeneous_single_charge_converges_toward_coulomb() -> None:
    """With equal dielectrics, PB reduces to a finite-difference 1/r field."""

    coarse, exact, coarse_field = _homogeneous_pb_single_charge(1.0)
    fine, _, fine_field = _homogeneous_pb_single_charge(0.5)
    assert abs(fine - exact) < abs(coarse - exact)
    assert abs(fine - exact) / exact < 0.06
    assert coarse_field.solve_residual < 1.0e-8
    assert fine_field.solve_residual < 1.0e-8


def test_pb_reaction_field_is_zero_for_constant_dielectric() -> None:
    """The reaction formulation must cancel exactly when no interface exists."""

    shape = (7, 6, 5)
    spec = PBSpecification(
        grid_spacing_angs=1.0,
        grid_padding_angs=4.0,
        eps_in=3.0,
        eps_out=3.0,
        smooth_width_angs=0.5,
        cg_rtol=1.0e-10,
        cg_maxiter=500,
    )
    geometry = build_pb_reaction_geometry(
        grid_origin_angs=np.asarray([-3.0, -2.0, -2.0]),
        grid_shape=shape,
        spec=spec,
        receptor_coords_angs=np.asarray([[0.0, 0.0, 0.0]]),
        receptor_elements=np.asarray(["H"]),
        probe_radius_angs=1.5,
    )
    coordinates = grid_points_bohr(
        geometry.grid_origin_angs, geometry.grid_spacing_angs, geometry.grid_shape
    )[geometry.required_node_indices]
    free = 1.0 / np.linalg.norm(coordinates - np.asarray([[-12.0, 0.0, 0.0]]), axis=1)
    result = solve_pb_reaction_field(geometry, free, spec=spec)
    np.testing.assert_allclose(result.phi_reaction_au, 0.0, atol=1.0e-11)


def test_cic_electron_source_compression_preserves_charge_and_first_moment() -> None:
    coords = np.asarray([[0.11, -0.17, 0.23], [0.49, 0.07, -0.31], [-0.22, 0.44, 0.18]])
    charges = np.asarray([-1.3, -0.8, -0.4])
    packed_coords, packed_charges, audit = _cic_compress_electron_sources(
        coords, charges, spacing_angs=0.25
    )
    assert audit["enabled"]
    np.testing.assert_allclose(np.sum(packed_charges), np.sum(charges), atol=1.0e-12)
    np.testing.assert_allclose(
        np.einsum("i,ij->j", packed_charges, packed_coords),
        np.einsum("i,ij->j", charges, coords),
        atol=1.0e-12,
    )
