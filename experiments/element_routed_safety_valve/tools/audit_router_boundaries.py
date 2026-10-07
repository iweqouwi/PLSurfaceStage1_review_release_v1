#!/usr/bin/env python3
"""Audit frozen element-router boundaries on held-out test centers only.

This is intentionally a deployment gate, not another selection tool.  It
requires a validation-selection lock, evaluates no train/validation feature
table, and writes a report with ``deployable: false`` whenever a direct C2 or
runtime public-density check fails.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TOOLS))

from evaluate_controlled_shells import (  # noqa: E402
    controlled_probe_data,
    find_router,
    load_state,
    make_bound,
    resolve_device,
    to_device,
)
from recalibration_common import (  # noqa: E402
    assert_disjoint_partitions,
    portable,
    read_json,
    require_within,
    sha256_file,
    write_json_atomic,
)
from src.data.collate import collate_list_of_dicts  # noqa: E402
from src.data.dataset import DensityData  # noqa: E402
from src.data.graph_construction import GraphConstructor  # noqa: E402
from src.models.physics_trust_router import ElementPhysicsTrustRouter  # noqa: E402
from src.train_qmmm import build_model, load_config_file, prepare_training_config  # noqa: E402


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def validate_audit_access(
    run_dir: Path,
    center_manifest_path: Path,
    selection_path: Path,
    lock_path: Path | None,
) -> dict:
    """Validate the route lock before any test artifact can be opened."""

    run_dir = run_dir.expanduser().resolve()
    center_manifest_path = require_within(
        center_manifest_path, run_dir, label="recalibration center manifest"
    )
    selection_path = require_within(selection_path, run_dir, label="route selection")
    manifest = read_json(center_manifest_path)
    assert_disjoint_partitions(manifest)
    if not manifest.get("route_manifest_frozen", False):
        raise ValueError("test audit is forbidden until validation route selection is frozen")
    configured_lock = manifest.get("route_selection_lock")
    if lock_path is None:
        if not configured_lock:
            raise ValueError("frozen center manifest does not reference a route-selection lock")
        lock_path = project_path(configured_lock)
    lock_path = require_within(lock_path, run_dir, label="route-selection lock")
    lock = read_json(lock_path)
    if not lock.get("allows_test_audit", False):
        raise ValueError("route-selection lock does not permit test audit")
    if lock.get("selection_sha256") != sha256_file(selection_path):
        raise ValueError("route-selection file differs from the frozen validation lock")
    selection = read_json(selection_path)
    if selection.get("selection_partition") not in {"route_selection", "validation only"}:
        raise ValueError("the selected route is not validation-only")
    return {
        "center_manifest": center_manifest_path,
        "selection": selection_path,
        "lock": lock_path,
        "manifest": manifest,
        "selection_payload": selection,
        "lock_payload": lock,
    }


def scalar_value_derivatives(
    function, x_value: float, device: torch.device
) -> tuple[float, float, float]:
    """Return a scalar value and its first two x derivatives in float64."""

    x = torch.tensor(x_value, dtype=torch.float64, device=device, requires_grad=True)
    value = function(x)
    first = torch.autograd.grad(value, x, create_graph=True)[0]
    second = torch.autograd.grad(first, x)[0]
    return float(value.detach()), float(first.detach()), float(second.detach())


def route_vdw(router: ElementPhysicsTrustRouter, z: int) -> float:
    matches = torch.nonzero(router.proatom_atomic_numbers == z).reshape(-1)
    if matches.numel() != 1:
        raise ValueError(f"router lacks a unique pro-atom VdW radius for Z={z}")
    return float(router.proatom_vdw_radii_angs[int(matches[0])])


def direct_boundary_audit(
    router: ElementPhysicsTrustRouter,
    *,
    epsilon_norm: float,
) -> list[dict]:
    """Check C0/C1/C2 endpoint limits and exact outer public identity."""

    reports = []
    device = next(router.buffers()).device
    dtype = torch.float64
    for route_index, z_value in enumerate(router.route_atomic_numbers.detach().cpu().tolist()):
        z = int(z_value)
        mode = int(router.route_mode_codes[route_index])
        vdw = route_vdw(router, z)
        inner = float(router.inner_radii_norm[route_index]) * vdw
        outer = float(router.outer_radii_norm[route_index]) * vdw
        epsilon = max(float(epsilon_norm) * vdw, 1e-10)
        atoms = torch.zeros((1, 3), dtype=dtype, device=device)
        numbers = torch.tensor([z], dtype=torch.long, device=device)

        def fields(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            probes = torch.stack((x, x * 0.0, x * 0.0)).reshape(1, 3)
            raw = (0.7 + 0.35 * x + 0.08 * x * x).reshape(1)
            routed, public = router.forward_with_public_density(
                raw, atoms, numbers, probes, [1], [1]
            )
            return raw[0], routed[0], public[0], router._soft_bounded_density(raw, upper=7.0)[0]

        outer_routed = scalar_value_derivatives(lambda x: fields(x)[1], outer, device)
        outer_routed_left = scalar_value_derivatives(
            lambda x: fields(x)[1], outer - epsilon, device
        )
        outer_public = scalar_value_derivatives(lambda x: fields(x)[2], outer, device)
        outer_public_left = scalar_value_derivatives(
            lambda x: fields(x)[2], outer - epsilon, device
        )
        outer_raw = scalar_value_derivatives(lambda x: fields(x)[0], outer, device)
        outer_raw_public = scalar_value_derivatives(
            lambda x: fields(x)[3], outer, device
        )
        # C2 joins converge cubically in value and quadratically in the first
        # derivative.  Tolerances scale with epsilon rather than pretending
        # finite differences are exact symbolic equality.
        tolerance_value = 2e-5
        tolerance_first = 2e-4
        tolerance_second = 8e-2
        outer_log_identity = all(
            math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12)
            for left, right in zip(outer_routed, outer_raw)
        )
        outer_public_identity = all(
            math.isclose(left, right, rel_tol=0.0, abs_tol=2e-10)
            for left, right in zip(outer_public, outer_raw_public)
        )
        outer_c2 = all(
            abs(left - right) <= tolerance
            for left, right, tolerance in zip(
                outer_routed_left,
                outer_routed,
                (tolerance_value, tolerance_first, tolerance_second),
            )
        ) and all(
            abs(left - right) <= tolerance
            for left, right, tolerance in zip(
                outer_public_left,
                outer_public,
                (tolerance_value, tolerance_first, tolerance_second),
            )
        )
        inner_c2 = True
        if mode != router.MODE["outlier_radial_reference"]:
            inner_routed = scalar_value_derivatives(lambda x: fields(x)[1], inner, device)
            inner_routed_right = scalar_value_derivatives(
                lambda x: fields(x)[1], inner + epsilon, device
            )
            inner_public = scalar_value_derivatives(lambda x: fields(x)[2], inner, device)
            inner_public_right = scalar_value_derivatives(
                lambda x: fields(x)[2], inner + epsilon, device
            )
            inner_c2 = all(
                abs(left - right) <= tolerance
                for left, right, tolerance in zip(
                    inner_routed_right,
                    inner_routed,
                    (tolerance_value, tolerance_first, tolerance_second),
                )
            ) and all(
                abs(left - right) <= tolerance
                for left, right, tolerance in zip(
                    inner_public_right,
                    inner_public,
                    (tolerance_value, tolerance_first, tolerance_second),
                )
            )
        reports.append(
            {
                "atomic_number": z,
                "route_index": route_index,
                "inner_radius_norm": float(router.inner_radii_norm[route_index]),
                "outer_radius_norm": float(router.outer_radii_norm[route_index]),
                "mode": mode,
                "epsilon_norm": epsilon / vdw,
                "outer_log_identity": outer_log_identity,
                "outer_public_identity": outer_public_identity,
                "outer_c2": outer_c2,
                "inner_c2": inner_c2,
                "passes": bool(outer_log_identity and outer_public_identity and outer_c2 and inner_c2),
            }
        )
    return reports


def centers_for_runtime_audit(
    shell_manifest: dict,
    router: ElementPhysicsTrustRouter,
    max_centers_per_element: int,
) -> list[dict]:
    """Derive custom b_Z probes from held-out shell centers and directions."""

    routed_elements = set(int(value) for value in router.route_atomic_numbers.tolist())
    selected: list[dict] = []
    used = defaultdict(int)
    for record in shell_manifest.get("records", []):
        with np.load(record["npz"]) as shell:
            atom_index = shell["atom_index"].astype(np.int64)
            center_id = shell["center_id"].astype(np.int64)
            element = shell["element"].astype(np.int64)
            xyz = shell["probe_xyz"].astype(np.float64)
            center_xyz = shell["center_xyz"].astype(np.float64)
        centers_by_id = {
            int(center["center_id"]): center
            for center in record.get("centers", [])
            if "center_id" in center
        }
        for current_center in sorted(np.unique(center_id)):
            mask = center_id == current_center
            z = int(element[mask][0])
            if z not in routed_elements or used[z] >= max_centers_per_element:
                continue
            current_atom = int(atom_index[mask][0])
            displacement = xyz[mask][0] - center_xyz[mask][0]
            norm = float(np.linalg.norm(displacement))
            if not math.isfinite(norm) or norm <= 0.0:
                continue
            center = centers_by_id.get(int(current_center), {})
            selected.append(
                {
                    "dataset_index": int(record["dataset_index"]),
                    "system_id": str(record["system_id"]),
                    "element": z,
                    "atom_index": current_atom,
                    "center_xyz": center_xyz[mask][0].tolist(),
                    "direction": (displacement / norm).tolist(),
                    "selection_reasons": center.get("selection_reasons", []),
                }
            )
            used[z] += 1
    return selected


def runtime_boundary_audit(
    *,
    model: torch.nn.Module,
    router: ElementPhysicsTrustRouter,
    dataset: DensityData,
    graph_constructor: GraphConstructor,
    device: torch.device,
    centers: list[dict],
    deltas_norm: list[float],
    tolerance: float,
) -> dict:
    """Probe actual model public density/gradient on held-out b_Z offsets."""

    grouped: dict[int, list[dict]] = defaultdict(list)
    for center in centers:
        grouped[int(center["dataset_index"])].append(center)
    reports = []
    all_finite = True
    all_outer_identity = True
    all_safety_fade = True
    all_center_owned = True
    required_safety_routes = {
        int(z)
        for index, z in enumerate(router.route_atomic_numbers.detach().cpu().tolist())
        if bool(router.pointwise_safety_enabled[index])
    }
    activated_safety_routes: set[int] = set()
    tested = 0
    for dataset_index, system_centers in sorted(grouped.items()):
        data = dataset[dataset_index]
        system_id = str(data["metadata"]["filename"])
        xyz_blocks = []
        metadata = []
        for center in system_centers:
            if system_id != center["system_id"]:
                raise ValueError("test shell manifest/DensityData index mismatch")
            z = int(center["element"])
            route_index = router.route_atomic_numbers.tolist().index(z)
            outer = float(router.outer_radii_norm[route_index])
            vdw = route_vdw(router, z)
            direction = np.asarray(center["direction"], dtype=np.float32)
            origin = np.asarray(center["center_xyz"], dtype=np.float32)
            for delta in deltas_norm:
                xyz_blocks.append(origin + direction * np.float32((outer + delta) * vdw))
                metadata.append((center, float(delta)))
        xyz = np.asarray(xyz_blocks, dtype=np.float32)
        zeros = np.zeros(len(xyz), dtype=np.float32)
        zero_grad = np.zeros((len(xyz), 3), dtype=np.float32)
        graph = graph_constructor(controlled_probe_data(data, xyz, zeros, zero_grad))
        batch = to_device(collate_list_of_dicts([graph], pin_memory=False), device)
        batch["probe_xyz"].requires_grad_(True)
        with torch.enable_grad():
            output = model(batch, compute_color=False)
            count = int(batch["num_probes"][0].item())
            raw_log = output["raw_log_rho_nn"][0, :count]
            public = output.get("public_rho")
            if not isinstance(public, torch.Tensor):
                raise ValueError("runtime config does not expose router public_rho")
            public = public[0, :count]
            raw_public = router._soft_bounded_density(raw_log, upper=7.0)
            raw_grad = torch.autograd.grad(
                raw_public.sum(), batch["probe_xyz"], retain_graph=True
            )[0][0, :count]
            public_grad = torch.autograd.grad(public.sum(), batch["probe_xyz"], retain_graph=True)[0][0, :count]
            n_atoms = int(batch["num_nodes"][0].item())
            diagnostics = router.routing_diagnostics(
                raw_log,
                batch["atom_xyz"][0, :n_atoms],
                batch["nodes"][0, :n_atoms],
                batch["probe_xyz"][0, :count],
                [n_atoms],
                [count],
            )
            exploded = torch.full_like(raw_log, 128.0)
            _, exploded_public = router.forward_with_public_density(
                exploded,
                batch["atom_xyz"][0, :n_atoms],
                batch["nodes"][0, :n_atoms],
                batch["probe_xyz"][0, :count],
                [n_atoms],
                [count],
            )
            exploded_diagnostics = router.routing_diagnostics(
                exploded,
                batch["atom_xyz"][0, :n_atoms],
                batch["nodes"][0, :n_atoms],
                batch["probe_xyz"][0, :count],
                [n_atoms],
                [count],
            )
        raw_np = raw_public.detach().cpu().numpy()
        public_np = public.detach().cpu().numpy()
        raw_grad_np = raw_grad.detach().cpu().numpy()
        public_grad_np = public_grad.detach().cpu().numpy()
        nearest_radius = diagnostics["nearest_radius_norm"].detach().cpu().numpy()
        outer_radius = diagnostics["outer_radius_norm"].detach().cpu().numpy()
        supported = diagnostics["route_supported"].detach().cpu().numpy().astype(bool)
        nearest_atom = diagnostics["nearest_atom_index"].detach().cpu().numpy()
        nearest_z = diagnostics["nearest_atomic_number"].detach().cpu().numpy()
        safety = exploded_diagnostics["safety_weight"].detach().cpu().numpy()
        exploded_public_np = exploded_public.detach().cpu().numpy()
        for index, (center, delta) in enumerate(metadata):
            center_owned = bool(
                nearest_atom[index] == int(center["atom_index"])
                and nearest_z[index] == int(center["element"])
            )
            is_finite = bool(
                np.isfinite(public_np[index])
                and np.all(np.isfinite(public_grad_np[index]))
                and np.isfinite(exploded_public_np[index])
            )
            above = bool(supported[index] and nearest_radius[index] >= outer_radius[index])
            identity = (
                abs(float(public_np[index] - raw_np[index])) <= tolerance
                and float(np.max(np.abs(public_grad_np[index] - raw_grad_np[index]))) <= tolerance
            ) if above else True
            fade = bool(abs(float(safety[index])) <= tolerance) if above else True
            if (
                center_owned
                and supported[index]
                and nearest_radius[index] < outer_radius[index] - 5e-4
                and float(safety[index]) > tolerance
            ):
                activated_safety_routes.add(int(nearest_z[index]))
            reports.append(
                {
                    **center,
                    "delta_norm": delta,
                    "runtime_nearest_radius_norm": float(nearest_radius[index]),
                    "runtime_outer_radius_norm": float(outer_radius[index]),
                    "runtime_nearest_atom_index": int(nearest_atom[index]),
                    "runtime_nearest_atomic_number": int(nearest_z[index]),
                    "runtime_center_owned": center_owned,
                    "runtime_supported_route": bool(supported[index]),
                    "public_finite": is_finite,
                    "outer_identity": identity,
                    "exploded_safety_weight": float(safety[index]),
                    "safety_faded_at_or_outside_outer": fade,
                }
            )
            all_finite &= is_finite
            all_outer_identity &= identity
            all_safety_fade &= fade
            all_center_owned &= center_owned
            tested += 1
        del graph, batch, output
    return {
        "points": tested,
        "all_public_finite": all_finite,
        "all_outer_public_identity": all_outer_identity,
        "all_safety_faded_at_or_outside_outer": all_safety_fade,
        "configured_safety_elements": sorted(required_safety_routes),
        "activated_safety_elements": sorted(activated_safety_routes),
        "all_configured_safety_routes_activate_inside": (
            required_safety_routes <= activated_safety_routes
        ),
        "all_runtime_points_remain_center_owned": all_center_owned,
        "passes": bool(
            tested > 0
            and all_finite
            and all_outer_identity
            and all_safety_fade
            and all_center_owned
            and required_safety_routes <= activated_safety_routes
        ),
        "points_detail": reports,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--center-manifest", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--test-shell-manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--route-selection-lock", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--gpu-id", type=int)
    parser.add_argument(
        "--epsilon-norm",
        type=float,
        default=1e-10,
        help="Double-precision one-sided endpoint limit offset; runtime probes use --boundary-deltas.",
    )
    parser.add_argument("--boundary-deltas", default="-0.002,-0.001,-0.0005,-0.0001,0.0001,0.0005,0.001,0.002")
    parser.add_argument("--max-centers-per-element", type=int, default=4)
    parser.add_argument("--runtime-tolerance", type=float, default=2e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epsilon_norm <= 0.0 or args.max_centers_per_element < 1:
        raise ValueError("--epsilon-norm and --max-centers-per-element must be positive")
    deltas = [float(value) for value in args.boundary_deltas.split(",")]
    if not any(value < 0.0 for value in deltas) or not any(value > 0.0 for value in deltas):
        raise ValueError("--boundary-deltas must contain offsets on both sides of b_Z")
    run_dir = args.run_dir.expanduser().resolve()
    output = require_within(args.output, run_dir, label="boundary audit output")
    access = validate_audit_access(
        run_dir, args.center_manifest, args.selection, args.route_selection_lock
    )
    test_shell_manifest = require_within(
        args.test_shell_manifest, run_dir, label="test shell manifest"
    )
    shell_payload = read_json(test_shell_manifest)
    if shell_payload.get("partition") != "test_audit":
        raise ValueError("boundary audit accepts only the test_audit controlled-shell manifest")

    device = resolve_device(args)
    cfg = prepare_training_config(load_config_file(args.config))
    model = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
    load_info = load_state(model, args.checkpoint)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    router = find_router(model)
    if router is None:
        raise ValueError("runtime model does not contain ElementPhysicsTrustRouter")
    direct = direct_boundary_audit(router.double(), epsilon_norm=args.epsilon_norm)
    # Keep the actual inference model's original dtype/device after the direct
    # numerical test, which uses double precision to resolve first/second
    # derivative endpoint limits.
    model.float().to(device).eval()
    router = find_router(model)
    assert router is not None
    dataset = DensityData(cfg["data"]["data_root"])
    graph_constructor = GraphConstructor(cutoff=cfg["graph"]["cutoff"], num_probes=None)
    centers = centers_for_runtime_audit(
        shell_payload, router, args.max_centers_per_element
    )
    runtime = runtime_boundary_audit(
        model=model,
        router=router,
        dataset=dataset,
        graph_constructor=graph_constructor,
        device=device,
        centers=centers,
        deltas_norm=deltas,
        tolerance=args.runtime_tolerance,
    )
    direct_passes = bool(direct) and all(item["passes"] for item in direct)
    report = {
        "schema": "element-router-held-out-boundary-audit-v1",
        "run_dir": portable(run_dir),
        "route_lock": portable(access["lock"]),
        "route_lock_sha256": sha256_file(access["lock"]),
        "selection": portable(access["selection"]),
        "selection_sha256": sha256_file(access["selection"]),
        "center_manifest": portable(access["center_manifest"]),
        "test_shell_manifest": portable(test_shell_manifest),
        "config": portable(args.config),
        "checkpoint": portable(args.checkpoint),
        "device": str(device),
        "checkpoint_load": load_info,
        "direct_boundary": direct,
        "runtime_boundary": runtime,
        "deployable": bool(direct_passes and runtime["passes"]),
        "deployment_gate": "held-out test audit only; a false result must not be deployed",
    }
    write_json_atomic(output, report)
    print(json.dumps({
        "output": str(output),
        "direct_passes": direct_passes,
        "runtime_passes": runtime["passes"],
        "deployable": report["deployable"],
    }, indent=2))


if __name__ == "__main__":
    main()
