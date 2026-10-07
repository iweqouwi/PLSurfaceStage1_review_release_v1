#!/usr/bin/env python3
"""Evaluate a locked PaiNN physics-trust router on controlled radial shells.

The report keeps three quantities separate: the pre-gate raw PaiNN log field,
the corrected log field, and the numerically stable soft-bounded public
density.  Pointwise arrays are optionally retained for validation-only gate
selection; aggregate test reports can be produced without reopening test data
during model selection.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from deepdft_dataset.utils.calc_density_property import BOHR_TO_ANGS  # noqa: E402
from src.data.collate import collate_list_of_dicts  # noqa: E402
from src.data.dataset import DensityData  # noqa: E402
from src.data.graph_construction import GraphConstructor  # noqa: E402
from src.models.loss import QMFieldMultiTaskLoss  # noqa: E402
from src.models.physics_trust_router import ElementPhysicsTrustRouter  # noqa: E402
from src.train_qmmm import build_model, load_config_file, prepare_training_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--device",
        help="Torch device, for example cuda:0 or cpu. Preferred over the legacy --gpu-id.",
    )
    parser.add_argument("--gpu-id", type=int, help="Legacy spelling for --device cuda:<id>.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pointwise-output", type=Path)
    parser.add_argument("--chunk-size", type=int, default=512)
    return parser.parse_args()


def resolve_device(args: argparse.Namespace) -> torch.device:
    if args.device and args.gpu_id is not None:
        raise ValueError("specify only one of --device and --gpu-id")
    if args.device:
        device = torch.device(args.device)
    elif args.gpu_id is not None:
        device = torch.device(f"cuda:{args.gpu_id}")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA was requested ({device}) but is unavailable")
        torch.cuda.set_device(device)
    return device


def find_router(model: torch.nn.Module) -> ElementPhysicsTrustRouter | None:
    """Locate the shared router without assuming a PaiNN module path."""

    routers = [module for module in model.modules() if isinstance(module, ElementPhysicsTrustRouter)]
    if len(routers) > 1:
        raise ValueError("the evaluation model contains more than one physics trust router")
    return routers[0] if routers else None


def load_state(model: torch.nn.Module, path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return {"strict": True, "missing_keys": [], "unexpected_keys": []}


def make_bound(cfg: dict, device: torch.device) -> QMFieldMultiTaskLoss:
    loss = cfg["loss"]
    return QMFieldMultiTaskLoss(
        eps=loss.get("eps", 1e-8),
        rho_log_min=loss.get("rho_log_min", -20.0),
        rho_log_max=loss.get("rho_log_max", 7.0),
        log_rho_bound_mode=loss.get("log_rho_bound_mode", "soft"),
        log_rho_bound_tau=loss.get("log_rho_bound_tau", 0.25),
        w_rho=1.0,
        w_sign=0.0,
        w_grad=0.0,
    ).to(device).eval()


def bound_derivative(bound: QMFieldMultiTaskLoss, value: torch.Tensor) -> torch.Tensor:
    mode = bound.log_rho_bound_mode
    if mode in ("none", "identity", "off"):
        return torch.ones_like(value)
    if mode in ("hard", "clamp"):
        return ((value > bound.rho_log_min) & (value < bound.rho_log_max)).to(value.dtype)
    lo = float(bound.rho_log_min)
    hi = float(bound.rho_log_max)
    tau = max(float(bound.log_rho_bound_tau), float(bound.eps))
    upper = hi - tau * torch.nn.functional.softplus((hi - value) / tau)
    return torch.sigmoid((hi - value) / tau) * torch.sigmoid((upper - lo) / tau)


def controlled_probe_data(data: dict, xyz: np.ndarray, target: np.ndarray, grad: np.ndarray) -> dict:
    out = dict(data)
    original_count = len(data["probe_xyz"])
    count = len(xyz)
    for key, value in data.items():
        if not (
            key.startswith("probe_")
            and isinstance(value, np.ndarray)
            and len(value) == original_count
        ):
            continue
        replacement = np.zeros((count, *value.shape[1:]), dtype=value.dtype)
        if key == "probe_xyz":
            replacement = np.asarray(xyz, dtype=value.dtype)
        elif key == "probe_target":
            replacement = np.asarray(target, dtype=value.dtype)
        elif key == "probe_grad":
            replacement = np.asarray(grad, dtype=value.dtype)
        elif key == "probe_grad_mask":
            replacement = np.ones((count,), dtype=value.dtype)
        out[key] = replacement
    metadata = dict(data.get("metadata", {}))
    metadata["controlled_wavefunction_points"] = count
    out["metadata"] = metadata
    return out


def to_device(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def new_accumulator() -> dict:
    return {
        "points": 0,
        "target_abs_sum": 0.0,
        "abs_error_sum": 0.0,
        "target_grad_norm_sum": 0.0,
        "grad_error_norm_sum": 0.0,
        "log_abs_error_sum": 0.0,
        "log_gt_88p7": 0,
        "log_gt_100": 0,
        "log_nonfinite": 0,
        "log_max": -float("inf"),
    }


def update_accumulator(
    accumulator: dict,
    log_value: np.ndarray,
    density: np.ndarray,
    gradient: np.ndarray,
    target: np.ndarray,
    target_gradient: np.ndarray,
) -> None:
    target_log = np.log(np.maximum(target, 1e-30))
    accumulator["points"] += int(len(target))
    accumulator["target_abs_sum"] += float(np.abs(target).sum(dtype=np.float64))
    accumulator["abs_error_sum"] += float(np.abs(density - target).sum(dtype=np.float64))
    target_norm = np.linalg.norm(target_gradient, axis=-1)
    error_norm = np.linalg.norm(gradient - target_gradient, axis=-1)
    accumulator["target_grad_norm_sum"] += float(target_norm.sum(dtype=np.float64))
    accumulator["grad_error_norm_sum"] += float(error_norm.sum(dtype=np.float64))
    accumulator["log_abs_error_sum"] += float(
        np.abs(log_value - target_log).sum(dtype=np.float64)
    )
    accumulator["log_gt_88p7"] += int(np.sum(log_value > 88.7))
    accumulator["log_gt_100"] += int(np.sum(log_value > 100.0))
    accumulator["log_nonfinite"] += int(np.sum(~np.isfinite(log_value)))
    finite = log_value[np.isfinite(log_value)]
    if len(finite):
        accumulator["log_max"] = max(accumulator["log_max"], float(np.max(finite)))


def finalize(accumulator: dict) -> dict:
    out = dict(accumulator)
    out["rho_nmape_pct"] = (
        100.0 * accumulator["abs_error_sum"]
        / max(accumulator["target_abs_sum"], 1e-300)
    )
    out["grad_nmae_pct"] = (
        100.0 * accumulator["grad_error_norm_sum"]
        / max(accumulator["target_grad_norm_sum"], 1e-300)
    )
    out["log_mae"] = accumulator["log_abs_error_sum"] / max(accumulator["points"], 1)
    if not math.isfinite(out["log_max"]):
        out["log_max"] = None
    return out


def metric_tree():
    return {
        "global": new_accumulator(),
        "element": defaultdict(new_accumulator),
        "shell": defaultdict(lambda: defaultdict(new_accumulator)),
    }


def update_tree(tree, log_value, density, gradient, target, target_gradient, elements, radii):
    update_accumulator(tree["global"], log_value, density, gradient, target, target_gradient)
    for z in np.unique(elements):
        z = int(z)
        element_mask = elements == z
        update_accumulator(
            tree["element"][z],
            log_value[element_mask], density[element_mask], gradient[element_mask],
            target[element_mask], target_gradient[element_mask],
        )
        for radius in np.unique(radii[element_mask]):
            mask = element_mask & np.isclose(radii, radius, atol=2e-6, rtol=0)
            update_accumulator(
                tree["shell"][z][float(radius)],
                log_value[mask], density[mask], gradient[mask],
                target[mask], target_gradient[mask],
            )


def finalize_tree(tree) -> dict:
    return {
        "global": finalize(tree["global"]),
        "by_element": {
            str(z): finalize(accumulator)
            for z, accumulator in sorted(tree["element"].items())
        },
        "by_element_radius": {
            str(z): {
                f"{radius:.6f}": finalize(accumulator)
                for radius, accumulator in sorted(shells.items())
            }
            for z, shells in sorted(tree["shell"].items())
        },
    }


def naive_tree():
    def accumulator():
        return {
            "points": 0,
            "target_abs_sum": 0.0,
            "abs_error_sum": 0.0,
            "prediction_nonfinite": 0,
        }
    return {
        "factory": accumulator,
        "global": accumulator(),
        "element": defaultdict(accumulator),
        "shell": defaultdict(lambda: defaultdict(accumulator)),
    }


def update_naive_accumulator(accumulator, prediction, target):
    accumulator["points"] += int(len(target))
    accumulator["target_abs_sum"] += float(np.abs(target).sum(dtype=np.float64))
    accumulator["abs_error_sum"] += float(np.abs(prediction - target).sum(dtype=np.float64))
    accumulator["prediction_nonfinite"] += int(np.sum(~np.isfinite(prediction)))


def update_naive_tree(tree, raw_log, target, elements, radii):
    with np.errstate(over="ignore", invalid="ignore"):
        prediction = np.exp(raw_log.astype(np.float32)).astype(np.float64)
    update_naive_accumulator(tree["global"], prediction, target)
    for z in np.unique(elements):
        z = int(z)
        element_mask = elements == z
        update_naive_accumulator(tree["element"][z], prediction[element_mask], target[element_mask])
        for radius in np.unique(radii[element_mask]):
            mask = element_mask & np.isclose(radii, radius, atol=2e-6, rtol=0)
            update_naive_accumulator(tree["shell"][z][float(radius)], prediction[mask], target[mask])


def finalize_naive_accumulator(accumulator):
    out = dict(accumulator)
    value = (
        100.0 * accumulator["abs_error_sum"]
        / max(accumulator["target_abs_sum"], 1e-300)
    )
    out["rho_nmape_pct"] = value if math.isfinite(value) else None
    if not math.isfinite(out["abs_error_sum"]):
        out["abs_error_sum"] = None
    return out


def finalize_naive_tree(tree):
    return {
        "global": finalize_naive_accumulator(tree["global"]),
        "by_element": {
            str(z): finalize_naive_accumulator(accumulator)
            for z, accumulator in sorted(tree["element"].items())
        },
        "by_element_radius": {
            str(z): {
                f"{radius:.6f}": finalize_naive_accumulator(accumulator)
                for radius, accumulator in sorted(shells.items())
            }
            for z, shells in sorted(tree["shell"].items())
        },
    }


def main() -> None:
    args = parse_args()
    device = resolve_device(args)
    torch.set_float32_matmul_precision("highest")
    cfg = prepare_training_config(load_config_file(args.config))
    dataset = DensityData(cfg["data"]["data_root"])
    model = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
    load_info = load_state(model, args.checkpoint)
    model.to(device).eval()
    router = find_router(model)
    gate_outer_by_element = {}
    if router is not None:
        gate_outer_by_element = {
            int(z): float(outer)
            for z, outer in zip(
                router.route_atomic_numbers.detach().cpu().tolist(),
                router.outer_radii_norm.detach().cpu().tolist(),
            )
        }
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    bound = make_bound(cfg, device)
    graph_constructor = GraphConstructor(cutoff=cfg["graph"]["cutoff"], num_probes=None)
    manifest = json.loads(args.manifest.read_text())

    raw_metrics = metric_tree()
    routed_log_metrics = metric_tree()
    public_metrics = metric_tree()
    original_naive_metrics = naive_tree()
    pointwise = defaultdict(list)
    system_reports = []
    max_log_difference = 0.0
    outside_gate_max_log_difference = 0.0
    outside_gate_max_public_difference = 0.0
    outside_gate_max_public_gradient_difference = 0.0
    outside_gate_points = 0
    started = time.time()

    for record_index, record in enumerate(manifest["records"], 1):
        dataset_index = int(record["dataset_index"])
        data = dataset[dataset_index]
        expected_system = record.get("system_id", record.get("system"))
        if data["metadata"]["filename"] != expected_system:
            raise ValueError(
                f"dataset index mismatch: {dataset_index}: "
                f"{data['metadata']['filename']} != {expected_system}"
            )
        with np.load(record["npz"]) as shell:
            xyz = shell["probe_xyz"].astype(np.float32)
            target = shell["probe_target"].astype(np.float64)
            target_grad = shell["probe_grad_target"].astype(np.float64)
            elements = shell["element"].astype(np.int64)
            radii = shell["r_norm_nominal"].astype(np.float64)
            radii_actual = shell["r_norm"].astype(np.float64)
            atom_indices = shell["atom_index"].astype(np.int64)
            direction_ids = shell["direction_id"].astype(np.int64)
            center_xyz = shell["center_xyz"].astype(np.float64)
            displacement = xyz.astype(np.float64) - center_xyz
            radial_unit = displacement / np.maximum(
                np.linalg.norm(displacement, axis=-1, keepdims=True), 1e-30
            )

        chunk_values = defaultdict(list)
        for lo in range(0, len(xyz), args.chunk_size):
            hi = min(lo + args.chunk_size, len(xyz))
            graph = graph_constructor(controlled_probe_data(
                data,
                xyz[lo:hi],
                target[lo:hi],
                target_grad[lo:hi],
            ))
            batch = to_device(collate_list_of_dicts([graph], pin_memory=False), device)
            batch["probe_xyz"].requires_grad_(True)
            with torch.enable_grad():
                output = model(batch, compute_color=False)
                count = int(batch["num_probes"][0].item())
                raw_log = output["raw_log_rho_nn"][0, :count]
                routed_log = output["log_rho"][0, :count]
                # With a router, this is the exact historical raw-public
                # branch used at and beyond b_Z (upper=7 by router contract),
                # not a possibly different loss-time bound from the template.
                raw_rho = (
                    router._soft_bounded_density(raw_log, upper=7.0)
                    if router is not None
                    else torch.exp(bound.bound_log_rho(raw_log))
                )
                routed_log_rho = torch.exp(bound.bound_log_rho(routed_log))
                runtime_public = output.get("public_rho")
                has_runtime_public = isinstance(runtime_public, torch.Tensor)
                public_rho = (
                    runtime_public[0, :count]
                    if has_runtime_public
                    else routed_log_rho
                )

                # Never reuse a corrected-field derivative for the raw neural
                # field: a router can make two values numerically close while
                # their spatial derivatives differ in the transition shell.
                raw_log_grad_angs = torch.autograd.grad(
                    raw_log.sum(), batch["probe_xyz"], retain_graph=True
                )[0][0, :count]
                routed_log_grad_angs = torch.autograd.grad(
                    routed_log.sum(), batch["probe_xyz"], retain_graph=True
                )[0][0, :count]
                raw_grad_angs = torch.autograd.grad(
                    raw_rho.sum(), batch["probe_xyz"], retain_graph=True
                )[0][0, :count]
                routed_log_grad_density_angs = torch.autograd.grad(
                    routed_log_rho.sum(), batch["probe_xyz"], retain_graph=True
                )[0][0, :count]
                public_grad_angs = torch.autograd.grad(
                    public_rho.sum(), batch["probe_xyz"]
                )[0][0, :count]
                public_log = torch.log(
                    public_rho.clamp_min(torch.finfo(public_rho.dtype).tiny)
                )

            chunk_values["raw_log"].append(raw_log.detach().cpu().numpy().astype(np.float64))
            chunk_values["routed_log"].append(routed_log.detach().cpu().numpy().astype(np.float64))
            # Legacy aliases are retained so existing physics-feature files
            # remain readable; the explicit routed/public names are canonical.
            chunk_values["corrected_log"].append(routed_log.detach().cpu().numpy().astype(np.float64))
            chunk_values["raw_rho"].append(raw_rho.detach().cpu().numpy().astype(np.float64))
            chunk_values["routed_log_rho"].append(routed_log_rho.detach().cpu().numpy().astype(np.float64))
            chunk_values["corrected_rho"].append(routed_log_rho.detach().cpu().numpy().astype(np.float64))
            chunk_values["public_rho"].append(public_rho.detach().cpu().numpy().astype(np.float64))
            chunk_values["public_log"].append(public_log.detach().cpu().numpy().astype(np.float64))
            chunk_values["raw_grad"].append(
                (raw_grad_angs * BOHR_TO_ANGS).detach().cpu().numpy().astype(np.float64)
            )
            chunk_values["raw_log_grad_angs"].append(
                raw_log_grad_angs.detach().cpu().numpy().astype(np.float64)
            )
            chunk_values["routed_log_grad_angs"].append(
                routed_log_grad_angs.detach().cpu().numpy().astype(np.float64)
            )
            chunk_values["routed_log_grad"].append(
                (routed_log_grad_density_angs * BOHR_TO_ANGS).detach().cpu().numpy().astype(np.float64)
            )
            chunk_values["corrected_grad"].append(
                (routed_log_grad_density_angs * BOHR_TO_ANGS).detach().cpu().numpy().astype(np.float64)
            )
            chunk_values["public_grad"].append(
                (public_grad_angs * BOHR_TO_ANGS).detach().cpu().numpy().astype(np.float64)
            )
            del graph, batch, output, raw_log, routed_log, raw_rho, routed_log_rho, public_rho

        values = {key: np.concatenate(parts, axis=0) for key, parts in chunk_values.items()}
        max_log_difference = max(
            max_log_difference,
            float(np.nanmax(np.abs(values["routed_log"] - values["raw_log"]))),
        )
        # Nominal shell radii can differ from reconstructed float32 radii by
        # several e-6.  A 1e-4 margin makes this an empirical check of points
        # strictly outside the configured mathematical gate, not a boundary
        # rounding test (covered separately by CPU unit tests).
        outside_gate = np.asarray([
            int(z) not in gate_outer_by_element
            or float(actual_radius) >= gate_outer_by_element[int(z)] + 1.0e-4
            for z, actual_radius in zip(elements, radii_actual)
        ], dtype=bool)
        outside_gate_points += int(outside_gate.sum())
        if np.any(outside_gate):
            outside_gate_max_log_difference = max(
                outside_gate_max_log_difference,
                float(np.nanmax(np.abs(
                    values["routed_log"][outside_gate]
                    - values["raw_log"][outside_gate]
                ))),
            )
            outside_gate_max_public_difference = max(
                outside_gate_max_public_difference,
                float(np.nanmax(np.abs(
                    values["public_rho"][outside_gate] - values["raw_rho"][outside_gate]
                ))),
            )
            outside_gate_max_public_gradient_difference = max(
                outside_gate_max_public_gradient_difference,
                float(np.nanmax(np.abs(
                    values["public_grad"][outside_gate] - values["raw_grad"][outside_gate]
                ))),
            )
        update_tree(
            raw_metrics,
            values["raw_log"], values["raw_rho"], values["raw_grad"],
            target, target_grad, elements, radii,
        )
        update_naive_tree(
            original_naive_metrics,
            values["raw_log"], target, elements, radii,
        )
        update_tree(
            routed_log_metrics,
            values["routed_log"], values["routed_log_rho"], values["routed_log_grad"],
            target, target_grad, elements, radii,
        )
        update_tree(
            public_metrics,
            values["public_log"], values["public_rho"], values["public_grad"],
            target, target_grad, elements, radii,
        )
        if args.pointwise_output:
            pointwise["dataset_index"].append(np.full(len(target), dataset_index, dtype=np.int32))
            pointwise["system_id"].append(np.full(len(target), expected_system, dtype=f"U{max(1, len(expected_system))}"))
            pointwise["element"].append(elements.astype(np.int16))
            pointwise["atom_index"].append(atom_indices.astype(np.int32))
            pointwise["r_norm"].append(radii_actual.astype(np.float32))
            pointwise["r_norm_nominal"].append(radii.astype(np.float32))
            pointwise["direction_id"].append(direction_ids.astype(np.int16))
            pointwise["radial_unit"].append(radial_unit.astype(np.float32))
            pointwise["target"].append(target.astype(np.float32))
            pointwise["target_grad"].append(target_grad.astype(np.float32))
            for key in values:
                pointwise[key].append(values[key].astype(np.float32))
        system_reports.append({
            "dataset_index": dataset_index,
            "system_id": expected_system,
            "points": len(target),
        })
        if record_index == 1 or record_index % 10 == 0:
            print(
                f"{record_index}/{len(manifest['records'])} system={expected_system} "
                f"points={sum(row['points'] for row in system_reports)}",
                flush=True,
            )

    payload = {
        "schema": "controlled-near-core-runtime-public-evaluation-v2",
        "label": args.label,
        "config": str(args.config.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "manifest": str(args.manifest.resolve()),
        "device": str(device),
        "chunk_size": args.chunk_size,
        "elapsed_seconds": time.time() - started,
        "checkpoint_load": load_info,
        "density_metric": "100 * sum(abs(predicted_rho-target_rho)) / sum(abs(target_rho))",
        "gradient_metric": "100 * sum(L2(predicted_grad-target_grad)) / sum(L2(target_grad))",
        "gradient_unit": "e/Bohr^4; autograd d(rho_au)/d(Angstrom) multiplied by BOHR_TO_ANGS",
        "stable_density_bound": {
            "mode": cfg["loss"].get("log_rho_bound_mode", "soft"),
            "min": cfg["loss"].get("rho_log_min", -20.0),
            "max": cfg["loss"].get("rho_log_max", 7.0),
            "tau": cfg["loss"].get("log_rho_bound_tau", 0.25),
        },
        "max_abs_corrected_minus_raw_log": max_log_difference,
        "raw_gradient_source": "autograd(raw_public_rho); never reused from routed/public field",
        "runtime_public_source": (
            "model output['public_rho']" if router is not None else "stable bound of model output['log_rho'] (no router)"
        ),
        "router_detected": router is not None,
        "outside_gate_definition": (
            "element omitted from gate OR reconstructed r_norm >= element outer radius + 1e-4"
        ),
        "outside_gate_points": outside_gate_points,
        "outside_gate_max_abs_corrected_minus_raw_log": outside_gate_max_log_difference,
        "outside_gate_max_abs_public_minus_raw_density": outside_gate_max_public_difference,
        "outside_gate_max_abs_public_minus_raw_gradient": outside_gate_max_public_gradient_difference,
        "systems": system_reports,
        "original_painn_naive_float32_exp": finalize_naive_tree(original_naive_metrics),
        "raw_painn_with_stable_bound": finalize_tree(raw_metrics),
        "routed_log_with_stable_bound": finalize_tree(routed_log_metrics),
        "runtime_public_density": finalize_tree(public_metrics),
        # Compatibility name: it denotes bound(log_rho), not the router's
        # deployment public density. Consumers should use runtime_public_density.
        "corrected_with_stable_bound": finalize_tree(routed_log_metrics),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    if args.pointwise_output:
        args.pointwise_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.pointwise_output,
            **{key: np.concatenate(parts, axis=0) for key, parts in pointwise.items()},
        )
    print(json.dumps({
        "label": args.label,
        "elapsed_seconds": payload["elapsed_seconds"],
        "max_abs_corrected_minus_raw_log": max_log_difference,
        "outside_gate_points": outside_gate_points,
        "outside_gate_max_abs_corrected_minus_raw_log": outside_gate_max_log_difference,
        "outside_gate_max_abs_public_minus_raw_density": outside_gate_max_public_difference,
        "raw_global": payload["raw_painn_with_stable_bound"]["global"],
        "routed_log_global": payload["routed_log_with_stable_bound"]["global"],
        "public_global": payload["runtime_public_density"]["global"],
    }, indent=2))


if __name__ == "__main__":
    main()
