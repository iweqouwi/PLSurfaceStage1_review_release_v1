"""Evaluate a trained PaiNN ablation checkpoint on a held-out split.

Writes one frozen JSON result and one per-system CSV. The JSON schema matches
the cached results in ``evaluation/best_checkpoint_test/``: a single
``metrics.current_public`` entry with the ``all`` / ``lt_0p1`` / ``ge_0p1``
density partitions, computed from the routed public density prediction.

Usage:
    python experiments/painn_physical_embedding_ablation/scripts/evaluate_density_only.py \
        --config configs/runs/full_seed42.yaml \
        --checkpoint runs/full_seed42/checkpoint.pt \
        --output-prefix evaluation/best_checkpoint_test/full_seed42_best_test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from functools import partial
from pathlib import Path

import torch

from common import PROJECT_ROOT, atomic_json, relpath_to_project, utc_now

sys.path.insert(0, str(PROJECT_ROOT))
from src.data.dataset import DensityDatamodule
from src.data.graph_construction import GraphConstructor
from src.data.layer import pad_and_stack
from src.models.loss import QMFieldMultiTaskLoss
from src.train_qmmm import build_model, load_config_file, prepare_training_config


PARTITIONS = ("all", "lt_0p1", "ge_0p1")


def criterion_from_config(cfg: dict) -> QMFieldMultiTaskLoss:
    loss = cfg["loss"]
    return QMFieldMultiTaskLoss(
        eps=loss.get("eps", 1.0e-8),
        huber_delta=loss.get("huber_delta", 0.1),
        rho_log_min=loss.get("rho_log_min", -20.0),
        rho_log_max=loss.get("rho_log_max", 7.0),
        log_rho_bound_mode=loss.get("log_rho_bound_mode", "soft"),
        log_rho_bound_tau=loss.get("log_rho_bound_tau", 0.25),
        log_rho_diff_clip=loss.get("log_rho_diff_clip", 100.0),
        log_rho_diff_clip_mode=loss.get("log_rho_diff_clip_mode", "hard"),
        w_rho=loss.get("w_rho", 1.0),
        w_sign=0.0,
        w_grad=0.0,
        density_exclusion_radii_angs=loss.get("density_exclusion_radii_angs"),
        density_only=True,
    )


def to_device(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def slice_probe_batch(batch: dict, start: int, end: int) -> dict:
    sliced = dict(batch)
    old_num_probes = batch["num_probes"]
    width = max(0, int(end) - int(start))
    sliced["num_probes"] = (old_num_probes - int(start)).clamp(min=0, max=width)
    for key in (
        "probe_xyz",
        "probe_target",
        "probe_grad",
        "probe_grad_mask",
        "probe_lambda2",
        "probe_hessian_mask",
        "probe_sl2rho",
        "probe_rdg",
        "probe_rdg_mask",
        "probe_region_id",
        "probe_region_membership",
        "probe_supervision_weight",
    ):
        if key in batch:
            sliced[key] = batch[key][:, start:end, ...]
    edges, displacements, edge_counts = [], [], []
    for index in range(batch["probe_edges"].shape[0]):
        n_edges = int(batch["num_probe_edges"][index].item())
        n_probe = int(old_num_probes[index].item())
        edge = batch["probe_edges"][index, :n_edges]
        displacement = batch["probe_edges_displacement"][index, :n_edges]
        keep = (
            (edge[:, 1] >= start)
            & (edge[:, 1] < end)
            & (edge[:, 1] < n_probe)
        )
        edge = edge[keep].clone()
        edge[:, 1] -= start
        edges.append(edge)
        displacements.append(displacement[keep])
        edge_counts.append(torch.tensor(edge.shape[0], dtype=torch.long))
    sliced["probe_edges"] = pad_and_stack(edges)
    sliced["probe_edges_displacement"] = pad_and_stack(displacements)
    sliced["num_probe_edges"] = torch.stack(edge_counts)
    return sliced


def infer_output(model, batch_cpu: dict, device: torch.device, micro_batch: int) -> list[tuple[dict, dict]]:
    p_max = int(batch_cpu["num_probes"].max().item())
    if micro_batch <= 0 or micro_batch >= p_max:
        batch = to_device(batch_cpu, device)
        return [(batch, model(batch, compute_color=False))]
    if not (hasattr(model, "atom_model") and hasattr(model, "probe_model")):
        raise RuntimeError("micro-batching requires PaiNN atom_model/probe_model")
    ranges = [(start, min(start + micro_batch, p_max)) for start in range(0, p_max, micro_batch)]
    atom_cpu = slice_probe_batch(batch_cpu, *ranges[0])
    atom_batch = to_device(atom_cpu, device)
    atom_scalar, atom_vector = model.atom_model(atom_batch)
    outputs = []
    for start, end in ranges:
        batch = to_device(slice_probe_batch(batch_cpu, start, end), device)
        outputs.append(
            (
                batch,
                model.probe_model(
                    batch,
                    atom_scalar,
                    atom_vector,
                    compute_color=False,
                ),
            )
        )
    return outputs


def update_accumulator(acc: dict, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> None:
    valid = mask & torch.isfinite(pred) & torch.isfinite(target)
    if not bool(valid.any()):
        return
    error = (pred - target).abs()
    acc["abs_error"] += float(error[valid].sum().item())
    acc["square_error"] += float(error[valid].square().sum().item())
    acc["reference"] += float(target.abs()[valid].sum().item())
    acc["points"] += int(valid.sum().item())


def finalize(acc: dict) -> dict:
    if acc["points"] == 0:
        return {"nmape_percent": math.nan, "mae": math.nan, "rmse": math.nan, "points": 0}
    return {
        "nmape_percent": 100.0 * acc["abs_error"] / max(acc["reference"], 1.0e-12),
        "mae": acc["abs_error"] / acc["points"],
        "rmse": math.sqrt(acc["square_error"] / acc["points"]),
        "points": acc["points"],
    }


def pdb_id_from_filename(value: object) -> str:
    text = str(value).lower()
    match = re.search(r"(?<![a-z0-9])([0-9][a-z0-9]{3})(?![a-z0-9])", text)
    return match.group(1) if match else Path(text).stem[:4]


def load_model(cfg: dict, checkpoint_path: Path, device: torch.device):
    model = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
    payload = torch.load(checkpoint_path, map_location="cpu")
    state = payload.get("model", payload.get("state_dict", payload))
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--micro-batch", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--output-prefix", required=True)
    args = parser.parse_args()

    cfg = prepare_training_config(load_config_file(args.config))
    device = torch.device(args.device)
    model = load_model(cfg, Path(args.checkpoint), device)
    criterion = criterion_from_config(cfg).to(device)
    data = cfg["data"]
    module = DensityDatamodule(
        data_root=data["data_root"],
        graph_constructor=partial(GraphConstructor, cutoff=cfg["graph"]["cutoff"]),
        train_probes=data["train_probes"],
        val_probes=data["val_probes"],
        test_probes=data["test_probes"],
        val_sampling_seed=data.get("val_sampling_seed"),
        test_sampling_seed=data.get("test_sampling_seed"),
        batch_size=data["batch_size"],
        val_batch_size=1,
        train_workers=data["train_workers"],
        val_workers=data["val_workers"],
        pin_memory=False,
        val_frac=data["val_frac"],
        drop_last=False,
        split_file=data["split_file"],
        loader_seed=data.get("loader_seed", cfg["seed"]),
    )
    loader = module.test_dataloader() if args.split == "test" else module.val_dataloader()
    partitions = {
        name: {"abs_error": 0.0, "square_error": 0.0, "reference": 0.0, "points": 0}
        for name in PARTITIONS
    }
    per_system = []
    processed = 0

    with torch.no_grad():
        for batch_index, batch_cpu in enumerate(loader):
            if args.max_batches is not None and batch_index >= args.max_batches:
                break
            outputs = infer_output(model, batch_cpu, device, args.micro_batch)
            for batch, output in outputs:
                log_public = output["log_rho"]
                public = output.get("public_rho")
                public_density = (
                    public if isinstance(public, torch.Tensor)
                    else torch.exp(criterion.bound_log_rho(log_public))
                )
                target = batch["probe_target"]
                valid = criterion.density_valid_mask(target, batch)
                count_per_system = batch["num_probes"].tolist()
                filenames = batch.get("filename", ["unknown"] * len(count_per_system))
                if not isinstance(filenames, (list, tuple)):
                    filenames = [filenames] * len(count_per_system)
                for system_index, n_probe in enumerate(count_per_system):
                    if n_probe <= 0:
                        continue
                    pdb_id = pdb_id_from_filename(filenames[system_index])
                    mask = valid[system_index, :n_probe]
                    target_i = target[system_index, :n_probe]
                    public_i = public_density[system_index, :n_probe]
                    update_accumulator(partitions["all"], public_i, target_i, mask)
                    update_accumulator(
                        partitions["lt_0p1"],
                        public_i,
                        target_i,
                        mask & (target_i < 0.1),
                    )
                    update_accumulator(
                        partitions["ge_0p1"],
                        public_i,
                        target_i,
                        mask & (target_i >= 0.1),
                    )
                    one = {"abs_error": 0.0, "square_error": 0.0, "reference": 0.0, "points": 0}
                    update_accumulator(one, public_i, target_i, mask)
                    summary = finalize(one)
                    per_system.append(
                        {
                            "pdb_id": pdb_id,
                            "filename": str(filenames[system_index]),
                            "nmape_percent": summary["nmape_percent"],
                            "mae": summary["mae"],
                            "rmse": summary["rmse"],
                            "points": summary["points"],
                        }
                    )
                    processed += 1

    prefix = Path(args.output_prefix).resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "evaluated_at": utc_now(),
        "config": relpath_to_project(args.config),
        "checkpoint": relpath_to_project(args.checkpoint),
        "split": args.split,
        "systems": processed,
        "metrics": {
            "current_public": {
                name: finalize(partitions[name]) for name in PARTITIONS
            }
        },
    }
    atomic_json(prefix.with_suffix(".json"), result)
    with prefix.with_suffix(".systems.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["pdb_id", "filename", "nmape_percent", "mae", "rmse", "points"],
        )
        writer.writeheader()
        writer.writerows(per_system)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
