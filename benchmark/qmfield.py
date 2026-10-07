"""QMField-system loading, stable sampling and per-system gradient/NCI evaluation.

This module contains the model-agnostic machinery of the gradient/NCI
evaluator (``evaluate_grad_nci.py``): partition resolution over
``DensityData``, deterministic probe sampling, micro-batch slicing, nearest
atom metadata and the per-system autograd scoring pass (public-density
gradients plus the learned NCI sign head).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from deepdft_dataset.samplers.adaptive_qm_field import ID_TO_REGION

from src.data.collate import collate_list_of_dicts
from src.data.graph_construction import GraphConstructor
from src.data.layer import pad_and_stack
from src.models.loss import QMFieldMultiTaskLoss

from benchmark.cache import cache_fields
from benchmark.common import pdb_id_from_system, sha256, to_device
from benchmark.metrics import (
    ELEMENT_NAMES,
    NEAR_CORE_BINS,
    NEAR_CORE_ELEMENTS,
    anomaly_records,
    empty_accumulator,
    empty_bundle,
    finalize,
    keep_top,
    top_records,
    update_all_metrics,
    update_density_raw,
)


def stable_indices(total: int, size: int, seed: int, system: str) -> np.ndarray:
    if size <= 0 or size >= total:
        return np.arange(total, dtype=np.int64)
    material = f"{seed}:{system}:{total}".encode("utf-8")
    system_seed = int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "little")
    selected = np.random.default_rng(system_seed).choice(total, size=size, replace=False)
    selected.sort()
    return selected.astype(np.int64, copy=False)


def select_partition(
    dataset: Any,
    split_path: Path | None,
    partition: str,
    max_systems: int = 0,
) -> tuple[list[int], list[str], list[str], str | None, str | None]:
    """Resolve dataset indices, system names and PDB IDs for one partition."""
    if split_path is None:
        partition_indices = list(range(len(dataset)))
        split_file_identity = None
        split_sha256_identity = None
    else:
        split = json.loads(split_path.read_text(encoding="utf-8"))
        partition_indices = [int(value) for value in split[partition]]
        split_file_identity = str(split_path)
        split_sha256_identity = sha256(split_path)
    if max_systems > 0:
        partition_indices = partition_indices[:max_systems]
    member_list = getattr(getattr(dataset, "data", None), "member_list", None)
    if member_list is None:
        selected_systems = [
            str(dataset[index]["metadata"]["filename"])
            for index in partition_indices
        ]
    else:
        selected_systems = [str(member_list[index]) for index in partition_indices]
    selected_pdb_ids = [pdb_id_from_system(system) for system in selected_systems]
    if len(set(selected_systems)) != len(selected_systems):
        raise RuntimeError("selected partition contains duplicate system names")
    if len(set(selected_pdb_ids)) != len(selected_pdb_ids):
        raise RuntimeError("selected partition contains duplicate four-character PDB IDs")
    return (
        partition_indices,
        selected_systems,
        selected_pdb_ids,
        split_file_identity,
        split_sha256_identity,
    )


def subset_probe_data(data: dict, indices: np.ndarray) -> dict:
    out = dict(data)
    total = len(data["probe_xyz"])
    for key, value in data.items():
        if key.startswith("probe_") and isinstance(value, np.ndarray) and len(value) == total:
            out[key] = value[indices]
    out["metadata"] = dict(data.get("metadata", {}))
    return out


def slice_probe_batch(batch: dict, start: int, end: int) -> dict:
    sliced = dict(batch)
    width = max(0, int(end) - int(start))
    old_num_probes = batch["num_probes"]
    sliced["num_probes"] = (old_num_probes - int(start)).clamp(min=0, max=width)
    for key in (
        "probe_xyz", "probe_target", "probe_grad", "probe_grad_mask",
        "probe_lambda2", "probe_hessian_mask", "probe_sl2rho", "probe_rdg",
        "probe_rdg_mask", "probe_region_id", "probe_region_membership",
        "probe_supervision_weight",
    ):
        if key in batch:
            sliced[key] = batch[key][:, start:end, ...]
    edge_list = []
    displacement_list = []
    edge_counts = []
    for batch_index in range(batch["probe_edges"].shape[0]):
        edge_count = int(batch["num_probe_edges"][batch_index].item())
        probe_count = int(old_num_probes[batch_index].item())
        edges = batch["probe_edges"][batch_index, :edge_count]
        displacement = batch["probe_edges_displacement"][batch_index, :edge_count]
        destination = edges[:, 1]
        keep = (destination >= start) & (destination < end) & (destination < probe_count)
        kept_edges = edges[keep].clone()
        if kept_edges.numel():
            kept_edges[:, 1] -= int(start)
        edge_list.append(kept_edges)
        displacement_list.append(displacement[keep])
        edge_counts.append(torch.tensor(kept_edges.shape[0], device=edges.device))
    sliced["probe_edges"] = pad_and_stack(edge_list)
    sliced["probe_edges_displacement"] = pad_and_stack(displacement_list)
    sliced["num_probe_edges"] = torch.stack(edge_counts)
    return sliced


def load_nearest_metadata(data: dict, selected: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    metadata = data["metadata"]
    with h5py.File(metadata["source_h5"], "r") as handle:
        group = handle[metadata["filename"]]
        nearest = [group["points/nearest_atom_index"][:].astype(np.int64)]
        norm = [group["points/nearest_norm_vdw"][:].astype(np.float64)]
        source = [np.zeros(len(nearest[0]), dtype=np.int8)]
        dense = group.get("nci_dense")
        if dense is not None and bool(dense.attrs.get("complete", False)):
            dense_nearest = dense["points/nearest_atom_index"][:].astype(np.int64)
            nearest.append(dense_nearest)
            norm.append(dense["points/nearest_norm_vdw"][:].astype(np.float64))
            source.append(np.ones(len(dense_nearest), dtype=np.int8))
    nearest_index = np.concatenate(nearest)[selected]
    nearest_z = np.asarray(data["qm_numbers"], dtype=np.int64)[nearest_index]
    return nearest_z, np.concatenate(norm)[selected], np.concatenate(source)[selected]


def evaluate_system(
    model: torch.nn.Module,
    bound: QMFieldMultiTaskLoss,
    graph_constructor: GraphConstructor,
    data: dict,
    device: torch.device,
    micro_batch: int,
    probes_per_system: int,
    sampling_seed: int,
    cache_density: bool,
) -> tuple[dict, dict, list[dict], list[dict], list[dict], dict[str, np.ndarray] | None]:
    system = data["metadata"]["filename"]
    selected = stable_indices(len(data["probe_xyz"]), probes_per_system, sampling_seed, system)
    nearest_z, nearest_norm, source = load_nearest_metadata(data, selected)
    graph = graph_constructor(subset_probe_data(data, selected))
    full_batch_cpu = collate_list_of_dicts([graph], pin_memory=False)
    total = int(full_batch_cpu["num_probes"][0].item())
    ranges = [(start, min(start + micro_batch, total)) for start in range(0, total, micro_batch)]
    atom_batch = to_device(slice_probe_batch(full_batch_cpu, *ranges[0]), device)
    with torch.no_grad():
        atom_scalar, atom_vector = model.atom_model(atom_batch)
        atom_scalar = [value.detach() for value in atom_scalar]
        if atom_vector is not None:
            atom_vector = [value.detach() for value in atom_vector]
    del atom_batch

    bundle = empty_bundle()
    system_acc = empty_accumulator()
    raw_top: list[dict] = []
    error_top: list[dict] = []
    anomalies: list[dict] = []
    cache_chunks: dict[str, list[np.ndarray]] | None = None
    if cache_density:
        cache_chunks = {field: [] for field in cache_fields()}
    tau = float(bound.lambda2_tanh_tau)
    for start, end in ranges:
        batch = to_device(slice_probe_batch(full_batch_cpu, start, end), device)
        probe_xyz = batch["probe_xyz"].detach().requires_grad_(True)
        batch["probe_xyz"] = probe_xyz
        with torch.enable_grad():
            output = model.probe_model(batch, atom_scalar, atom_vector, compute_color=True)
            routed_log = output["log_rho"][0, : end - start]
            raw_tensor = output.get("raw_log_rho_nn", output["log_rho"])[0, : end - start]
            public = output.get("public_rho")
            if public is None:
                pred_tensor = torch.exp(bound.bound_log_rho(routed_log))
            else:
                pred_tensor = public[0, : end - start]
            # Differentiate the public field itself. This preserves the router's
            # physical core, C2 transition, and exact legacy-bound outer field.
            pred_grad = torch.autograd.grad(
                pred_tensor.sum(), probe_xyz, create_graph=False
            )[0][0, : end - start] * bound.BOHR_TO_ANG
        pred_grad_norm = torch.linalg.vector_norm(pred_grad, dim=-1)
        sign_logit = output.get("sign_logit")
        if sign_logit is None:
            raise RuntimeError("checkpoint/model did not return sign_logit with compute_color=True")
        values = {
            "raw": raw_tensor.detach().float().cpu().numpy().astype(np.float64),
            "pred": pred_tensor.detach().float().cpu().numpy().astype(np.float64),
            "target": batch["probe_target"][0, : end - start].detach().float().cpu().numpy().astype(np.float64),
            "pred_grad": pred_grad.detach().float().cpu().numpy().astype(np.float64),
            "pred_grad_norm": pred_grad_norm.detach().float().cpu().numpy().astype(np.float64),
            "target_grad": batch["probe_grad"][0, : end - start].detach().float().cpu().numpy().astype(np.float64),
            "grad_mask": batch["probe_grad_mask"][0, : end - start].detach().cpu().numpy().astype(bool),
            "pred_sign": (sign_logit[0, : end - start].detach().float().cpu().numpy() >= 0.0),
            "target_lambda2": batch["probe_lambda2"][0, : end - start].detach().float().cpu().numpy().astype(np.float64),
            "hessian_mask": batch["probe_hessian_mask"][0, : end - start].detach().cpu().numpy().astype(bool),
            "target_rdg": batch["probe_rdg"][0, : end - start].detach().float().cpu().numpy().astype(np.float64),
            "rdg_mask": batch["probe_rdg_mask"][0, : end - start].detach().cpu().numpy().astype(bool),
        }
        density_mask = bound.density_valid_mask(batch["probe_target"], batch)[
            0, : end - start
        ].detach().cpu().numpy().astype(bool)
        metadata = {
            "nearest_z": nearest_z[start:end],
            "nearest_norm": nearest_norm[start:end],
            "source": source[start:end],
            "region_id": batch["probe_region_id"][0, : end - start].detach().cpu().numpy().astype(np.int64),
        }
        if cache_chunks is not None:
            cache_chunks["density_prediction"].append(values["pred"].astype(np.float32, copy=False))
            cache_chunks["selected_probe_index"].append(selected[start:end].astype(np.int64, copy=False))
            cache_chunks["raw_log_rho"].append(values["raw"].astype(np.float32, copy=False))
            cache_chunks["density_target"].append(values["target"].astype(np.float32, copy=False))
            cache_chunks["density_valid_mask"].append(density_mask.astype(np.uint8, copy=False))
            cache_chunks["density_gradient_prediction"].append(values["pred_grad"].astype(np.float32, copy=False))
            cache_chunks["density_gradient_target"].append(values["target_grad"].astype(np.float32, copy=False))
            cache_chunks["density_gradient_mask"].append(values["grad_mask"].astype(np.uint8, copy=False))
            cache_chunks["nci_sign_prediction"].append(values["pred_sign"].astype(np.uint8, copy=False))
            cache_chunks["nci_lambda2_target"].append(values["target_lambda2"].astype(np.float32, copy=False))
            cache_chunks["nci_hessian_mask"].append(values["hessian_mask"].astype(np.uint8, copy=False))
            cache_chunks["nci_rdg_target"].append(values["target_rdg"].astype(np.float32, copy=False))
            cache_chunks["nci_rdg_mask"].append(values["rdg_mask"].astype(np.uint8, copy=False))
            cache_chunks["probe_region_id"].append(metadata["region_id"].astype(np.int16, copy=False))
            cache_chunks["nearest_atomic_number"].append(metadata["nearest_z"].astype(np.int16, copy=False))
            cache_chunks["nearest_norm_vdw"].append(metadata["nearest_norm"].astype(np.float32, copy=False))
            cache_chunks["probe_source"].append(metadata["source"].astype(np.int8, copy=False))
        # Match training/model selection: the production iodine add-back is a
        # 53-electron field and must not be scored against 25-electron ECP
        # labels inside its non-identity gate.
        all_mask = density_mask
        update_all_metrics(bundle["global"], values, all_mask, tau, full=True)
        update_all_metrics(system_acc, values, all_mask, tau, full=True)
        update_density_raw(
            bundle["rho_lt_0p1"], values["raw"], values["pred"], values["target"],
            density_mask & (values["target"] < 0.1),
        )
        update_density_raw(
            bundle["rho_gt_0p1"], values["raw"], values["pred"], values["target"],
            density_mask & (values["target"] > 0.1),
        )
        for region_id in sorted(ID_TO_REGION):
            update_all_metrics(
                bundle["by_region"][str(region_id)], values,
                metadata["region_id"] == region_id, tau, full=True,
            )
        update_all_metrics(bundle["by_source"]["base"], values, metadata["source"] == 0, tau, full=True)
        update_all_metrics(bundle["by_source"]["nci_dense"], values, metadata["source"] == 1, tau, full=True)
        for element in NEAR_CORE_ELEMENTS:
            for low, high, name in NEAR_CORE_BINS:
                mask = (
                    density_mask
                    & (metadata["nearest_z"] == element)
                    & (metadata["nearest_norm"] >= low)
                    & (metadata["nearest_norm"] < high)
                )
                update_density_raw(
                    bundle["near_core"][f"{ELEMENT_NAMES[element]}@{name}"],
                    values["raw"], values["pred"], values["target"], mask,
                )
        raw_top = keep_top(raw_top + top_records(values, metadata, system, start, "raw"))
        error_top = keep_top(error_top + top_records(values, metadata, system, start, "error"))
        anomalies.extend(anomaly_records(values, metadata, system, start))
        del batch, probe_xyz, output, routed_log, raw_tensor, pred_tensor, pred_grad, pred_grad_norm, sign_logit
    del graph, full_batch_cpu, atom_scalar, atom_vector
    torch.cuda.empty_cache()
    system_summary = {
        "system": system,
        "dataset_index": int(data["metadata"].get("dataset_index", -1)),
        "selected_probes": int(total),
        "metrics": finalize(system_acc),
    }
    cache_payload = (
        {key: np.concatenate(chunks) for key, chunks in cache_chunks.items()}
        if cache_chunks is not None
        else None
    )
    return bundle, system_summary, raw_top, error_top, anomalies, cache_payload
