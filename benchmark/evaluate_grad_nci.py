#!/usr/bin/env python3
"""Evaluate an optional gradient/NCI release role on one fixed QMField partition.

The metric definitions match ``Trainer._valid_epoch``.  The script reports
global, base-vs-NCI-dense, six sampling regions, and all-element near-core
stability.  The public density is the physics router public field, which is
differentiated with respect to probe coordinates; the learned NCI sign head is
scored against the reference :math:`\\lambda_2` sign.  Raw neural log-density
sentinels remain diagnostic only, so numerical bounding cannot hide
instability.

A color-head-only checkpoint may be composed onto the density checkpoint with
``--color-head-checkpoint``; the overlay accepts exactly the
``probe_readout.head_color.*`` tensors.

This is the single canonical interface for optional gradient/NCI testing.  The
release catalog binds the wB97X-D4 and TIP3P suites to PaiNN color-head
checkpoints and the r2SCAN-3c suite to its complete ChargeE3Net checkpoint.
Density-only testing always goes through ``evaluate_density.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.data.dataset import DensityData
from src.data.graph_construction import GraphConstructor
from src.train_qmmm import build_model, load_config_file, prepare_training_config

from benchmark.cache import cache_has_system, initialize_npy_cache, write_system_cache
from benchmark.common import atomic_json_shard, sha256
from benchmark.metrics import empty_bundle, finalize, finalize_bundle, keep_top, merge_bundle
from benchmark.model_loading import is_cuda_oom, load_state_with_color_head, make_bound
from benchmark.qmfield import evaluate_system, select_partition


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--color-head-checkpoint",
        type=Path,
        default=None,
        help="optional color-head-only checkpoint (probe_readout.head_color.* tensors) composed onto the density checkpoint",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="optional split manifest; omit for an already-filtered single HDF5",
    )
    parser.add_argument("--partition", choices=["train", "validation", "test"], required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="per-PDB NPY cache root; one typed NPY per field under <cache>/<field>/<pdb_id>.npy",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="override config data_root with an already-filtered HDF5",
    )
    parser.add_argument("--micro-batch", type=int, default=2000)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--max-systems", type=int, default=0)
    parser.add_argument("--probes-per-system", type=int, default=0, help="0 evaluates all probes")
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_shards <= 0 or not (0 <= args.shard_rank < args.num_shards):
        raise ValueError("require num_shards > 0 and 0 <= shard_rank < num_shards")
    if args.micro_batch <= 0:
        raise ValueError("micro_batch must be positive")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    torch.set_num_threads(1)
    torch.cuda.set_device(args.gpu_id)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(f"cuda:{args.gpu_id}")
    config_path = args.config.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    color_head_path = args.color_head_checkpoint.expanduser().resolve() if args.color_head_checkpoint else None
    split_path = args.split_file.expanduser().resolve() if args.split_file is not None else None
    output_path = args.output.expanduser().resolve()
    cache_path = args.cache.expanduser().resolve() if args.cache is not None else None
    # A frozen HDF5 passed on the command line is the authoritative data root.
    # Give the portable config loader a harmless value for its data placeholder
    # before the explicit path below replaces config[data][data_root].
    if args.data_root is not None:
        os.environ.setdefault(
            "PLSURFACE_DATA_ROOT",
            str(args.data_root.expanduser().resolve().parent),
        )
    cfg = prepare_training_config(load_config_file(config_path))
    if args.data_root is not None:
        cfg["data"]["data_root"] = str(args.data_root.expanduser().resolve())
    cfg_data_root = Path(cfg["data"]["data_root"]).expanduser().resolve()
    dataset = DensityData(cfg_data_root)
    (
        partition_indices,
        selected_systems,
        _selected_pdb_ids,
        split_file_identity,
        split_sha256_identity,
    ) = select_partition(dataset, split_path, args.partition, args.max_systems)
    jobs = partition_indices[args.shard_rank :: args.num_shards]
    identity = {
        "schema": "qmfield-physics-routed-zero-shot-shard-v1",
        "mode": "grad_nci",
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "color_head_checkpoint": str(color_head_path) if color_head_path else None,
        "color_head_checkpoint_sha256": sha256(color_head_path) if color_head_path else None,
        "split_file": split_file_identity,
        "split_sha256": split_sha256_identity,
        "data_root": str(cfg_data_root),
        "partition": args.partition,
        "num_shards": args.num_shards,
        "shard_rank": args.shard_rank,
        "micro_batch": args.micro_batch,
        "probes_per_system": args.probes_per_system,
        "sampling_seed": args.sampling_seed,
    }
    progress = {
        **identity,
        "status": "running",
        "gpu_id": args.gpu_id,
        "assigned_dataset_indices": jobs,
        "completed_dataset_indices": [],
        "raw_accumulators": empty_bundle(),
        "system_summaries": [],
        "top_raw_log_rho": [],
        "top_absolute_density_error": [],
        "raw_anomalies": [],
        "elapsed_seconds": 0.0,
    }
    if cache_path is not None:
        progress["density_cache"] = str(cache_path)
    if args.resume and output_path.exists():
        prior = json.loads(output_path.read_text(encoding="utf-8"))
        for key, value in identity.items():
            if prior.get(key) != value:
                raise RuntimeError(f"resume identity mismatch for {key}: {prior.get(key)!r} != {value!r}")
        progress = prior
        progress["status"] = "running"
        progress.setdefault("raw_anomalies", [])
        if cache_path is not None and progress.get("density_cache") != str(cache_path):
            raise RuntimeError("resume density cache path mismatch")

    if cache_path is not None:
        initialize_npy_cache(cache_path)

    graph_constructor = GraphConstructor(cutoff=float(cfg["graph"]["cutoff"]), num_probes=None)
    model = build_model(cfg, cutoff=float(cfg["graph"]["cutoff"]))
    checkpoint_metadata = load_state_with_color_head(model, checkpoint_path, color_head_path)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    bound = make_bound(cfg, device)
    progress["checkpoint_metadata"] = checkpoint_metadata
    progress["density_prediction_contract"] = "ElementPhysicsTrustRouter public_rho; raw_log_rho_nn is diagnostic only"
    progress["autograd_contract"] = "probe-coordinate autograd enabled for gradient metrics; learned NCI sign head scored against reference lambda2"
    completed = set(int(value) for value in progress["completed_dataset_indices"])
    if cache_path is not None:
        system_by_index = dict(zip(partition_indices, selected_systems))
        expected_points = None if args.probes_per_system > 0 else 66_000
        missing_cache = sorted(
            index
            for index in completed
            if not cache_has_system(cache_path, system_by_index[index], expected_points)
        )
        if missing_cache:
            raise RuntimeError(f"resume output lists uncached systems: {missing_cache[:10]}")
    started = time.time()
    prior_elapsed = float(progress.get("elapsed_seconds", 0.0))
    for local_position, dataset_index in enumerate(jobs):
        if dataset_index in completed:
            continue
        system_started = time.time()
        data = dataset[dataset_index]
        data["metadata"]["dataset_index"] = dataset_index
        effective_micro_batch = int(args.micro_batch)
        while True:
            try:
                bundle, summary, raw_top, error_top, anomalies, cache_payload = evaluate_system(
                    model,
                    bound,
                    graph_constructor,
                    data,
                    device,
                    effective_micro_batch,
                    args.probes_per_system,
                    args.sampling_seed,
                    cache_path is not None,
                )
                break
            except RuntimeError as error:
                if not is_cuda_oom(error) or effective_micro_batch <= 1:
                    raise
                retry_micro_batch = max(1, effective_micro_batch // 2)
                print(
                    f"[{args.partition} shard {args.shard_rank}/{args.num_shards}] "
                    f"CUDA OOM for index={dataset_index}; retrying with "
                    f"micro_batch={retry_micro_batch}",
                    flush=True,
                )
                torch.cuda.empty_cache()
                effective_micro_batch = retry_micro_batch
        summary["effective_micro_batch"] = effective_micro_batch
        if cache_path is not None:
            assert cache_payload is not None
            written = write_system_cache(cache_path, summary["system"], cache_payload)
            summary["npy_cache"] = written
        merge_bundle(progress["raw_accumulators"], bundle)
        summary["wall_seconds"] = time.time() - system_started
        progress["system_summaries"].append(summary)
        progress["top_raw_log_rho"] = keep_top(progress["top_raw_log_rho"] + raw_top)
        progress["top_absolute_density_error"] = keep_top(progress["top_absolute_density_error"] + error_top)
        progress["raw_anomalies"].extend(anomalies)
        progress["completed_dataset_indices"].append(dataset_index)
        completed.add(dataset_index)
        progress["elapsed_seconds"] = prior_elapsed + time.time() - started
        progress["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if len(completed) % max(1, args.progress_every) == 0:
            atomic_json_shard(output_path, progress)
        global_now = finalize(progress["raw_accumulators"]["global"])
        print(
            f"[{args.partition} shard {args.shard_rank}/{args.num_shards}] "
            f"{len(completed)}/{len(jobs)} index={dataset_index} system={summary['system']} "
            f"probes={summary['selected_probes']} nmape={global_now['rho_nmape_pct']:.6f}% "
            f"raw_max={global_now['raw_max']} wall={summary['wall_seconds']:.1f}s",
            flush=True,
        )
    progress["status"] = "complete"
    progress["elapsed_seconds"] = prior_elapsed + time.time() - started
    progress["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    progress["metrics"] = finalize_bundle(progress["raw_accumulators"])
    atomic_json_shard(output_path, progress)
    print(
        json.dumps(
            {
                "status": progress["status"],
                "partition": args.partition,
                "shard": f"{args.shard_rank}/{args.num_shards}",
                "systems": len(progress["completed_dataset_indices"]),
                "metrics": progress["metrics"],
            },
            indent=2,
            allow_nan=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
