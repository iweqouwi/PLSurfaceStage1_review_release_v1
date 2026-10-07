#!/usr/bin/env python3
"""Merge completed gradient/NCI shard outputs from ``evaluate_grad_nci.py``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.common import atomic_json_shard
from benchmark.metrics import (
    empty_bundle,
    finalize_bundle,
    keep_top,
    merge_bundle,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shards = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    if any(item.get("status") != "complete" for item in shards):
        raise RuntimeError("all shards must have status=complete")
    reference = shards[0]
    identity_keys = (
        "schema", "mode", "config", "checkpoint", "checkpoint_sha256",
        "color_head_checkpoint", "color_head_checkpoint_sha256", "split_file",
        "split_sha256", "data_root", "partition", "num_shards", "micro_batch",
        "probes_per_system", "sampling_seed",
    )
    for shard in shards[1:]:
        for key in identity_keys:
            if shard.get(key) != reference.get(key):
                raise RuntimeError(f"shard identity mismatch for {key}")
    ranks = sorted(int(item["shard_rank"]) for item in shards)
    expected_ranks = list(range(int(reference["num_shards"])))
    if ranks != expected_ranks:
        raise RuntimeError(f"expected shard ranks {expected_ranks}, got {ranks}")
    assigned = [int(index) for item in shards for index in item["assigned_dataset_indices"]]
    completed = [int(index) for item in shards for index in item["completed_dataset_indices"]]
    if sorted(assigned) != sorted(completed) or len(set(completed)) != len(completed):
        raise RuntimeError("completed indices are not an exact disjoint cover of assigned indices")
    bundle = empty_bundle()
    summaries = []
    top_raw = []
    top_error = []
    anomalies = []
    for shard in shards:
        merge_bundle(bundle, shard["raw_accumulators"])
        summaries.extend(shard["system_summaries"])
        top_raw.extend(shard["top_raw_log_rho"])
        top_error.extend(shard["top_absolute_density_error"])
        anomalies.extend(shard.get("raw_anomalies", []))
    summaries.sort(key=lambda item: int(item["dataset_index"]))
    payload = {
        "schema": "qmfield-zero-shot-merged-v1",
        "mode": reference.get("mode", "grad_nci"),
        "status": "complete",
        "partition": reference["partition"],
        "config": reference["config"],
        "checkpoint": reference["checkpoint"],
        "checkpoint_sha256": reference["checkpoint_sha256"],
        "checkpoint_metadata": reference.get("checkpoint_metadata", {}),
        "color_head_checkpoint": reference.get("color_head_checkpoint"),
        "color_head_checkpoint_sha256": reference.get("color_head_checkpoint_sha256"),
        "split_file": reference["split_file"],
        "split_sha256": reference["split_sha256"],
        "data_root": reference["data_root"],
        "systems": len(completed),
        "total_wall_seconds_across_shards": sum(float(item["elapsed_seconds"]) for item in shards),
        "max_shard_wall_seconds": max(float(item["elapsed_seconds"]) for item in shards),
        "raw_accumulators": bundle,
        "metrics": finalize_bundle(bundle),
        "system_summaries": summaries,
        "top_raw_log_rho": keep_top(top_raw),
        "top_absolute_density_error": keep_top(top_error),
        "raw_anomalies": anomalies,
        "source_shards": [str(path.resolve()) for path in args.inputs],
        "source_density_cache_dirs": [
            str(item["density_cache"])
            for item in shards
            if item.get("density_cache") is not None
        ],
    }
    atomic_json_shard(args.output.resolve(), payload)
    print(
        json.dumps(
            {
                "partition": payload["partition"],
                "systems": payload["systems"],
                "metrics": payload["metrics"],
            },
            indent=2,
            allow_nan=True,
        )
    )


if __name__ == "__main__":
    main()
