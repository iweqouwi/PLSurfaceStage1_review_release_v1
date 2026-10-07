#!/usr/bin/env python3
"""Validate and merge rank manifests for one controlled-shell partition."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rank_payloads = [json.loads(path.read_text()) for path in args.input_json]
    rank_payloads.sort(key=lambda payload: int(payload["rank"]))
    world_size = int(rank_payloads[0]["world_size"])
    ranks = [int(payload["rank"]) for payload in rank_payloads]
    if ranks != list(range(world_size)):
        raise ValueError(f"rank coverage mismatch: {ranks} != {list(range(world_size))}")
    for key in (
        "partition",
        "world_size",
        "seed",
        "directions",
        "radial_plan",
        "center_manifest",
    ):
        values = [payload[key] for payload in rank_payloads]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"rank metadata mismatch for {key}: {values}")

    records = sorted(
        (record for payload in rank_payloads for record in payload["records"]),
        key=lambda record: (int(record["dataset_index"]), record["system_id"]),
    )
    failures = [failure for payload in rank_payloads for failure in payload["failures"]]
    seen = set()
    centers = Counter()
    points = Counter()
    for record in records:
        key = (int(record["dataset_index"]), record["system_id"])
        if key in seen:
            raise RuntimeError(f"duplicate system record {key}")
        seen.add(key)
        npz_path = Path(record["npz"])
        if not npz_path.is_file():
            raise FileNotFoundError(npz_path)
        with np.load(npz_path) as shell:
            lengths = {
                len(shell[name]) for name in (
                    "probe_xyz", "probe_target", "probe_grad_target", "element",
                    "atom_index", "center_id", "center_xyz", "r_norm_nominal",
                    "r_norm", "radius_angs", "direction_id", "selection_reasons",
                    "forced_anomaly_center", "pdb_group",
                )
            }
            if lengths != {int(record["points"])}:
                raise RuntimeError(f"array length mismatch in {npz_path}: {lengths}")
            for element in np.unique(shell["element"]):
                element = int(element)
                points[element] += int(np.sum(shell["element"] == element))
        for center in record["centers"]:
            centers[int(center["element"])] += 1

    center_manifest = json.loads(Path(rank_payloads[0]["center_manifest"]).read_text())
    partition = rank_payloads[0]["partition"]
    partition_payload = center_manifest["partitions"][partition]
    expected = partition_payload.get("counts_by_element", partition_payload.get("counts"))
    if expected is None:
        raise KeyError("center manifest partition needs counts_by_element")
    mismatched = {
        z: {"actual": centers[int(z)], "expected": int(count)}
        for z, count in expected.items() if centers[int(z)] != int(count)
    }
    if failures or mismatched:
        raise RuntimeError(f"incomplete generation: failures={len(failures)} centers={mismatched}")

    payload = {
        "schema": "qmfield-controlled-near-core-shell-manifest-v1",
        "partition": partition,
        "center_manifest": rank_payloads[0]["center_manifest"],
        "seed": rank_payloads[0]["seed"],
        "directions": rank_payloads[0]["directions"],
        "radial_plan": rank_payloads[0]["radial_plan"],
        "systems": len(records),
        "centers_by_element": {str(z): int(count) for z, count in sorted(centers.items())},
        "points_by_element": {str(z): int(count) for z, count in sorted(points.items())},
        "total_points": sum(int(record["points"]) for record in records),
        "generation_elapsed_seconds_sum": sum(float(payload["elapsed_seconds"]) for payload in rank_payloads),
        "records": records,
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: value for key, value in payload.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
