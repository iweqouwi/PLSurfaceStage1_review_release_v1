#!/usr/bin/env python3
"""Verify the nine frozen runs behind Extended Data Table 4."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
VARIANTS = ("full", "potential_only", "qm_only")
SEEDS = (42, 2026, 3407)
PARTS = ("all", "lt_0p1", "ge_0p1")
EXPECTED_POINTS = {
    "all": 67_187_568,
    "lt_0p1": 50_537_480,
    "ge_0p1": 16_650_088,
}
EXPECTED_ROUNDED = {
    "full": {
        "all": (0.3188, 0.0157),
        "lt_0p1": (0.6791, 0.0269),
        "ge_0p1": (0.2958, 0.0157),
    },
    "potential_only": {
        "all": (0.3194, 0.0020),
        "lt_0p1": (0.7616, 0.0036),
        "ge_0p1": (0.2912, 0.0023),
    },
    "qm_only": {
        "all": (0.3917, 0.0187),
        "lt_0p1": (1.0822, 0.0213),
        "ge_0p1": (0.3475, 0.0185),
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=EXPERIMENT / "evaluation" / "best_checkpoint_test",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=EXPERIMENT / "evaluation" / "extended_data_table_4_audit.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_manifest = json.loads(
        (ROOT / "metadata" / "checkpoint_manifest.json").read_text(encoding="utf-8")
    )
    declared_hashes = {
        item["release_path"]: item["sha256"]
        for item in checkpoint_manifest["checkpoints"]
    }
    records: dict[str, dict[str, dict]] = {variant: {} for variant in VARIANTS}
    values = {
        variant: {part: [] for part in PARTS}
        for variant in VARIANTS
    }
    for variant in VARIANTS:
        for seed in SEEDS:
            result_path = args.input_dir / f"{variant}_seed{seed}_best_test.json"
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            expected_checkpoint = (
                f"models/extended_data_table_4/{variant}/seed{seed}/checkpoint.pt"
            )
            expected_config = (
                "experiments/painn_physical_embedding_ablation/configs/runs/"
                f"{variant}_seed{seed}.yaml"
            )
            if payload.get("checkpoint") != expected_checkpoint:
                raise RuntimeError(f"{result_path}: wrong checkpoint path")
            if payload.get("config") != expected_config:
                raise RuntimeError(f"{result_path}: wrong config path")
            if payload.get("split") != "test" or int(payload.get("systems", -1)) != 6108:
                raise RuntimeError(f"{result_path}: wrong split/system count")
            checkpoint_path = ROOT / expected_checkpoint
            expected_hash = declared_hashes.get(expected_checkpoint)
            actual_hash = sha256(checkpoint_path)
            if expected_hash is None or actual_hash != expected_hash:
                raise RuntimeError(f"{checkpoint_path}: checkpoint hash mismatch")
            metrics = payload["metrics"]["current_public"]
            per_seed = {}
            for part in PARTS:
                if int(metrics[part]["points"]) != EXPECTED_POINTS[part]:
                    raise RuntimeError(f"{result_path}: wrong {part} point count")
                value = float(metrics[part]["nmape_percent"])
                values[variant][part].append(value)
                per_seed[part] = value
            records[variant][str(seed)] = {
                "result": str(result_path.relative_to(ROOT)),
                "result_sha256": sha256(result_path),
                "checkpoint": expected_checkpoint,
                "checkpoint_sha256": actual_hash,
                "nmape_percent": per_seed,
            }

    summary = {}
    for variant in VARIANTS:
        summary[variant] = {}
        for part in PARTS:
            observed = (
                statistics.mean(values[variant][part]),
                statistics.stdev(values[variant][part]),
            )
            expected = EXPECTED_ROUNDED[variant][part]
            if tuple(round(value, 4) for value in observed) != expected:
                raise RuntimeError(
                    f"paper table mismatch for {variant}/{part}: {observed} != {expected}"
                )
            summary[variant][part] = {
                "values": values[variant][part],
                "mean": observed[0],
                "sample_std": observed[1],
                "paper_rounded": list(expected),
            }
    output = {
        "schema": "plsurface-extended-data-table-4-audit-v1",
        "status": "passed",
        "systems_per_run": 6108,
        "valid_probe_counts": EXPECTED_POINTS,
        "seeds": list(SEEDS),
        "records": records,
        "summary": summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"status": "passed", "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
