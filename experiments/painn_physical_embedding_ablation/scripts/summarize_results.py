"""Aggregate per-seed test evaluations and PDB-paired bootstrap intervals.

Reads the cached ``*_best_test.json`` results (plus their optional
``*.systems.csv`` sidecars) and reports mean ± sample standard deviation
(ddof=1) per variant over the three seeds, plus paired bootstrap 95% CIs of
the per-system NMAPE difference between ``full`` and each other variant.

Usage:
    python experiments/painn_physical_embedding_ablation/scripts/summarize_results.py
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import EXPERIMENT_ROOT, atomic_json, utc_now


def variant_and_seed(path: Path) -> tuple[str | None, int | None]:
    """Parse ``<variant>_seed<seed>`` from a config filename, else (None, None)."""
    stem = path.stem
    if "_seed" not in stem:
        return None, None
    variant, seed_text = stem.rsplit("_seed", 1)
    return variant, int(seed_text)


def read_record(json_path: Path) -> dict:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if "config" not in payload or "metrics" not in payload:
        raise ValueError(f"not an evaluation result: {json_path}")
    config_name = Path(payload["config"]).stem
    variant, seed = variant_and_seed(Path(payload["config"]))
    if variant is None:
        variant = config_name
        seed = 0
    systems = []
    systems_path = json_path.with_suffix(".systems.csv")
    if systems_path.exists():
        with systems_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                row["nmape_percent"] = float(row["nmape_percent"])
                systems.append(row)
    return {
        "variant": variant,
        "seed": int(seed),
        "checkpoint_label": json_path.parent.name,
        "result": payload,
        "systems": systems,
        "path": str(json_path),
    }


def paired_bootstrap(full: list[dict], other: list[dict], draws: int, rng) -> dict:
    left = {row["pdb_id"]: row["nmape_percent"] for row in full if math.isfinite(row["nmape_percent"])}
    right = {row["pdb_id"]: row["nmape_percent"] for row in other if math.isfinite(row["nmape_percent"])}
    common = sorted(set(left) & set(right))
    if not common:
        return {"pdb_count": 0, "mean_delta": math.nan, "ci95": [math.nan, math.nan]}
    differences = np.asarray([left[pdb] - right[pdb] for pdb in common], dtype=float)
    indices = rng.integers(0, len(differences), size=(draws, len(differences)))
    samples = differences[indices].mean(axis=1)
    return {
        "pdb_count": len(common),
        "mean_delta": float(differences.mean()),
        "ci95": [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--glob",
        dest="pattern",
        default=str(EXPERIMENT_ROOT / "evaluation" / "best_checkpoint_test" / "*.json"),
    )
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument(
        "--output",
        default=str(EXPERIMENT_ROOT / "evaluation" / "summary.json"),
    )
    args = parser.parse_args()
    records = [
        read_record(Path(path))
        for path in glob.glob(args.pattern, recursive=True)
        if not path.endswith("summary.json")
    ]
    grouped = defaultdict(list)
    for record in records:
        metrics = record["result"]["metrics"]["current_public"]
        grouped[(record["variant"], record["checkpoint_label"])].append(
            metrics["all"]["nmape_percent"]
        )
    aggregate = {
        f"{variant}:{label}": {
            "n": len(values),
            "mean_nmape_percent": float(np.mean(values)),
            "sd_nmape_percent": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        }
        for (variant, label), values in grouped.items()
    }
    by_seed = defaultdict(dict)
    for record in records:
        if not record["systems"]:
            continue
        by_seed[(record["seed"], record["checkpoint_label"])][record["variant"]] = record
    rng = np.random.default_rng(42)
    paired = {}
    for (seed, label), variants in by_seed.items():
        if "full" not in variants:
            continue
        for other_name in ("qm_only", "potential_only"):
            if other_name not in variants:
                continue
            paired[f"seed{seed}:{label}:full_minus_{other_name}"] = paired_bootstrap(
                variants["full"]["systems"],
                variants[other_name]["systems"],
                args.bootstrap_draws,
                rng,
            )
    result = {
        "summarized_at": utc_now(),
        "records": [record["path"] for record in records],
        "seed_summary": aggregate,
        "pdb_paired_bootstrap": paired,
    }
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
