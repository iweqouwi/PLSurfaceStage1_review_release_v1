#!/usr/bin/env python3
"""Summarize system-macro AO-PB versus NN-PB field-fidelity results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _bootstrap_mean(values: np.ndarray, draws: int, seed: int) -> dict[str, float]:
    if len(values) == 0:
        return {"mean": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), size=(int(draws), len(values)))].mean(axis=1)
    return {
        "mean": float(np.mean(values)),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
    }


def _mae(predicted: np.ndarray, reference: np.ndarray) -> float:
    """Return the finite paired MAE, rejecting a broken surface artifact."""

    pred = np.asarray(predicted, dtype=np.float64).reshape((-1,))
    ref = np.asarray(reference, dtype=np.float64).reshape((-1,))
    if len(pred) != len(ref):
        raise ValueError("paired surface fields have different lengths")
    valid = np.isfinite(pred) & np.isfinite(ref)
    if not np.all(valid):
        raise ValueError(f"paired surface fields contain {int(np.size(valid) - np.sum(valid))} nonfinite values")
    return float(np.mean(np.abs(pred - ref)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260731)
    args = parser.parse_args()
    root = Path(args.run_dir).expanduser().resolve()
    rows: list[dict[str, object]] = []
    for path in sorted((root / "systems").glob("*/metadata.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        system_id = str(payload["system_id"])
        samples_path = path.parent / "surface_esp_samples.npz"
        if not samples_path.is_file():
            raise FileNotFoundError(f"{system_id}: paired-PB surface samples are missing")
        with np.load(samples_path, allow_pickle=False) as samples:
            required = (
                "phi_ao_free_strict_ao_au",
                "phi_nn_free_strict_nn_au",
                "phi_ao_reaction_pb_au",
                "phi_nn_reaction_pb_au",
            )
            missing = [name for name in required if name not in samples.files]
            if missing:
                raise KeyError(f"{system_id}: surface samples lack {missing}")
            vacuum_mae = _mae(samples["phi_nn_free_strict_nn_au"], samples["phi_ao_free_strict_ao_au"])
            reaction_mae = _mae(samples["phi_nn_reaction_pb_au"], samples["phi_ao_reaction_pb_au"])
        for region, metrics in payload["metrics_nn_vs_ao_pb"].items():
            # The all-surface values are source-level diagnostics.  Region
            # rows remain the primary endpoint because the frozen strict SES
            # defines the core/context benchmark strata.
            if region == "all":
                region_vacuum_mae = vacuum_mae
                region_reaction_mae = reaction_mae
            else:
                with np.load(samples_path, allow_pickle=False) as samples:
                    core = np.asarray(samples["is_core_5A"], dtype=bool)
                    context = np.asarray(samples["is_context_8A"], dtype=bool) & ~core
                    mask = core if region == "core_le_5A" else context
                    region_vacuum_mae = _mae(
                        samples["phi_nn_free_strict_nn_au"][mask], samples["phi_ao_free_strict_ao_au"][mask]
                    )
                    region_reaction_mae = _mae(
                        samples["phi_nn_reaction_pb_au"][mask], samples["phi_ao_reaction_pb_au"][mask]
                    )
            rows.append(
                {
                    "system_id": system_id,
                    "region": region,
                    "mae_au": metrics["mae_au"],
                    "rmse_au": metrics["rmse_au"],
                    "p95_abs_au": metrics["p95_abs_au"],
                    "bias_au": metrics["bias_au"],
                    "pearson_r": metrics["pearson_r"],
                    "spearman_rho": metrics["spearman_rho"],
                    "sign_agreement": metrics["sign_agreement"],
                    "vacuum_strict_mae_au": region_vacuum_mae,
                    "reaction_pb_mae_au": region_reaction_mae,
                    "solvation_minus_vacuum_mae_au": metrics["mae_au"] - region_vacuum_mae,
                    "ao_fmm_vacuum_mae_au": payload["reaction_source_audit"]["ao_becke_fmm_vs_strict_ao_vacuum"]["mae_au"],
                    "nn_fmm_vacuum_mae_au": payload["reaction_source_audit"]["nn_becke_fmm_vs_strict_nn_vacuum"]["mae_au"],
                }
            )
    if not rows:
        raise FileNotFoundError(f"no completed paired-PB system metadata below {root / 'systems'}")
    fields = list(rows[0])
    with (root / "system_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary: dict[str, object] = {"system_count": len({str(row['system_id']) for row in rows}), "regions": {}}
    for region in sorted({str(row["region"]) for row in rows}):
        selected = [row for row in rows if row["region"] == region]
        region_summary: dict[str, object] = {"system_count": len(selected)}
        for metric in (
            "mae_au",
            "rmse_au",
            "p95_abs_au",
            "bias_au",
            "pearson_r",
            "spearman_rho",
            "sign_agreement",
            "vacuum_strict_mae_au",
            "reaction_pb_mae_au",
            "solvation_minus_vacuum_mae_au",
            "ao_fmm_vacuum_mae_au",
            "nn_fmm_vacuum_mae_au",
        ):
            region_summary[metric] = _bootstrap_mean(
                np.asarray([float(row[metric]) for row in selected]), args.bootstrap_draws, args.seed
            )
        summary["regions"][region] = region_summary
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
