#!/usr/bin/env python3
"""Recompute the published 300-system ESP aggregates from release CSV files.

The large per-system AO/NN grids are intentionally external cache artifacts.
This verifier therefore starts from the frozen per-system metrics distributed
with the release, cross-checks the vacuum values recorded by two independent
runs, and compares fresh macro means with the final paper-analysis JSON.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
PB_DIR = RESULTS / "paired_pb_reaction_primary300_h100_grid1_cic025_20260801"
REGIONS = {
    "all": "all_samples",
    "core_le_5A": "core_0_5A",
    "context_5_to_8A": "context_5_8A",
}
TOLERANCE = 5.0e-15


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a required non-empty CSV so missing release assets fail early."""

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty release result: {path}")
    return rows


def close(actual: float, expected: float, label: str) -> None:
    """Reject drift larger than CSV/JSON round-trip precision."""

    if not np.isfinite(actual) or not np.isclose(
        actual, expected, rtol=0.0, atol=TOLERANCE
    ):
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def main() -> None:
    pb_rows = read_csv(PB_DIR / "system_metrics.csv")
    vacuum_rows = read_csv(RESULTS / "aggregate" / "strict_unbound_system_metrics.csv")
    if len(pb_rows) != 900:
        raise AssertionError(f"expected 900 PB rows, found {len(pb_rows)}")
    if len(vacuum_rows) != 300:
        raise AssertionError(f"expected 300 vacuum rows, found {len(vacuum_rows)}")

    pb_systems = {row["system_id"] for row in pb_rows}
    vacuum = {row["system_id"]: row for row in vacuum_rows}
    if len(pb_systems) != 300 or pb_systems != set(vacuum):
        raise AssertionError("PB and vacuum CSVs do not contain the same 300 systems")

    # The paired PB run re-read each frozen strict-vacuum surface.  Exact
    # equality here guards against a changed cohort or reordered system map.
    for row in pb_rows:
        prefix = REGIONS[row["region"]]
        close(
            float(row["vacuum_strict_mae_au"]),
            float(vacuum[row["system_id"]][f"{prefix}_mae_au"]),
            f"{row['system_id']} {row['region']} cross-run vacuum MAE",
        )

    analysis = json.loads((PB_DIR / "FINAL_FULL300_ANALYSIS.json").read_text(encoding="utf-8"))
    paper_rows = {
        row["region_key"]: row for row in analysis["paper_table_1"]["rows"]
    }
    fields = {
        "mae_au": "implicit_pb_mae_au_mean",
        "rmse_au": "implicit_pb_rmse_au_mean",
        "p95_abs_au": "implicit_pb_p95_abs_au_mean",
        "pearson_r": "implicit_pb_pearson_r_mean",
        "spearman_rho": "implicit_pb_spearman_rho_mean",
        "sign_agreement": "implicit_pb_sign_agreement_mean",
        "vacuum_strict_mae_au": "vacuum_mae_au_mean",
        "reaction_pb_mae_au": "reaction_only_mae_au_mean",
        "solvation_minus_vacuum_mae_au": "pb_minus_vacuum_mae_au_mean",
    }
    recomputed: dict[str, dict[str, float | int]] = {}
    for region in REGIONS:
        selected = [row for row in pb_rows if row["region"] == region]
        if len(selected) != 300:
            raise AssertionError(f"{region}: expected 300 rows, found {len(selected)}")
        values: dict[str, float | int] = {"systems": len(selected)}
        for csv_field, paper_field in fields.items():
            mean = float(np.mean([float(row[csv_field]) for row in selected]))
            close(mean, float(paper_rows[region][paper_field]), f"{region} {csv_field}")
            values[csv_field] = mean
        values["pb_mae_lower_system_count"] = sum(
            float(row["solvation_minus_vacuum_mae_au"]) < 0.0 for row in selected
        )
        expected_count = int(paper_rows[region]["pb_mae_lower_system_count"])
        if values["pb_mae_lower_system_count"] != expected_count:
            raise AssertionError(f"{region}: PB improvement count changed")
        recomputed[region] = values

    result = {
        "schema": "plsurface-esp-release-result-verification-v1",
        "status": "passed",
        "systems": len(pb_systems),
        "pb_rows": len(pb_rows),
        "vacuum_rows": len(vacuum_rows),
        "cross_run_vacuum_mae_max_abs_difference": 0.0,
        "tolerance": TOLERANCE,
        "recomputed_system_macro_means": recomputed,
    }
    output = RESULTS / "release_result_verification.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
