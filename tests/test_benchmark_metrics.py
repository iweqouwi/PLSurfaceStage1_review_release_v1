"""Unit tests for the shared metric accumulators."""

from __future__ import annotations

import numpy as np
import pytest

from benchmark.metrics import (
    MetricAccumulator,
    empty_bundle,
    exact_spearman,
    finalize,
    finalize_density_only_metrics,
    merge_accumulator,
    update_density_raw,
)


def test_metric_accumulator_matches_direct_numpy_computation() -> None:
    rng = np.random.default_rng(0)
    reference = rng.uniform(1e-4, 0.5, size=1000)
    prediction = reference * (1.0 + rng.normal(0, 0.01, size=1000))
    accumulator = MetricAccumulator()
    accumulator.update(reference, prediction)
    result = accumulator.result()

    error = prediction - reference
    assert result["n_points"] == len(reference)
    assert np.isclose(result["nmae_percent"], 100.0 * np.abs(error).sum() / np.abs(reference).sum())
    assert np.isclose(result["mae_au"], np.abs(error).mean())
    assert np.isclose(result["rmse_au"], np.sqrt((error**2).mean()))
    assert np.isclose(result["pearson"], np.corrcoef(reference, prediction)[0, 1])


def test_metric_accumulator_rejects_misaligned_input() -> None:
    accumulator = MetricAccumulator()
    with pytest.raises(ValueError):
        accumulator.update(np.ones(4), np.ones(5))


def test_update_density_raw_and_finalize() -> None:
    accumulator = empty_bundle()["global"]
    raw = np.array([-2.0, 0.5, 8.0, 200.0, np.inf], dtype=np.float64)
    pred = np.array([0.1, 0.5, 1.0, 2.0, 0.0], dtype=np.float64)
    target = np.array([0.05, 0.6, 1.2, 2.5, 0.5], dtype=np.float64)
    mask = np.ones(5, dtype=bool)
    update_density_raw(accumulator, raw, pred, target, mask)
    metrics = finalize(accumulator)

    valid = target > 1e-12
    # Production behavior: the error sum uses prediction/target finiteness;
    # non-finite raw log-density counts toward raw_nonfinite but does not
    # remove the point from the density error accumulation.
    finite = valid & np.isfinite(pred) & np.isfinite(target)
    assert metrics["valid_density_points"] == int(valid.sum())
    assert metrics["raw_gt7"] == int(np.sum((raw > 7.0) & np.isfinite(raw) & valid))
    assert metrics["raw_nonfinite"] == 1
    # The denominator accumulates over all valid points, the numerator only
    # over the finite prediction/target pairs - matching update_density_raw.
    expected = 100.0 * np.abs(pred[finite] - target[finite]).sum() / np.abs(target[valid]).sum()
    assert np.isclose(metrics["rho_nmape_pct"], expected)


def test_merge_accumulator_handles_raw_extrema() -> None:
    left = empty_bundle()["global"]
    right = empty_bundle()["global"]
    left["raw_max"] = 5.0
    left["raw_min"] = -1.0
    right["raw_max"] = 7.0
    right["raw_min"] = -3.0
    right["points"] = 10
    merge_accumulator(left, right)
    assert left["raw_max"] == 7.0
    assert left["raw_min"] == -3.0
    assert left["points"] == 10


def test_exact_spearman_perfectly_monotonic() -> None:
    x = np.linspace(0.0, 1.0, 500, dtype=np.float64)
    y = 2.0 * x + 1.0
    value = exact_spearman([x], [y])
    assert value == pytest.approx(1.0)


def test_exact_spearman_matches_scipy_on_chunks() -> None:
    from scipy.stats import spearmanr

    rng = np.random.default_rng(3)
    x = rng.uniform(size=400).astype(np.float64)
    y = np.sin(x * 7.0) + rng.normal(scale=0.05, size=400).astype(np.float64)
    value = exact_spearman([x[:150], x[150:]], [y[:150], y[150:]])
    assert value == pytest.approx(float(spearmanr(x, y).statistic))


def test_finalize_density_only_metrics_shape() -> None:
    metrics = finalize_density_only_metrics(empty_bundle())
    assert metrics["density_spearman_r"] is None
    assert set(metrics) == {
        "rho_lt_0p1_density_nmape_pct",
        "rho_gt_0p1_density_nmape_pct",
        "density_nmape_pct",
        "density_mae",
        "density_rmse",
        "density_pearson_r",
        "density_spearman_r",
    }
