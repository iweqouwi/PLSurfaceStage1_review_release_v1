"""Metrics contracts for finite, partially referenced surface arrays."""

import numpy as np

from src.surface_esp.output import finite_metrics


def test_finite_metrics_reports_spearman_and_p95_over_finite_points() -> None:
    predicted = np.asarray([0.0, 4.0, 2.0, np.nan])
    reference = np.asarray([0.0, 2.0, 1.0, 9.0])
    metrics = finite_metrics(predicted, reference)

    assert metrics["n"] == 3
    assert metrics["spearman_rho"] == 1.0
    assert metrics["p95_abs_au"] == np.quantile([0.0, 2.0, 1.0], 0.95)


def test_finite_metrics_handles_constant_vectors_without_warning_or_crash() -> None:
    metrics = finite_metrics(np.ones(3), np.ones(3))
    assert np.isnan(metrics["pearson_r"])
    assert np.isnan(metrics["spearman_rho"])
