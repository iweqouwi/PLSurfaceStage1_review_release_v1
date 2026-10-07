"""Density, gradient and NCI metric accumulators shared by both evaluators.

``MetricAccumulator`` powers the 816-audit density benchmark (``evaluate_density.py``).
The ``*_accumulator`` / ``finalize`` family powers the gradient/NCI evaluator
(``evaluate_grad_nci.py``) and the cache-recompute tools, whose metric
definitions match ``Trainer._valid_epoch`` exactly.
"""

from __future__ import annotations

import gc
import math

import numpy as np
from scipy.stats import rankdata

from deepdft_dataset.samplers.adaptive_qm_field import ID_TO_REGION

ELEMENT_NAMES = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}
NEAR_CORE_ELEMENTS = tuple(ELEMENT_NAMES)
NEAR_CORE_BINS = (
    (0.00, 0.04, "0.00-0.04"),
    (0.04, 0.06, "0.04-0.06"),
    (0.06, 0.08, "0.06-0.08"),
    (0.08, 0.10, "0.08-0.10"),
    (0.10, 0.15, "0.10-0.15"),
    (0.15, 0.20, "0.15-0.20"),
    (0.04, 0.10, "0.04-0.10"),
    (0.04, 0.20, "0.04-0.20"),
)
TOP_K = 20


class MetricAccumulator:
    def __init__(self) -> None:
        self.n = 0
        self.ref_abs = self.abs_error = self.squared_error = 0.0
        self.sum_x = self.sum_y = self.sum_x2 = self.sum_y2 = self.sum_xy = 0.0

    def update(self, reference: np.ndarray, prediction: np.ndarray) -> None:
        x = np.asarray(reference, dtype=np.float64)
        y = np.asarray(prediction, dtype=np.float64)
        if x.shape != y.shape or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("metric input must be finite and shape-aligned")
        error = y - x
        self.n += len(x)
        self.ref_abs += float(np.abs(x).sum())
        self.abs_error += float(np.abs(error).sum())
        self.squared_error += float(np.dot(error, error))
        self.sum_x += float(x.sum())
        self.sum_y += float(y.sum())
        self.sum_x2 += float(np.dot(x, x))
        self.sum_y2 += float(np.dot(y, y))
        self.sum_xy += float(np.dot(x, y))

    def result(self) -> dict[str, float | int]:
        if self.n == 0:
            return {
                "n_points": 0,
                "nmae_percent": float("nan"),
                "mae_au": float("nan"),
                "rmse_au": float("nan"),
                "pearson": float("nan"),
            }
        n = float(self.n)
        dx = self.sum_x2 - self.sum_x * self.sum_x / n
        dy = self.sum_y2 - self.sum_y * self.sum_y / n
        covariance = self.sum_xy - self.sum_x * self.sum_y / n
        pearson = covariance / math.sqrt(dx * dy) if dx > 0.0 and dy > 0.0 else float("nan")
        return {
            "n_points": int(self.n),
            "nmae_percent": 100.0 * self.abs_error / self.ref_abs if self.ref_abs else float("nan"),
            "mae_au": self.abs_error / n,
            "rmse_au": math.sqrt(self.squared_error / n),
            "pearson": pearson,
        }


def empty_accumulator() -> dict[str, float | int | None]:
    return {
        "points": 0,
        "valid_density_points": 0,
        "density_abs_error_sum": 0.0,
        "density_sq_error_sum": 0.0,
        "density_target_abs_sum": 0.0,
        "density_prediction_sum": 0.0,
        "density_target_sum": 0.0,
        "density_prediction_sq_sum": 0.0,
        "density_target_sq_sum": 0.0,
        "density_prediction_target_sum": 0.0,
        "density_prediction_nonfinite": 0,
        "raw_gt7": 0,
        "raw_gt100": 0,
        "raw_nonfinite": 0,
        "raw_max": None,
        "raw_min": None,
        "grad_points": 0,
        "grad_abs_error_sum": 0.0,
        "grad_vector_abs_error_sum": 0.0,
        "grad_target_norm_sum": 0.0,
        "grad_prediction_nonfinite": 0,
        "nci_sign_count": 0,
        "nci_sign_correct": 0,
        "nci_sign_pos_count": 0,
        "nci_sign_pos_correct": 0,
        "nci_sign_neg_count": 0,
        "nci_sign_neg_correct": 0,
        "nci_sign_margin1_count": 0,
        "nci_sign_margin1_correct": 0,
        "nci_sign_margin2_count": 0,
        "nci_sign_margin2_correct": 0,
    }


def merge_accumulator(left: dict, right: dict) -> dict:
    for key, value in right.items():
        if key == "raw_max":
            if value is not None:
                left[key] = float(value) if left[key] is None else max(float(left[key]), float(value))
        elif key == "raw_min":
            if value is not None:
                left[key] = float(value) if left[key] is None else min(float(left[key]), float(value))
        else:
            left[key] += value
    return left


def update_density_raw(acc: dict, raw: np.ndarray, pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> None:
    mask = np.asarray(mask, dtype=bool)
    acc["points"] += int(mask.sum())
    valid = mask & (np.abs(target) > 1.0e-12)
    acc["valid_density_points"] += int(valid.sum())
    if not np.any(valid):
        return
    raw_valid = raw[valid]
    pred_valid = pred[valid]
    target_valid = target[valid]
    raw_finite = np.isfinite(raw_valid)
    pred_finite = np.isfinite(pred_valid)
    acc["raw_gt7"] += int(np.sum(raw_finite & (raw_valid > 7.0)))
    acc["raw_gt100"] += int(np.sum(raw_finite & (raw_valid > 100.0)))
    acc["raw_nonfinite"] += int(np.sum(~raw_finite))
    acc["density_prediction_nonfinite"] += int(np.sum(~pred_finite))
    if np.any(raw_finite):
        observed_max = float(np.max(raw_valid[raw_finite]))
        observed_min = float(np.min(raw_valid[raw_finite]))
        acc["raw_max"] = observed_max if acc["raw_max"] is None else max(float(acc["raw_max"]), observed_max)
        acc["raw_min"] = observed_min if acc["raw_min"] is None else min(float(acc["raw_min"]), observed_min)
    acc["density_target_abs_sum"] += float(np.abs(target_valid).sum(dtype=np.float64))
    finite_pair = pred_finite & np.isfinite(target_valid)
    if np.any(finite_pair):
        pred_finite_values = pred_valid[finite_pair]
        target_finite_values = target_valid[finite_pair]
        residual = pred_finite_values - target_finite_values
        acc["density_abs_error_sum"] += float(np.abs(residual).sum(dtype=np.float64))
        acc["density_sq_error_sum"] += float(np.square(residual).sum(dtype=np.float64))
        acc["density_prediction_sum"] += float(pred_finite_values.sum(dtype=np.float64))
        acc["density_target_sum"] += float(target_finite_values.sum(dtype=np.float64))
        acc["density_prediction_sq_sum"] += float(np.square(pred_finite_values).sum(dtype=np.float64))
        acc["density_target_sq_sum"] += float(np.square(target_finite_values).sum(dtype=np.float64))
        acc["density_prediction_target_sum"] += float((pred_finite_values * target_finite_values).sum(dtype=np.float64))


def update_grad(acc: dict, pred_grad: np.ndarray, target_grad: np.ndarray, grad_mask: np.ndarray, mask: np.ndarray) -> None:
    selected = np.asarray(mask, dtype=bool) & np.asarray(grad_mask, dtype=bool)
    if not np.any(selected):
        return
    target_norm = np.linalg.norm(target_grad[selected], axis=-1)
    predicted_vector = pred_grad[selected]
    predicted_norm = np.linalg.norm(predicted_vector, axis=-1)
    finite = np.isfinite(target_norm) & np.isfinite(predicted_vector).all(axis=-1)
    acc["grad_points"] += int(selected.sum())
    acc["grad_prediction_nonfinite"] += int(np.sum(~np.isfinite(predicted_vector).all(axis=-1)))
    if np.any(finite):
        acc["grad_abs_error_sum"] += float(np.abs(predicted_norm[finite] - target_norm[finite]).sum(dtype=np.float64))
        acc["grad_vector_abs_error_sum"] += float(
            np.linalg.norm(predicted_vector[finite] - target_grad[selected][finite], axis=-1).sum(dtype=np.float64)
        )
        acc["grad_target_norm_sum"] += float(target_norm[finite].sum(dtype=np.float64))


def update_sign(
    acc: dict,
    pred_sign: np.ndarray,
    target_lambda2: np.ndarray,
    target_rho: np.ndarray,
    target_rdg: np.ndarray,
    hessian_mask: np.ndarray,
    rdg_mask: np.ndarray,
    mask: np.ndarray,
    tau: float,
) -> None:
    selected = (
        np.asarray(mask, dtype=bool)
        & np.asarray(hessian_mask, dtype=bool)
        & np.asarray(rdg_mask, dtype=bool)
        & np.isfinite(target_rdg)
        & (target_rho <= 0.12)
        & (target_rdg <= 0.70)
        & (np.abs(target_rho) > 1.0e-12)
    )
    if not np.any(selected):
        return
    target_sign = target_lambda2 >= 0.0
    correct = pred_sign == target_sign
    pos = selected & target_sign
    neg = selected & ~target_sign
    margin1 = selected & (np.abs(target_lambda2) > tau)
    margin2 = selected & (np.abs(target_lambda2) > 2.0 * tau)
    acc["nci_sign_count"] += int(selected.sum())
    acc["nci_sign_correct"] += int(np.sum(selected & correct))
    acc["nci_sign_pos_count"] += int(pos.sum())
    acc["nci_sign_pos_correct"] += int(np.sum(pos & correct))
    acc["nci_sign_neg_count"] += int(neg.sum())
    acc["nci_sign_neg_correct"] += int(np.sum(neg & correct))
    acc["nci_sign_margin1_count"] += int(margin1.sum())
    acc["nci_sign_margin1_correct"] += int(np.sum(margin1 & correct))
    acc["nci_sign_margin2_count"] += int(margin2.sum())
    acc["nci_sign_margin2_correct"] += int(np.sum(margin2 & correct))


def update_all_metrics(acc: dict, values: dict[str, np.ndarray], mask: np.ndarray, tau: float, full: bool = True) -> None:
    update_density_raw(acc, values["raw"], values["pred"], values["target"], mask)
    if not full:
        return
    update_grad(acc, values["pred_grad"], values["target_grad"], values["grad_mask"], mask)
    update_sign(
        acc,
        values["pred_sign"],
        values["target_lambda2"],
        values["target"],
        values["target_rdg"],
        values["hessian_mask"],
        values["rdg_mask"],
        mask,
        tau,
    )


def finalize(acc: dict) -> dict:
    result = dict(acc)
    if int(acc["valid_density_points"]) == 0:
        result["rho_nmape_pct"] = None
    elif int(acc["density_prediction_nonfinite"]) > 0 or float(acc["density_target_abs_sum"]) <= 0.0:
        result["rho_nmape_pct"] = float("inf")
    else:
        result["rho_nmape_pct"] = 100.0 * float(acc["density_abs_error_sum"]) / float(acc["density_target_abs_sum"])
    finite_count = int(acc["valid_density_points"]) - int(acc["density_prediction_nonfinite"])
    if finite_count > 0:
        result["density_mae"] = float(acc["density_abs_error_sum"]) / finite_count
        result["density_rmse"] = math.sqrt(float(acc["density_sq_error_sum"]) / finite_count)
        centered_pred = float(acc["density_prediction_sq_sum"]) - float(acc["density_prediction_sum"]) ** 2 / finite_count
        centered_target = float(acc["density_target_sq_sum"]) - float(acc["density_target_sum"]) ** 2 / finite_count
        covariance = float(acc["density_prediction_target_sum"]) - (
            float(acc["density_prediction_sum"]) * float(acc["density_target_sum"]) / finite_count
        )
        if centered_pred > 0.0 and centered_target > 0.0:
            result["density_pearson_r"] = covariance / math.sqrt(centered_pred * centered_target)
    if float(acc["grad_target_norm_sum"]) > 0.0:
        result["grad_nmae_pct"] = 100.0 * float(acc["grad_abs_error_sum"]) / float(acc["grad_target_norm_sum"])
        result["grad_vector_nmae_pct"] = 100.0 * float(acc["grad_vector_abs_error_sum"]) / float(acc["grad_target_norm_sum"])
    for output_key, correct_key, count_key in (
        ("nci_sign_acc_pct", "nci_sign_correct", "nci_sign_count"),
        ("nci_sign_pos_acc_pct", "nci_sign_pos_correct", "nci_sign_pos_count"),
        ("nci_sign_neg_acc_pct", "nci_sign_neg_correct", "nci_sign_neg_count"),
        ("nci_sign_acc_abs_l2_gt_tau_pct", "nci_sign_margin1_correct", "nci_sign_margin1_count"),
        ("nci_sign_acc_abs_l2_gt_2tau_pct", "nci_sign_margin2_correct", "nci_sign_margin2_count"),
    ):
        if int(acc[count_key]) > 0:
            result[output_key] = 100.0 * int(acc[correct_key]) / int(acc[count_key])
    if result["raw_max"] is None or not math.isfinite(float(result["raw_max"])):
        result["raw_max"] = None
    if result["raw_min"] is None or not math.isfinite(float(result["raw_min"])):
        result["raw_min"] = None
    return result


def empty_bundle() -> dict:
    return {
        "global": empty_accumulator(),
        "rho_lt_0p1": empty_accumulator(),
        "rho_gt_0p1": empty_accumulator(),
        "by_region": {str(key): empty_accumulator() for key in sorted(ID_TO_REGION)},
        "by_source": {"base": empty_accumulator(), "nci_dense": empty_accumulator()},
        "near_core": {
            f"{ELEMENT_NAMES[element]}@{name}": empty_accumulator()
            for element in NEAR_CORE_ELEMENTS
            for _low, _high, name in NEAR_CORE_BINS
        },
    }


def merge_bundle(left: dict, right: dict) -> dict:
    for key in ("global", "rho_lt_0p1", "rho_gt_0p1"):
        merge_accumulator(left[key], right[key])
    for section in ("by_region", "by_source", "near_core"):
        for key, value in right[section].items():
            merge_accumulator(left[section][key], value)
    return left


def finalize_bundle(bundle: dict) -> dict:
    global_metrics = finalize(bundle["global"])
    low = finalize(bundle["rho_lt_0p1"])
    high = finalize(bundle["rho_gt_0p1"])
    score = 0.40 * global_metrics["rho_nmape_pct"] + 0.40 * low["rho_nmape_pct"] + 0.20 * high["rho_nmape_pct"]
    return {
        "global": global_metrics,
        "rho_lt_0p1": low,
        "rho_gt_0p1": high,
        "model_select_score_pct": score,
        "by_region": {ID_TO_REGION[int(key)]: finalize(value) for key, value in bundle["by_region"].items()},
        "by_source": {key: finalize(value) for key, value in bundle["by_source"].items()},
        "near_core": {key: finalize(value) for key, value in bundle["near_core"].items()},
    }


def finalize_density_only_metrics(bundle: dict) -> dict:
    """The complete public result for a density-only evaluation.

    Keep the resumable raw accumulators internally, but deliberately expose
    only density prediction metrics.  Spearman is populated from the cached
    per-probe outputs after the shards are merged.
    """
    global_metrics = finalize(bundle["global"])
    return {
        "rho_lt_0p1_density_nmape_pct": finalize(bundle["rho_lt_0p1"])["rho_nmape_pct"],
        "rho_gt_0p1_density_nmape_pct": finalize(bundle["rho_gt_0p1"])["rho_nmape_pct"],
        "density_nmape_pct": global_metrics["rho_nmape_pct"],
        "density_mae": global_metrics.get("density_mae"),
        "density_rmse": global_metrics.get("density_rmse"),
        "density_pearson_r": global_metrics.get("density_pearson_r"),
        "density_spearman_r": None,
    }


def top_records(values: dict[str, np.ndarray], metadata: dict[str, np.ndarray], system: str, start: int, kind: str) -> list[dict]:
    if kind == "raw":
        score = np.where(np.isfinite(values["raw"]), values["raw"], np.inf)
    else:
        score = np.abs(values["pred"] - values["target"])
        score = np.where(np.isfinite(score), score, np.inf)
    count = min(TOP_K, len(score))
    if count == 0:
        return []
    indices = np.argpartition(score, -count)[-count:]
    indices = indices[np.argsort(score[indices])[::-1]]
    records = []
    for index in indices:
        element = int(metadata["nearest_z"][index])
        region_id = int(metadata["region_id"][index])
        records.append(
            {
                "score": float(score[index]),
                "system": system,
                "selected_probe_index": int(start + index),
                "raw_log_rho": float(values["raw"][index]),
                "bounded_rho_pred": float(values["pred"][index]),
                "rho_target": float(values["target"][index]),
                "nearest_element": ELEMENT_NAMES.get(element, str(element)),
                "nearest_norm_vdw": float(metadata["nearest_norm"][index]),
                "region": ID_TO_REGION.get(region_id, str(region_id)),
                "source": "nci_dense" if int(metadata["source"][index]) else "base",
            }
        )
    return records


def anomaly_records(values: dict[str, np.ndarray], metadata: dict[str, np.ndarray], system: str, start: int) -> list[dict]:
    """Retain every raw>7/nonfinite point for small targeted diagnostics."""
    selected = np.flatnonzero((values["raw"] > 7.0) | ~np.isfinite(values["raw"]))
    records = []
    for index in selected:
        element = int(metadata["nearest_z"][index])
        region_id = int(metadata["region_id"][index])
        records.append(
            {
                "system": system,
                "selected_probe_index": int(start + index),
                "raw_log_rho": float(values["raw"][index]),
                "bounded_rho_pred": float(values["pred"][index]),
                "rho_target": float(values["target"][index]),
                "nearest_element": ELEMENT_NAMES.get(element, str(element)),
                "nearest_atomic_number": element,
                "nearest_norm_vdw": float(metadata["nearest_norm"][index]),
                "region": ID_TO_REGION.get(region_id, str(region_id)),
                "source": "nci_dense" if int(metadata["source"][index]) else "base",
            }
        )
    return records


def keep_top(records: list[dict]) -> list[dict]:
    return sorted(records, key=lambda item: item["score"], reverse=True)[:TOP_K]


def exact_spearman(prediction_chunks: list[np.ndarray], target_chunks: list[np.ndarray]) -> float | None:
    """Exact global Spearman rank correlation over concatenated valid points.

    Both inputs must be non-empty lists of finite arrays with equal combined
    length.  Ranks use the average method and intermediate buffers are freed
    incrementally, exactly matching the historical cache-recompute tools.
    """
    if not prediction_chunks or not target_chunks:
        raise ValueError("exact_spearman requires at least one chunk")
    prediction_values = np.concatenate(prediction_chunks)
    target_values = np.concatenate(target_chunks)
    del prediction_chunks, target_chunks
    gc.collect()
    prediction_rank = rankdata(prediction_values, method="average")
    del prediction_values
    gc.collect()
    target_rank = rankdata(target_values, method="average")
    del target_values
    gc.collect()
    prediction_rank -= prediction_rank.mean(dtype=np.float64)
    target_rank -= target_rank.mean(dtype=np.float64)
    denominator = float(np.linalg.norm(prediction_rank) * np.linalg.norm(target_rank))
    return float(np.dot(prediction_rank, target_rank) / denominator) if denominator > 0.0 else None
