#!/usr/bin/env python3
"""Summarize explicit-profile surface-ESP benchmark artifacts.

This program deliberately separates *technical* completion from model error.
A system is eligible for aggregation only when the runner reports a technical
success **and** its saved reference covers every regular SES sample.  Large
MAE/RMSE values, low correlations, or a poor rank correlation are measurements
to report, not reasons to discard a successfully computed system.

The canonical input is ``batch_summary.json`` produced by
:mod:`run_surface_esp_batch`.  It is atomically replaced after every task, so
the same one-file record supports both recovery and final aggregation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


SCHEMA = "plsurface-surface-esp-summary-v2"
METRICS = ("mae_au", "rmse_au", "p95_abs_au", "pearson_r", "spearman_rho")
PARTITIONS = (
    ("all_samples", "all regular ligand-facing SES samples"),
    ("core_0_5A", "core samples at ligand distance <= 5 Å"),
    ("context_5_8A", "context-only samples at ligand distance > 5 and <= 8 Å"),
)
_SUCCESS_STATUS = {
    "ok",
    "success",
    "succeeded",
    "completed",
    "complete",
    "technical_success",
    "technical-success",
}
_SKIPPED_STATUS = {
    "discarded_after_target",
    "discarded-after-target",
    "not_attempted",
    "not-attempted",
    "skipped",
    "pending",
    "reserved",
    "reserve",
}
_FAILURE_STATUS = {"failed", "failure", "error", "technical_failure", "technical-failure"}


def _sha256_path(path: Path) -> str:
    """Hash a file, or deterministically hash all JSON files in a ledger directory."""

    digest = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    if not path.is_dir():
        raise FileNotFoundError(path)
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(str(child.relative_to(path)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(_sha256_path(child).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _read_json_or_jsonl(path: Path) -> Any:
    """Read a normal JSON document or a line-oriented JSON ledger."""

    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        records: list[Any] = []
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSONL record") from exc
        if not records:
            raise ValueError(f"{path}: neither JSON nor nonempty JSONL")
        return records


def _load_ledger(path: Path) -> tuple[Any, list[dict[str, Any]]]:
    """Load either a canonical summary, JSON/JSONL ledger, or ledger directory."""

    if path.is_dir():
        documents = []
        records: list[dict[str, Any]] = []
        for child in sorted(item for item in path.rglob("*.json") if item.is_file()):
            payload = _read_json_or_jsonl(child)
            documents.append({"path": str(child), "payload": payload})
            records.extend(_extract_records(payload))
        if not documents:
            raise ValueError(f"{path}: no JSON atomic task ledgers found")
        return {"documents": documents}, records
    payload = _read_json_or_jsonl(path)
    return payload, _extract_records(payload)


def _extract_records(payload: Any) -> list[dict[str, Any]]:
    """Extract task records from common summary/ledger shapes without guessing metrics."""

    candidate: Any
    if isinstance(payload, list):
        candidate = payload
    elif isinstance(payload, dict):
        candidate = None
        for key in ("results", "records", "tasks", "ledger", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                candidate = value
                break
        if candidate is None:
            # An atomic ledger commonly is a single task record.
            candidate = [payload]
    else:
        raise ValueError("ledger document must be a JSON object or array")

    records: list[dict[str, Any]] = []
    for index, value in enumerate(candidate):
        if not isinstance(value, dict):
            continue
        record = dict(value)
        nested = record.get("result")
        # Some lightweight wrappers put the runner result one level below a
        # record envelope.  Preserve envelope fields while exposing the result
        # paths/status at top level.
        if isinstance(nested, dict):
            for key, nested_value in nested.items():
                record.setdefault(key, nested_value)
        record.setdefault("_ledger_index", index)
        records.append(record)
    return records


def _iter_manifest_tasks(node: Any, *, tier: str | None = None) -> Iterable[dict[str, Any]]:
    """Yield task-like mappings from permissive manifest layouts."""

    if isinstance(node, list):
        for item in node:
            yield from _iter_manifest_tasks(item, tier=tier)
        return
    if not isinstance(node, dict):
        return
    if "system_id" in node or ("system_dir" in node and "pdb_id" in node):
        item = dict(node)
        if tier and not item.get("selection_tier"):
            item["selection_tier"] = tier
        yield item
        return
    for key, value in node.items():
        if key in {"systems", "tasks", "candidates", "primary", "reserve", "reserves"}:
            child_tier = tier
            if key in {"primary", "reserve", "reserves"}:
                child_tier = "reserve" if key in {"reserve", "reserves"} else "primary"
            yield from _iter_manifest_tasks(value, tier=child_tier)


def _load_manifest(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    payload = _read_json_or_jsonl(path)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: strict benchmark manifest must be a JSON object")
    by_system: dict[str, dict[str, Any]] = {}
    for task in _iter_manifest_tasks(payload):
        system_id = str(task.get("system_id", "")).strip()
        if system_id and system_id not in by_system:
            by_system[system_id] = task
    return payload, by_system


def _status_text(record: dict[str, Any]) -> str:
    for key in ("status", "state", "result_status", "failure_class"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower().replace(" ", "_")
    return ""


def _classify_technical_status(record: dict[str, Any]) -> tuple[str, str]:
    """Return (technical state, reason) without applying any model-quality QC."""

    status = _status_text(record)
    if status in _SKIPPED_STATUS:
        return "not_attempted", status
    explicit = (
        ("technical_success", record.get("technical_success")),
        ("technical_ok", record.get("technical_ok")),
        ("success", record.get("success")),
        ("ok", record.get("ok")),
    )
    for key, value in explicit:
        if isinstance(value, bool):
            return ("success", key) if value else ("failure", key)
    if status in _SUCCESS_STATUS:
        return "success", status
    if status in _FAILURE_STATUS or record.get("error"):
        return "failure", status or "error field"
    if any(record.get(key) for key in ("metadata_path", "output_dir")):
        # A simple ledger with paths but no explicit status is a completed
        # technical record.  Artifact verification below is still mandatory.
        return "success", "artifact paths present"
    return "unknown", "no technical status or artifact paths"


def _record_system_id(record: dict[str, Any]) -> str:
    for key in ("system_id", "id", "name"):
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    task = record.get("task")
    if isinstance(task, dict) and task.get("system_id"):
        return str(task["system_id"])
    return ""


def _record_path(record: dict[str, Any], keys: Iterable[str], base: Path) -> Path | None:
    for key in keys:
        value = record.get(key)
        if value is None and isinstance(record.get("output"), dict):
            value = record["output"].get(key)
        if value is None and isinstance(record.get("result"), dict):
            value = record["result"].get(key)
        if not isinstance(value, (str, Path)) or not str(value).strip():
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = base / path
        return path.resolve()
    return None


def _read_metadata(record: dict[str, Any], ledger_base: Path) -> tuple[dict[str, Any], Path, Path]:
    """Return metadata, its path, and output directory for a completed record."""

    direct = record.get("metadata")
    metadata_path = _record_path(record, ("metadata_path", "metadata_file"), ledger_base)
    output_dir = _record_path(record, ("output_dir",), ledger_base)
    if isinstance(direct, dict):
        if output_dir is None and metadata_path is not None:
            output_dir = metadata_path.parent
        if output_dir is None:
            raise ValueError("ledger record has inline metadata but no output_dir")
        return direct, metadata_path or output_dir / "metadata.json", output_dir
    if metadata_path is None and output_dir is not None:
        metadata_path = output_dir / "metadata.json"
    if metadata_path is None:
        raise ValueError("successful ledger record has neither metadata_path nor output_dir")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata artifact does not exist: {metadata_path}")
    payload = _read_json_or_jsonl(metadata_path)
    if not isinstance(payload, dict):
        raise ValueError(f"{metadata_path}: metadata must be a JSON object")
    return payload, metadata_path, output_dir or metadata_path.parent


def _as_int(value: Any) -> int | None:
    try:
        if value is None:
            return None
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number


def _metric_values(predicted: np.ndarray, reference: np.ndarray) -> dict[str, float | int | None]:
    pred = np.asarray(predicted, dtype=np.float64).reshape((-1,))
    ref = np.asarray(reference, dtype=np.float64).reshape((-1,))
    if pred.shape != ref.shape:
        raise ValueError("prediction and reference have different shapes")
    finite = np.isfinite(pred) & np.isfinite(ref)
    if not np.any(finite):
        return {"n": 0, **{name: None for name in METRICS}}
    pred = pred[finite]
    ref = ref[finite]
    error = pred - ref
    if len(pred) > 1 and np.std(pred) > 0.0 and np.std(ref) > 0.0:
        pearson: float | None = float(np.corrcoef(pred, ref)[0, 1])
        try:
            from scipy.stats import spearmanr

            spearman: float | None = float(spearmanr(pred, ref).statistic)
        except Exception:  # pragma: no cover - SciPy is a project dependency
            spearman = None
    else:
        pearson = None
        spearman = None
    return {
        "n": int(len(pred)),
        "mae_au": float(np.mean(np.abs(error))),
        "rmse_au": float(np.sqrt(np.mean(error**2))),
        "p95_abs_au": float(np.quantile(np.abs(error), 0.95)),
        "pearson_r": pearson,
        "spearman_rho": spearman,
    }


def _full_surface_coverage(
    metadata: dict[str, Any], output_dir: Path
) -> tuple[dict[str, Any], dict[str, dict[str, float | int | None]]]:
    """Independently audit saved reference coverage and calculate partition metrics."""

    audit: dict[str, Any] = {
        "passed": False,
        "checks": {},
        "issues": [],
        "reference_backend": None,
        "gpu4pyscf_backend": False,
        "gpu_isolation_verified": False,
    }
    reference = metadata.get("reference")
    if not isinstance(reference, dict):
        audit["issues"].append("metadata has no reference section")
        return audit, {}
    total = _as_int(reference.get("surface_total_points"))
    selected = _as_int(reference.get("surface_reference_points"))
    audit["surface_total_points"] = total
    audit["surface_reference_points"] = selected
    audit["checks"]["metadata_counts_present"] = total is not None and selected is not None
    audit["checks"]["metadata_selected_equals_total"] = (
        total is not None and selected is not None and total == selected
    )
    if not audit["checks"]["metadata_counts_present"]:
        audit["issues"].append("reference metadata lacks surface selected/total counts")
    elif selected != total:
        audit["issues"].append(
            f"reference covers {selected} of {total} regular samples, not the full surface"
        )

    selection = reference.get("surface_reference_selection")
    if isinstance(selection, dict):
        audit["reference_selection"] = selection
        core_rate = selection.get("core_rate")
        context_rate = selection.get("context_rate")
        if core_rate is not None or context_rate is not None:
            try:
                rates_full = float(core_rate) == 1.0 and float(context_rate) == 1.0
            except (TypeError, ValueError):
                rates_full = False
            audit["checks"]["reference_rates_are_full"] = rates_full
            if not rates_full:
                audit["issues"].append(
                    "reference sampling rates are not exact-core-rate=1.0 and exact-ctx-rate=1.0"
                )
        else:
            audit["checks"]["reference_rates_are_full"] = None
    else:
        audit["checks"]["reference_rates_are_full"] = None

    backend = reference.get("backend")
    audit["reference_backend"] = backend
    audit["gpu4pyscf_backend"] = backend == "gpu4pyscf_int1e_grids"
    visible = _as_int(reference.get("gpu_visible_device_count"))
    audit["gpu_visible_device_count"] = visible
    audit["gpu_device"] = reference.get("gpu_device")
    audit["gpu_isolation_verified"] = bool(
        audit["gpu4pyscf_backend"] and visible == 1 and audit["gpu_device"] == "cuda:0"
    )

    sample_path = output_dir / "surface_esp_samples.npz"
    audit["sample_path"] = str(sample_path)
    if not sample_path.is_file():
        audit["issues"].append(f"sample artifact does not exist: {sample_path}")
        return audit, {}
    try:
        with np.load(sample_path, allow_pickle=False) as arrays:
            required = {
                "esp_qm_polarized_au",
                "reference_esp_qm_polarized_au",
                "is_core_5A",
                "is_context_8A",
            }
            missing = sorted(required.difference(arrays.files))
            if missing:
                audit["issues"].append("sample artifact lacks " + ", ".join(missing))
                return audit, {}
            predicted = np.asarray(arrays["esp_qm_polarized_au"], dtype=np.float64).reshape((-1,))
            exact = np.asarray(arrays["reference_esp_qm_polarized_au"], dtype=np.float64).reshape((-1,))
            core = np.asarray(arrays["is_core_5A"], dtype=bool).reshape((-1,))
            context = np.asarray(arrays["is_context_8A"], dtype=bool).reshape((-1,))
    except Exception as exc:
        audit["issues"].append(f"cannot read sample artifact: {type(exc).__name__}: {exc}")
        return audit, {}

    n = len(predicted)
    audit["sample_points"] = int(n)
    shape_match = exact.shape == predicted.shape == core.shape == context.shape
    audit["checks"]["sample_arrays_same_length"] = shape_match
    if not shape_match:
        audit["issues"].append("prediction/reference/mask arrays have incompatible lengths")
        return audit, {}
    audit["checks"]["sample_count_matches_metadata"] = total is not None and n == total
    if not audit["checks"]["sample_count_matches_metadata"]:
        audit["issues"].append(f"sample artifact has {n} points but metadata reports {total}")
    audit["checks"]["reference_values_finite_at_all_samples"] = bool(np.all(np.isfinite(exact)))
    audit["checks"]["prediction_values_finite_at_all_samples"] = bool(np.all(np.isfinite(predicted)))
    if not audit["checks"]["reference_values_finite_at_all_samples"]:
        audit["issues"].append("reference ESP contains NaN/infinite values")
    if not audit["checks"]["prediction_values_finite_at_all_samples"]:
        audit["issues"].append("predicted ESP contains NaN/infinite values")
    audit["checks"]["core_is_subset_of_context"] = bool(np.all(~core | context))
    audit["checks"]["all_samples_are_context"] = bool(np.all(context))
    if not audit["checks"]["core_is_subset_of_context"]:
        audit["issues"].append("core mask is not a subset of context mask")
    if not audit["checks"]["all_samples_are_context"]:
        audit["issues"].append("saved regular samples include points outside the 8 Å context patch")

    validation = metadata.get("validation")
    validation_n = _as_int(validation.get("n")) if isinstance(validation, dict) else None
    audit["validation_n"] = validation_n
    audit["checks"]["metadata_validation_n_matches"] = validation_n is None or validation_n == n
    if validation_n is not None and validation_n != n:
        audit["issues"].append(f"metadata validation n={validation_n} but sample count={n}")

    # All checks that establish full exact coverage.  The GPU checks are
    # reported separately: they prove the requested acceleration/isolation but
    # do not reinterpret a numerical error as an execution failure here.
    required_checks = (
        "metadata_counts_present",
        "metadata_selected_equals_total",
        "sample_arrays_same_length",
        "sample_count_matches_metadata",
        "reference_values_finite_at_all_samples",
        "prediction_values_finite_at_all_samples",
        "core_is_subset_of_context",
        "all_samples_are_context",
        "metadata_validation_n_matches",
    )
    rate_check = audit["checks"].get("reference_rates_are_full")
    if rate_check is False:
        required_result = False
    else:
        required_result = all(bool(audit["checks"].get(key)) for key in required_checks)
    audit["passed"] = bool(required_result)

    partitions = {
        "all_samples": np.ones(n, dtype=bool),
        "core_0_5A": core,
        "context_5_8A": context & ~core,
    }
    values = {name: _metric_values(predicted[mask], exact[mask]) for name, mask in partitions.items()}
    audit["partition_points"] = {name: int(np.sum(mask)) for name, mask in partitions.items()}
    return audit, values


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "p05": None,
            "p25": None,
            "p75": None,
            "p95": None,
            "max": None,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(array)),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "std": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "min": float(np.min(array)),
        "p05": float(np.quantile(array, 0.05)),
        "p25": float(np.quantile(array, 0.25)),
        "p75": float(np.quantile(array, 0.75)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(np.max(array)),
    }


def _stable_bootstrap_seed(seed: int, partition: str, metric: str) -> int:
    text = f"{int(seed)}|{partition}|{metric}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little", signed=False)


def _bootstrap_ci(values: list[float], *, replicates: int, seed: int) -> dict[str, Any]:
    """Nonparametric bootstrap CIs for system-level macro mean and median."""

    if not values:
        return {
            "n_systems": 0,
            "replicates": int(replicates),
            "mean_95_ci": [None, None],
            "median_95_ci": [None, None],
        }
    array = np.asarray(values, dtype=np.float64)
    n = len(array)
    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    rng = np.random.default_rng(seed)
    means = np.empty(replicates, dtype=np.float64)
    medians = np.empty(replicates, dtype=np.float64)
    # Bound temporary memory for long benchmarks and large requested bootstrap
    # counts.  The output distribution itself is only two 1-D arrays.
    for start in range(0, replicates, 512):
        end = min(start + 512, replicates)
        picked = array[rng.integers(0, n, size=(end - start, n))]
        means[start:end] = np.mean(picked, axis=1)
        medians[start:end] = np.median(picked, axis=1)
    return {
        "n_systems": int(n),
        "replicates": int(replicates),
        "mean_95_ci": [float(item) for item in np.quantile(means, [0.025, 0.975])],
        "median_95_ci": [float(item) for item in np.quantile(medians, [0.025, 0.975])],
    }


def _summarize_metrics(
    systems: list[dict[str, Any]], *, bootstrap_replicates: int, seed: int
) -> dict[str, Any]:
    output: dict[str, Any] = {
        "partition_semantics": {name: description for name, description in PARTITIONS},
        "bootstrap": {
            "method": "nonparametric system-level resampling with replacement",
            "confidence_level": 0.95,
            "replicates": int(bootstrap_replicates),
            "seed": int(seed),
        },
        "partitions": {},
    }
    for partition, _ in PARTITIONS:
        metrics: dict[str, Any] = {}
        for metric in METRICS:
            values = [
                numeric
                for system in systems
                if isinstance(system.get("metrics"), dict)
                and isinstance(system["metrics"].get(partition), dict)
                and (numeric := _float_or_none(system["metrics"][partition].get(metric)))
                is not None
            ]
            summary = _distribution(values)
            summary["bootstrap_95_ci"] = _bootstrap_ci(
                values,
                replicates=bootstrap_replicates,
                seed=_stable_bootstrap_seed(seed, partition, metric),
            )
            metrics[metric] = summary
        point_counts = [
            int(system["metrics"][partition].get("n", 0))
            for system in systems
            if isinstance(system.get("metrics"), dict)
            and isinstance(system["metrics"].get(partition), dict)
        ]
        output["partitions"][partition] = {
            "systems": int(len(point_counts)),
            "total_points": int(sum(point_counts)),
            "per_system_metrics": metrics,
        }
    return output


def _json_safe(value: Any) -> Any:
    """Convert NumPy values and non-finite floats into strict JSON values."""

    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value


def _write_system_csv(path: Path, systems: list[dict[str, Any]]) -> None:
    columns = [
        "system_id",
        "pdb_id",
        "selection_tier",
        "task_index",
        "output_dir",
        "metadata_path",
        "reference_backend",
        "gpu4pyscf_backend",
        "gpu_isolation_verified",
        "full_surface_reference_verified",
    ]
    for partition, _ in PARTITIONS:
        columns.append(f"{partition}_n")
        columns.extend(f"{partition}_{metric}" for metric in METRICS)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for system in systems:
            audit = system.get("coverage_audit", {})
            row: dict[str, Any] = {
                "system_id": system.get("system_id"),
                "pdb_id": system.get("pdb_id"),
                "selection_tier": system.get("selection_tier"),
                "task_index": system.get("task_index"),
                "output_dir": system.get("output_dir"),
                "metadata_path": system.get("metadata_path"),
                "reference_backend": audit.get("reference_backend"),
                "gpu4pyscf_backend": audit.get("gpu4pyscf_backend"),
                "gpu_isolation_verified": audit.get("gpu_isolation_verified"),
                "full_surface_reference_verified": audit.get("passed"),
            }
            for partition, _ in PARTITIONS:
                metrics = system.get("metrics", {}).get(partition, {})
                row[f"{partition}_n"] = metrics.get("n")
                for metric in METRICS:
                    row[f"{partition}_{metric}"] = metrics.get(metric)
            writer.writerow({key: _csv_value(value) for key, value in row.items()})


def _deduplicate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Avoid double-counting a resumed task represented in a summary and ledger."""

    chosen: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        system_id = _record_system_id(record)
        task_index = record.get("task_index")
        key = (str(task_index) if task_index is not None else "", system_id)
        previous = chosen.get(key)
        if previous is None:
            chosen[key] = record
            continue
        # Prefer an eventual success over an earlier failed retry.  If both
        # have the same technical class, retain the later ledger entry.
        old_state, _ = _classify_technical_status(previous)
        new_state, _ = _classify_technical_status(record)
        if old_state != "success" and new_state == "success":
            chosen[key] = record
        elif old_state == new_state:
            chosen[key] = record
    return list(chosen.values())


def summarize(
    manifest_path: Path,
    ledger_path: Path,
    *,
    bootstrap_replicates: int = 10_000,
    seed: int = 20260730,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build the strict summary and return (JSON payload, successful rows)."""

    manifest, manifest_tasks = _load_manifest(manifest_path)
    ledger_payload, raw_records = _load_ledger(ledger_path)
    records = _deduplicate_records(raw_records)
    ledger_base = ledger_path if ledger_path.is_dir() else ledger_path.parent

    successes: list[dict[str, Any]] = []
    execution_failures: list[dict[str, Any]] = []
    coverage_failures: list[dict[str, Any]] = []
    not_attempted: list[dict[str, Any]] = []
    unknown_records: list[dict[str, Any]] = []
    unmatched_ledger_records: list[dict[str, Any]] = []

    reported_systems: set[str] = set()
    for record in records:
        system_id = _record_system_id(record)
        if system_id:
            reported_systems.add(system_id)
        task = manifest_tasks.get(system_id, {})
        if not task and system_id:
            unmatched_ledger_records.append(
                {"system_id": system_id, "ledger_index": record.get("_ledger_index")}
            )
        state, reason = _classify_technical_status(record)
        base = {
            "system_id": system_id or None,
            "pdb_id": record.get("pdb_id") or task.get("pdb_id"),
            "selection_tier": record.get("selection_tier")
            or task.get("selection_tier")
            or task.get("tier"),
            "task_index": record.get("task_index"),
            "technical_status_reason": reason,
        }
        if state == "not_attempted":
            not_attempted.append({**base, "status": _status_text(record) or "not_attempted"})
            continue
        if state == "failure":
            execution_failures.append(
                {
                    **base,
                    "status": _status_text(record) or "failure",
                    "failure_class": record.get("failure_class"),
                    "error": record.get("error"),
                    "traceback": record.get("traceback"),
                }
            )
            continue
        if state != "success":
            unknown_records.append(
                {**base, "status": _status_text(record) or "unknown", "record": record}
            )
            continue

        try:
            metadata, metadata_path, output_dir = _read_metadata(record, ledger_base)
            coverage, metrics = _full_surface_coverage(metadata, output_dir)
        except Exception as exc:
            coverage = {
                "passed": False,
                "checks": {},
                "issues": [f"artifact verification error: {type(exc).__name__}: {exc}"],
                "reference_backend": None,
                "gpu4pyscf_backend": False,
                "gpu_isolation_verified": False,
            }
            metrics = {}
            metadata_path = _record_path(record, ("metadata_path", "metadata_file"), ledger_base)
            output_dir = _record_path(record, ("output_dir",), ledger_base)
        if not coverage.get("passed"):
            coverage_failures.append(
                {
                    **base,
                    "output_dir": str(output_dir) if output_dir else None,
                    "metadata_path": str(metadata_path) if metadata_path else None,
                    "coverage_audit": coverage,
                }
            )
            continue
        successes.append(
            {
                **base,
                "output_dir": str(output_dir),
                "metadata_path": str(metadata_path),
                "coverage_audit": coverage,
                "metrics": metrics,
            }
        )

    # A reserve queue intentionally contains tasks that the runner will never
    # launch after reaching target_successes.  Keep those separate; absence in
    # a ledger is not an execution failure and must not change a 300-success
    # benchmark into an apparent failure.
    unreported_manifest_tasks = [
        {
            "system_id": system_id,
            "pdb_id": task.get("pdb_id"),
            "selection_tier": task.get("selection_tier") or task.get("tier"),
        }
        for system_id, task in manifest_tasks.items()
        if system_id not in reported_systems
    ]
    successes.sort(key=lambda item: (item.get("task_index") is None, item.get("task_index"), item["system_id"] or ""))
    metric_summary = _summarize_metrics(
        successes, bootstrap_replicates=bootstrap_replicates, seed=seed
    )
    gpu_backend_not_verified = [
        {
            "system_id": item["system_id"],
            "reference_backend": item["coverage_audit"].get("reference_backend"),
            "gpu_visible_device_count": item["coverage_audit"].get("gpu_visible_device_count"),
            "gpu_device": item["coverage_audit"].get("gpu_device"),
        }
        for item in successes
        if not item["coverage_audit"].get("gpu_isolation_verified")
    ]
    target_successes = None
    if isinstance(ledger_payload, dict):
        # The strict runner deliberately spells this out as
        # ``target_technical_successes``.  Older/simple ledger wrappers often
        # use ``target_successes``; accept both without changing the meaning.
        target_successes = _as_int(
            ledger_payload.get("target_technical_successes", ledger_payload.get("target_successes"))
        )
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": _sha256_path(manifest_path),
        "manifest_schema": manifest.get("schema"),
        "ledger": str(ledger_path.resolve()),
        "ledger_sha256": _sha256_path(ledger_path),
        "ledger_schema": ledger_payload.get("schema") if isinstance(ledger_payload, dict) else None,
        "target_successes": target_successes,
        "policy": {
            "aggregate_only": "runner-declared technical successes with independently verified full-surface exact references",
            "model_error_policy": "MAE/RMSE/p95/correlation values are reported and never used as technical failure thresholds",
            "full_reference_policy": "selected==total, exact-core/context rates are 1.0 when recorded, and every saved reference/prediction is finite",
            "gpu_policy": "GPU4PySCF backend and one-visible-GPU isolation are reported separately for every eligible artifact",
        },
        "counts": {
            "manifest_systems": len(manifest_tasks),
            "ledger_records_raw": len(raw_records),
            "ledger_records_deduplicated": len(records),
            "aggregated_technical_successes": len(successes),
            "execution_failures": len(execution_failures),
            "reference_coverage_failures": len(coverage_failures),
            "not_attempted_ledger_records": len(not_attempted),
            "unknown_ledger_records": len(unknown_records),
            "unreported_manifest_tasks": len(unreported_manifest_tasks),
            "gpu_backend_or_isolation_not_verified": len(gpu_backend_not_verified),
        },
        "target_reached_by_aggregated_successes": (
            None if target_successes is None else len(successes) >= target_successes
        ),
        "metric_summary": metric_summary,
        "systems": successes,
        "execution_failures": execution_failures,
        "reference_coverage_failures": coverage_failures,
        "not_attempted_ledger_records": not_attempted,
        "unreported_manifest_tasks": unreported_manifest_tasks,
        "unknown_ledger_records": unknown_records,
        "unmatched_ledger_records": unmatched_ledger_records,
        "gpu_backend_or_isolation_not_verified": gpu_backend_not_verified,
    }
    return summary, successes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="run-local manifest.json")
    parser.add_argument("--batch-summary", required=True, help="run-local batch_summary.json")
    parser.add_argument("--output-dir", required=True, help="the same self-contained run directory")
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260730)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.bootstrap_replicates <= 0:
        raise ValueError("--bootstrap-replicates must be positive")
    manifest = Path(args.manifest).expanduser().resolve()
    batch_summary = Path(args.batch_summary).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    summary_path = output_dir / "surface_esp_summary.json"
    csv_path = output_dir / "surface_esp_system_metrics.csv"
    summary, systems = summarize(manifest, batch_summary, bootstrap_replicates=args.bootstrap_replicates, seed=args.seed)
    summary["output_json"] = str(summary_path)
    summary["output_csv"] = str(csv_path)
    _write_json(summary_path, summary)
    _write_system_csv(csv_path, systems)
    print(json.dumps({"schema": SCHEMA, "aggregated_technical_successes": summary["counts"]["aggregated_technical_successes"], "execution_failures": summary["counts"]["execution_failures"], "reference_coverage_failures": summary["counts"]["reference_coverage_failures"], "output_json": str(summary_path), "output_csv": str(csv_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
