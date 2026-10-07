#!/usr/bin/env python3
"""Run a leakage-audited density benchmark declared by one YAML specification.

The same program evaluates PaiNN and ChargeE3Net.  Model identity, checkpoint,
configuration, target density, and optional reference methods belong in the
experiment's ``benchmark.yaml``; no experiment-specific paths are hard-coded.

The parsing, hashing, metric and checkpoint helpers live in the ``benchmark``
package (``common``, ``spec``, ``metrics``, ``cache``, ``model_loading``).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in os.sys.path:
    os.sys.path.insert(0, str(PROJECT))

from src.data.collate import collate_list_of_dicts
from src.data.graph_construction import GraphConstructor

from benchmark.cache import load_prediction, prediction_path
from benchmark.common import (
    atomic_json,
    data_artifact,
    file_artifact,
    finite,
    portable_path,
    prediction_cache_artifact,
    sha256,
    synchronize,
    to_device,
)
from benchmark.metrics import MetricAccumulator
from benchmark.model_loading import load_model
from benchmark.spec import (
    ModelSpec,
    SystemRef,
    audit_ids,
    index_systems,
    load_spec,
    load_system,
    model_specs,
    resolve,
    score_arrays,
    select_audit_ids,
    select_model_specs,
)

# Re-exported names keep the public test and tooling contract stable.
__all__ = [
    "ModelSpec",
    "SystemRef",
    "audit_ids",
    "build_parser",
    "file_artifact",
    "index_systems",
    "load_spec",
    "main",
    "model_specs",
    "portable_path",
    "prediction_cache_artifact",
    "resolve",
    "select_audit_ids",
    "select_model_specs",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path, help="experiment benchmark.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force-recompute", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--aggregate-only", action="store_true")
    mode.add_argument(
        "--prediction-only",
        action="store_true",
        help="generate/validate model NPY caches without aggregating reference baselines",
    )
    parser.add_argument(
        "--only-models",
        default="",
        help="comma-separated model names from the specification (smoke/diagnostic use)",
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="diagnostic override for the benchmark HDF5; model/cache bindings remain spec-controlled",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="override the specification's batch_size (useful on GPUs shared with other jobs)",
    )
    parser.add_argument("--limit-systems", type=int, default=0, help="smoke test only")
    parser.add_argument(
        "--shard-count",
        type=int,
        default=1,
        help="split the retained audit IDs into this many deterministic shards",
    )
    parser.add_argument(
        "--shard-rank",
        type=int,
        default=0,
        help="zero-based shard selected when --shard-count is greater than one",
    )
    parser.add_argument(
        "--spearman-workers",
        type=int,
        default=1,
        help="processes for the per-method global Spearman correlation (1 keeps the legacy serial order)",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def graph_input(system: dict[str, np.ndarray], probes: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "qm_positions": system["qm_positions"],
        "qm_numbers": system["qm_numbers"],
        "qm_fragment_mask": system["component_id"],
        "mm_positions": system["mm_positions"],
        "mm_charges": system["mm_charges"],
        "probe_xyz": probes,
    }


def predict(
    model: torch.nn.Module,
    config: dict[str, Any],
    constructor: GraphConstructor,
    system: dict[str, np.ndarray],
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, float]]:
    points = system["points"]
    started = time.perf_counter()
    atom_graph = constructor(graph_input(system, points[:1]))
    atom_batch = to_device(collate_list_of_dicts([atom_graph], pin_memory=False), device)
    synchronize(device)
    atom_started = time.perf_counter()
    with torch.inference_mode():
        scalar, vector = model.atom_model(atom_batch)
    synchronize(device)
    atom_seconds = time.perf_counter() - atom_started
    values: list[np.ndarray] = []
    graph_seconds = forward_seconds = 0.0
    rho_min = float(config.get("loss", {}).get("rho_log_min", -20.0))
    rho_max = float(config.get("loss", {}).get("rho_log_max", 7.0))
    for start in range(0, len(points), batch_size):
        graph_started = time.perf_counter()
        graph = constructor(graph_input(system, points[start:start + batch_size]))
        batch = to_device(collate_list_of_dicts([graph], pin_memory=False), device)
        graph_seconds += time.perf_counter() - graph_started
        synchronize(device)
        forward_started = time.perf_counter()
        with torch.inference_mode():
            output = model.probe_model(batch, scalar, vector, compute_color=False)
            rho = output.get("public_rho") if isinstance(output, dict) else None
            if not isinstance(rho, torch.Tensor):
                log_rho = output["log_rho"] if isinstance(output, dict) else output
                rho = torch.exp(torch.clamp(log_rho, min=rho_min, max=rho_max))
            count = int(batch["num_probes"][0].item())
            values.append(rho[0, :count].detach().cpu().numpy().astype(np.float32, copy=True))
        synchronize(device)
        forward_seconds += time.perf_counter() - forward_started
        del graph, batch, output, rho
    del scalar, vector, atom_graph, atom_batch
    prediction = np.concatenate(values)
    if not np.all(np.isfinite(prediction)):
        raise FloatingPointError("density prediction contains non-finite values")
    return prediction, {
        "wall_seconds": time.perf_counter() - started,
        "atom_seconds": atom_seconds,
        "graph_seconds": graph_seconds,
        "probe_forward_seconds": forward_seconds,
        "n_points": float(len(prediction)),
    }


def run_predictions(
    models: list[ModelSpec],
    refs: list[SystemRef],
    cache_dir: Path,
    batch_size: int,
    device: torch.device,
    force: bool,
    use_pdb_id: bool = False,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for model_spec in models:
        started = time.perf_counter()
        model, config, provenance = load_model(model_spec, device)
        constructor = GraphConstructor(cutoff=float(config["graph"]["cutoff"]), num_probes=None)
        timings: list[dict[str, Any]] = []
        fresh = reused = 0
        for index, ref in enumerate(refs, 1):
            output = prediction_path(cache_dir, model_spec.name, ref.system_id, use_pdb_id)
            system = None
            valid = False
            if output.exists() and not force:
                try:
                    system = load_system(ref)
                    load_prediction(output, len(system["points"]))
                    valid = True
                except (EOFError, OSError, ValueError):
                    valid = False
            if valid:
                reused += 1
                continue
            if system is None:
                system = load_system(ref)
            prediction, timing = predict(model, config, constructor, system, batch_size, device)
            output.parent.mkdir(parents=True, exist_ok=True)
            np.save(output, prediction)
            timing.update({"system_id": ref.system_id, "prediction_points": int(len(prediction))})
            timings.append(timing)
            fresh += 1
            if index % 10 == 0 or index == len(refs):
                print(f"[{model_spec.name}] {index}/{len(refs)} new={fresh} reused={reused}", flush=True)
        summary[model_spec.name] = {
            **provenance,
            "systems_targeted": len(refs),
            "systems_inferred_this_run": fresh,
            "systems_reused_from_cache": reused,
            "wall_seconds": time.perf_counter() - started,
            "timing_new_systems": timings,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return summary


def _spearman_pair(argument: tuple[str, str]) -> float:
    truth_path, prediction_path = argument
    truth = np.memmap(truth_path, mode="r", dtype=np.float32)
    prediction = np.memmap(prediction_path, mode="r", dtype=np.float32)
    return float(spearmanr(truth, prediction).statistic)


def _global_spearman(
    truth_file: Path,
    inputs: list[tuple[str, str]],
    workers: int,
) -> dict[str, float]:
    """Per-method global Spearman; workers>1 computes methods in a process pool.

    Each method is an independent exact ``spearmanr`` over the same truth
    memmap, so the returned values are identical in serial and parallel mode.
    """
    if not inputs:
        return {}
    if workers <= 1:
        return {method: _spearman_pair((str(truth_file), prediction_path)) for method, prediction_path in inputs}
    values: list[float] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_spearman_pair, (str(truth_file), prediction_path)) for _, prediction_path in inputs]
        values = [future.result() for future in futures]
    return {method: values[index] for index, (method, _prediction_path) in enumerate(inputs)}


def metric_rows(
    refs: list[SystemRef],
    spec: dict[str, Any],
    cache_dir: Path,
    model_names: list[str],
    temporary_dir: Path,
    spearman_workers: int = 1,
    use_pdb_id: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], list[str]]:
    scoring = spec.get("scoring", {})
    truth_paths = [str(item) for item in spec["truth_paths"]]
    baseline_paths = {str(name): [str(item) for item in paths] for name, paths in scoring.get("baselines", {}).items()}
    all_methods = [*model_names, *baseline_paths]
    iodine_radius = float(scoring.get("iodine_core_radius_angs", 0.50))
    gfn2_threshold = float(scoring.get("gfn2_core_threshold", 0.35))
    mask_mode = str(scoring.get("mask_mode", "gfn2_iodine"))
    exclusion_radii = {
        int(atomic_number): float(radius)
        for atomic_number, radius in scoring.get("exclusion_radii_angs", {}).items()
    }
    test_probes = int(scoring.get("test_probes", 66000))
    valid: list[tuple[SystemRef, dict[str, np.ndarray], dict[str, int]]] = []
    unavailable: list[str] = []
    for ref in refs:
        parsed = score_arrays(
            ref, truth_paths, baseline_paths, iodine_radius, gfn2_threshold, test_probes,
            mask_mode, exclusion_radii,
        )
        if parsed is None:
            unavailable.append(ref.system_id)
        else:
            valid.append((ref, *parsed))
    total = {method: MetricAccumulator() for method in all_methods}
    low = {method: MetricAccumulator() for method in all_methods}
    high = {method: MetricAccumulator() for method in all_methods}
    count: dict[str, int] = {}
    n_points = sum(len(values["truth"]) for _, values, _ in valid)
    temporary_dir.mkdir(parents=True, exist_ok=True)
    truth_file = temporary_dir / "truth.float32.bin"
    truth_values = np.memmap(truth_file, mode="w+", dtype=np.float32, shape=(n_points,))
    offset = 0
    for ref, values, info in valid:
        truth = values["truth"]
        truth_values[offset:offset + len(truth)] = truth
        offset += len(truth)
        for key in info:
            count[key] = count.get(key, 0) + int(info[key])
    truth_values.flush()
    result: dict[str, dict[str, Any]] = {}
    spearman_inputs: list[tuple[str, str]] = []
    prediction_files: list[Path] = []
    for method_index, method in enumerate(all_methods):
        predicted_file = temporary_dir / f"prediction.float32.bin.{method_index}"
        predictions = np.memmap(predicted_file, mode="w+", dtype=np.float32, shape=(n_points,))
        offset = 0
        for ref, values, info in valid:
            truth = values["truth"]
            if method in baseline_paths:
                prediction = values[method]
            else:
                # ``score_arrays`` has already read this system's complete
                # point array to produce ``raw_points``.  Reusing that exact
                # count avoids a second HDF5 geometry read per model merely
                # to validate the released NPY cache length.
                full = load_prediction(
                    prediction_path(cache_dir, method, ref.system_id, use_pdb_id),
                    int(info["raw_points"]),
                )
                prediction = full[values["indices"]]
            total[method].update(truth, prediction)
            low_mask, high_mask = truth < 0.1, truth > 0.1
            if np.any(low_mask):
                low[method].update(truth[low_mask], prediction[low_mask])
            if np.any(high_mask):
                high[method].update(truth[high_mask], prediction[high_mask])
            predictions[offset:offset + len(truth)] = prediction
            offset += len(truth)
        predictions.flush()
        metrics = total[method].result()
        metrics.update(
            {
                "nmae_rho_lt_0p1_percent": low[method].result()["nmae_percent"],
                "nmae_rho_gt_0p1_percent": high[method].result()["nmae_percent"],
            }
        )
        result[method] = metrics
        del predictions
        prediction_files.append(predicted_file)
        spearman_inputs.append((method, str(predicted_file)))
    for method, value in _global_spearman(truth_file, spearman_inputs, spearman_workers).items():
        result[method]["spearman"] = value
    for predicted_file in prediction_files:
        predicted_file.unlink(missing_ok=True)
    del truth_values
    truth_file.unlink(missing_ok=True)
    try:
        temporary_dir.rmdir()
    except OSError:
        pass
    return (
        result,
        {
            "audit_systems": len(refs),
            "common_scored_systems": len(valid),
            "unavailable_for_common_scoring": unavailable,
            "raw_common_points": count["raw_points"],
            "evaluated_common_points": count["selected_points"],
            "iodine_lt_0p5_angs_excluded_points": count["iodine_excluded_points"],
            "gfn2_r_over_vdw_lt_threshold_excluded_points": count["gfn2_excluded_points"],
            "test_probes_per_system_cap": test_probes,
            "spearman": "exact global Spearman rank correlation",
        },
        unavailable,
    )


def write_table(results_dir: Path, title: str, method_order: list[str], metrics: dict[str, dict[str, Any]]) -> None:
    rows = [
        {
            "Method": name,
            "NMAE(total) [%]": metrics[name]["nmae_percent"],
            "NMAE(rho<0.1) [%]": metrics[name]["nmae_rho_lt_0p1_percent"],
            "NMAE(rho>0.1) [%]": metrics[name]["nmae_rho_gt_0p1_percent"],
            "MAE [e/Bohr^3]": metrics[name]["mae_au"],
            "RMSE [e/Bohr^3]": metrics[name]["rmse_au"],
            "Pearson": metrics[name]["pearson"],
            "Spearman": metrics[name]["spearman"],
            "n_points": metrics[name]["n_points"],
        }
        for name in method_order
    ]
    with (results_dir / "density_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(finite(rows))


def main() -> None:
    args = parse_args()
    spec_path = args.spec.expanduser().resolve()
    spec, root = load_spec(spec_path)
    data_dir = (
        args.data_dir.expanduser().resolve()
        if args.data_dir is not None
        else resolve(root, spec["data_dir"])
    )
    audit_csv = resolve(root, spec["audit_csv"])
    results_dir = (
        args.results_dir.expanduser().resolve()
        if args.results_dir is not None
        else resolve(root, spec["results_dir"])
    )
    cache_dir = (
        args.cache_dir.expanduser().resolve()
        if args.cache_dir is not None
        else resolve(root, spec["cache_dir"])
    )
    if not (data_dir.is_dir() or data_dir.is_file()):
        raise FileNotFoundError(data_dir)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    ids = audit_ids(audit_csv, spec.get("audit_count", 816))
    excluded = {str(item).lower() for item in spec.get("excluded_systems", [])}
    retained_ids = select_audit_ids(ids, excluded, args.limit_systems)
    if args.shard_count <= 0:
        raise ValueError("--shard-count must be positive")
    if not 0 <= args.shard_rank < args.shard_count:
        raise ValueError("--shard-rank must satisfy 0 <= shard-rank < shard-count")
    if args.shard_count > 1:
        retained_ids = retained_ids[args.shard_rank :: args.shard_count]
    prefix_match = str(spec.get("system_id_mode", "exact")) == "pdb_prefix"
    refs_by_id = index_systems(data_dir, set(retained_ids), prefix_match)
    refs = [refs_by_id[item] for item in retained_ids]
    if not refs:
        raise RuntimeError("no retained audited systems")
    use_pdb_id = str(spec.get("cache_naming", "system_id")) == "pdb_id"
    models = model_specs(spec, root)
    models = select_model_specs(models, str(args.only_models))
    model_artifacts = {
        item.name: {
            "checkpoint": portable_path(item.checkpoint),
            "checkpoint_sha256": sha256(item.checkpoint),
            "config": portable_path(item.config),
            "config_sha256": sha256(item.config),
            "proatom_override": portable_path(item.proatom_override) if item.proatom_override else None,
            "proatom_override_sha256": sha256(item.proatom_override) if item.proatom_override else None,
        }
        for item in models
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    if not args.aggregate_only:
        batch_size = int(args.batch_size) if args.batch_size is not None else int(spec.get("batch_size", 4096))
        timing = run_predictions(
            models, refs, cache_dir, batch_size, device, args.force_recompute, use_pdb_id
        )
        timing["shard_count"] = args.shard_count
        timing["shard_rank"] = args.shard_rank
        timing["audit_systems_total"] = len(ids)
        timing["retained_systems_in_shard"] = len(refs)
        atomic_json(results_dir / "inference_manifest.json", timing)
    if args.prediction_only:
        print(
            json.dumps(
                {
                    "status": "prediction_only_complete",
                    "systems": len(refs),
                    "models": [item.name for item in models],
                    "cache_dir": str(cache_dir),
                    "shard_count": args.shard_count,
                    "shard_rank": args.shard_rank,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    model_names = [item.name for item in models]
    # A process-unique scratch directory prevents two independent aggregation
    # runs from deleting each other's memmapped Spearman buffers.
    metrics, coverage, unavailable = metric_rows(
        refs,
        spec,
        cache_dir,
        model_names,
        results_dir / f".spearman_tmp.{os.getpid()}",
        int(args.spearman_workers),
        use_pdb_id,
    )
    write_table(
        results_dir,
        str(spec["name"]),
        [*model_names, *spec.get("scoring", {}).get("baselines", {})],
        metrics,
    )
    manifest = {
        "schema": "plsurface-density-benchmark-v2",
        "name": spec["name"],
        "spec": portable_path(spec_path),
        "spec_sha256": sha256(spec_path),
        "audit_csv": portable_path(audit_csv),
        "audit_csv_sha256": sha256(audit_csv),
        "data_artifact": data_artifact(data_dir),
        "prediction_cache": prediction_cache_artifact(cache_dir),
        "audit_pdb_ids": len(ids),
        "excluded_geometry_systems": sorted(excluded),
        "cached_audited_systems": len(refs),
        "model_artifacts": model_artifacts,
        "coverage": coverage,
        "metrics": metrics,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_json(results_dir / "benchmark_manifest.json", manifest)
    atomic_json(
        results_dir / "cache_coverage.json",
        {
            "audit_ids": ids,
            "excluded_geometry_systems": sorted(excluded),
            "cached_ids": [ref.system_id for ref in refs],
            "unavailable_for_common_scoring": unavailable,
        },
    )
    print(json.dumps(finite(manifest), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
