#!/usr/bin/env python3
"""Recompute QMField density metrics from the released per-PDB NPY caches.

The released NN test caches use exactly one format everywhere: one ``float32``
``<pdb_id>.npy`` array per system.  This tool validates those caches against
the frozen HDF5, recomputes the scalar metrics, adds the exact global Spearman
rank correlation, and cross-checks every value against the online metrics
recorded in the merged result JSON.  It never loads a model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.train_qmmm import load_config_file, prepare_training_config

from benchmark.common import atomic_json_shard, pdb_id_from_system
from benchmark.metrics import (
    empty_bundle,
    exact_spearman,
    finalize_density_only_metrics,
    update_density_raw,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="subcommand", required=True)

    from_npy = subcommands.add_parser("from-npy", help="recompute metrics from released per-PDB NPY caches")
    from_npy.add_argument("--merged", type=Path, required=True)
    from_npy.add_argument("--data-h5", type=Path, required=True)
    from_npy.add_argument("--cache-dir", type=Path, required=True)
    from_npy.add_argument(
        "--skip-online-check",
        action="store_true",
        help="skip the online-vs-recomputed metric comparison (verification runs without frozen online metrics)",
    )
    return parser


def read_targets(group: h5py.Group) -> np.ndarray:
    target = [group["labels/rho_au"][:].astype(np.float32, copy=False)]
    dense = group.get("nci_dense")
    if dense is not None and bool(dense.attrs.get("complete", False)):
        target.append(dense["labels/rho_au"][:].astype(np.float32, copy=False))
    return np.concatenate(target)


def density_valid_mask(
    group: h5py.Group,
    target: np.ndarray,
    exclusions: dict[int, float],
) -> np.ndarray:
    mask = np.isfinite(target) & (target > 1.0e-12)
    if not exclusions:
        return mask
    points = [group["points/xyz_angs"][:].astype(np.float32, copy=False)]
    dense = group.get("nci_dense")
    if dense is not None and bool(dense.attrs.get("complete", False)):
        points.append(dense["points/xyz_angs"][:].astype(np.float32, copy=False))
    xyz = np.concatenate(points)
    qm_xyz = group["qm/positions_angs"][:].astype(np.float32, copy=False)
    qm_z = group["qm/atomic_numbers"][:].astype(np.int64, copy=False)
    for atomic_number, radius_angs in exclusions.items():
        atoms = qm_xyz[qm_z == atomic_number]
        if not len(atoms):
            continue
        excluded = np.zeros(len(xyz), dtype=bool)
        for atom in atoms:
            excluded |= np.einsum("ij,ij->i", xyz - atom, xyz - atom) < radius_angs**2
        mask &= ~excluded
    return mask


def run_from_npy(args: argparse.Namespace) -> None:
    merged_path = args.merged.expanduser().resolve()
    data_path = args.data_h5.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    payload = json.loads(merged_path.read_text(encoding="utf-8"))
    if not bool(payload.get("density_only", False)):
        raise RuntimeError("merged result is not density-only")

    os.environ.setdefault("PLSURFACE_DATA_ROOT", str(data_path.parent))
    config_path = Path(payload["config"]).expanduser()
    if not config_path.is_absolute():
        config_path = PROJECT / config_path
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"merged result references missing config: {config_path}")
    config = prepare_training_config(load_config_file(config_path))
    exclusions = {
        int(atomic_number): float(radius)
        for atomic_number, radius in config.get("loss", {}).get(
            "density_exclusion_radii_angs", {}
        ).items()
    }
    bundle = empty_bundle()
    prediction_chunks: list[np.ndarray] = []
    target_chunks: list[np.ndarray] = []
    files: list[str] = []
    with h5py.File(data_path, "r") as handle:
        systems = sorted(handle.keys())
        pdb_ids = [pdb_id_from_system(system) for system in systems]
        if len(systems) != int(payload["systems"]):
            raise RuntimeError(f"HDF5 systems={len(systems)} but merged systems={payload['systems']}")
        if len(set(pdb_ids)) != len(pdb_ids):
            raise RuntimeError("duplicate four-character PDB IDs")
        expected_files = {f"{pdb_id}.npy" for pdb_id in pdb_ids}
        actual_files = {path.name for path in cache_dir.glob("*.npy")}
        if actual_files != expected_files:
            raise RuntimeError(
                f"cache coverage mismatch: missing={sorted(expected_files-actual_files)[:10]} "
                f"extra={sorted(actual_files-expected_files)[:10]}"
            )
        for system, pdb_id in zip(systems, pdb_ids):
            cache_path = cache_dir / f"{pdb_id}.npy"
            prediction = np.load(cache_path, allow_pickle=False)
            target = read_targets(handle[system])
            if prediction.dtype != np.float32 or prediction.shape != target.shape:
                raise RuntimeError(
                    f"{cache_path}: expected float32 {target.shape}, got {prediction.dtype} {prediction.shape}"
                )
            if not np.isfinite(prediction).all():
                raise RuntimeError(f"{cache_path}: non-finite prediction")
            mask = density_valid_mask(handle[system], target, exclusions)
            raw_proxy = np.log(np.maximum(prediction, np.finfo(np.float32).tiny))
            update_density_raw(bundle["global"], raw_proxy, prediction, target, mask)
            update_density_raw(
                bundle["rho_lt_0p1"], raw_proxy, prediction, target, mask & (target < 0.1)
            )
            update_density_raw(
                bundle["rho_gt_0p1"], raw_proxy, prediction, target, mask & (target > 0.1)
            )
            valid = mask & np.isfinite(prediction)
            prediction_chunks.append(prediction[valid].astype(np.float64))
            target_chunks.append(target[valid].astype(np.float64))
            files.append(cache_path.name)

    spearman = exact_spearman(prediction_chunks, target_chunks)

    metrics = finalize_density_only_metrics(bundle)
    metrics["density_spearman_r"] = spearman
    if not args.skip_online_check:
        online = payload.get("metrics", {})
        for key in (
            "density_nmape_pct",
            "rho_lt_0p1_density_nmape_pct",
            "rho_gt_0p1_density_nmape_pct",
            "density_mae",
            "density_rmse",
            "density_pearson_r",
        ):
            if not np.isclose(float(metrics[key]), float(online[key]), rtol=5e-7, atol=1e-12):
                raise RuntimeError(f"NPY-recomputed {key} differs from online metric")
    payload["metrics"] = metrics
    payload["metrics_recomputed_from_npy"] = True
    payload["cache_metric_schema"] = "density-npy-metrics-v1"
    payload["cache_dir"] = str(cache_dir)
    payload["cache_files"] = len(files)
    payload["cache_dtype"] = "float32"
    payload["cache_shape"] = [66_000]
    payload["metric_recompute_config"] = str(config_path)
    payload["density_exclusion_radii_angs"] = {
        str(key): value for key, value in exclusions.items()
    }
    atomic_json_shard(merged_path, payload)
    print(json.dumps({"systems": len(files), "metrics": metrics}, indent=2))


def main() -> None:
    args = build_parser().parse_args()
    if args.subcommand == "from-npy":
        run_from_npy(args)
    else:  # pragma: no cover - argparse enforces the subcommand set
        raise ValueError(f"unknown subcommand: {args.subcommand}")


if __name__ == "__main__":
    main()
