#!/usr/bin/env python3
"""Evaluate trained DeepDFT-PaiNN on ORCA R2SCAN-3c test complexes.

The labels are evaluated online from PySCF ``.chk`` files at uniformly spaced
ligand-pocket contact-surface points.  The contact-surface candidate set is the
shared IGMH definition in ``plsurface_common.surface``:

    ligand/pocket vdW-union overlap after scaling by igm_vdwscl,
    then promolecular density thresholding.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pyscf import lib
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deepdft_dataset.utils.mm_field import (  # noqa: E402
    build_mm_field_feature_dict,
    build_mm_field_feature_dict_torch,
)
from plsurface_common.surface import (  # noqa: E402
    ANGS_TO_BOHR,
    BOHR_TO_ANGS,
    compute_pro_density_batched,
    grid_points_from_mask,
    load_sto_table,
    prescreen_grid_structured,
    setup_grid,
)
from src.data.collate import collate_list_of_dicts  # noqa: E402
from src.inference import IGMHInferenceEngine  # noqa: E402


@dataclass(frozen=True)
class TestSystem:
    name: str
    root: Path
    chk_path: Path
    manifest_path: Path


def find_test_systems(prepared_dir: Path) -> list[TestSystem]:
    systems = []
    for root in sorted(p for p in prepared_dir.iterdir() if p.is_dir()):
        chk_files = sorted(root.glob("*.chk"))
        manifest_files = sorted(root.rglob("qmmm_region.json"))
        if not chk_files or not manifest_files:
            continue
        systems.append(
            TestSystem(
                name=root.name,
                root=root,
                chk_path=chk_files[0],
                manifest_path=manifest_files[0],
            )
        )
    return systems


def load_qmmm_inputs(system: TestSystem) -> dict[str, np.ndarray]:
    manifest = json.loads(system.manifest_path.read_text(encoding="utf-8"))
    model = manifest["model_inputs"]
    manifest_z = np.asarray(model["qm_model_z"], dtype=np.int64).reshape(-1)

    mol = lib.chkfile.load_mol(str(system.chk_path))
    chk_coords = mol.atom_coords(unit="Angstrom").astype(np.float32)
    chk_z = mol.atom_charges().astype(np.int64)
    if len(chk_z) != len(manifest_z):
        raise ValueError(
            f"{system.name}: chk QM atom count {len(chk_z)} != manifest {len(manifest_z)}"
        )
    if not np.array_equal(chk_z, manifest_z):
        raise ValueError(f"{system.name}: chk atomic numbers differ from qmmm_region.json")

    fragment_mask = np.asarray(model["fragment_mask"], dtype=np.int8).reshape(-1)
    link_atom_mask = np.asarray(
        model.get("link_atom_mask", np.zeros(len(chk_z), dtype=np.int8)),
        dtype=np.int8,
    ).reshape(-1)
    if len(fragment_mask) != len(chk_z) or len(link_atom_mask) != len(chk_z):
        raise ValueError(f"{system.name}: fragment/link mask length mismatch")

    mm_coords = np.asarray(model["mm_point_coords"], dtype=np.float32).reshape((-1, 3))
    mm_charges = np.asarray(model["mm_point_charges"], dtype=np.float32).reshape(-1)
    if len(mm_coords) != len(mm_charges):
        raise ValueError(f"{system.name}: MM point coords/charges length mismatch")

    return {
        "qm_coords": chk_coords,
        "qm_z": chk_z,
        "fragment_mask": fragment_mask,
        "link_atom_mask": link_atom_mask,
        "mm_coords": mm_coords,
        "mm_charges": mm_charges,
    }


def sample_contact_candidates(
    qm_coords_angs: np.ndarray,
    qm_z: np.ndarray,
    fragment_mask: np.ndarray,
    link_atom_mask: np.ndarray,
    sto_table: dict[int, dict[str, np.ndarray]],
    *,
    grid_spacing_angs: float,
    grid_aug3d_bohr: float,
    igm_vdwscl: float,
    promol_batch_size: int,
    max_grid_points: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    link_mask = link_atom_mask.astype(bool)
    ligand_idx = np.where((fragment_mask == 0) & ~link_mask)[0].astype(np.int64)
    pocket_idx = np.where((fragment_mask != 0) & ~link_mask)[0].astype(np.int64)
    if len(ligand_idx) == 0 or len(pocket_idx) == 0:
        raise ValueError("Empty ligand or pocket fragment after excluding link atoms")

    qm_coords_bohr = qm_coords_angs.astype(np.float32) * ANGS_TO_BOHR
    grid_info = setup_grid(
        qm_coords_bohr,
        grid_spacing=float(grid_spacing_angs) * ANGS_TO_BOHR,
        aug3d=float(grid_aug3d_bohr),
    )
    if int(grid_info["n_total"]) > int(max_grid_points):
        raise ValueError(f"Grid too large: {grid_info['n_total']} > {max_grid_points}")

    active_mask = prescreen_grid_structured(
        grid_info,
        qm_coords_bohr,
        qm_z,
        ligand_idx,
        pocket_idx,
        igm_vdwscl=float(igm_vdwscl),
    )
    active_points_bohr = grid_points_from_mask(grid_info, active_mask)
    rho_pro = compute_pro_density_batched(
        qm_coords_bohr,
        qm_z,
        active_points_bohr,
        sto_table,
        batch_size=int(promol_batch_size),
    )
    stats = {
        "grid_points": int(grid_info["n_total"]),
        "vdw_overlap_points": int(len(active_points_bohr)),
        "ligand_atoms": int(len(ligand_idx)),
        "pocket_atoms": int(len(pocket_idx)),
    }
    return active_points_bohr, rho_pro, stats


def eval_qm_density_gpu(
    chk_path: Path,
    points_angs: np.ndarray,
    *,
    gpu_id: int,
    batch_size: int,
) -> np.ndarray:
    import cupy as cp
    import gpu4pyscf.dft.numint as gpu_numint

    cp.cuda.Device(int(gpu_id)).use()
    mol = lib.chkfile.load_mol(str(chk_path))
    mol.precision = 1e-14
    dm_real = lib.chkfile.load(str(chk_path), "dm_real")
    if dm_real.ndim == 3:
        dm_real = dm_real[0] + dm_real[1]
    dm_cp = cp.asarray(dm_real, dtype=cp.float64)
    ni = gpu_numint.NumInt()

    out = np.zeros((len(points_angs),), dtype=np.float64)
    points_bohr = np.asarray(points_angs, dtype=np.float64) * ANGS_TO_BOHR
    for start in range(0, len(points_bohr), max(1, int(batch_size))):
        chunk = points_bohr[start:start + int(batch_size)]
        coords_cp = cp.asarray(chunk, dtype=cp.float64)
        ao = ni.eval_ao(mol, coords_cp, deriv=0)
        if ao.ndim != 2:
            raise RuntimeError(f"Unexpected AO shape for deriv=0: {ao.shape}")
        if ao.shape[0] != len(chunk) and ao.shape[1] == len(chunk):
            ao = ao.T
        if ao.shape[0] != len(chunk):
            raise RuntimeError(f"Cannot orient AO matrix: ao={ao.shape}, n={len(chunk)}")
        ao_dm = cp.dot(ao, dm_cp)
        rho_bohr = cp.sum(ao * ao_dm, axis=1)
        out[start:start + len(chunk)] = rho_bohr.get()
        del coords_cp, ao, ao_dm, rho_bohr
    cp.get_default_memory_pool().free_all_blocks()
    return (out / (BOHR_TO_ANGS ** 3)).astype(np.float32)


def eval_qm_density_cpu(
    chk_path: Path,
    points_angs: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    from pyscf.dft import numint

    mol = lib.chkfile.load_mol(str(chk_path))
    mol.precision = 1e-14
    dm_real = lib.chkfile.load(str(chk_path), "dm_real")
    if dm_real.ndim == 3:
        dm_real = dm_real[0] + dm_real[1]
    dm_real = np.asarray(dm_real, dtype=np.float64)

    out = np.zeros((len(points_angs),), dtype=np.float64)
    points_bohr = np.asarray(points_angs, dtype=np.float64) * ANGS_TO_BOHR
    for start in range(0, len(points_bohr), max(1, int(batch_size))):
        chunk = points_bohr[start:start + int(batch_size)]
        ao = numint.eval_ao(mol, chunk, deriv=0)
        ao_dm = np.dot(ao, dm_real)
        out[start:start + len(chunk)] = np.einsum("pi,pi->p", ao, ao_dm, optimize=True)
    return (out / (BOHR_TO_ANGS ** 3)).astype(np.float32)


def predict_rho_grid(
    engine: IGMHInferenceEngine,
    *,
    qm_coords: np.ndarray,
    qm_z: np.ndarray,
    fragment_mask: np.ndarray,
    mm_coords: np.ndarray,
    mm_charges: np.ndarray,
    qm_mm_potential: np.ndarray,
    qm_mm_field: np.ndarray,
    points_angs: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    all_rho = []
    for start in range(0, len(points_angs), max(1, int(batch_size))):
        probe_batch = points_angs[start:start + int(batch_size)]
        data_dict = {
            "qm_positions": qm_coords.astype(np.float32),
            "qm_numbers": qm_z.astype(np.int64),
            "qm_fragment_mask": fragment_mask.astype(np.int8),
            "mm_positions": mm_coords.astype(np.float32),
            "mm_charges": mm_charges.astype(np.float32),
            "qm_mm_potential": qm_mm_potential.astype(np.float32),
            "qm_mm_field": qm_mm_field.astype(np.float32),
            "qm_mm_field_valid": True,
            "probe_xyz": probe_batch.astype(np.float32),
        }
        graph_dict = engine.graph_ctor(data_dict)
        batch = collate_list_of_dicts([graph_dict], pin_memory=False)
        batch = {
            k: v.to(engine.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        with torch.no_grad():
            output = engine.model(batch)
            pred_log_rho = output["log_rho"] if isinstance(output, dict) else output
            p = int(batch["num_probes"][0].item())
            rho = torch.exp(torch.clamp(pred_log_rho[0, :p], min=-30.0, max=0.5))
        all_rho.append(rho.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(all_rho, axis=0)


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return float("nan")
    return float(spearmanr(x, y).correlation)


def mae_value(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0:
        return float("nan")
    return float(np.mean(np.abs(np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64))))


def finite_float(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {k: finite_float(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite_float(v) for v in value]
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared_dir", required=True)
    parser.add_argument("--config_path", default=str(PROJECT_ROOT / "configs/release/r2scan3c/painn_density.yaml"))
    parser.add_argument("--checkpoint_path", default=str(PROJECT_ROOT / "models/r2scan3c_painn_paper_archive/checkpoint.pt"))
    parser.add_argument("--sto_h5_path", default=str(PROJECT_ROOT / "data/free_atom_sto.h5"))
    parser.add_argument("--out_dir", default=str(PROJECT_ROOT / "reports/test_r2scan3c_surface_eval"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--torch_num_threads",
        type=int,
        default=0,
        help="PyTorch CPU intra-op threads. Use 0 to keep the PyTorch default.",
    )
    parser.add_argument("--label_gpu_id", type=int, default=0)
    parser.add_argument("--label_backend", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--thresholds", default="0.05,0.10,0.15,0.20")
    parser.add_argument("--grid_spacing_angs", type=float, default=0.3)
    parser.add_argument("--grid_aug3d_bohr", type=float, default=2.0)
    parser.add_argument("--igm_vdwscl", type=float, default=1.5)
    parser.add_argument("--rho_pro_max_au", type=float, default=0.20)
    parser.add_argument("--promol_batch_size", type=int, default=200000)
    parser.add_argument("--max_grid_points", type=int, default=200000000)
    parser.add_argument("--qm_batch_size", type=int, default=4096)
    parser.add_argument("--predict_batch_size", type=int, default=4096)
    parser.add_argument("--field_point_batch", type=int, default=4096)
    parser.add_argument("--field_mm_batch", type=int, default=8192)
    parser.add_argument("--limit_systems", type=int, default=0)
    parser.add_argument(
        "--reuse_nested_threshold_eval",
        action="store_true",
        help="Evaluate labels/predictions once at the largest rho threshold and reuse nested subsets.",
    )
    parser.add_argument(
        "--exclude_systems",
        default="",
        help="Comma-separated prepared system directory names to exclude, e.g. 4u5t_78_complex",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.torch_num_threads < 0:
        raise ValueError("--torch_num_threads must be >= 0")
    if args.torch_num_threads:
        torch.set_num_threads(int(args.torch_num_threads))

    prepared_dir = Path(args.prepared_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    thresholds = [float(x) for x in str(args.thresholds).split(",") if x.strip()]
    if max(thresholds) > float(args.rho_pro_max_au):
        raise ValueError("--rho_pro_max_au must be >= max(thresholds)")

    excluded_systems = {
        x.strip()
        for x in str(args.exclude_systems).split(",")
        if x.strip()
    }
    systems = [s for s in find_test_systems(prepared_dir) if s.name not in excluded_systems]
    if args.limit_systems > 0:
        systems = systems[: int(args.limit_systems)]
    if not systems:
        raise SystemExit(f"No test systems found under {prepared_dir}")

    print(f"[Eval] systems={len(systems)} thresholds={thresholds}")
    sto_table = load_sto_table(args.sto_h5_path)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t_model0 = time.perf_counter()
    engine = IGMHInferenceEngine(
        args.config_path,
        args.checkpoint_path,
        args.sto_h5_path,
        device=device,
    )
    model_load_seconds = time.perf_counter() - t_model0

    per_system: list[dict[str, Any]] = []
    threshold_values: dict[float, dict[str, list[np.ndarray] | float]] = {
        thr: {"target": [], "pred": [], "qm_seconds": 0.0, "predict_seconds": 0.0}
        for thr in thresholds
    }
    shared_sampling_seconds = 0.0
    failed: list[dict[str, str]] = []
    script_t0 = time.perf_counter()

    for system in systems:
        try:
            sys_t0 = time.perf_counter()
            q = load_qmmm_inputs(system)
            field_t0 = time.perf_counter()
            if device.type == "cuda":
                field = build_mm_field_feature_dict_torch(
                    q["qm_coords"],
                    q["mm_coords"],
                    q["mm_charges"],
                    device=str(device),
                    point_batch=int(args.field_point_batch),
                    mm_batch=int(args.field_mm_batch),
                )
            else:
                field = build_mm_field_feature_dict(
                    q["qm_coords"],
                    q["mm_coords"],
                    q["mm_charges"],
                    point_batch=int(args.field_point_batch),
                    mm_batch=int(args.field_mm_batch),
                )
            field_seconds = time.perf_counter() - field_t0

            sample_t0 = time.perf_counter()
            active_points_bohr, rho_pro, sample_stats = sample_contact_candidates(
                q["qm_coords"],
                q["qm_z"],
                q["fragment_mask"],
                q["link_atom_mask"],
                sto_table,
                grid_spacing_angs=float(args.grid_spacing_angs),
                grid_aug3d_bohr=float(args.grid_aug3d_bohr),
                igm_vdwscl=float(args.igm_vdwscl),
                promol_batch_size=int(args.promol_batch_size),
                max_grid_points=int(args.max_grid_points),
            )
            sample_seconds = time.perf_counter() - sample_t0
            shared_sampling_seconds += sample_seconds
            print(
                f"[Eval] {system.name}: active={len(active_points_bohr)} "
                f"sample={sample_seconds:.2f}s field={field_seconds:.2f}s"
            )

            if args.reuse_nested_threshold_eval:
                max_thr = max(thresholds)
                max_mask = rho_pro <= float(max_thr)
                max_points_angs = (active_points_bohr[max_mask] * BOHR_TO_ANGS).astype(np.float32)
                if len(max_points_angs) == 0:
                    continue

                qm_t0 = time.perf_counter()
                if args.label_backend == "gpu":
                    max_target_rho = eval_qm_density_gpu(
                        system.chk_path,
                        max_points_angs,
                        gpu_id=int(args.label_gpu_id),
                        batch_size=int(args.qm_batch_size),
                    )
                else:
                    max_target_rho = eval_qm_density_cpu(
                        system.chk_path,
                        max_points_angs,
                        batch_size=int(args.qm_batch_size),
                    )
                max_qm_seconds = time.perf_counter() - qm_t0

                pred_t0 = time.perf_counter()
                max_pred_rho = predict_rho_grid(
                    engine,
                    qm_coords=q["qm_coords"],
                    qm_z=q["qm_z"],
                    fragment_mask=q["fragment_mask"],
                    mm_coords=q["mm_coords"],
                    mm_charges=q["mm_charges"],
                    qm_mm_potential=field["qm_mm_potential"],
                    qm_mm_field=field["qm_mm_field"],
                    points_angs=max_points_angs,
                    batch_size=int(args.predict_batch_size),
                )
                max_predict_seconds = time.perf_counter() - pred_t0
                max_rho_pro = rho_pro[max_mask]

                for thr in thresholds:
                    submask = max_rho_pro <= float(thr)
                    target_rho = max_target_rho[submask]
                    pred_rho = max_pred_rho[submask]
                    if len(target_rho) == 0:
                        continue
                    fraction = float(len(target_rho)) / float(len(max_target_rho))
                    qm_seconds = max_qm_seconds * fraction
                    predict_seconds = max_predict_seconds * fraction

                    threshold_values[thr]["target"].append(target_rho)
                    threshold_values[thr]["pred"].append(pred_rho)
                    threshold_values[thr]["qm_seconds"] = float(threshold_values[thr]["qm_seconds"]) + qm_seconds
                    threshold_values[thr]["predict_seconds"] = float(threshold_values[thr]["predict_seconds"]) + predict_seconds
                    per_system.append(
                        {
                            "system": system.name,
                            "threshold_au": thr,
                            "n_points": int(len(target_rho)),
                            "pearson": pearson_corr(target_rho, pred_rho),
                            "spearman": spearman_corr(target_rho, pred_rho),
                            "mae": mae_value(target_rho, pred_rho),
                            "sampling_seconds": sample_seconds,
                            "mm_field_seconds": field_seconds,
                            "qm_seconds": qm_seconds,
                            "predict_seconds": predict_seconds,
                            "time_seconds": sample_seconds + field_seconds + qm_seconds + predict_seconds,
                            **sample_stats,
                        }
                    )
                    print(
                        f"  thr={thr:.2f} n={len(target_rho)} "
                        f"r={per_system[-1]['pearson']:.4f} "
                        f"rho={per_system[-1]['spearman']:.4f} "
                        f"mae={per_system[-1]['mae']:.6g} "
                        f"qm~={qm_seconds:.2f}s pred~={predict_seconds:.2f}s"
                    )
                continue

            for thr in thresholds:
                mask = rho_pro <= float(thr)
                points_angs = (active_points_bohr[mask] * BOHR_TO_ANGS).astype(np.float32)
                if len(points_angs) == 0:
                    continue

                qm_t0 = time.perf_counter()
                if args.label_backend == "gpu":
                    target_rho = eval_qm_density_gpu(
                        system.chk_path,
                        points_angs,
                        gpu_id=int(args.label_gpu_id),
                        batch_size=int(args.qm_batch_size),
                    )
                else:
                    target_rho = eval_qm_density_cpu(
                        system.chk_path,
                        points_angs,
                        batch_size=int(args.qm_batch_size),
                    )
                qm_seconds = time.perf_counter() - qm_t0

                pred_t0 = time.perf_counter()
                pred_rho = predict_rho_grid(
                    engine,
                    qm_coords=q["qm_coords"],
                    qm_z=q["qm_z"],
                    fragment_mask=q["fragment_mask"],
                    mm_coords=q["mm_coords"],
                    mm_charges=q["mm_charges"],
                    qm_mm_potential=field["qm_mm_potential"],
                    qm_mm_field=field["qm_mm_field"],
                    points_angs=points_angs,
                    batch_size=int(args.predict_batch_size),
                )
                predict_seconds = time.perf_counter() - pred_t0

                threshold_values[thr]["target"].append(target_rho)
                threshold_values[thr]["pred"].append(pred_rho)
                threshold_values[thr]["qm_seconds"] = float(threshold_values[thr]["qm_seconds"]) + qm_seconds
                threshold_values[thr]["predict_seconds"] = float(threshold_values[thr]["predict_seconds"]) + predict_seconds

                per_system.append(
                    {
                        "system": system.name,
                        "threshold_au": thr,
                        "n_points": int(len(points_angs)),
                        "pearson": pearson_corr(target_rho, pred_rho),
                        "spearman": spearman_corr(target_rho, pred_rho),
                        "mae": mae_value(target_rho, pred_rho),
                        "sampling_seconds": sample_seconds,
                        "mm_field_seconds": field_seconds,
                        "qm_seconds": qm_seconds,
                        "predict_seconds": predict_seconds,
                        "time_seconds": sample_seconds + field_seconds + qm_seconds + predict_seconds,
                        **sample_stats,
                    }
                )
                print(
                    f"  thr={thr:.2f} n={len(points_angs)} "
                    f"r={per_system[-1]['pearson']:.4f} "
                    f"rho={per_system[-1]['spearman']:.4f} "
                    f"mae={per_system[-1]['mae']:.6g} "
                    f"qm={qm_seconds:.2f}s pred={predict_seconds:.2f}s"
                )

            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"[Eval] {system.name} done in {time.perf_counter() - sys_t0:.2f}s")

        except Exception as exc:
            failed.append({"system": system.name, "error": repr(exc)})
            print(f"[Eval][FAIL] {system.name}: {exc}", file=sys.stderr, flush=True)

    summary = []
    for thr in thresholds:
        targets = threshold_values[thr]["target"]
        preds = threshold_values[thr]["pred"]
        if targets and preds:
            y = np.concatenate(targets).astype(np.float64)
            p = np.concatenate(preds).astype(np.float64)
        else:
            y = np.zeros((0,), dtype=np.float64)
            p = np.zeros((0,), dtype=np.float64)
        qm_seconds = float(threshold_values[thr]["qm_seconds"])
        predict_seconds = float(threshold_values[thr]["predict_seconds"])
        summary.append(
            {
                "threshold_au": thr,
                "n_systems": int(sum(1 for row in per_system if row["threshold_au"] == thr)),
                "n_points": int(len(y)),
                "pearson": pearson_corr(y, p),
                "spearman": spearman_corr(y, p),
                "mae": mae_value(y, p),
                "sampling_seconds": shared_sampling_seconds,
                "qm_seconds": qm_seconds,
                "predict_seconds": predict_seconds,
                "time_seconds": shared_sampling_seconds + qm_seconds + predict_seconds,
            }
        )

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "prepared_dir": str(prepared_dir),
        "config_path": str(args.config_path),
        "checkpoint_path": str(args.checkpoint_path),
        "sto_h5_path": str(args.sto_h5_path),
        "device": str(device),
        "torch_num_threads": torch.get_num_threads(),
        "label_gpu_id": int(args.label_gpu_id),
        "label_backend": str(args.label_backend),
        "timing_mode": (
            "proportional_from_nested_max_threshold"
            if args.reuse_nested_threshold_eval
            else "direct_per_threshold"
        ),
        "excluded_systems": sorted(excluded_systems),
        "grid_spacing_angs": float(args.grid_spacing_angs),
        "igm_vdwscl": float(args.igm_vdwscl),
        "thresholds_au": thresholds,
        "model_load_seconds": model_load_seconds,
        "wall_seconds": time.perf_counter() - script_t0,
        "summary": summary,
        "per_system": per_system,
        "failed": failed,
    }

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"metrics_{stamp}.json"
    summary_csv = out_dir / f"summary_{stamp}.csv"
    per_system_csv = out_dir / f"per_system_{stamp}.csv"
    json_path.write_text(json.dumps(finite_float(payload), indent=2), encoding="utf-8")

    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()) if summary else [])
        writer.writeheader()
        writer.writerows(finite_float(summary))

    if per_system:
        with per_system_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_system[0].keys()))
            writer.writeheader()
            writer.writerows(finite_float(per_system))

    print("[Eval] Summary")
    for row in summary:
        print(
            f"  rho_pro<={row['threshold_au']:.2f} a.u. "
            f"n={row['n_points']} Pearson={row['pearson']:.6f} "
            f"Spearman={row['spearman']:.6f} MAE={row['mae']:.6g} "
            f"Time={row['time_seconds']:.2f}s"
        )
    print(f"[Eval] JSON: {json_path}")
    print(f"[Eval] CSV: {summary_csv}")
    if failed:
        print(f"[Eval] Failed systems: {len(failed)}", file=sys.stderr)


if __name__ == "__main__":
    main()
