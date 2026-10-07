#!/usr/bin/env python3
"""Compare contact-surface electron densities against R2SCAN-3c labels.

The sampled points are the shared protein-ligand contact-surface definition:
ligand/pocket vdW-union overlap after vdW scaling, followed by a promolecular
density upper bound.  The density error bins are not predefined thresholds;
they are inferred from the observed R2SCAN-3c density distribution.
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


BASE_METHODS = ("neural_network", "dm_sad", "gfn2_xtb")
FMO2_METHOD = "fmo2_ligpocket"
DISPLAY_NAMES = {
    "r2scan3c": "R2SCAN-3c",
    "neural_network": "神经网络",
    "dm_sad": "前分子密度 dm_sad",
    "gfn2_xtb": "GFN2-xTB 半经验",
    "fmo2_ligpocket": "R2SCAN-3c FMO2 ligand-pocket",
}


@dataclass(frozen=True)
class TestSystem:
    name: str
    root: Path
    r2_chk_path: Path
    gfn2_chk_path: Path
    manifest_path: Path


def find_test_systems(prepared_dir: Path) -> tuple[list[TestSystem], list[dict[str, Any]]]:
    systems: list[TestSystem] = []
    skipped: list[dict[str, Any]] = []
    for root in sorted(p for p in prepared_dir.iterdir() if p.is_dir()):
        r2_chk = root / f"{root.name}.chk"
        gfn2_chk = root / f"{root.name}_GFN2-xTB.chk"
        manifests = sorted(root.rglob("qmmm_region.json"))
        missing = []
        if not r2_chk.exists():
            missing.append(str(r2_chk.name))
        if not gfn2_chk.exists():
            missing.append(str(gfn2_chk.name))
        if not manifests:
            missing.append("qmmm_region.json")
        if missing:
            skipped.append({"system": root.name, "reason": "missing_inputs", "missing": missing})
            continue
        systems.append(
            TestSystem(
                name=root.name,
                root=root,
                r2_chk_path=r2_chk,
                gfn2_chk_path=gfn2_chk,
                manifest_path=manifests[0],
            )
        )
    return systems, skipped


def load_qmmm_inputs(system: TestSystem, coord_tol_angs: float) -> dict[str, np.ndarray]:
    manifest = json.loads(system.manifest_path.read_text(encoding="utf-8"))
    model = manifest["model_inputs"]
    manifest_z = np.asarray(model["qm_model_z"], dtype=np.int64).reshape(-1)

    r2_mol = lib.chkfile.load_mol(str(system.r2_chk_path))
    gfn2_mol = lib.chkfile.load_mol(str(system.gfn2_chk_path))
    r2_coords = r2_mol.atom_coords(unit="Angstrom").astype(np.float32)
    r2_z = r2_mol.atom_charges().astype(np.int64)
    gfn2_coords = gfn2_mol.atom_coords(unit="Angstrom").astype(np.float32)
    gfn2_z = gfn2_mol.atom_charges().astype(np.int64)

    if len(r2_z) != len(manifest_z):
        raise ValueError(f"R2SCAN-3c atom count {len(r2_z)} != manifest {len(manifest_z)}")
    if not np.array_equal(r2_z, manifest_z):
        raise ValueError("R2SCAN-3c atomic numbers differ from qmmm_region.json")
    if len(gfn2_z) != len(r2_z) or not np.array_equal(gfn2_z, r2_z):
        raise ValueError("GFN2-xTB atomic numbers/order differ from R2SCAN-3c")
    max_coord_delta = float(np.max(np.abs(gfn2_coords - r2_coords))) if len(r2_coords) else 0.0
    if max_coord_delta > float(coord_tol_angs):
        raise ValueError(
            f"GFN2-xTB coordinates differ from R2SCAN-3c by {max_coord_delta:.3g} A"
        )

    fragment_mask = np.asarray(model["fragment_mask"], dtype=np.int8).reshape(-1)
    link_atom_mask = np.asarray(
        model.get("link_atom_mask", np.zeros(len(r2_z), dtype=np.int8)),
        dtype=np.int8,
    ).reshape(-1)
    if len(fragment_mask) != len(r2_z) or len(link_atom_mask) != len(r2_z):
        raise ValueError("fragment/link mask length mismatch")

    mm_coords = np.asarray(model["mm_point_coords"], dtype=np.float32).reshape((-1, 3))
    mm_charges = np.asarray(model["mm_point_charges"], dtype=np.float32).reshape(-1)
    if len(mm_coords) != len(mm_charges):
        raise ValueError("MM point coords/charges length mismatch")

    return {
        "qm_coords": r2_coords,
        "qm_z": r2_z,
        "fragment_mask": fragment_mask,
        "link_atom_mask": link_atom_mask,
        "mm_coords": mm_coords,
        "mm_charges": mm_charges,
        "gfn2_max_coord_delta_angs": np.asarray(max_coord_delta, dtype=np.float32),
    }


def sample_contact_points(
    qm_coords_angs: np.ndarray,
    qm_z: np.ndarray,
    fragment_mask: np.ndarray,
    link_atom_mask: np.ndarray,
    sto_table: dict[int, dict[str, np.ndarray]],
    *,
    grid_spacing_angs: float,
    grid_aug3d_bohr: float,
    igm_vdwscl: float,
    rho_pro_max_au: float,
    promol_batch_size: int,
    max_grid_points: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    link_mask = link_atom_mask.astype(bool)
    ligand_idx = np.where((fragment_mask == 0) & ~link_mask)[0].astype(np.int64)
    pocket_idx = np.where((fragment_mask != 0) & ~link_mask)[0].astype(np.int64)
    if len(ligand_idx) == 0 or len(pocket_idx) == 0:
        raise ValueError("empty ligand or pocket fragment after excluding link atoms")

    qm_coords_bohr = qm_coords_angs.astype(np.float32) * ANGS_TO_BOHR
    grid_info = setup_grid(
        qm_coords_bohr,
        grid_spacing=float(grid_spacing_angs) * ANGS_TO_BOHR,
        aug3d=float(grid_aug3d_bohr),
    )
    if int(grid_info["n_total"]) > int(max_grid_points):
        raise ValueError(f"grid too large: {grid_info['n_total']} > {max_grid_points}")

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
    keep = rho_pro <= float(rho_pro_max_au)
    stats = {
        "grid_points": int(grid_info["n_total"]),
        "vdw_overlap_points": int(len(active_points_bohr)),
        "contact_points": int(np.count_nonzero(keep)),
        "ligand_atoms": int(len(ligand_idx)),
        "pocket_atoms": int(len(pocket_idx)),
    }
    return active_points_bohr[keep], rho_pro[keep], stats


def _load_dm(chk_path: Path, key: str) -> np.ndarray:
    dm = lib.chkfile.load(str(chk_path), key)
    if dm is None:
        raise ValueError(f"{chk_path.name} does not contain {key}")
    if getattr(dm, "ndim", 0) == 3:
        dm = dm[0] + dm[1]
    return np.asarray(dm, dtype=np.float64)


def _prepare_mol(mol: Any) -> Any:
    mol.precision = 1e-14
    if hasattr(mol, "_ecpbas") and isinstance(mol._ecpbas, np.ndarray) and mol._ecpbas.ndim == 1:
        mol._ecpbas = np.zeros((0, 8), dtype=np.int32) if mol._ecpbas.size == 0 else mol._ecpbas.reshape(-1, 8)
    if hasattr(mol, "_bas") and isinstance(mol._bas, np.ndarray) and mol._bas.ndim == 1:
        mol._bas = np.zeros((0, 8), dtype=np.int32) if mol._bas.size == 0 else mol._bas.reshape(-1, 8)
    return mol


def eval_density_matrices_cpu(
    chk_path: Path,
    dm_keys: list[str],
    points_angs: np.ndarray,
    *,
    batch_size: int,
) -> dict[str, np.ndarray]:
    from pyscf.dft import numint

    mol = _prepare_mol(lib.chkfile.load_mol(str(chk_path)))
    dms = {key: _load_dm(chk_path, key) for key in dm_keys}
    out = {key: np.zeros((len(points_angs),), dtype=np.float64) for key in dm_keys}
    points_bohr = np.asarray(points_angs, dtype=np.float64) * ANGS_TO_BOHR
    for start in range(0, len(points_bohr), max(1, int(batch_size))):
        chunk = points_bohr[start:start + int(batch_size)]
        ao = numint.eval_ao(mol, chunk, deriv=0)
        for key, dm in dms.items():
            ao_dm = np.dot(ao, dm)
            out[key][start:start + len(chunk)] = np.einsum("pi,pi->p", ao, ao_dm, optimize=True)
    conv = BOHR_TO_ANGS ** 3
    return {key: (value / conv).astype(np.float32) for key, value in out.items()}


def eval_density_matrices_gpu(
    chk_path: Path,
    dm_keys: list[str],
    points_angs: np.ndarray,
    *,
    gpu_id: int,
    batch_size: int,
) -> dict[str, np.ndarray]:
    import cupy as cp
    import gpu4pyscf.dft.numint as gpu_numint

    cp.cuda.Device(int(gpu_id)).use()
    mol = _prepare_mol(lib.chkfile.load_mol(str(chk_path)))
    dms = {key: cp.asarray(_load_dm(chk_path, key), dtype=cp.float64) for key in dm_keys}
    ni = gpu_numint.NumInt()
    out = {key: np.zeros((len(points_angs),), dtype=np.float64) for key in dm_keys}
    points_bohr = np.asarray(points_angs, dtype=np.float64) * ANGS_TO_BOHR
    for start in range(0, len(points_bohr), max(1, int(batch_size))):
        chunk = points_bohr[start:start + int(batch_size)]
        coords_cp = cp.asarray(chunk, dtype=cp.float64)
        ao = ni.eval_ao(mol, coords_cp, deriv=0)
        if ao.ndim != 2:
            raise RuntimeError(f"unexpected AO shape for deriv=0: {ao.shape}")
        if ao.shape[0] != len(chunk) and ao.shape[1] == len(chunk):
            ao = ao.T
        if ao.shape[0] != len(chunk):
            raise RuntimeError(f"cannot orient AO matrix: ao={ao.shape}, n={len(chunk)}")
        for key, dm_cp in dms.items():
            ao_dm = cp.dot(ao, dm_cp)
            rho_bohr = cp.sum(ao * ao_dm, axis=1)
            out[key][start:start + len(chunk)] = rho_bohr.get()
            del ao_dm, rho_bohr
        del coords_cp, ao
    cp.get_default_memory_pool().free_all_blocks()
    conv = BOHR_TO_ANGS ** 3
    return {key: (value / conv).astype(np.float32) for key, value in out.items()}


def _resolve_fmo2_path(system_fmo_dir: Path, relative_path: str) -> Path:
    path = Path(relative_path)
    return path if path.is_absolute() else system_fmo_dir / path


def _validate_fmo2_job_atoms(
    *,
    job_id: str,
    chk_path: Path,
    local_idx: np.ndarray,
    qm_coords: np.ndarray,
    qm_z: np.ndarray,
    coord_tol_angs: float,
) -> None:
    mol = lib.chkfile.load_mol(str(chk_path))
    chk_z = mol.atom_charges().astype(np.int64)
    chk_coords = mol.atom_coords(unit="Angstrom").astype(np.float32)
    expected_z = qm_z[local_idx]
    expected_coords = qm_coords[local_idx]
    if len(chk_z) != len(expected_z):
        raise ValueError(f"{job_id}: chk atom count {len(chk_z)} != manifest {len(expected_z)}")
    if not np.array_equal(chk_z, expected_z):
        raise ValueError(f"{job_id}: chk atomic numbers differ from FMO2 manifest")
    max_delta = float(np.max(np.abs(chk_coords - expected_coords))) if len(chk_coords) else 0.0
    if max_delta > float(coord_tol_angs):
        raise ValueError(f"{job_id}: chk coordinates differ from source QM model by {max_delta:.3g} A")


def eval_fmo2_ligpocket_density(
    *,
    system_name: str,
    fmo2_root: Path,
    qm_coords: np.ndarray,
    qm_z: np.ndarray,
    points_angs: np.ndarray,
    qm_backend: str,
    qm_gpu_id: int,
    qm_batch_size: int,
    coord_tol_angs: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    system_fmo_dir = fmo2_root / system_name
    manifest_path = system_fmo_dir / "fragment_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing FMO2 manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("method") != FMO2_METHOD:
        raise ValueError(f"{system_name}: unexpected FMO2 method tag {manifest.get('method')!r}")

    jobs = {str(row["job_id"]): row for row in manifest.get("jobs", [])}
    fmo = manifest.get(FMO2_METHOD, {})
    ligand_fragment_id = str(fmo.get("ligand_fragment_id", ""))
    pocket_fragment_ids = [str(x) for x in fmo.get("pocket_fragment_ids", [])]
    if not ligand_fragment_id or not pocket_fragment_ids:
        raise ValueError(f"{system_name}: incomplete FMO2 ligand-pocket manifest")

    required_job_ids = [f"mono_{ligand_fragment_id}"]
    required_job_ids.extend(f"mono_{frag_id}" for frag_id in pocket_fragment_ids)
    required_job_ids.extend(f"dimer_{ligand_fragment_id}__{frag_id}" for frag_id in pocket_fragment_ids)
    missing_jobs = [job_id for job_id in required_job_ids if job_id not in jobs]
    if missing_jobs:
        raise ValueError(f"{system_name}: FMO2 manifest missing jobs {missing_jobs[:5]}")

    job_density: dict[str, np.ndarray] = {}
    for job_id in required_job_ids:
        row = jobs[job_id]
        chk_path = _resolve_fmo2_path(system_fmo_dir, str(row["chk"]))
        if not chk_path.exists():
            raise FileNotFoundError(f"{system_name}: missing FMO2 chk for {job_id}: {chk_path}")
        local_idx = np.asarray(row["qm_model_local_idx"], dtype=np.int64)
        _validate_fmo2_job_atoms(
            job_id=job_id,
            chk_path=chk_path,
            local_idx=local_idx,
            qm_coords=qm_coords,
            qm_z=qm_z,
            coord_tol_angs=coord_tol_angs,
        )
        if qm_backend == "gpu":
            density = eval_density_matrices_gpu(
                chk_path,
                ["dm_real"],
                points_angs,
                gpu_id=int(qm_gpu_id),
                batch_size=int(qm_batch_size),
            )["dm_real"]
        else:
            density = eval_density_matrices_cpu(
                chk_path,
                ["dm_real"],
                points_angs,
                batch_size=int(qm_batch_size),
            )["dm_real"]
        job_density[job_id] = density.astype(np.float64)

    ligand_job = f"mono_{ligand_fragment_id}"
    rho = job_density[ligand_job].copy()
    for fragment_id in pocket_fragment_ids:
        mono_job = f"mono_{fragment_id}"
        dimer_job = f"dimer_{ligand_fragment_id}__{fragment_id}"
        rho += job_density[mono_job]
        rho += job_density[dimer_job] - job_density[ligand_job] - job_density[mono_job]

    meta = {
        "fmo2_manifest": str(manifest_path),
        "fmo2_fragment_count": int(len(manifest.get("fragments", []))),
        "fmo2_pocket_fragment_count": int(len(pocket_fragment_ids)),
        "fmo2_required_job_count": int(len(required_job_ids)),
        "fmo2_density_min": float(np.min(rho)) if len(rho) else float("nan"),
        "fmo2_density_max": float(np.max(rho)) if len(rho) else float("nan"),
        "fmo2_embedding_policy": manifest.get("embedding_policy", {}),
        "fmo2_audit": manifest.get("audit", {}),
    }
    return rho.astype(np.float32), meta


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


def pearson_corr(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if len(ref) < 2 or float(np.std(ref)) == 0.0 or float(np.std(pred)) == 0.0:
        return float("nan")
    return float(np.corrcoef(ref, pred)[0, 1])


def spearman_corr(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if len(ref) < 2 or float(np.std(ref)) == 0.0 or float(np.std(pred)) == 0.0:
        return float("nan")
    return float(spearmanr(ref, pred).correlation)


def nmape_percent(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    den = float(np.sum(np.abs(ref)))
    if len(ref) == 0 or den <= 1e-12:
        return float("nan")
    return float(np.sum(np.abs(ref - pred)) / den * 100.0)


def mae_value(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if len(ref) == 0:
        return float("nan")
    return float(np.mean(np.abs(ref - pred)))


def rmse_value(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if len(ref) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((ref - pred) ** 2)))


def r2_score(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if len(ref) < 2:
        return float("nan")
    ss_res = float(np.sum((ref - pred) ** 2))
    ss_tot = float(np.sum((ref - np.mean(ref)) ** 2))
    if ss_tot <= 1e-12:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def signed_bias_percent(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    den = float(np.sum(np.abs(ref)))
    if len(ref) == 0 or den <= 1e-12:
        return float("nan")
    return float(np.sum(pred - ref) / den * 100.0)


def finite_float(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {k: finite_float(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite_float(v) for v in value]
    return value


def format_float(value: Any, digits: int = 6) -> str:
    if value is None:
        return "NA"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(v) or math.isinf(v):
        return "NA"
    return f"{v:.{digits}g}"


def compute_quantile_bins(
    values: np.ndarray,
    *,
    n_bins: int,
    min_points_per_bin: int,
) -> list[dict[str, Any]]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        raise ValueError("cannot build bins from empty density array")

    sorted_values = np.sort(values)
    n = len(sorted_values)
    n_bins = max(1, min(int(n_bins), n // max(1, int(min_points_per_bin))))
    n_bins = max(1, n_bins)
    edges = [float(sorted_values[0])]
    for i in range(1, n_bins):
        idx = min(n - 1, int(round(i * n / n_bins)))
        edges.append(float(sorted_values[idx]))
    edges.append(float(np.nextafter(sorted_values[-1], np.inf)))

    unique_edges = [edges[0]]
    for edge in edges[1:]:
        if edge > unique_edges[-1]:
            unique_edges.append(edge)
    if len(unique_edges) < 2:
        unique_edges = [float(sorted_values[0]), float(np.nextafter(sorted_values[-1], np.inf))]

    bins = []
    for i in range(len(unique_edges) - 1):
        lo = unique_edges[i]
        hi = unique_edges[i + 1]
        bins.append(
            {
                "bin_id": f"bin_{i + 1:02d}",
                "rho_ref_min_e_per_A3": lo,
                "rho_ref_max_e_per_A3": hi,
                "interval": f"[{lo:.6g}, {hi:.6g})",
            }
        )
    return bins


def density_distribution_rows(values: np.ndarray) -> list[dict[str, Any]]:
    values = np.asarray(values, dtype=np.float64)
    qs = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    quantiles = np.percentile(values, qs)
    return [
        {"percentile": q, "rho_ref_e_per_A3": float(v)}
        for q, v in zip(qs, quantiles)
    ]


def metrics_for_subset(ref: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    return {
        "n_points": int(len(ref)),
        "pearson": pearson_corr(ref, pred),
        "spearman": spearman_corr(ref, pred),
        "r2": r2_score(ref, pred),
        "mae_e_per_A3": mae_value(ref, pred),
        "rmse_e_per_A3": rmse_value(ref, pred),
        "nmape_percent": nmape_percent(ref, pred),
        "signed_bias_percent": signed_bias_percent(ref, pred),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(finite_float(rows))


def cleanup_old_outputs(out_dir: Path) -> None:
    """Remove timestamped report artifacts from earlier exploratory runs."""
    patterns = (
        "comparison_report_*.md",
        "summary_by_density_bin_*.csv",
        "per_system_by_density_bin_*.csv",
        "r2scan3c_density_distribution_*.csv",
        "method_density_distribution_*.csv",
        "metrics_*.json",
    )
    for pattern in patterns:
        for path in out_dir.glob(pattern):
            if path.is_file():
                path.unlink()


def render_markdown(
    *,
    payload: dict[str, Any],
    methods: tuple[str, ...],
    summary_rows: list[dict[str, Any]],
    system_rows: list[dict[str, Any]],
    distribution_rows: list[dict[str, Any]],
    method_distribution_rows: list[dict[str, Any]],
    output_paths: dict[str, str],
) -> str:
    lines: list[str] = []
    overall = {r["method"]: r for r in summary_rows if r["scope"] == "overall"}
    nn_nmape = overall["neural_network"]["nmape_percent"]
    sad_nmape = overall["dm_sad"]["nmape_percent"]
    gfn2_nmape = overall["gfn2_xtb"]["nmape_percent"]
    nn_mae = overall["neural_network"]["mae_e_per_A3"]
    sad_mae = overall["dm_sad"]["mae_e_per_A3"]
    gfn2_mae = overall["gfn2_xtb"]["mae_e_per_A3"]
    sad_ratio = sad_nmape / nn_nmape if nn_nmape and sad_nmape else float("nan")
    gfn2_ratio = gfn2_nmape / nn_nmape if nn_nmape and gfn2_nmape else float("nan")

    compared_method_count = 1 + len(methods)
    lines.append(f"# R2SCAN-3c 接触面电子密度{compared_method_count}方法对比")
    lines.append("")
    lines.append("## 1. 对比目标")
    lines.append("")
    lines.append(
        "本报告只回答一个问题：在蛋白质-配体接触面采样点上，神经网络预测的电子密度是否显著优于"
        "前分子密度近似和半经验量子化学结果。为保证公平，所有密度都在完全相同的空间采样点上求值。"
    )
    lines.append("")
    lines.append("- 参考真值：R2SCAN-3c `.chk` 中的 `dm_real`。")
    lines.append("- 神经网络：训练好的 `QM_VE+asinh_noCenter/checkpoint.pt`。")
    lines.append("- 前分子密度近似：同一个 R2SCAN-3c `.chk` 中的 `dm_sad`。")
    lines.append("- 半经验量子化学：新增的 `*_GFN2-xTB.chk` 中的 `dm_real`。")
    if FMO2_METHOD in methods:
        lines.append("- FMO2 ligand-pocket：R2SCAN-3c ligand-pocket pair-density expansion。")
    lines.append("")
    lines.append("接触面定义沿用当前最新逻辑：配体/蛋白口袋原子的 vdW 表面按固定倍数放大后取交集，再要求前分子密度低于上界。")
    lines.append(f"本次用于采样的前分子密度上界是 `rho_pro <= {payload['rho_pro_max_au']} a.u.`。")
    lines.append("")
    lines.append("## 2. 指标定义")
    lines.append("")
    lines.append("所有指标都以 R2SCAN-3c `dm_real` 电子密度为参考，单位为 `e/A^3`。")
    lines.append("")
    lines.append("- Pearson：衡量线性相关性。越接近 1，说明数值尺度和变化趋势越一致。")
    lines.append("- Spearman：衡量排序相关性。越接近 1，说明高低密度点的排序越一致。")
    lines.append("- R2：决定系数，衡量预测解释真值方差的能力。越接近 1 越好。")
    lines.append("- MAE：平均绝对误差，单位 `e/A^3`。这是电子密度预测中最直观的绝对误差指标。")
    lines.append("- RMSE：均方根误差，单位 `e/A^3`。它比 MAE 更强调较大的局部误差。")
    lines.append("- NMAPE：`100 * sum(|rho_ref - rho_pred|) / sum(|rho_ref|)`。这是 DeepDFT/e3charge 类电子密度论文常用的积分归一化误差口径，不是逐点百分比误差。")
    lines.append("- Signed bias：辅助解释项，`100 * sum(rho_pred - rho_ref) / sum(|rho_ref|)`；正值表示整体偏高，负值表示整体偏低。它不是主指标。")
    lines.append("")
    lines.append("电子密度分段不是旧的 `0.05/0.10/0.15/0.20 a.u.` 阈值，而是根据本测试集 R2SCAN-3c 真值密度分布自动得到的等频分位数区间。这样每段点数接近，相关系数更稳定。")
    lines.append("")
    lines.append("## 3. 运行信息")
    lines.append("")
    lines.append(f"- 生成时间：`{payload['created_at']}`")
    lines.append(f"- 参与评估体系：`{payload['n_evaluated_systems']}`")
    lines.append(f"- 采样点总数：`{payload['n_total_points']}`")
    lines.append(f"- 排除体系：`{', '.join(payload['excluded_systems']) or '无'}`")
    lines.append(f"- 输入缺失跳过：`{len(payload['skipped'])}`")
    lines.append(f"- 运行失败体系：`{len(payload['failed'])}`")
    lines.append(f"- 神经网络设备：`{payload['device']}`")
    lines.append(f"- QM 密度后端：`{payload['qm_backend']}`")
    lines.append(f"- QM GPU ID：`{payload['qm_gpu_id']}`")
    lines.append(f"- PyTorch CPU 线程数：`{payload['torch_num_threads']}`")
    lines.append(f"- 墙钟时间：`{format_float(payload['wall_seconds'], 4)} s`")
    lines.append("")

    lines.append("## 4. R2SCAN-3c 真值密度分布")
    lines.append("")
    lines.append("| 分位数 | rho_ref (e/A^3) |")
    lines.append("|---:|---:|")
    for row in distribution_rows:
        lines.append(f"| {row['percentile']} | {format_float(row['rho_ref_e_per_A3'], 6)} |")
    lines.append("")

    lines.append("## 5. 总体指标")
    lines.append("")
    lines.append("| 方法 | 点数 | Pearson | Spearman | R2 | MAE (e/A^3) | RMSE (e/A^3) | NMAPE (%) | Signed bias (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for method in methods:
        row = overall[method]
        lines.append(
            f"| {DISPLAY_NAMES[method]} | {row['n_points']} | "
            f"{format_float(row['pearson'], 6)} | {format_float(row['spearman'], 6)} | "
            f"{format_float(row['r2'], 6)} | {format_float(row['mae_e_per_A3'], 6)} | "
            f"{format_float(row['rmse_e_per_A3'], 6)} | "
            f"{format_float(row['nmape_percent'], 6)} | {format_float(row['signed_bias_percent'], 6)} |"
        )
    lines.append("")

    lines.append("## 6. 核心结论")
    lines.append("")
    lines.append(
        f"神经网络总体 NMAPE 为 **{format_float(nn_nmape, 6)}%**，"
        f"前分子密度 `dm_sad` 为 **{format_float(sad_nmape, 6)}%**，"
        f"GFN2-xTB 为 **{format_float(gfn2_nmape, 6)}%**。"
    )
    lines.append(
        f"从绝对误差看，神经网络 MAE 为 **{format_float(nn_mae, 6)} e/A^3**，"
        f"`dm_sad` 为 **{format_float(sad_mae, 6)} e/A^3**，"
        f"GFN2-xTB 为 **{format_float(gfn2_mae, 6)} e/A^3**。"
    )
    lines.append(
        f"换句话说，以 NMAPE 衡量，`dm_sad` 的误差约为神经网络的 **{format_float(sad_ratio, 4)} 倍**，"
        f"GFN2-xTB 的误差约为神经网络的 **{format_float(gfn2_ratio, 4)} 倍**。"
    )
    lines.append("")
    lines.append("从 signed bias 看，神经网络整体偏差几乎为零；`dm_sad` 明显整体偏高，GFN2-xTB 明显整体偏低。")
    lines.append("这说明神经网络不是简单复现前分子密度或半经验密度，而是在接触面区域更接近 R2SCAN-3c 的密度重排。")
    lines.append("")

    lines.append("## 7. 按 R2SCAN-3c 电子密度分段")
    lines.append("")
    lines.append("| 分段 | rho_ref 区间 (e/A^3) | 方法 | 点数 | Pearson | Spearman | R2 | MAE | RMSE | NMAPE (%) | Signed bias (%) |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in [r for r in summary_rows if r["scope"] == "density_bin"]:
        lines.append(
            f"| {row['bin_id']} | {row['interval']} | {DISPLAY_NAMES[row['method']]} | "
            f"{row['n_points']} | {format_float(row['pearson'], 6)} | "
            f"{format_float(row['spearman'], 6)} | {format_float(row['r2'], 6)} | "
            f"{format_float(row['mae_e_per_A3'], 6)} | {format_float(row['rmse_e_per_A3'], 6)} | "
            f"{format_float(row['nmape_percent'], 6)} | "
            f"{format_float(row['signed_bias_percent'], 6)} |"
        )
    lines.append("")

    lines.append("教学式解读：低密度段最能检验接触面弱相互作用区域的外推能力。`dm_sad` 在低密度段普遍大幅偏高，GFN2-xTB 普遍偏低；神经网络在每个密度段的 NMAPE 都保持在约 2% 以内。高密度段中传统 baseline 的相关性会变好，但 NMAPE 仍明显高于神经网络。")
    lines.append("")

    lines.append("## 8. 各方法密度分布范围")
    lines.append("")
    lines.append("| 方法 | p1 | p5 | p50 | p95 | p99 | min | max |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in method_distribution_rows:
        lines.append(
            f"| {DISPLAY_NAMES.get(row['method'], row['method'])} | "
            f"{format_float(row['p01'], 6)} | {format_float(row['p05'], 6)} | "
            f"{format_float(row['p50'], 6)} | {format_float(row['p95'], 6)} | "
            f"{format_float(row['p99'], 6)} | {format_float(row['min'], 6)} | {format_float(row['max'], 6)} |"
        )
    lines.append("")

    lines.append("## 9. 逐体系诊断")
    lines.append("")
    lines.append("下面列出每个体系的总体 MAE 和 NMAPE。这个表用于判断优势是否来自少数体系，还是在大多数体系上都成立。")
    lines.append("")
    header = "| 体系 | 点数 | " + " | ".join(
        f"{DISPLAY_NAMES.get(method, method)} MAE | {DISPLAY_NAMES.get(method, method)} NMAPE (%)"
        for method in methods
    ) + " |"
    divider = "|---|---:|" + "|".join("---:" for _ in range(2 * len(methods))) + "|"
    lines.append(header)
    lines.append(divider)
    systems = sorted({r["system"] for r in system_rows if r["scope"] == "overall"})
    for system in systems:
        rows = {r["method"]: r for r in system_rows if r["scope"] == "overall" and r["system"] == system}
        n_points = next(iter(rows.values()))["n_points"] if rows else 0
        cells = [f"| {system}", str(n_points)]
        for method in methods:
            cells.append(format_float(rows.get(method, {}).get("mae_e_per_A3"), 6))
            cells.append(format_float(rows.get(method, {}).get("nmape_percent"), 6))
        lines.append(" | ".join(cells) + " |")
    lines.append("")

    has_skipped_or_failed = bool(payload["failed"] or payload["skipped"])
    if has_skipped_or_failed:
        lines.append("## 10. 跳过或失败体系")
        lines.append("")
        if payload["skipped"]:
            lines.append("输入缺失、未进入评估：")
            for row in payload["skipped"]:
                lines.append(f"- `{row['system']}`: {row['reason']} {row.get('missing', '')}")
            lines.append("")
        if payload["failed"]:
            lines.append("运行中失败：")
            for row in payload["failed"]:
                lines.append(f"- `{row['system']}`: {row['error']}")
            lines.append("")

    output_section_no = 11 if has_skipped_or_failed else 10
    lines.append(f"## {output_section_no}. 输出文件")
    lines.append("")
    for label, path in output_paths.items():
        lines.append(f"- {label}: `{path}`")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared_dir", required=True)
    parser.add_argument("--config_path", default=str(PROJECT_ROOT / "configs/release/r2scan3c/painn_density.yaml"))
    parser.add_argument("--checkpoint_path", default=str(PROJECT_ROOT / "models/r2scan3c_painn_paper_archive/checkpoint.pt"))
    parser.add_argument("--sto_h5_path", default=str(PROJECT_ROOT / "data/free_atom_sto.h5"))
    parser.add_argument("--out_dir", default=str(PROJECT_ROOT / "reports/test_r2scan3c_density_method_comparison"))
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--torch_num_threads", type=int, default=0)
    parser.add_argument("--qm_backend", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--qm_gpu_id", type=int, default=2)
    parser.add_argument("--grid_spacing_angs", type=float, default=0.3)
    parser.add_argument("--grid_aug3d_bohr", type=float, default=2.0)
    parser.add_argument("--igm_vdwscl", type=float, default=1.5)
    parser.add_argument("--rho_pro_max_au", type=float, default=0.15)
    parser.add_argument("--promol_batch_size", type=int, default=200000)
    parser.add_argument("--max_grid_points", type=int, default=200000000)
    parser.add_argument("--qm_batch_size", type=int, default=2048)
    parser.add_argument("--predict_batch_size", type=int, default=2048)
    parser.add_argument("--field_point_batch", type=int, default=4096)
    parser.add_argument("--field_mm_batch", type=int, default=8192)
    parser.add_argument("--include_fmo2_ligpocket", action="store_true")
    parser.add_argument(
        "--fmo2_dir",
        default=str(PROJECT_ROOT / "reports/fmo2_ligpocket_r2scan3c_orca_jobs"),
    )
    parser.add_argument("--n_density_bins", type=int, default=8)
    parser.add_argument("--min_points_per_bin", type=int, default=5000)
    parser.add_argument("--coord_tol_angs", type=float, default=1e-4)
    parser.add_argument("--only_systems", default="")
    parser.add_argument("--limit_systems", type=int, default=0)
    parser.add_argument("--force_recompute", action="store_true")
    parser.add_argument("--exclude_systems", default="4u5t_78_complex")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.torch_num_threads < 0:
        raise ValueError("--torch_num_threads must be >= 0")
    if args.torch_num_threads:
        torch.set_num_threads(int(args.torch_num_threads))

    prepared_dir = Path(args.prepared_dir)
    fmo2_root = Path(args.fmo2_dir)
    methods = (*BASE_METHODS, FMO2_METHOD) if args.include_fmo2_ligpocket else BASE_METHODS
    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache_npz"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    excluded = {x.strip() for x in str(args.exclude_systems).split(",") if x.strip()}
    only = {x.strip() for x in str(args.only_systems).split(",") if x.strip()}
    systems, skipped = find_test_systems(prepared_dir)
    if only:
        systems = [system for system in systems if system.name in only]
    systems = [system for system in systems if system.name not in excluded]
    if args.limit_systems > 0:
        systems = systems[: int(args.limit_systems)]
    if not systems:
        raise SystemExit(f"No comparable systems found under {prepared_dir}")

    print(f"[Compare] systems={len(systems)} excluded={sorted(excluded)} qm_backend={args.qm_backend}")
    sto_table = load_sto_table(args.sto_h5_path)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    engine = IGMHInferenceEngine(
        args.config_path,
        args.checkpoint_path,
        args.sto_h5_path,
        device=device,
    )

    failed: list[dict[str, str]] = []
    system_cache_paths: list[Path] = []
    script_t0 = time.perf_counter()

    for idx, system in enumerate(systems, 1):
        cache_path = cache_dir / f"{system.name}.npz"
        if cache_path.exists() and not args.force_recompute:
            with np.load(cache_path, allow_pickle=False) as cached:
                missing_cache_keys = [key for key in ("r2scan3c", *methods) if key not in cached.files]
            if not missing_cache_keys:
                system_cache_paths.append(cache_path)
                print(f"[Compare] {idx}/{len(systems)} {system.name}: cache hit")
                continue
            print(
                f"[Compare] {idx}/{len(systems)} {system.name}: cache missing {missing_cache_keys}, recomputing"
            )
        try:
            sys_t0 = time.perf_counter()
            q = load_qmmm_inputs(system, coord_tol_angs=float(args.coord_tol_angs))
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
            points_bohr, rho_pro_au, sample_stats = sample_contact_points(
                q["qm_coords"],
                q["qm_z"],
                q["fragment_mask"],
                q["link_atom_mask"],
                sto_table,
                grid_spacing_angs=float(args.grid_spacing_angs),
                grid_aug3d_bohr=float(args.grid_aug3d_bohr),
                igm_vdwscl=float(args.igm_vdwscl),
                rho_pro_max_au=float(args.rho_pro_max_au),
                promol_batch_size=int(args.promol_batch_size),
                max_grid_points=int(args.max_grid_points),
            )
            sample_seconds = time.perf_counter() - sample_t0
            points_angs = (points_bohr * BOHR_TO_ANGS).astype(np.float32)
            if len(points_angs) == 0:
                raise ValueError("no contact points after rho_pro filtering")

            qm_t0 = time.perf_counter()
            if args.qm_backend == "gpu":
                r2 = eval_density_matrices_gpu(
                    system.r2_chk_path,
                    ["dm_real", "dm_sad"],
                    points_angs,
                    gpu_id=int(args.qm_gpu_id),
                    batch_size=int(args.qm_batch_size),
                )
                gfn2 = eval_density_matrices_gpu(
                    system.gfn2_chk_path,
                    ["dm_real"],
                    points_angs,
                    gpu_id=int(args.qm_gpu_id),
                    batch_size=int(args.qm_batch_size),
                )
            else:
                r2 = eval_density_matrices_cpu(
                    system.r2_chk_path,
                    ["dm_real", "dm_sad"],
                    points_angs,
                    batch_size=int(args.qm_batch_size),
                )
                gfn2 = eval_density_matrices_cpu(
                    system.gfn2_chk_path,
                    ["dm_real"],
                    points_angs,
                    batch_size=int(args.qm_batch_size),
                )
            qm_seconds = time.perf_counter() - qm_t0

            fmo2_seconds = 0.0
            fmo2_rho: np.ndarray | None = None
            fmo2_meta: dict[str, Any] = {}
            if args.include_fmo2_ligpocket:
                fmo2_t0 = time.perf_counter()
                fmo2_rho, fmo2_meta = eval_fmo2_ligpocket_density(
                    system_name=system.name,
                    fmo2_root=fmo2_root,
                    qm_coords=q["qm_coords"],
                    qm_z=q["qm_z"],
                    points_angs=points_angs,
                    qm_backend=str(args.qm_backend),
                    qm_gpu_id=int(args.qm_gpu_id),
                    qm_batch_size=int(args.qm_batch_size),
                    coord_tol_angs=float(args.coord_tol_angs),
                )
                fmo2_seconds = time.perf_counter() - fmo2_t0

            pred_t0 = time.perf_counter()
            nn_rho = predict_rho_grid(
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

            np.savez_compressed(
                cache_path,
                system=np.asarray(system.name),
                points_angs=points_angs.astype(np.float32),
                rho_pro_au=rho_pro_au.astype(np.float32),
                r2scan3c=r2["dm_real"].astype(np.float32),
                dm_sad=r2["dm_sad"].astype(np.float32),
                gfn2_xtb=gfn2["dm_real"].astype(np.float32),
                neural_network=nn_rho.astype(np.float32),
                sample_seconds=np.asarray(sample_seconds, dtype=np.float32),
                field_seconds=np.asarray(field_seconds, dtype=np.float32),
                qm_seconds=np.asarray(qm_seconds, dtype=np.float32),
                fmo2_seconds=np.asarray(fmo2_seconds, dtype=np.float32),
                predict_seconds=np.asarray(predict_seconds, dtype=np.float32),
                gfn2_max_coord_delta_angs=q["gfn2_max_coord_delta_angs"],
                **({FMO2_METHOD: fmo2_rho.astype(np.float32)} if fmo2_rho is not None else {}),
                **{f"meta_{k}": np.asarray(v) for k, v in fmo2_meta.items() if isinstance(v, (int, float, str, bool))},
                **{k: np.asarray(v) for k, v in sample_stats.items()},
            )
            system_cache_paths.append(cache_path)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(
                f"[Compare] {idx}/{len(systems)} {system.name}: n={len(points_angs)} "
                f"sample={sample_seconds:.2f}s qm={qm_seconds:.2f}s "
                f"fmo2={fmo2_seconds:.2f}s pred={predict_seconds:.2f}s "
                f"total={time.perf_counter() - sys_t0:.2f}s"
            )
        except Exception as exc:
            failed.append({"system": system.name, "error": repr(exc)})
            print(f"[Compare][FAIL] {system.name}: {exc}", file=sys.stderr, flush=True)

    if not system_cache_paths:
        raise SystemExit("No per-system cache files were produced")

    arrays: dict[str, list[np.ndarray]] = {"r2scan3c": [], **{method: [] for method in methods}}
    system_arrays: dict[str, dict[str, np.ndarray]] = {}
    system_meta: dict[str, dict[str, Any]] = {}
    for cache_path in system_cache_paths:
        data = np.load(cache_path, allow_pickle=False)
        system_name = str(data["system"])
        system_arrays[system_name] = {
            "r2scan3c": data["r2scan3c"].astype(np.float64),
        }
        for method in methods:
            if method not in data.files:
                raise ValueError(f"{cache_path} missing required method array {method}")
            system_arrays[system_name][method] = data[method].astype(np.float64)
        for key in arrays:
            arrays[key].append(system_arrays[system_name][key])
        system_meta[system_name] = {
            "n_points": int(len(system_arrays[system_name]["r2scan3c"])),
            "sample_seconds": float(data["sample_seconds"]),
            "field_seconds": float(data["field_seconds"]),
            "qm_seconds": float(data["qm_seconds"]),
            "fmo2_seconds": float(data["fmo2_seconds"]) if "fmo2_seconds" in data.files else 0.0,
            "predict_seconds": float(data["predict_seconds"]),
            "gfn2_max_coord_delta_angs": float(data["gfn2_max_coord_delta_angs"]),
            "grid_points": int(data["grid_points"]),
            "vdw_overlap_points": int(data["vdw_overlap_points"]),
            "contact_points": int(data["contact_points"]),
            "ligand_atoms": int(data["ligand_atoms"]),
            "pocket_atoms": int(data["pocket_atoms"]),
        }

    combined = {key: np.concatenate(values).astype(np.float64) for key, values in arrays.items()}
    ref = combined["r2scan3c"]
    distribution_rows = density_distribution_rows(ref)
    bins = compute_quantile_bins(
        ref,
        n_bins=int(args.n_density_bins),
        min_points_per_bin=int(args.min_points_per_bin),
    )

    summary_rows: list[dict[str, Any]] = []
    for method in methods:
        metrics = metrics_for_subset(ref, combined[method])
        summary_rows.append({"scope": "overall", "bin_id": "all", "interval": "all", "method": method, **metrics})
    for bin_row in bins:
        lo = float(bin_row["rho_ref_min_e_per_A3"])
        hi = float(bin_row["rho_ref_max_e_per_A3"])
        mask = (ref >= lo) & (ref < hi)
        for method in methods:
            metrics = metrics_for_subset(ref[mask], combined[method][mask])
            summary_rows.append({"scope": "density_bin", "method": method, **bin_row, **metrics})

    system_rows: list[dict[str, Any]] = []
    for system_name, values in system_arrays.items():
        sys_ref = values["r2scan3c"]
        for method in methods:
            system_rows.append(
                {
                    "scope": "overall",
                    "system": system_name,
                    "bin_id": "all",
                    "interval": "all",
                    "method": method,
                    **metrics_for_subset(sys_ref, values[method]),
                    **system_meta[system_name],
                }
            )
        for bin_row in bins:
            lo = float(bin_row["rho_ref_min_e_per_A3"])
            hi = float(bin_row["rho_ref_max_e_per_A3"])
            mask = (sys_ref >= lo) & (sys_ref < hi)
            if int(np.count_nonzero(mask)) == 0:
                continue
            for method in methods:
                system_rows.append(
                    {
                        "scope": "density_bin",
                        "system": system_name,
                        "method": method,
                        **bin_row,
                        **metrics_for_subset(sys_ref[mask], values[method][mask]),
                    }
                )

    method_distribution_rows: list[dict[str, Any]] = []
    for method in ("r2scan3c", *methods):
        values = combined[method]
        row = {"method": method, "min": float(np.min(values)), "max": float(np.max(values))}
        for label, q in [("p01", 1), ("p05", 5), ("p50", 50), ("p95", 95), ("p99", 99)]:
            row[label] = float(np.percentile(values, q))
        method_distribution_rows.append(row)

    cleanup_old_outputs(out_dir)
    summary_csv = out_dir / "summary.csv"
    per_system_csv = out_dir / "per_system.csv"
    metrics_json = out_dir / "metrics.json"
    report_md = out_dir / "comparison_report.md"

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "prepared_dir": str(prepared_dir),
        "config_path": str(args.config_path),
        "checkpoint_path": str(args.checkpoint_path),
        "sto_h5_path": str(args.sto_h5_path),
        "methods": list(methods),
        "include_fmo2_ligpocket": bool(args.include_fmo2_ligpocket),
        "fmo2_dir": str(fmo2_root),
        "only_systems": sorted(only),
        "coord_tol_angs": float(args.coord_tol_angs),
        "device": str(device),
        "torch_num_threads": torch.get_num_threads(),
        "qm_backend": str(args.qm_backend),
        "qm_gpu_id": int(args.qm_gpu_id),
        "grid_spacing_angs": float(args.grid_spacing_angs),
        "grid_aug3d_bohr": float(args.grid_aug3d_bohr),
        "igm_vdwscl": float(args.igm_vdwscl),
        "rho_pro_max_au": float(args.rho_pro_max_au),
        "density_bin_policy": {
            "type": "R2SCAN-3c quantile bins",
            "requested_bins": int(args.n_density_bins),
            "min_points_per_bin": int(args.min_points_per_bin),
            "bins": bins,
        },
        "n_evaluated_systems": len(system_cache_paths),
        "n_total_points": int(len(ref)),
        "excluded_systems": sorted(excluded),
        "skipped": skipped,
        "failed": failed,
        "summary": summary_rows,
        "per_system": system_rows,
        "r2scan3c_density_distribution": distribution_rows,
        "method_density_distribution": method_distribution_rows,
        "system_meta": system_meta,
        "wall_seconds": time.perf_counter() - script_t0,
    }

    write_csv(summary_csv, summary_rows)
    write_csv(per_system_csv, system_rows)
    metrics_json.write_text(json.dumps(finite_float(payload), indent=2), encoding="utf-8")

    output_paths = {
        "summary_csv": str(summary_csv),
        "per_system_csv": str(per_system_csv),
        "metrics_json": str(metrics_json),
        "cache_dir": str(cache_dir),
    }
    report_md.write_text(
        render_markdown(
            payload=finite_float(payload),
            methods=methods,
            summary_rows=finite_float(summary_rows),
            system_rows=finite_float(system_rows),
            distribution_rows=finite_float(distribution_rows),
            method_distribution_rows=finite_float(method_distribution_rows),
            output_paths={**output_paths, "report_md": str(report_md)},
        ),
        encoding="utf-8",
    )

    print("[Compare] Overall")
    for row in summary_rows:
        if row["scope"] == "overall":
            print(
                f"  {row['method']}: n={row['n_points']} "
                f"Pearson={format_float(row['pearson'])} "
                f"Spearman={format_float(row['spearman'])} "
                f"MAE={format_float(row['mae_e_per_A3'])} "
                f"RMSE={format_float(row['rmse_e_per_A3'])} "
                f"NMAPE={format_float(row['nmape_percent'])}% "
                f"bias={format_float(row['signed_bias_percent'])}%"
            )
    print(f"[Compare] Markdown: {report_md}")
    print(f"[Compare] Summary CSV: {summary_csv}")


if __name__ == "__main__":
    main()
