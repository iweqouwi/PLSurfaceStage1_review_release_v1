#!/usr/bin/env python3
"""Unified QMField evaluation against R2SCAN-3c QMMM test labels.

This script replaces the old contact-surface-only evaluation with the same
six-region QMField sampling strategy used by the current dataset builder:
core_shell, bond_tube, contact_nci, qm_surface, qm_body, and background.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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

from deepdft_dataset.samplers.adaptive_qm_field import (  # noqa: E402
    ID_TO_REGION,
    REGION_NAMES,
    REGION_TO_ID,
    adaptive_qm_field_sampling,
    parsed_data_from_manifest,
)
from deepdft_dataset.utils.calc_density_property import (  # noqa: E402
    BOHR_TO_ANGS,
    eval_hessian_subset_with_context_adaptive,
    eval_sparse_rho_grad_with_context_adaptive,
    load_wavefunction_context,
    release_wavefunction_context,
)
from deepdft_dataset.utils.mm_field import (  # noqa: E402
    build_mm_field_feature_dict,
    build_mm_field_feature_dict_torch,
)
from deepdft_dataset.utils.wavefunction_data import fix_mol_basis_arrays  # noqa: E402
from plsurface_common.surface import compute_pro_density_batched, load_sto_table, rdg_from_rho_grad  # noqa: E402
from src.data.collate import collate_list_of_dicts  # noqa: E402
from src.inference import IGMHInferenceEngine  # noqa: E402


FMO2_METHOD = "fmo2_ligpocket"
DISPLAY_NAMES = {
    "r2scan3c": "R2SCAN-3c QMMM",
    "dm_sad": "dm_sad promolecular",
    "rho_pro_sto": "free-atom STO promolecular",
    "gfn2_xtb": "GFN2-xTB",
    FMO2_METHOD: "R2SCAN-3c FMO2 ligand-pocket",
    "checkpoint": "NN checkpoint.pt",
    "checkpoint_latest": "NN checkpoint_latest.pt",
}


@dataclass(frozen=True)
class TestSystem:
    name: str
    root: Path
    r2_chk_path: Path
    gfn2_chk_path: Path
    manifest_path: Path


def set_thread_limits(n_threads: int) -> None:
    n = max(1, int(n_threads))
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = str(n)
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def find_test_systems(prepared_dir: Path) -> tuple[list[TestSystem], list[dict[str, Any]]]:
    systems: list[TestSystem] = []
    skipped: list[dict[str, Any]] = []
    for root in sorted(p for p in prepared_dir.iterdir() if p.is_dir()):
        r2_chk = root / f"{root.name}.chk"
        gfn2_chk = root / f"{root.name}_GFN2-xTB.chk"
        manifests = sorted(root.rglob("qmmm_region.json"))
        missing = []
        if not r2_chk.exists():
            missing.append(r2_chk.name)
        if not gfn2_chk.exists():
            missing.append(gfn2_chk.name)
        if not manifests:
            missing.append("qmmm_region.json")
        if missing:
            skipped.append({"system": root.name, "reason": "missing_inputs", "missing": missing})
            continue
        systems.append(TestSystem(root.name, root, r2_chk, gfn2_chk, manifests[0]))
    return systems, skipped


def _read_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _prepare_mol(mol: Any) -> Any:
    mol.precision = 1e-14
    fix_mol_basis_arrays(mol)
    return mol


def _load_dm(chk_path: Path, key: str) -> np.ndarray:
    dm = lib.chkfile.load(str(chk_path), key)
    if dm is None:
        raise ValueError(f"{chk_path} does not contain {key}")
    if getattr(dm, "ndim", 0) == 3:
        dm = dm[0] + dm[1]
    return np.asarray(dm, dtype=np.float64)


def load_qmmm_inputs(system: TestSystem, coord_tol_angs: float) -> dict[str, np.ndarray | dict[str, Any]]:
    manifest = _read_manifest(system.manifest_path)
    model = manifest["model_inputs"]
    manifest_z = np.asarray(model["qm_model_z"], dtype=np.int64).reshape(-1)

    r2_mol = _prepare_mol(lib.chkfile.load_mol(str(system.r2_chk_path)))
    gfn2_mol = _prepare_mol(lib.chkfile.load_mol(str(system.gfn2_chk_path)))
    r2_coords = r2_mol.atom_coords(unit="Angstrom").astype(np.float32)
    r2_z = r2_mol.atom_charges().astype(np.int64)
    gfn2_coords = gfn2_mol.atom_coords(unit="Angstrom").astype(np.float32)
    gfn2_z = gfn2_mol.atom_charges().astype(np.int64)

    if len(r2_z) != len(manifest_z):
        raise ValueError(f"{system.name}: R2SCAN-3c atom count {len(r2_z)} != manifest {len(manifest_z)}")
    if not np.array_equal(r2_z, manifest_z):
        raise ValueError(f"{system.name}: R2SCAN-3c atomic numbers differ from qmmm_region.json")
    if len(gfn2_z) != len(r2_z) or not np.array_equal(gfn2_z, r2_z):
        raise ValueError(f"{system.name}: GFN2-xTB atomic numbers/order differ from R2SCAN-3c")
    max_coord_delta = float(np.max(np.abs(gfn2_coords - r2_coords))) if len(r2_coords) else 0.0
    if max_coord_delta > float(coord_tol_angs):
        raise ValueError(f"{system.name}: GFN2-xTB coordinates differ from R2SCAN-3c by {max_coord_delta:.3g} A")

    parsed = parsed_data_from_manifest(manifest)
    fragment_mask = np.asarray(model["fragment_mask"], dtype=np.int16).reshape(-1)
    link_atom_mask = np.asarray(
        model.get("link_atom_mask", np.zeros(len(r2_z), dtype=np.uint8)),
        dtype=np.uint8,
    ).reshape(-1)
    if len(fragment_mask) != len(r2_z) or len(link_atom_mask) != len(r2_z):
        raise ValueError(f"{system.name}: fragment/link mask length mismatch")

    mm_coords = np.asarray(model["mm_point_coords"], dtype=np.float32).reshape((-1, 3))
    mm_charges = np.asarray(model["mm_point_charges"], dtype=np.float32).reshape(-1)
    if len(mm_coords) != len(mm_charges):
        raise ValueError(f"{system.name}: MM point coords/charges length mismatch")

    return {
        "manifest": manifest,
        "qm_coords": r2_coords,
        "qm_z": r2_z,
        "fragment_mask": fragment_mask,
        "link_atom_mask": link_atom_mask,
        "mm_coords": mm_coords,
        "mm_charges": mm_charges,
        "bonds": np.asarray(parsed["qm_bonds"], dtype=np.int32).reshape((-1, 2)),
        "gfn2_max_coord_delta_angs": np.asarray(max_coord_delta, dtype=np.float32),
    }


def sample_qmfield_points(
    q: dict[str, Any],
    *,
    sampling_cfg: dict[str, Any],
    seed: int,
) -> dict[str, np.ndarray | dict[str, Any]]:
    rng = np.random.default_rng(int(seed))
    result = adaptive_qm_field_sampling(
        q["qm_coords"],
        q["qm_z"],
        q["fragment_mask"],
        q["bonds"],
        sampling_cfg,
        rng=rng,
    )
    return {
        "points_angs": result.points_angs.astype(np.float32, copy=False),
        "region_id": result.region_ids.astype(np.uint8, copy=False),
        "region_membership": result.region_membership.astype(np.uint16, copy=False),
        "sampling_stats": result.stats,
    }


def _orient_ao_grid_major(ao: Any, n_points: int) -> Any:
    if ao.ndim == 2:
        if ao.shape[0] == n_points:
            return ao
        if ao.shape[1] == n_points:
            return ao.T
    raise RuntimeError(f"Cannot orient AO matrix: ao={ao.shape}, n={n_points}")


def eval_density_matrices_gpu_au(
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
    points_bohr = np.asarray(points_angs, dtype=np.float64) / BOHR_TO_ANGS
    step = max(1, int(batch_size))
    for start in range(0, len(points_bohr), step):
        chunk = points_bohr[start:start + step]
        coords_cp = cp.asarray(chunk, dtype=cp.float64)
        ao = _orient_ao_grid_major(ni.eval_ao(mol, coords_cp, deriv=0), len(chunk))
        for key, dm_cp in dms.items():
            ao_dm = cp.dot(ao, dm_cp)
            rho = cp.sum(ao * ao_dm, axis=1)
            out[key][start:start + len(chunk)] = rho.get()
            del ao_dm, rho
        del coords_cp, ao
    cp.get_default_memory_pool().free_all_blocks()
    try:
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass
    return {key: value.astype(np.float32) for key, value in out.items()}


def eval_density_matrices_cpu_au(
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
    points_bohr = np.asarray(points_angs, dtype=np.float64) / BOHR_TO_ANGS
    step = max(1, int(batch_size))
    for start in range(0, len(points_bohr), step):
        chunk = points_bohr[start:start + step]
        ao = numint.eval_ao(mol, chunk, deriv=0)
        for key, dm in dms.items():
            ao_dm = np.dot(ao, dm)
            out[key][start:start + len(chunk)] = np.einsum("pi,pi->p", ao, ao_dm, optimize=True)
    return {key: value.astype(np.float32) for key, value in out.items()}


def eval_r2scan_labels_gpu(
    chk_path: Path,
    points_angs: np.ndarray,
    region_id: np.ndarray,
    *,
    gpu_id: int,
    rho_grad_batch_size: int,
    hessian_batch_size: int,
    min_rho_grad_batch_size: int,
    min_hessian_batch_size: int,
    nci_rho_max_au: float,
    nci_rdg_max: float,
    max_nci_hessian_points: int,
    seed: int,
) -> dict[str, np.ndarray | dict[str, Any]]:
    grad_regions = np.isin(
        region_id,
        [REGION_TO_ID["contact_nci"], REGION_TO_ID["qm_surface"]],
    )
    grad_idx = np.where(grad_regions)[0].astype(np.int32)
    ctx = load_wavefunction_context(chk_path, gpu_id)
    try:
        rho, grad_sparse, final_rho_grad_batch = eval_sparse_rho_grad_with_context_adaptive(
            points_angs,
            grad_idx,
            ctx,
            batch_size=int(rho_grad_batch_size),
            min_batch_size=int(min_rho_grad_batch_size),
        )
        rdg_sparse = rdg_from_rho_grad(
            rho[grad_idx].astype(np.float64),
            grad_sparse.astype(np.float64),
        ).astype(np.float32)
        nci_local = np.where(
            (rho[grad_idx] <= float(nci_rho_max_au))
            & np.isfinite(rdg_sparse)
            & (rdg_sparse <= float(nci_rdg_max))
        )[0].astype(np.int32)
        nci_idx = grad_idx[nci_local]
        if int(max_nci_hessian_points) > 0 and len(nci_idx) > int(max_nci_hessian_points):
            rng = np.random.default_rng(int(seed))
            keep = rng.choice(len(nci_idx), size=int(max_nci_hessian_points), replace=False)
            keep.sort()
            nci_local = nci_local[keep]
            nci_idx = nci_idx[keep]
        _hessian, lambda2, sign_lambda2_rho, final_hessian_batch = eval_hessian_subset_with_context_adaptive(
            points_angs[nci_idx],
            ctx,
            batch_size=int(hessian_batch_size),
            min_batch_size=int(min_hessian_batch_size),
        )
    finally:
        release_wavefunction_context(ctx)
    return {
        "r2scan3c": rho.astype(np.float32),
        "grad_idx": grad_idx.astype(np.int32),
        "grad_rdg": rdg_sparse.astype(np.float32),
        "nci_idx": nci_idx.astype(np.int32),
        "nci_grad_local_idx": nci_local.astype(np.int32),
        "nci_lambda2": lambda2.astype(np.float32),
        "nci_sign_lambda2_rho": sign_lambda2_rho.astype(np.float32),
        "nci_meta": {
            "gradient_point_count": int(len(grad_idx)),
            "nci_hessian_point_count": int(len(nci_idx)),
            "rho_grad_batch_size_used": int(final_rho_grad_batch),
            "hessian_batch_size_used": int(final_hessian_batch),
            "nci_rho_max_au": float(nci_rho_max_au),
            "nci_rdg_max": float(nci_rdg_max),
        },
    }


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
    mol = _prepare_mol(lib.chkfile.load_mol(str(chk_path)))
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
            density = eval_density_matrices_gpu_au(
                chk_path,
                ["dm_real"],
                points_angs,
                gpu_id=int(qm_gpu_id),
                batch_size=int(qm_batch_size),
            )["dm_real"]
        else:
            density = eval_density_matrices_cpu_au(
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
    }
    return rho.astype(np.float32), meta


def predict_nn_grid(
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
) -> tuple[np.ndarray, np.ndarray]:
    all_rho = []
    all_color = []
    loss_cfg = engine.cfg.get("loss", {})
    rho_log_min = float(loss_cfg.get("rho_log_min", -20.0))
    rho_log_max = float(loss_cfg.get("rho_log_max", 7.0))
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
        batch = {k: v.to(engine.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.no_grad():
            output = engine.model(batch, compute_color=True)
            pred_log_rho = output["log_rho"] if isinstance(output, dict) else output
            pred_color = output.get("color") if isinstance(output, dict) else None
            p = int(batch["num_probes"][0].item())
            rho = torch.exp(torch.clamp(pred_log_rho[0, :p], min=rho_log_min, max=rho_log_max))
            if pred_color is None:
                color = torch.zeros_like(rho)
            else:
                color = pred_color[0, :p]
        all_rho.append(rho.detach().cpu().numpy().astype(np.float32))
        all_color.append(color.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(all_rho, axis=0), np.concatenate(all_color, axis=0)


def pearson_corr(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(ref) & np.isfinite(pred)
    ref = ref[mask]
    pred = pred[mask]
    if len(ref) < 2 or float(np.std(ref)) == 0.0 or float(np.std(pred)) == 0.0:
        return float("nan")
    return float(np.corrcoef(ref, pred)[0, 1])


def spearman_corr(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(ref) & np.isfinite(pred)
    ref = ref[mask]
    pred = pred[mask]
    if len(ref) < 2 or float(np.std(ref)) == 0.0 or float(np.std(pred)) == 0.0:
        return float("nan")
    return float(spearmanr(ref, pred).correlation)


def nmape_percent(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(ref) & np.isfinite(pred)
    ref = ref[mask]
    pred = pred[mask]
    den = float(np.sum(np.abs(ref)))
    if len(ref) == 0 or den <= 1e-30:
        return float("nan")
    return float(np.sum(np.abs(ref - pred)) / den * 100.0)


def mae_value(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(ref) & np.isfinite(pred)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(ref[mask] - pred[mask])))


def rmse_value(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(ref) & np.isfinite(pred)
    if not np.any(mask):
        return float("nan")
    diff = ref[mask] - pred[mask]
    return float(np.sqrt(np.mean(diff * diff)))


def r2_score(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(ref) & np.isfinite(pred)
    ref = ref[mask]
    pred = pred[mask]
    if len(ref) < 2:
        return float("nan")
    ss_res = float(np.sum((ref - pred) ** 2))
    ss_tot = float(np.sum((ref - np.mean(ref)) ** 2))
    if ss_tot <= 1e-30:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def signed_bias_percent(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(ref) & np.isfinite(pred)
    ref = ref[mask]
    pred = pred[mask]
    den = float(np.sum(np.abs(ref)))
    if len(ref) == 0 or den <= 1e-30:
        return float("nan")
    return float(np.sum(pred - ref) / den * 100.0)


def metrics_for_subset(ref: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    ref = np.asarray(ref)
    pred = np.asarray(pred)
    mask = np.isfinite(ref.reshape(-1)) & np.isfinite(pred.reshape(-1))
    return {
        "n_points": int(np.count_nonzero(mask)),
        "pearson": pearson_corr(ref, pred),
        "spearman": spearman_corr(ref, pred),
        "r2": r2_score(ref, pred),
        "mae_au": mae_value(ref, pred),
        "rmse_au": rmse_value(ref, pred),
        "nmape_percent": nmape_percent(ref, pred),
        "signed_bias_percent": signed_bias_percent(ref, pred),
    }


def density_fixed_bins(values: np.ndarray) -> list[dict[str, Any]]:
    values = np.asarray(values, dtype=np.float64)
    vmax = float(np.nanmax(values)) if len(values) else 0.0
    edges = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    while edges[-1] <= vmax:
        edges.append(edges[-1] * 10.0)
    edges[-1] = float(np.nextafter(max(edges[-1], vmax), np.inf))
    bins = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]), 1):
        bins.append(
            {
                "bin_id": f"rho_{i:02d}",
                "interval": f"[{lo:.1e}, {hi:.1e})",
                "rho_ref_min_au": float(lo),
                "rho_ref_max_au": float(hi),
            }
        )
    return bins


def density_distribution_rows(values: np.ndarray) -> list[dict[str, Any]]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return []
    qs = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    quantiles = np.percentile(values, qs)
    return [{"percentile": int(q), "rho_ref_au": float(v)} for q, v in zip(qs, quantiles)]


def finite_float(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, np.floating):
        return finite_float(float(value))
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return finite_float(value.tolist())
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


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(finite_float(rows))


def checkpoint_specs(args: argparse.Namespace) -> list[tuple[str, Path]]:
    specs: list[tuple[str, Path]] = []
    for raw in str(args.checkpoints).split(","):
        raw = raw.strip()
        if not raw:
            continue
        if "=" in raw:
            name, path = raw.split("=", 1)
            specs.append((name.strip(), Path(path.strip())))
        else:
            path = Path(raw)
            name = path.stem
            if name == "checkpoint":
                name = "checkpoint"
            elif name == "checkpoint_latest":
                name = "checkpoint_latest"
            specs.append((name, path))
    return specs


def stable_seed(system_name: str, base_seed: int) -> int:
    digest = hashlib.blake2b(system_name.encode("utf-8"), digest_size=4).hexdigest()
    return (int(base_seed) + int(digest, 16)) % (2**32 - 1)


def cache_has_arrays(cache_path: Path, methods: list[str], checkpoints: list[str]) -> bool:
    if not cache_path.exists():
        return False
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            required = ["r2scan3c", "region_id", "points_angs", *methods, *checkpoints]
            return all(key in data.files for key in required)
    except Exception:
        return False


def process_system(
    system: TestSystem,
    args: argparse.Namespace,
    *,
    sto_table: dict[int, dict[str, np.ndarray]],
    engines: dict[str, IGMHInferenceEngine],
    device: torch.device,
    sampling_cfg: dict[str, Any],
    cache_path: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    q = load_qmmm_inputs(system, coord_tol_angs=float(args.coord_tol_angs))
    seed = stable_seed(system.name, int(args.seed))

    sample_t0 = time.perf_counter()
    sampled = sample_qmfield_points(q, sampling_cfg=sampling_cfg, seed=seed)
    points_angs = sampled["points_angs"]
    region_id = sampled["region_id"]
    sample_seconds = time.perf_counter() - sample_t0
    if len(points_angs) == 0:
        raise ValueError(f"{system.name}: no QMField sample points")

    promol_t0 = time.perf_counter()
    rho_pro_sto = compute_pro_density_batched(
        np.asarray(q["qm_coords"], dtype=np.float32) / BOHR_TO_ANGS,
        np.asarray(q["qm_z"], dtype=np.int64),
        points_angs.astype(np.float32) / BOHR_TO_ANGS,
        sto_table,
        batch_size=int(args.promol_batch_size),
    ).astype(np.float32)
    promol_seconds = time.perf_counter() - promol_t0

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

    r2_t0 = time.perf_counter()
    if args.qm_backend != "gpu":
        raise ValueError("NCI label evaluation currently requires --qm_backend gpu")
    r2_labels = eval_r2scan_labels_gpu(
        system.r2_chk_path,
        points_angs,
        region_id,
        gpu_id=int(args.qm_gpu_id),
        rho_grad_batch_size=int(args.rho_grad_batch_size),
        hessian_batch_size=int(args.hessian_batch_size),
        min_rho_grad_batch_size=int(args.min_rho_grad_batch_size),
        min_hessian_batch_size=int(args.min_hessian_batch_size),
        nci_rho_max_au=float(args.nci_rho_max_au),
        nci_rdg_max=float(args.nci_rdg_max),
        max_nci_hessian_points=int(args.max_nci_hessian_points),
        seed=seed,
    )
    r2_extra = eval_density_matrices_gpu_au(
        system.r2_chk_path,
        ["dm_sad"],
        points_angs,
        gpu_id=int(args.qm_gpu_id),
        batch_size=int(args.qm_batch_size),
    )
    r2_seconds = time.perf_counter() - r2_t0

    gfn2_t0 = time.perf_counter()
    if args.qm_backend == "gpu":
        gfn2 = eval_density_matrices_gpu_au(
            system.gfn2_chk_path,
            ["dm_real"],
            points_angs,
            gpu_id=int(args.qm_gpu_id),
            batch_size=int(args.qm_batch_size),
        )["dm_real"]
    else:
        gfn2 = eval_density_matrices_cpu_au(
            system.gfn2_chk_path,
            ["dm_real"],
            points_angs,
            batch_size=int(args.qm_batch_size),
        )["dm_real"]
    gfn2_seconds = time.perf_counter() - gfn2_t0

    fmo2_seconds = 0.0
    fmo2_rho = None
    fmo2_meta: dict[str, Any] = {}
    if not args.skip_fmo2:
        fmo2_t0 = time.perf_counter()
        try:
            fmo2_rho, fmo2_meta = eval_fmo2_ligpocket_density(
                system_name=system.name,
                fmo2_root=Path(args.fmo2_dir),
                qm_coords=q["qm_coords"],
                qm_z=q["qm_z"],
                points_angs=points_angs,
                qm_backend=str(args.qm_backend),
                qm_gpu_id=int(args.qm_gpu_id),
                qm_batch_size=int(args.qm_batch_size),
                coord_tol_angs=float(args.coord_tol_angs),
            )
        except Exception as exc:
            if args.require_fmo2:
                raise
            fmo2_rho = np.full((len(points_angs),), np.nan, dtype=np.float32)
            fmo2_meta = {"fmo2_error": repr(exc)}
            print(f"[QMFieldEval][WARN] {system.name}: FMO2 unavailable: {exc}", flush=True)
        fmo2_seconds = time.perf_counter() - fmo2_t0

    nn_arrays: dict[str, np.ndarray] = {}
    nn_color_arrays: dict[str, np.ndarray] = {}
    nn_seconds: dict[str, float] = {}
    for ckpt_name, engine in engines.items():
        pred_t0 = time.perf_counter()
        rho_pred, color_pred = predict_nn_grid(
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
        nn_arrays[ckpt_name] = rho_pred.astype(np.float32)
        nn_color_arrays[f"{ckpt_name}_color"] = color_pred.astype(np.float32)
        nn_seconds[f"{ckpt_name}_predict_seconds"] = float(time.perf_counter() - pred_t0)

    np.savez_compressed(
        cache_path,
        system=np.asarray(system.name),
        points_angs=points_angs.astype(np.float32),
        region_id=np.asarray(region_id, dtype=np.uint8),
        region_membership=np.asarray(sampled["region_membership"], dtype=np.uint16),
        r2scan3c=np.asarray(r2_labels["r2scan3c"], dtype=np.float32),
        dm_sad=r2_extra["dm_sad"].astype(np.float32),
        rho_pro_sto=rho_pro_sto.astype(np.float32),
        gfn2_xtb=np.asarray(gfn2, dtype=np.float32),
        grad_idx=np.asarray(r2_labels["grad_idx"], dtype=np.int32),
        grad_rdg=np.asarray(r2_labels["grad_rdg"], dtype=np.float32),
        nci_idx=np.asarray(r2_labels["nci_idx"], dtype=np.int32),
        nci_grad_local_idx=np.asarray(r2_labels["nci_grad_local_idx"], dtype=np.int32),
        nci_lambda2=np.asarray(r2_labels["nci_lambda2"], dtype=np.float32),
        nci_sign_lambda2_rho=np.asarray(r2_labels["nci_sign_lambda2_rho"], dtype=np.float32),
        sample_seconds=np.asarray(sample_seconds, dtype=np.float32),
        promol_seconds=np.asarray(promol_seconds, dtype=np.float32),
        field_seconds=np.asarray(field_seconds, dtype=np.float32),
        r2_seconds=np.asarray(r2_seconds, dtype=np.float32),
        gfn2_seconds=np.asarray(gfn2_seconds, dtype=np.float32),
        fmo2_seconds=np.asarray(fmo2_seconds, dtype=np.float32),
        total_seconds=np.asarray(time.perf_counter() - t0, dtype=np.float32),
        gfn2_max_coord_delta_angs=q["gfn2_max_coord_delta_angs"],
        **({FMO2_METHOD: fmo2_rho.astype(np.float32)} if fmo2_rho is not None else {}),
        **nn_arrays,
        **nn_color_arrays,
        **{k: np.asarray(v, dtype=np.float32) for k, v in nn_seconds.items()},
        **{f"sample_{k}": np.asarray(v) for k, v in sampled["sampling_stats"].items() if isinstance(v, (int, float, str, bool))},
        **{f"nci_{k}": np.asarray(v) for k, v in r2_labels["nci_meta"].items() if isinstance(v, (int, float, str, bool))},
        **{f"meta_{k}": np.asarray(v) for k, v in fmo2_meta.items() if isinstance(v, (int, float, str, bool))},
    )

    return {
        "system": system.name,
        "n_points": int(len(points_angs)),
        "nci_points": int(len(r2_labels["nci_idx"])),
        "cache_path": str(cache_path),
        "seconds": float(time.perf_counter() - t0),
    }


def aggregate_results(
    *,
    out_dir: Path,
    cache_paths: list[Path],
    methods: list[str],
    checkpoints: list[str],
    args: argparse.Namespace,
    skipped: list[dict[str, Any]],
    failed: list[dict[str, Any]],
    script_t0: float,
) -> dict[str, Any]:
    arrays: dict[str, list[np.ndarray]] = {"r2scan3c": [], **{m: [] for m in methods}, **{c: [] for c in checkpoints}}
    regions: list[np.ndarray] = []
    nci_rho_ref: list[np.ndarray] = []
    nci_ref: list[np.ndarray] = []
    nci_rho_pred: dict[str, list[np.ndarray]] = {c: [] for c in checkpoints}
    nci_soft: dict[str, list[np.ndarray]] = {c: [] for c in checkpoints}
    nci_color_pred: dict[str, list[np.ndarray]] = {c: [] for c in checkpoints}
    nci_lambda2: list[np.ndarray] = []
    per_system_rows: list[dict[str, Any]] = []
    system_meta: dict[str, Any] = {}

    for cache_path in cache_paths:
        data = np.load(cache_path, allow_pickle=False)
        system_name = str(data["system"])
        ref = data["r2scan3c"].astype(np.float64)
        region_id = data["region_id"].astype(np.uint8)
        arrays["r2scan3c"].append(ref)
        regions.append(region_id)
        for method in methods:
            if method in data.files:
                arrays[method].append(data[method].astype(np.float64))
        for ckpt in checkpoints:
            arrays[ckpt].append(data[ckpt].astype(np.float64))

        nci_idx = data["nci_idx"].astype(np.int64)
        if len(nci_idx) > 0:
            nci_rho_ref.append(ref[nci_idx])
            nci_true = data["nci_sign_lambda2_rho"].astype(np.float64)
            nci_ref.append(nci_true)
            nci_lambda2.append(data["nci_lambda2"].astype(np.float64))
            for ckpt in checkpoints:
                rho_pred = data[ckpt].astype(np.float64)[nci_idx]
                color_pred = data[f"{ckpt}_color"].astype(np.float64)[nci_idx]
                nci_rho_pred[ckpt].append(rho_pred)
                nci_soft[ckpt].append(color_pred * rho_pred)
                nci_color_pred[ckpt].append(color_pred)

        meta = {
            "n_points": int(len(ref)),
            "nci_points": int(len(nci_idx)),
            "sample_seconds": float(data["sample_seconds"]),
            "promol_seconds": float(data["promol_seconds"]),
            "field_seconds": float(data["field_seconds"]),
            "r2_seconds": float(data["r2_seconds"]),
            "gfn2_seconds": float(data["gfn2_seconds"]),
            "fmo2_seconds": float(data["fmo2_seconds"]) if "fmo2_seconds" in data.files else 0.0,
            "total_seconds": float(data["total_seconds"]),
            "cache_path": str(cache_path),
        }
        system_meta[system_name] = meta
        for method in [*methods, *checkpoints]:
            if method not in data.files:
                continue
            per_system_rows.append(
                {
                    "scope": "overall",
                    "system": system_name,
                    "region": "all",
                    "density_bin": "all",
                    "method": method,
                    **metrics_for_subset(ref, data[method]),
                    **meta,
                }
            )

    combined = {key: np.concatenate(values).astype(np.float64) for key, values in arrays.items() if values}
    ref = combined["r2scan3c"]
    region_all = np.concatenate(regions).astype(np.uint8)
    compared_methods = [m for m in [*methods, *checkpoints] if m in combined]

    summary_rows: list[dict[str, Any]] = []
    for method in compared_methods:
        summary_rows.append({"scope": "overall", "region": "all", "density_bin": "all", "method": method, **metrics_for_subset(ref, combined[method])})

    for region_id, region_name in ID_TO_REGION.items():
        mask = region_all == int(region_id)
        if not np.any(mask):
            continue
        for method in compared_methods:
            summary_rows.append(
                {
                    "scope": "region",
                    "region": region_name,
                    "density_bin": "all",
                    "method": method,
                    **metrics_for_subset(ref[mask], combined[method][mask]),
                }
            )

    positive_ref = np.clip(ref, 0.0, None)
    bins = density_fixed_bins(positive_ref)
    for bin_row in bins:
        lo = float(bin_row["rho_ref_min_au"])
        hi = float(bin_row["rho_ref_max_au"])
        mask = (positive_ref >= lo) & (positive_ref < hi)
        if not np.any(mask):
            continue
        for method in compared_methods:
            summary_rows.append(
                {
                    "scope": "density_bin",
                    "region": "all",
                    "method": method,
                    **bin_row,
                    **metrics_for_subset(ref[mask], combined[method][mask]),
                }
            )

    nci_rows: list[dict[str, Any]] = []
    if nci_ref:
        rho_true_nci = np.concatenate(nci_rho_ref).astype(np.float64)
        nci_true = np.concatenate(nci_ref).astype(np.float64)
        lambda2_true = np.concatenate(nci_lambda2).astype(np.float64)
        color_target = np.tanh(float(args.k_tanh) * lambda2_true)
        valid_sign = np.abs(color_target) >= float(args.nci_sign_color_min_abs)
        for ckpt in checkpoints:
            rho_pred_nci = np.concatenate(nci_rho_pred[ckpt]).astype(np.float64) if nci_rho_pred[ckpt] else np.zeros((0,), dtype=np.float64)
            soft = np.concatenate(nci_soft[ckpt]).astype(np.float64) if nci_soft[ckpt] else np.zeros((0,), dtype=np.float64)
            color = np.concatenate(nci_color_pred[ckpt]).astype(np.float64) if nci_color_pred[ckpt] else np.zeros((0,), dtype=np.float64)
            sign_acc = float("nan")
            if np.any(valid_sign) and len(color) == len(color_target):
                sign_acc = float(np.mean(np.sign(color[valid_sign]) == np.sign(lambda2_true[valid_sign])))
            nci_rows.append(
                {
                    "method": ckpt,
                    "n_points": int(len(nci_true)),
                    "rho_nmape_percent": nmape_percent(rho_true_nci, rho_pred_nci),
                    "rho_mae_au": mae_value(rho_true_nci, rho_pred_nci),
                    "color_mae": mae_value(color_target, color),
                    "color_rmse": rmse_value(color_target, color),
                    "sign_lambda2_rho_nmape_percent": nmape_percent(nci_true, soft),
                    "sign_lambda2_rho_mae_au": mae_value(nci_true, soft),
                    "lambda2_sign_acc": sign_acc,
                    "sign_acc_min_abs_color": float(args.nci_sign_color_min_abs),
                }
            )

    distribution_rows = density_distribution_rows(ref)
    method_distribution_rows: list[dict[str, Any]] = []
    for method in ["r2scan3c", *compared_methods]:
        values = ref if method == "r2scan3c" else combined[method]
        row = {"method": method, "min": float(np.min(values)), "max": float(np.max(values))}
        for label, q in [("p01", 1), ("p05", 5), ("p50", 50), ("p95", 95), ("p99", 99)]:
            row[label] = float(np.percentile(values, q))
        method_distribution_rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / "summary.csv"
    per_system_csv = out_dir / "per_system.csv"
    nci_csv = out_dir / "nci_summary.csv"
    metrics_json = out_dir / "metrics.json"
    report_md = out_dir / "comparison_report.md"
    write_csv(summary_csv, summary_rows)
    write_csv(per_system_csv, per_system_rows)
    write_csv(nci_csv, nci_rows)

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "prepared_dir": str(args.prepared_dir),
        "fmo2_dir": str(args.fmo2_dir),
        "config_path": str(args.config_path),
        "checkpoints": checkpoints,
        "methods": compared_methods,
        "sampling": {
            "target_total_points": int(args.target_total_points),
            "voxel_size_angs": float(args.voxel_size_angs),
            "region_fractions": dict(zip(REGION_NAMES, [float(x) for x in args.region_fractions.split(",")])),
            "contact_vdw_scale": float(args.contact_vdw_scale),
        },
        "n_systems": int(len(cache_paths)),
        "n_points": int(len(ref)),
        "n_nci_points": int(sum(meta.get("nci_points", 0) for meta in system_meta.values())),
        "density_bins": bins,
        "summary": summary_rows,
        "per_system": per_system_rows,
        "nci_summary": nci_rows,
        "r2scan3c_density_distribution": distribution_rows,
        "method_density_distribution": method_distribution_rows,
        "system_meta": system_meta,
        "skipped": skipped,
        "failed": failed,
        "torch_num_threads": int(torch.get_num_threads()),
        "qm_backend": str(args.qm_backend),
        "qm_gpu_id": int(args.qm_gpu_id),
        "device": str(args.device),
        "wall_seconds": float(time.perf_counter() - script_t0),
    }
    metrics_json.write_text(json.dumps(finite_float(payload), indent=2), encoding="utf-8")
    report_md.write_text(render_markdown(payload, summary_rows, nci_rows, distribution_rows), encoding="utf-8")
    return payload


def render_markdown(
    payload: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    nci_rows: list[dict[str, Any]],
    distribution_rows: list[dict[str, Any]],
) -> str:
    overall = {r["method"]: r for r in summary_rows if r["scope"] == "overall"}
    lines: list[str] = []
    lines.append("# R2SCAN-3c QMField 测试集评估")
    lines.append("")
    lines.append("## 运行信息")
    lines.append("")
    lines.append(f"- 生成时间：`{payload['created_at']}`")
    lines.append(f"- 体系数：`{payload['n_systems']}`")
    lines.append(f"- 采样点数：`{payload['n_points']}`")
    lines.append(f"- NCI/Hessian 点数：`{payload['n_nci_points']}`")
    lines.append(f"- QMField 每体系目标点数：`{payload['sampling']['target_total_points']}`")
    lines.append(f"- QM 后端/GPU：`{payload['qm_backend']}` / `{payload['qm_gpu_id']}`")
    lines.append(f"- NN 设备：`{payload['device']}`")
    lines.append(f"- CPU 线程：`{payload['torch_num_threads']}`")
    lines.append("")
    lines.append("## 总体密度指标")
    lines.append("")
    lines.append("| 方法 | 点数 | Pearson | Spearman | R2 | MAE (a.u.) | RMSE (a.u.) | NMAPE (%) | bias (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for method, row in overall.items():
        lines.append(
            f"| {DISPLAY_NAMES.get(method, method)} | {row['n_points']} | "
            f"{format_float(row['pearson'])} | {format_float(row['spearman'])} | {format_float(row['r2'])} | "
            f"{format_float(row['mae_au'])} | {format_float(row['rmse_au'])} | "
            f"{format_float(row['nmape_percent'])} | {format_float(row['signed_bias_percent'])} |"
        )
    lines.append("")
    lines.append("## QMField 区域分解")
    lines.append("")
    lines.append("| 区域 | 方法 | 点数 | NMAPE (%) | R2 | MAE (a.u.) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    region_rows = [
        r for r in summary_rows
        if r.get("scope") == "region" and r.get("region") in REGION_NAMES
    ]
    region_order = {name: i for i, name in enumerate(REGION_NAMES)}
    region_rows.sort(key=lambda r: (region_order.get(r["region"], 999), r["method"]))
    for row in region_rows:
        lines.append(
            f"| {row['region']} | {DISPLAY_NAMES.get(row['method'], row['method'])} | "
            f"{row['n_points']} | {format_float(row['nmape_percent'])} | "
            f"{format_float(row['r2'])} | {format_float(row['mae_au'])} |"
        )
    lines.append("")
    lines.append("## 按真值密度分段")
    lines.append("")
    lines.append("| rho_ref 区间 (e/Bohr^3) | 方法 | 点数 | NMAPE (%) | R2 | MAE (a.u.) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    bin_rows = [r for r in summary_rows if r.get("scope") == "density_bin"]
    bin_rows.sort(key=lambda r: (float(r.get("rho_ref_min_au", 0.0)), r["method"]))
    for row in bin_rows:
        lines.append(
            f"| {row['interval']} | {DISPLAY_NAMES.get(row['method'], row['method'])} | "
            f"{row['n_points']} | {format_float(row['nmape_percent'])} | "
            f"{format_float(row['r2'])} | {format_float(row['mae_au'])} |"
        )
    lines.append("")
    lines.append("## R2SCAN-3c 密度分布")
    lines.append("")
    lines.append("| 分位数 | rho_ref (e/Bohr^3) |")
    lines.append("|---:|---:|")
    for row in distribution_rows:
        lines.append(f"| {row['percentile']} | {format_float(row['rho_ref_au'])} |")
    lines.append("")
    lines.append("## NCI 区域刻画")
    lines.append("")
    lines.append("NCI 点由训练数据策略定义：`contact_nci/qm_surface` 梯度点中满足 `rho <= rho_max` 且 `RDG <= rdg_max` 的点，再计算 Hessian/λ2。")
    lines.append("")
    lines.append("| NN 权重 | 点数 | rho NMAPE (%) | color MAE | color RMSE | soft sign(lambda2)*rho NMAPE (%) | λ2 符号准确率 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in nci_rows:
        lines.append(
            f"| {DISPLAY_NAMES.get(row['method'], row['method'])} | {row['n_points']} | "
            f"{format_float(row['rho_nmape_percent'])} | {format_float(row['color_mae'])} | {format_float(row['color_rmse'])} | "
            f"{format_float(row['sign_lambda2_rho_nmape_percent'])} | "
            f"{format_float(row['lambda2_sign_acc'])} |"
        )
    lines.append("")
    lines.append("## 输出文件")
    lines.append("")
    lines.append("- `summary.csv`: 总体、六个 QMField 区域、密度分段指标")
    lines.append("- `per_system.csv`: 逐体系总体指标")
    lines.append("- `nci_summary.csv`: NCI color / soft-sl2rho 指标")
    lines.append("- `metrics.json`: 完整机器可读结果")
    lines.append("- `cache_npz/`: 逐体系采样点、标签和预测缓存")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared_dir", required=True)
    parser.add_argument("--fmo2_dir", default=str(PROJECT_ROOT / "reports/fmo2_ligpocket_r2scan3c_orca_jobs"))
    parser.add_argument("--config_path", default=str(PROJECT_ROOT / "configs/release/r2scan3c/painn_density.yaml"))
    parser.add_argument(
        "--checkpoints",
        default=str(PROJECT_ROOT / "models/r2scan3c_painn_paper_archive/checkpoint.pt"),
    )
    parser.add_argument("--sto_h5_path", default=str(PROJECT_ROOT / "data/free_atom_sto.h5"))
    parser.add_argument("--out_dir", default=str(PROJECT_ROOT / "reports/test_r2scan3c_qmfield_eval"))
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--qm_backend", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--qm_gpu_id", type=int, default=3)
    parser.add_argument("--torch_num_threads", type=int, default=24)
    parser.add_argument("--target_total_points", type=int, default=30000)
    parser.add_argument("--voxel_size_angs", type=float, default=0.12)
    parser.add_argument("--region_fractions", default="0.12,0.13,0.30,0.10,0.30,0.05")
    parser.add_argument("--contact_vdw_scale", type=float, default=1.5)
    parser.add_argument("--background_min_norm_vdw", type=float, default=1.35)
    parser.add_argument("--background_max_norm_vdw", type=float, default=1.8)
    parser.add_argument("--seed", type=int, default=20260855)
    parser.add_argument("--promol_batch_size", type=int, default=200000)
    parser.add_argument("--qm_batch_size", type=int, default=2048)
    parser.add_argument("--rho_grad_batch_size", type=int, default=12000)
    parser.add_argument("--hessian_batch_size", type=int, default=2048)
    parser.add_argument("--min_rho_grad_batch_size", type=int, default=512)
    parser.add_argument("--min_hessian_batch_size", type=int, default=128)
    parser.add_argument("--predict_batch_size", type=int, default=4096)
    parser.add_argument("--field_point_batch", type=int, default=4096)
    parser.add_argument("--field_mm_batch", type=int, default=8192)
    parser.add_argument("--nci_rho_max_au", type=float, default=0.10)
    parser.add_argument("--nci_rdg_max", type=float, default=0.50)
    parser.add_argument("--max_nci_hessian_points", type=int, default=0)
    parser.add_argument("--k_tanh", type=float, default=35.0)
    parser.add_argument("--nci_sign_color_min_abs", type=float, default=0.05)
    parser.add_argument("--coord_tol_angs", type=float, default=0.02)
    parser.add_argument("--only_systems", default="")
    parser.add_argument("--exclude_systems", default="")
    parser.add_argument("--limit_systems", type=int, default=0)
    parser.add_argument("--force_recompute", action="store_true")
    parser.add_argument("--skip_fmo2", action="store_true")
    parser.add_argument("--require_fmo2", action="store_true")
    parser.add_argument("--compute_only", action="store_true")
    parser.add_argument("--aggregate_only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if int(args.torch_num_threads) > 24:
        raise ValueError("--torch_num_threads must be <= 24")
    set_thread_limits(int(args.torch_num_threads))

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache_npz"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    methods = ["dm_sad", "rho_pro_sto", "gfn2_xtb"]
    if not args.skip_fmo2:
        methods.append(FMO2_METHOD)
    ckpt_specs = checkpoint_specs(args)
    checkpoint_names = [name for name, _path in ckpt_specs]
    script_t0 = time.perf_counter()

    prepared_dir = Path(args.prepared_dir)
    systems, skipped = find_test_systems(prepared_dir)
    only = {x.strip() for x in str(args.only_systems).split(",") if x.strip()}
    excluded = {x.strip() for x in str(args.exclude_systems).split(",") if x.strip()}
    if only:
        systems = [s for s in systems if s.name in only]
    systems = [s for s in systems if s.name not in excluded]
    if int(args.limit_systems) > 0:
        systems = systems[: int(args.limit_systems)]
    if not systems and not args.aggregate_only:
        raise SystemExit(f"No systems selected under {prepared_dir}")

    cache_paths = [cache_dir / f"{s.name}.npz" for s in systems]
    failed: list[dict[str, Any]] = []

    if not args.aggregate_only:
        fractions = [float(x) for x in str(args.region_fractions).split(",") if x.strip()]
        if len(fractions) != len(REGION_NAMES):
            raise ValueError(f"--region_fractions must have {len(REGION_NAMES)} comma-separated values")
        sampling_cfg = {
            "target_total_points": int(args.target_total_points),
            "voxel_size_angs": float(args.voxel_size_angs),
            "region_fractions": dict(zip(REGION_NAMES, fractions)),
            "contact_vdw_scale": float(args.contact_vdw_scale),
            "background_min_norm_vdw": float(args.background_min_norm_vdw),
            "background_max_norm_vdw": float(args.background_max_norm_vdw),
            "fill_shortfall": True,
            "shortfall_fill_regions": ["contact_nci", "qm_body", "qm_surface", "bond_tube", "core_shell"],
        }
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        sto_table = load_sto_table(args.sto_h5_path)
        engines = {
            name: IGMHInferenceEngine(args.config_path, str(path), args.sto_h5_path, device=device)
            for name, path in ckpt_specs
        }
        print(
            f"[QMFieldEval] systems={len(systems)} points/system={args.target_total_points} "
            f"methods={methods} checkpoints={checkpoint_names} device={device} qm_gpu={args.qm_gpu_id}",
            flush=True,
        )
        for idx, (system, cache_path) in enumerate(zip(systems, cache_paths), 1):
            if cache_has_arrays(cache_path, methods, checkpoint_names) and not args.force_recompute:
                print(f"[QMFieldEval] {idx}/{len(systems)} {system.name}: cache hit", flush=True)
                continue
            try:
                result = process_system(
                    system,
                    args,
                    sto_table=sto_table,
                    engines=engines,
                    device=device,
                    sampling_cfg=sampling_cfg,
                    cache_path=cache_path,
                )
                print(
                    f"[QMFieldEval] {idx}/{len(systems)} {system.name}: "
                    f"n={result['n_points']} nci={result['nci_points']} time={result['seconds']:.1f}s",
                    flush=True,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception as exc:
                failed.append({"system": system.name, "error": repr(exc)})
                print(f"[QMFieldEval][FAIL] {system.name}: {exc}", file=sys.stderr, flush=True)

    existing_cache_paths = sorted(cache_dir.glob("*.npz")) if args.aggregate_only else [
        p for p in cache_paths if p.exists()
    ]
    if args.compute_only:
        print(f"[QMFieldEval] compute_only complete; caches={len(existing_cache_paths)} in {cache_dir}")
        if failed:
            (out_dir / "failed_compute.json").write_text(json.dumps(finite_float(failed), indent=2), encoding="utf-8")
        return
    if not existing_cache_paths:
        raise SystemExit("No cache files available for aggregation")
    payload = aggregate_results(
        out_dir=out_dir,
        cache_paths=existing_cache_paths,
        methods=methods,
        checkpoints=checkpoint_names,
        args=args,
        skipped=skipped,
        failed=failed,
        script_t0=script_t0,
    )
    print("[QMFieldEval] Overall")
    for row in payload["summary"]:
        if row["scope"] == "overall":
            print(
                f"  {row['method']}: n={row['n_points']} "
                f"NMAPE={format_float(row['nmape_percent'])}% "
                f"MAE={format_float(row['mae_au'])} "
                f"R2={format_float(row['r2'])}",
                flush=True,
            )
    print(f"[QMFieldEval] Report: {out_dir / 'comparison_report.md'}")
    print(f"[QMFieldEval] Summary: {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
