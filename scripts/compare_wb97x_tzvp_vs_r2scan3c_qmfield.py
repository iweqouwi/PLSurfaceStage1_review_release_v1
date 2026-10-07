#!/usr/bin/env python3
"""Compare gas-phase wB97x-D4/def2-TZVP and R2SCAN-3c densities on QMField points.

The two input directories are expected to contain matching conformers as
same-named child directories. Each child directory should contain a PySCF chk
file, usually named ``<system>.chk``. The script selects atom-count-diverse
systems, samples one shared set of QMField probe points per system, evaluates
both wavefunctions on exactly those points, and reports NMAPE using R2SCAN-3c
as the reference density.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plsurface_common.surface import BOHR_TO_ANGS  # noqa: E402


DEFAULT_OUT_DIR = PROJECT_ROOT / "reports/wb97x_tzvp_vs_r2scan3c_qmfield"
SYSTEM_ATOM_RE = re.compile(r"_(\d+)_complex$")
REGION_NAMES = [
    "core_shell",
    "bond_tube",
    "contact_nci",
    "qm_surface",
    "qm_body",
    "background",
]
REGION_TO_ID = {name: i for i, name in enumerate(REGION_NAMES)}
ID_TO_REGION = {i: name for name, i in REGION_TO_ID.items()}


@dataclass(frozen=True)
class SystemPair:
    name: str
    atom_count_hint: int
    r2scan_chk: Path
    wb97x_chk: Path


def import_pyscf_lib():
    try:
        from pyscf import lib
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "PySCF is required to read .chk wavefunctions. Run this script in "
            "the same environment used for evaluate_test_r2scan3c_qmfield.py."
        ) from exc
    return lib


def import_sampler_tools():
    try:
        from deepdft_dataset.samplers.adaptive_qm_field import adaptive_qm_field_sampling, infer_bonds
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "SciPy is required by deepdft_dataset.samplers.adaptive_qm_field. "
            "Run this script in the project environment that can build QMField datasets."
        ) from exc
    return adaptive_qm_field_sampling, infer_bonds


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


def stable_seed(system_name: str, base_seed: int) -> int:
    digest = hashlib.blake2b(system_name.encode("utf-8"), digest_size=4).hexdigest()
    return (int(base_seed) + int(digest, 16)) % (2**32 - 1)


def atom_count_hint_from_name(name: str) -> int | None:
    match = SYSTEM_ATOM_RE.search(name)
    if not match:
        return None
    return int(match.group(1))


def expected_or_first_chk(system_dir: Path, system_name: str) -> Path | None:
    expected = system_dir / f"{system_name}.chk"
    if expected.exists():
        return expected
    matches = sorted(system_dir.glob("*.chk"))
    return matches[0] if matches else None


def common_system_names(wb97x_dir: Path, r2scan_dir: Path) -> list[str]:
    wb_names = set(os.listdir(wb97x_dir))
    r2_names = set(os.listdir(r2scan_dir))
    return sorted(name for name in (wb_names & r2_names) if name.endswith("_complex"))


def atom_count_diverse_order(names: list[str], n_wanted: int) -> list[str]:
    parsed: list[tuple[int, str]] = []
    unparsed: list[str] = []
    for name in names:
        hint = atom_count_hint_from_name(name)
        if hint is None:
            unparsed.append(name)
        else:
            parsed.append((hint, name))
    parsed.sort()
    if not parsed:
        return sorted(unparsed)

    ordered: list[str] = []
    used: set[str] = set()
    n = len(parsed)
    anchors = np.linspace(0, n - 1, num=max(1, min(n, int(n_wanted))), dtype=int)
    # First pass: the first n_wanted systems span the full atom-count range.
    for idx in anchors:
        name = parsed[int(idx)][1]
        ordered.append(name)
        used.add(name)
    # Backfill around each anchor so skipped/failed systems do not collapse the
    # final selection into a narrow atom-count range.
    max_radius = max(int(np.ceil(n / max(1, len(anchors)))), 1)
    for radius in range(1, max_radius + 1):
        for anchor in anchors:
            for idx in (int(anchor) - radius, int(anchor) + radius):
                if idx < 0 or idx >= n:
                    continue
                name = parsed[idx][1]
                if name not in used:
                    ordered.append(name)
                    used.add(name)
    for _hint, name in parsed:
        if name not in used:
            ordered.append(name)
            used.add(name)
    ordered.extend(name for name in sorted(unparsed) if name not in used)
    return ordered


def build_system_pair(name: str, wb97x_dir: Path, r2scan_dir: Path) -> SystemPair | None:
    atom_hint = atom_count_hint_from_name(name)
    if atom_hint is None:
        return None
    r2_chk = expected_or_first_chk(r2scan_dir / name, name)
    wb_chk = expected_or_first_chk(wb97x_dir / name, name)
    if r2_chk is None or wb_chk is None:
        return None
    return SystemPair(name=name, atom_count_hint=atom_hint, r2scan_chk=r2_chk, wb97x_chk=wb_chk)


def _prepare_mol(mol: Any) -> Any:
    mol.precision = 1e-14
    fix_mol_basis_arrays(mol)
    return mol


def fix_mol_basis_arrays(mol: Any) -> Any:
    if hasattr(mol, "_ecpbas") and isinstance(mol._ecpbas, np.ndarray) and mol._ecpbas.ndim == 1:
        if mol._ecpbas.size == 0:
            mol._ecpbas = np.zeros((0, 8), dtype=np.int32)
        else:
            mol._ecpbas = mol._ecpbas.reshape(-1, 8)
    if hasattr(mol, "_bas") and isinstance(mol._bas, np.ndarray) and mol._bas.ndim == 1:
        if mol._bas.size == 0:
            mol._bas = np.zeros((0, 8), dtype=np.int32)
        else:
            mol._bas = mol._bas.reshape(-1, 8)
    return mol


def _load_dm(chk_path: Path, key: str) -> np.ndarray:
    lib = import_pyscf_lib()
    dm = lib.chkfile.load(str(chk_path), key)
    if dm is None:
        raise ValueError(f"{chk_path} does not contain {key}")
    if getattr(dm, "ndim", 0) == 3:
        dm = dm[0] + dm[1]
    return np.asarray(dm, dtype=np.float64, order="C")


def _orient_ao_grid_major(ao: Any, n_points: int) -> Any:
    if ao.ndim == 2:
        if ao.shape[0] == n_points:
            return ao
        if ao.shape[1] == n_points:
            return ao.T
    raise RuntimeError(f"Cannot orient AO matrix: ao={ao.shape}, n={n_points}")


def eval_density_cpu_au(
    chk_path: Path,
    points_angs: np.ndarray,
    *,
    dm_key: str,
    batch_size: int,
) -> np.ndarray:
    lib = import_pyscf_lib()
    from pyscf.dft import numint

    mol = _prepare_mol(lib.chkfile.load_mol(str(chk_path)))
    dm = _load_dm(chk_path, dm_key)
    points_bohr = np.asarray(points_angs, dtype=np.float64) / BOHR_TO_ANGS
    out = np.zeros((len(points_bohr),), dtype=np.float64)
    step = max(1, int(batch_size))
    for start in range(0, len(points_bohr), step):
        chunk = points_bohr[start:start + step]
        ao = numint.eval_ao(mol, chunk, deriv=0)
        ao = _orient_ao_grid_major(ao, len(chunk))
        ao_dm = np.dot(ao, dm)
        out[start:start + len(chunk)] = np.einsum("pi,pi->p", ao, ao_dm, optimize=True)
    return out.astype(np.float32)


def _is_gpu_memory_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return (
        "outofmemory" in text
        or "out of memory" in text
        or "cudaerrormemoryallocation" in text
        or "cudaerrorinvalidvalue" in text
        or "failed to allocate" in text
    )


def eval_density_gpu_au(
    chk_path: Path,
    points_angs: np.ndarray,
    *,
    dm_key: str,
    gpu_id: int,
    batch_size: int,
    min_batch_size: int,
) -> tuple[np.ndarray, int]:
    lib = import_pyscf_lib()
    import cupy as cp
    import gpu4pyscf.dft.numint as gpu_numint

    cp.cuda.Device(int(gpu_id)).use()
    mol = _prepare_mol(lib.chkfile.load_mol(str(chk_path)))
    dm_cp = cp.asarray(_load_dm(chk_path, dm_key), dtype=cp.float64)
    ni = gpu_numint.NumInt()
    points_bohr = np.asarray(points_angs, dtype=np.float64) / BOHR_TO_ANGS

    current = max(1, int(batch_size))
    min_batch = max(1, int(min_batch_size))
    while True:
        try:
            out = np.zeros((len(points_bohr),), dtype=np.float64)
            for start in range(0, len(points_bohr), current):
                chunk = points_bohr[start:start + current]
                coords_cp = cp.asarray(chunk, dtype=cp.float64)
                ao = _orient_ao_grid_major(ni.eval_ao(mol, coords_cp, deriv=0), len(chunk))
                ao_dm = cp.dot(ao, dm_cp)
                rho = cp.sum(ao * ao_dm, axis=1)
                out[start:start + len(chunk)] = rho.get()
                del coords_cp, ao, ao_dm, rho
            cp.get_default_memory_pool().free_all_blocks()
            try:
                cp.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass
            return out.astype(np.float32), current
        except Exception as exc:
            cp.get_default_memory_pool().free_all_blocks()
            try:
                cp.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass
            if not _is_gpu_memory_error(exc) or current <= min_batch:
                raise
            current = max(min_batch, current // 2)


def load_and_validate_pair(
    pair: SystemPair,
    *,
    coord_tol_angs: float,
    allow_coord_mismatch: bool,
) -> dict[str, Any]:
    lib = import_pyscf_lib()
    r2_mol = _prepare_mol(lib.chkfile.load_mol(str(pair.r2scan_chk)))
    wb_mol = _prepare_mol(lib.chkfile.load_mol(str(pair.wb97x_chk)))
    r2_coords = r2_mol.atom_coords(unit="Angstrom").astype(np.float32)
    wb_coords = wb_mol.atom_coords(unit="Angstrom").astype(np.float32)
    r2_z = r2_mol.atom_charges().astype(np.int64)
    wb_z = wb_mol.atom_charges().astype(np.int64)

    if len(r2_z) != len(wb_z):
        raise ValueError(f"atom count mismatch: R2SCAN={len(r2_z)} wB97x={len(wb_z)}")
    if not np.array_equal(r2_z, wb_z):
        raise ValueError("atomic numbers/order differ between chk files")
    max_delta = float(np.max(np.abs(r2_coords - wb_coords))) if len(r2_coords) else 0.0
    if max_delta > float(coord_tol_angs) and not allow_coord_mismatch:
        raise ValueError(
            f"coordinates differ by {max_delta:.4g} A > --coord_tol_angs={coord_tol_angs}"
        )

    _adaptive_qm_field_sampling, infer_bonds_fn = import_sampler_tools()
    bonds = infer_bonds_fn(r2_coords, r2_z).astype(np.int32)
    components = connected_components(len(r2_z), bonds)
    return {
        "qm_coords": r2_coords,
        "qm_z": r2_z,
        "wb_coords": wb_coords,
        "bonds": bonds,
        "component_id": components,
        "atom_count": int(len(r2_z)),
        "nao_r2scan": int(r2_mol.nao_nr()),
        "nao_wb97x": int(wb_mol.nao_nr()),
        "max_coord_delta_angs": max_delta,
    }


def connected_components(n_atoms: int, bonds: np.ndarray) -> np.ndarray:
    parent = list(range(int(n_atoms)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in np.asarray(bonds, dtype=np.int64).reshape((-1, 2)):
        if 0 <= int(a) < n_atoms and 0 <= int(b) < n_atoms:
            union(int(a), int(b))
    roots: dict[int, int] = {}
    comp = np.zeros((int(n_atoms),), dtype=np.int16)
    for idx in range(int(n_atoms)):
        root = find(idx)
        if root not in roots:
            roots[root] = len(roots)
        comp[idx] = roots[root]
    return comp


def sample_qmfield_points(
    q: dict[str, Any],
    *,
    sampling_cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    adaptive_qm_field_sampling_fn, _infer_bonds_fn = import_sampler_tools()
    result = adaptive_qm_field_sampling_fn(
        q["qm_coords"],
        q["qm_z"],
        q["component_id"],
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


def metrics_for_subset(ref: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(ref) & np.isfinite(pred)
    if not np.any(mask):
        return {
            "n_points": 0,
            "nmape_percent": float("nan"),
            "mae_au": float("nan"),
            "rmse_au": float("nan"),
            "signed_bias_percent": float("nan"),
            "max_abs_error_au": float("nan"),
            "mean_ref_au": float("nan"),
            "mean_pred_au": float("nan"),
        }
    r = ref[mask]
    p = pred[mask]
    diff = p - r
    den = float(np.sum(np.abs(r)))
    return {
        "n_points": int(len(r)),
        "nmape_percent": float(np.sum(np.abs(diff)) / den * 100.0) if den > 1e-30 else float("nan"),
        "mae_au": float(np.mean(np.abs(diff))),
        "rmse_au": float(np.sqrt(np.mean(diff * diff))),
        "signed_bias_percent": float(np.sum(diff) / den * 100.0) if den > 1e-30 else float("nan"),
        "max_abs_error_au": float(np.max(np.abs(diff))),
        "mean_ref_au": float(np.mean(r)),
        "mean_pred_au": float(np.mean(p)),
    }


def density_fixed_bins(values: np.ndarray) -> list[dict[str, Any]]:
    values = np.asarray(values, dtype=np.float64)
    values = np.clip(values[np.isfinite(values)], 0.0, None)
    if len(values) == 0:
        return []
    vmax = float(np.nanmax(values))
    edges = [0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    while edges[-1] <= vmax:
        edges.append(edges[-1] * 10.0)
    edges[-1] = float(np.nextafter(max(edges[-1], vmax), np.inf))
    bins: list[dict[str, Any]] = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]), 1):
        bins.append(
            {
                "density_bin": f"rho_{i:02d}",
                "interval": f"[{lo:.1e}, {hi:.1e})",
                "rho_ref_min_au": float(lo),
                "rho_ref_max_au": float(hi),
            }
        )
    return bins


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


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def cache_is_valid(cache_path: Path) -> bool:
    if not cache_path.exists():
        return False
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            return all(key in data.files for key in ("r2scan3c", "wb97x_tzvp", "region_id", "points_angs"))
    except Exception:
        return False


def eval_density(
    chk_path: Path,
    points_angs: np.ndarray,
    *,
    backend: str,
    dm_key: str,
    gpu_id: int,
    batch_size: int,
    min_batch_size: int,
) -> tuple[np.ndarray, int]:
    if backend == "gpu":
        return eval_density_gpu_au(
            chk_path,
            points_angs,
            dm_key=dm_key,
            gpu_id=int(gpu_id),
            batch_size=int(batch_size),
            min_batch_size=int(min_batch_size),
        )
    return (
        eval_density_cpu_au(
            chk_path,
            points_angs,
            dm_key=dm_key,
            batch_size=int(batch_size),
        ),
        int(batch_size),
    )


def process_pair(
    pair: SystemPair,
    args: argparse.Namespace,
    sampling_cfg: dict[str, Any],
    cache_path: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    q = load_and_validate_pair(
        pair,
        coord_tol_angs=float(args.coord_tol_angs),
        allow_coord_mismatch=bool(args.allow_coord_mismatch),
    )
    seed = stable_seed(pair.name, int(args.seed))
    sample_t0 = time.perf_counter()
    sampled = sample_qmfield_points(q, sampling_cfg=sampling_cfg, seed=seed)
    points = sampled["points_angs"]
    region_id = sampled["region_id"]
    sample_seconds = float(time.perf_counter() - sample_t0)
    if len(points) == 0:
        raise ValueError("no sampled points")

    r2_t0 = time.perf_counter()
    rho_r2, r2_batch = eval_density(
        pair.r2scan_chk,
        points,
        backend=str(args.qm_backend),
        dm_key=str(args.r2scan_dm_key),
        gpu_id=int(args.qm_gpu_id),
        batch_size=int(args.qm_batch_size),
        min_batch_size=int(args.min_qm_batch_size),
    )
    r2_seconds = float(time.perf_counter() - r2_t0)

    wb_t0 = time.perf_counter()
    rho_wb, wb_batch = eval_density(
        pair.wb97x_chk,
        points,
        backend=str(args.qm_backend),
        dm_key=str(args.wb97x_dm_key),
        gpu_id=int(args.qm_gpu_id),
        batch_size=int(args.qm_batch_size),
        min_batch_size=int(args.min_qm_batch_size),
    )
    wb_seconds = float(time.perf_counter() - wb_t0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        system=np.asarray(pair.name),
        atom_count_hint=np.asarray(pair.atom_count_hint, dtype=np.int32),
        atom_count=np.asarray(q["atom_count"], dtype=np.int32),
        nao_r2scan=np.asarray(q["nao_r2scan"], dtype=np.int32),
        nao_wb97x=np.asarray(q["nao_wb97x"], dtype=np.int32),
        max_coord_delta_angs=np.asarray(q["max_coord_delta_angs"], dtype=np.float32),
        points_angs=points.astype(np.float32),
        region_id=region_id.astype(np.uint8),
        region_membership=np.asarray(sampled["region_membership"], dtype=np.uint16),
        r2scan3c=rho_r2.astype(np.float32),
        wb97x_tzvp=rho_wb.astype(np.float32),
        sample_seconds=np.asarray(sample_seconds, dtype=np.float32),
        r2_seconds=np.asarray(r2_seconds, dtype=np.float32),
        wb97x_seconds=np.asarray(wb_seconds, dtype=np.float32),
        total_seconds=np.asarray(time.perf_counter() - t0, dtype=np.float32),
        r2_batch_size_used=np.asarray(r2_batch, dtype=np.int32),
        wb97x_batch_size_used=np.asarray(wb_batch, dtype=np.int32),
        **{
            f"sample_region_count_{name}": np.asarray(
                sampled["sampling_stats"].get("region_counts", {}).get(name, 0),
                dtype=np.int32,
            )
            for name in REGION_NAMES
        },
    )

    return {
        "system": pair.name,
        "atom_count": int(q["atom_count"]),
        "n_points": int(len(points)),
        "max_coord_delta_angs": float(q["max_coord_delta_angs"]),
        "seconds": float(time.perf_counter() - t0),
        "cache_path": str(cache_path),
    }


def aggregate(cache_paths: list[Path], args: argparse.Namespace, out_dir: Path, failed: list[dict[str, Any]]) -> dict[str, Any]:
    refs: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    regions: list[np.ndarray] = []
    per_system_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []

    for cache_path in cache_paths:
        data = np.load(cache_path, allow_pickle=False)
        system = str(data["system"])
        ref = data["r2scan3c"].astype(np.float64)
        pred = data["wb97x_tzvp"].astype(np.float64)
        region_id = data["region_id"].astype(np.uint8)
        refs.append(ref)
        preds.append(pred)
        regions.append(region_id)

        meta = {
            "system": system,
            "atom_count_hint": int(data["atom_count_hint"]),
            "atom_count": int(data["atom_count"]),
            "nao_r2scan": int(data["nao_r2scan"]),
            "nao_wb97x": int(data["nao_wb97x"]),
            "max_coord_delta_angs": float(data["max_coord_delta_angs"]),
            "n_points": int(len(ref)),
            "sample_seconds": float(data["sample_seconds"]),
            "r2_seconds": float(data["r2_seconds"]),
            "wb97x_seconds": float(data["wb97x_seconds"]),
            "total_seconds": float(data["total_seconds"]),
            "cache_path": str(cache_path),
        }
        selected_rows.append(meta)
        per_system_rows.append(
            {
                "scope": "system",
                "region": "all",
                "density_bin": "all",
                **meta,
                **metrics_for_subset(ref, pred),
            }
        )
        for rid, region_name in ID_TO_REGION.items():
            mask = region_id == int(rid)
            if not np.any(mask):
                continue
            per_system_rows.append(
                {
                    "scope": "system_region",
                    "system": system,
                    "atom_count_hint": int(data["atom_count_hint"]),
                    "atom_count": int(data["atom_count"]),
                    "region": region_name,
                    "density_bin": "all",
                    **metrics_for_subset(ref[mask], pred[mask]),
                }
            )

    ref_all = np.concatenate(refs).astype(np.float64)
    pred_all = np.concatenate(preds).astype(np.float64)
    region_all = np.concatenate(regions).astype(np.uint8)
    positive_ref = np.clip(ref_all, 0.0, None)

    summary_rows: list[dict[str, Any]] = [
        {
            "scope": "overall",
            "region": "all",
            "density_bin": "all",
            **metrics_for_subset(ref_all, pred_all),
        }
    ]
    for rid, region_name in ID_TO_REGION.items():
        mask = region_all == int(rid)
        if not np.any(mask):
            continue
        summary_rows.append(
            {
                "scope": "region",
                "region": region_name,
                "density_bin": "all",
                **metrics_for_subset(ref_all[mask], pred_all[mask]),
            }
        )

    density_bin_rows: list[dict[str, Any]] = []
    for bin_row in density_fixed_bins(positive_ref):
        lo = float(bin_row["rho_ref_min_au"])
        hi = float(bin_row["rho_ref_max_au"])
        mask = (positive_ref >= lo) & (positive_ref < hi)
        if not np.any(mask):
            continue
        row = {
            "scope": "density_bin",
            "region": "all",
            **bin_row,
            **metrics_for_subset(ref_all[mask], pred_all[mask]),
        }
        density_bin_rows.append(row)
        summary_rows.append(row)

    distribution_rows = density_distribution_rows(ref_all, pred_all)
    write_csv(out_dir / "selected_systems.csv", selected_rows)
    write_csv(out_dir / "per_system.csv", per_system_rows)
    write_csv(out_dir / "summary.csv", summary_rows)
    write_csv(out_dir / "density_bins.csv", density_bin_rows)
    write_csv(out_dir / "density_distribution.csv", distribution_rows)
    write_csv(out_dir / "failed.csv", failed)

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "wb97x_dir": str(args.wb97x_dir),
        "r2scan_dir": str(args.r2scan_dir),
        "reference": "r2scan3c",
        "comparison": "wb97x_tzvp",
        "qm_backend": str(args.qm_backend),
        "qm_gpu_id": int(args.qm_gpu_id),
        "target_total_points": int(args.target_total_points),
        "n_systems": int(len(cache_paths)),
        "n_points": int(len(ref_all)),
        "summary": summary_rows,
        "density_bins": density_bin_rows,
        "selected_systems": selected_rows,
        "failed": failed,
    }
    (out_dir / "metrics.json").write_text(json.dumps(finite_float(payload), indent=2), encoding="utf-8")
    (out_dir / "comparison_report.md").write_text(render_markdown(payload), encoding="utf-8")
    return payload


def density_distribution_rows(ref: np.ndarray, pred: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method, values in (("r2scan3c", ref), ("wb97x_tzvp", pred)):
        vals = np.asarray(values, dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        row: dict[str, Any] = {
            "method": method,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
        for label, q in (("p01", 1), ("p05", 5), ("p10", 10), ("p50", 50), ("p90", 90), ("p95", 95), ("p99", 99)):
            row[label] = float(np.percentile(vals, q))
        rows.append(row)
    return rows


def format_float(value: Any, digits: int = 6) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "NA"
    if math.isnan(v) or math.isinf(v):
        return "NA"
    return f"{v:.{digits}g}"


def render_markdown(payload: dict[str, Any]) -> str:
    overall = [r for r in payload["summary"] if r.get("scope") == "overall"][0]
    region_rows = [r for r in payload["summary"] if r.get("scope") == "region"]
    bin_rows = [r for r in payload["density_bins"]]
    lines: list[str] = []
    lines.append("# wB97x-D4/def2-TZVP vs R2SCAN-3c QMField Density")
    lines.append("")
    lines.append("## Run")
    lines.append("")
    lines.append(f"- Created: `{payload['created_at']}`")
    lines.append(f"- Systems: `{payload['n_systems']}`")
    lines.append(f"- Points: `{payload['n_points']}`")
    lines.append(f"- Reference: `r2scan3c`; compared density: `wb97x_tzvp`")
    lines.append(f"- Backend/GPU: `{payload['qm_backend']}` / `{payload['qm_gpu_id']}`")
    lines.append(f"- Target points per system: `{payload['target_total_points']}`")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append("| Points | NMAPE (%) | MAE (e/Bohr^3) | RMSE | Signed bias (%) |")
    lines.append("|---:|---:|---:|---:|---:|")
    lines.append(
        f"| {overall['n_points']} | {format_float(overall['nmape_percent'])} | "
        f"{format_float(overall['mae_au'])} | {format_float(overall['rmse_au'])} | "
        f"{format_float(overall['signed_bias_percent'])} |"
    )
    lines.append("")
    lines.append("## QMField Regions")
    lines.append("")
    lines.append("| Region | Points | NMAPE (%) | MAE | RMSE |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in sorted(region_rows, key=lambda r: REGION_NAMES.index(r["region"]) if r["region"] in REGION_NAMES else 999):
        lines.append(
            f"| {row['region']} | {row['n_points']} | {format_float(row['nmape_percent'])} | "
            f"{format_float(row['mae_au'])} | {format_float(row['rmse_au'])} |"
        )
    lines.append("")
    lines.append("## Density Bins")
    lines.append("")
    lines.append("| R2SCAN-3c rho interval (e/Bohr^3) | Points | NMAPE (%) | MAE | Signed bias (%) |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in bin_rows:
        lines.append(
            f"| {row['interval']} | {row['n_points']} | {format_float(row['nmape_percent'])} | "
            f"{format_float(row['mae_au'])} | {format_float(row['signed_bias_percent'])} |"
        )
    lines.append("")
    lines.append("## Output Files")
    lines.append("")
    lines.append("- `summary.csv`: overall, QMField region, and density-bin metrics")
    lines.append("- `density_bins.csv`: density-interval NMAPE table")
    lines.append("- `per_system.csv`: per-system overall and per-region metrics")
    lines.append("- `selected_systems.csv`: sampled conformers and runtime metadata")
    lines.append("- `metrics.json`: machine-readable payload")
    lines.append("- `cache_npz/`: per-system points and density arrays")
    lines.append("")
    return "\n".join(lines)


def build_sampling_cfg(args: argparse.Namespace) -> dict[str, Any]:
    fractions = [float(x) for x in str(args.region_fractions).split(",") if x.strip()]
    if len(fractions) != len(REGION_NAMES):
        raise ValueError(f"--region_fractions must contain {len(REGION_NAMES)} comma-separated values")
    return {
        "target_total_points": int(args.target_total_points),
        "voxel_size_angs": float(args.voxel_size_angs),
        "region_fractions": dict(zip(REGION_NAMES, fractions)),
        "contact_vdw_scale": float(args.contact_vdw_scale),
        "background_min_norm_vdw": float(args.background_min_norm_vdw),
        "background_max_norm_vdw": float(args.background_max_norm_vdw),
        "fill_shortfall": True,
        "shortfall_fill_regions": ["contact_nci", "qm_body", "qm_surface", "bond_tube", "core_shell"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wb97x_dir", required=True)
    parser.add_argument("--r2scan_dir", required=True)
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--n_systems", type=int, default=10)
    parser.add_argument("--target_total_points", type=int, default=30000)
    parser.add_argument("--voxel_size_angs", type=float, default=0.12)
    parser.add_argument("--region_fractions", default="0.12,0.13,0.30,0.10,0.30,0.05")
    parser.add_argument("--contact_vdw_scale", type=float, default=1.5)
    parser.add_argument("--background_min_norm_vdw", type=float, default=1.35)
    parser.add_argument("--background_max_norm_vdw", type=float, default=1.8)
    parser.add_argument("--seed", type=int, default=20260855)
    parser.add_argument("--qm_backend", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--qm_gpu_id", type=int, default=0)
    parser.add_argument("--qm_batch_size", type=int, default=2048)
    parser.add_argument("--min_qm_batch_size", type=int, default=128)
    parser.add_argument("--r2scan_dm_key", default="dm_real")
    parser.add_argument("--wb97x_dm_key", default="dm_real")
    parser.add_argument("--coord_tol_angs", type=float, default=0.02)
    parser.add_argument("--allow_coord_mismatch", action="store_true")
    parser.add_argument("--torch_num_threads", type=int, default=24)
    parser.add_argument("--only_systems", default="")
    parser.add_argument("--exclude_systems", default="")
    parser.add_argument("--force_recompute", action="store_true")
    parser.add_argument("--compute_only", action="store_true")
    parser.add_argument("--aggregate_only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_thread_limits(int(args.torch_num_threads))
    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache_npz"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    sampling_cfg = build_sampling_cfg(args)
    failed: list[dict[str, Any]] = []
    cache_paths: list[Path] = []

    if not args.aggregate_only:
        wb97x_dir = Path(args.wb97x_dir)
        r2scan_dir = Path(args.r2scan_dir)
        only = {x.strip() for x in str(args.only_systems).split(",") if x.strip()}
        excluded = {x.strip() for x in str(args.exclude_systems).split(",") if x.strip()}
        if only:
            candidate_names = sorted(only)
        else:
            candidate_names = atom_count_diverse_order(
                common_system_names(wb97x_dir, r2scan_dir),
                int(args.n_systems),
            )
        candidate_names = [name for name in candidate_names if name not in excluded]

        print(
            f"[WB97xVsR2] candidates={len(candidate_names)} target_systems={args.n_systems} "
            f"points/system={args.target_total_points} backend={args.qm_backend} gpu={args.qm_gpu_id}",
            flush=True,
        )

        for name in candidate_names:
            if len(cache_paths) >= int(args.n_systems):
                break
            pair = build_system_pair(name, wb97x_dir, r2scan_dir)
            if pair is None:
                failed.append({"system": name, "stage": "select", "error": "missing chk or atom-count hint"})
                continue
            cache_path = cache_dir / f"{pair.name}.npz"
            if cache_is_valid(cache_path) and not args.force_recompute:
                cache_paths.append(cache_path)
                print(f"[WB97xVsR2] {len(cache_paths)}/{args.n_systems} {pair.name}: cache hit", flush=True)
                continue
            try:
                result = process_pair(pair, args, sampling_cfg, cache_path)
                cache_paths.append(cache_path)
                print(
                    f"[WB97xVsR2] {len(cache_paths)}/{args.n_systems} {pair.name}: "
                    f"atoms={result['atom_count']} points={result['n_points']} "
                    f"coord_delta={result['max_coord_delta_angs']:.4g}A time={result['seconds']:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                failed.append({"system": pair.name, "stage": "process", "error": repr(exc)})
                print(f"[WB97xVsR2][FAIL] {pair.name}: {exc}", file=sys.stderr, flush=True)
    else:
        cache_paths = sorted(cache_dir.glob("*.npz"))

    if args.compute_only:
        write_csv(out_dir / "failed.csv", failed)
        print(f"[WB97xVsR2] compute_only complete; caches={len(cache_paths)} dir={cache_dir}", flush=True)
        return
    if not cache_paths:
        raise SystemExit(f"No cache files available under {cache_dir}")

    payload = aggregate(cache_paths, args, out_dir, failed)
    overall = [row for row in payload["summary"] if row.get("scope") == "overall"][0]
    print(
        f"[WB97xVsR2] Overall: n={overall['n_points']} "
        f"NMAPE={format_float(overall['nmape_percent'])}% "
        f"MAE={format_float(overall['mae_au'])} RMSE={format_float(overall['rmse_au'])}",
        flush=True,
    )
    print(f"[WB97xVsR2] Report: {out_dir / 'comparison_report.md'}", flush=True)
    print(f"[WB97xVsR2] Summary: {out_dir / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
