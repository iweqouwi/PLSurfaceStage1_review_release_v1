#!/usr/bin/env python3
"""Sample-point density comparison between final SCC-FMO2 and full ORCA GBWs."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


ORCA_2MKL = os.environ.get("ORCA_2MKL", "orca_2mkl")
MULTIWFN = os.environ.get("MULTIWFN", "Multiwfn")
# These defaults are release-local placeholders.  Production validation must
# pass the shared campaign and successful-input roots explicitly.
DEFAULT_CAMPAIGN_ROOT = REPO_ROOT / "run/fmo2_campaign"
DEFAULT_SUCCESS_DIR = REPO_ROOT / "run/qmmm_result/success"
DEFAULT_OUT_ROOT = REPO_ROOT / "run/fmo2_density_validation"
BOHR_TO_ANGS = 0.529177210903

REGION_NAMES = ["core_shell", "bond_tube", "contact_nci", "background"]
REGION_TO_ID = {name: i for i, name in enumerate(REGION_NAMES)}
VDW_RADII_ANGS = {
    1: 1.20,
    6: 1.70,
    7: 1.55,
    8: 1.52,
    9: 1.47,
    15: 1.80,
    16: 1.80,
    17: 1.75,
    35: 1.85,
    53: 1.98,
}
COVALENT_RADII_ANGS = {
    1: 0.31,
    6: 0.76,
    7: 0.71,
    8: 0.66,
    9: 0.57,
    15: 1.07,
    16: 1.05,
    17: 1.02,
    35: 1.20,
    53: 1.39,
}


@dataclass
class SampleResult:
    points_angs: np.ndarray
    region_ids: np.ndarray
    stats: dict[str, Any]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def _vdw_radius(z: np.ndarray | int) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.int32)
    return np.vectorize(lambda x: float(VDW_RADII_ANGS.get(int(x), 2.0)), otypes=[np.float32])(z_arr)


def _cov_radius(z: np.ndarray | int) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.int32)
    return np.vectorize(lambda x: float(COVALENT_RADII_ANGS.get(int(x), 0.77)), otypes=[np.float32])(z_arr)


def infer_bonds(coords: np.ndarray, numbers: np.ndarray, scale: float = 1.25, slack: float = 0.25) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32).reshape((-1, 3))
    numbers = np.asarray(numbers, dtype=np.int32).reshape((-1,))
    if len(coords) < 2:
        return np.zeros((0, 2), dtype=np.int32)
    tree = cKDTree(coords)
    pairs = np.asarray(list(tree.query_pairs(2.4)), dtype=np.int32).reshape((-1, 2))
    if len(pairs) == 0:
        return pairs
    cov = _cov_radius(numbers)
    cutoff = scale * (cov[pairs[:, 0]] + cov[pairs[:, 1]]) + float(slack)
    dist = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
    return pairs[dist <= cutoff].astype(np.int32, copy=False)


def _unit_vectors(rng: np.random.Generator, n: int) -> np.ndarray:
    raw = rng.normal(size=(int(n), 3))
    norm = np.linalg.norm(raw, axis=1, keepdims=True)
    return (raw / np.maximum(norm, 1e-12)).astype(np.float32)


def _sample_near_atoms(
    coords: np.ndarray,
    numbers: np.ndarray,
    n: int,
    rng: np.random.Generator,
    radius_low: float,
    radius_high: float,
    atom_weights: np.ndarray | None = None,
) -> np.ndarray:
    if n <= 0 or len(coords) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    prob = None
    if atom_weights is not None:
        weights = np.asarray(atom_weights, dtype=np.float64)
        if np.all(np.isfinite(weights)) and weights.sum() > 0:
            prob = weights / weights.sum()
    atom_idx = rng.choice(len(coords), size=int(n), replace=True, p=prob)
    radii = _vdw_radius(numbers[atom_idx])
    shell = rng.uniform(float(radius_low), float(radius_high), size=int(n)).astype(np.float32)
    direction = _unit_vectors(rng, int(n))
    return (coords[atom_idx] + direction * (radii * shell)[:, None]).astype(np.float32)


def _sample_bond_tubes(coords: np.ndarray, bonds: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0 or len(bonds) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    bonds = np.asarray(bonds, dtype=np.int32).reshape((-1, 2))
    sel = bonds[rng.integers(0, len(bonds), size=int(n))]
    a = coords[sel[:, 0]]
    b = coords[sel[:, 1]]
    t = rng.uniform(0.05, 0.95, size=(int(n), 1)).astype(np.float32)
    center = a * (1.0 - t) + b * t
    axis = b - a
    axis_norm = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-8)
    rand = _unit_vectors(rng, int(n))
    perp = rand - (rand * axis_norm).sum(axis=1, keepdims=True) * axis_norm
    perp = perp / np.maximum(np.linalg.norm(perp, axis=1, keepdims=True), 1e-8)
    radius = rng.uniform(0.04, 0.22, size=(int(n), 1)).astype(np.float32)
    return (center + perp * radius).astype(np.float32)


def _component_contact_pairs(
    coords: np.ndarray,
    numbers: np.ndarray,
    comp: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    if len(np.unique(comp)) < 2 or len(coords) == 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)
    radii = _vdw_radius(numbers)
    tree = cKDTree(coords)
    max_r = float(radii.max() * scale * 2.0 + 0.5)
    pairs_a: list[int] = []
    pairs_b: list[int] = []
    for i, j in tree.query_pairs(max_r):
        if comp[i] == comp[j]:
            continue
        dist = float(np.linalg.norm(coords[i] - coords[j]))
        if dist <= float(scale) * (float(radii[i]) + float(radii[j])):
            pairs_a.append(int(i))
            pairs_b.append(int(j))
    return np.asarray(pairs_a, dtype=np.int32), np.asarray(pairs_b, dtype=np.int32)


def _sample_contact_points(
    coords: np.ndarray,
    numbers: np.ndarray,
    comp: np.ndarray,
    n: int,
    rng: np.random.Generator,
    scale: float,
) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    a_idx, b_idx = _component_contact_pairs(coords, numbers, comp, scale)
    if len(a_idx) == 0:
        return _sample_near_atoms(coords, numbers, n, rng, 0.75, 1.35)
    pick = rng.integers(0, len(a_idx), size=int(n))
    a = coords[a_idx[pick]]
    b = coords[b_idx[pick]]
    mid = 0.5 * (a + b)
    axis = b - a
    axis_norm = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-8)
    jitter = _unit_vectors(rng, int(n))
    jitter = jitter - (jitter * axis_norm).sum(axis=1, keepdims=True) * axis_norm
    jitter = jitter / np.maximum(np.linalg.norm(jitter, axis=1, keepdims=True), 1e-8)
    along = rng.normal(0.0, 0.10, size=(int(n), 1)).astype(np.float32) * axis_norm
    radial = rng.normal(0.0, 0.25, size=(int(n), 1)).astype(np.float32) * jitter
    return (mid + along + radial).astype(np.float32)


def _voxel_unique(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if len(points) == 0 or voxel_size <= 0:
        return np.arange(len(points), dtype=np.int64)
    key = np.floor(points / float(voxel_size)).astype(np.int64)
    _uniq, idx = np.unique(key, axis=0, return_index=True)
    return np.sort(idx).astype(np.int64)


def sample_density_regions(
    coords: np.ndarray,
    numbers: np.ndarray,
    comp: np.ndarray,
    bonds: np.ndarray,
    *,
    target_points: int,
    rng: np.random.Generator,
) -> SampleResult:
    target = int(target_points)
    counts = {
        "core_shell": int(round(target * 0.16)),
        "bond_tube": int(round(target * 0.22)),
        "contact_nci": int(round(target * 0.47)),
    }
    counts["background"] = max(0, target - sum(counts.values()))
    generated = {
        "core_shell": _sample_near_atoms(coords, numbers, counts["core_shell"], rng, 0.04, 0.45, np.maximum(numbers, 1)),
        "bond_tube": _sample_bond_tubes(coords, bonds, counts["bond_tube"], rng),
        "contact_nci": _sample_contact_points(coords, numbers, comp, counts["contact_nci"], rng, 1.5),
        "background": _sample_near_atoms(coords, numbers, counts["background"], rng, 1.35, 1.8),
    }
    points_parts: list[np.ndarray] = []
    region_parts: list[np.ndarray] = []
    for name in REGION_NAMES:
        pts = generated[name]
        if len(pts) == 0:
            continue
        points_parts.append(pts)
        region_parts.append(np.full(len(pts), REGION_TO_ID[name], dtype=np.uint8))
    points = np.concatenate(points_parts, axis=0) if points_parts else np.zeros((0, 3), dtype=np.float32)
    regions = np.concatenate(region_parts, axis=0) if region_parts else np.zeros((0,), dtype=np.uint8)
    keep = _voxel_unique(points, 0.08)
    points = points[keep]
    regions = regions[keep]
    stats = {
        "target_total_points": target,
        "final_count": int(len(points)),
        "region_counts": {name: int(np.sum(regions == REGION_TO_ID[name])) for name in REGION_NAMES},
        "voxel_size_angs": 0.08,
        "inferred_or_manifest_bonds": int(len(bonds)),
        "component_count": int(len(np.unique(comp))) if len(comp) else 0,
    }
    return SampleResult(points, regions, stats)


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[:180]


def run_checked(cmd: list[str], *, cwd: Path, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    completed = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed rc={completed.returncode}: {' '.join(cmd)}\n"
            f"stdout:\n{completed.stdout[-4000:]}\nstderr:\n{completed.stderr[-4000:]}"
        )
    return completed


def link_or_copy(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        return
    try:
        os.symlink(source.resolve(), dest)
    except OSError:
        shutil.copy2(source, dest)


def gbw_to_molden(gbw: Path, work_dir: Path, stem: str, orca_2mkl: str) -> Path:
    target = work_dir / f"{stem}.gbw"
    link_or_copy(gbw, target)
    molden = work_dir / f"{stem}.molden.input"
    if not molden.is_file():
        run_checked([orca_2mkl, stem, "-molden"], cwd=work_dir, timeout=600)
    if not molden.is_file():
        raise FileNotFoundError(f"orca_2mkl did not create {molden}")
    return molden


def eval_density_multiwfn(task: tuple[str, str, list[list[float]], str, int]) -> tuple[str, list[float], str | None]:
    key, molden_path, points, multiwfn, threads = task
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(int(threads))
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env.setdefault("Multiwfnpath", str(Path(multiwfn).resolve().parent))
    with tempfile.TemporaryDirectory(prefix=f"mwfn_{safe_name(key)}_") as tmp_raw:
        tmp = Path(tmp_raw)
        point_path = tmp / "points_bohr.txt"
        out_path = tmp / "rho_out.txt"
        lines = [str(len(points))]
        for x, y, z in points:
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise ValueError(f"{key}: non-finite point {x},{y},{z}")
            xb, yb, zb = x / BOHR_TO_ANGS, y / BOHR_TO_ANGS, z / BOHR_TO_ANGS
            lines.append(f"{xb:.10f} {yb:.10f} {zb:.10f}")
        point_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        commands = ["5", "1", "100", str(point_path), str(out_path), "q"]
        completed = subprocess.run(
            [multiwfn, molden_path],
            input="\n".join(commands) + "\n",
            text=True,
            capture_output=True,
            env=env,
            timeout=max(300, 4 * len(points)),
            check=False,
        )
        if completed.returncode != 0:
            return key, [], (
                f"Multiwfn rc={completed.returncode}\nstdout tail:\n{completed.stdout[-4000:]}\n"
                f"stderr tail:\n{completed.stderr[-4000:]}"
            )
        if not out_path.is_file():
            return key, [], f"Multiwfn did not create point output; stdout tail:\n{completed.stdout[-4000:]}"
        rows = out_path.read_text(encoding="utf-8", errors="replace").splitlines()
        values: list[float] = []
        for raw in rows[1:]:
            fields = raw.split()
            if len(fields) >= 4:
                values.append(float(fields[3].replace("D", "E")))
        if len(values) != len(points):
            return key, values, f"parsed {len(values)} density values, expected {len(points)}"
        return key, values, None


def status_counts(campaign_root: Path) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    prepared = 0
    complete_with_manifest_gbw = 0
    scc_converged = 0
    final_monomers_done = 0
    final_monomer_gbw_missing = 0
    complete_gbw_missing = 0
    for system_dir in (campaign_root / "systems").iterdir():
        state_path = system_dir / "state.json"
        if not state_path.is_file():
            continue
        prepared += 1
        state = read_json(state_path)
        status = str(state.get("status", "unknown"))
        counts[status] += 1
        final_manifest_path = system_dir / "final_fmo2_manifest.json"
        if final_manifest_path.is_file():
            scc_converged += 1
            manifest = read_json(final_manifest_path)
            jobs = manifest.get("jobs", [])
            monomer_jobs = [job for job in jobs if job.get("job_kind") == "final_monomer"]
            monomer_gbw = sum(1 for job in monomer_jobs if (Path(job["result_dir"]) / "job.gbw").is_file())
            if monomer_jobs and monomer_gbw == len(monomer_jobs):
                final_monomers_done += 1
            elif status in {"dimer", "complete"}:
                final_monomer_gbw_missing += 1
            if status == "complete":
                all_gbw = sum(1 for job in jobs if (Path(job["result_dir"]) / "job.gbw").is_file())
                if all_gbw == len(jobs):
                    complete_with_manifest_gbw += 1
                else:
                    complete_gbw_missing += 1
    return {
        "prepared_system_count": prepared,
        "state_counts": dict(sorted(counts.items())),
        "scc_converged_final_manifest_count": scc_converged,
        "scc_converged_and_all_final_monomer_gbw_count": final_monomers_done,
        "complete_all_final_fmo2_gbw_count": complete_with_manifest_gbw,
        "final_monomer_gbw_missing_in_dimer_or_complete": final_monomer_gbw_missing,
        "complete_gbw_missing": complete_gbw_missing,
    }


def find_reference_archive(success_dir: Path, system_id: str) -> Path:
    matches = sorted(success_dir.glob(f"{system_id}_*_complex.tar.gz"))
    if not matches:
        raise FileNotFoundError(f"No reference archive for {system_id} in {success_dir}")
    return matches[0]


def extract_reference(archive: Path, out_dir: Path) -> tuple[Path, Path | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / ".extracted"
    if not marker.exists():
        with tarfile.open(archive, "r:gz") as tf:
            def ok(member: tarfile.TarInfo) -> bool:
                name = Path(member.name).name
                return name.endswith(".gbw") or name == "qmmm_region.json" or name.endswith(".out")

            tf.extractall(out_dir, members=[m for m in tf.getmembers() if ok(m)])
        marker.write_text(str(time.time()) + "\n", encoding="utf-8")
    gbws = sorted(out_dir.glob("*/*.gbw")) + sorted(out_dir.glob("*.gbw"))
    if not gbws:
        raise FileNotFoundError(f"No GBW extracted from {archive}")
    manifests = sorted(out_dir.glob("*/qmmm_region.json")) + sorted(out_dir.glob("qmmm_region.json"))
    return gbws[0], (manifests[0] if manifests else None)


def fmo2_component_ids(system_manifest: dict[str, Any], n_atoms: int) -> tuple[np.ndarray, dict[int, str]]:
    comp = np.full(n_atoms, -1, dtype=np.int16)
    names: dict[int, str] = {}
    for idx, fragment in enumerate(system_manifest["fragments"]):
        local = np.asarray(fragment["model_local_idx"], dtype=np.int64)
        comp[local] = idx
        names[idx] = str(fragment["fragment_id"])
    if np.any(comp < 0):
        raise ValueError("FMO2 fragments do not cover all model atoms")
    return comp, names


def nearest_fragment_pairs(points: np.ndarray, coords: np.ndarray, comp: np.ndarray) -> list[str]:
    out: list[str] = []
    for point in points:
        dist = np.linalg.norm(coords - point[None, :], axis=1)
        order = np.argsort(dist)
        first = int(comp[int(order[0])])
        second = None
        for atom_i in order[1:]:
            cand = int(comp[int(atom_i)])
            if cand != first:
                second = cand
                break
        if second is None:
            out.append(f"{first}|NA")
        else:
            a, b = sorted((first, second))
            out.append(f"{a}|{b}")
    return out


def stats(values: np.ndarray, ref: np.ndarray | None = None) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(arr) == 0:
        return {"n": 0}
    out = {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p05": float(np.quantile(arr, 0.05)),
        "p95": float(np.quantile(arr, 0.95)),
    }
    if ref is not None:
        ref_arr = np.asarray(ref, dtype=np.float64).reshape(-1)
        denom = np.maximum(np.abs(ref_arr), 1.0e-6)
        out["mean_abs_relative_to_ref_floor1e-6"] = float(np.mean(np.abs(arr) / denom))
    return out


def diff_stats(ref: np.ndarray, fmo2: np.ndarray) -> dict[str, Any]:
    ref = np.asarray(ref, dtype=np.float64)
    fmo2 = np.asarray(fmo2, dtype=np.float64)
    delta = fmo2 - ref
    abs_delta = np.abs(delta)
    return {
        "n": int(len(ref)),
        "rho_ref_mean": float(np.mean(ref)),
        "rho_fmo2_mean": float(np.mean(fmo2)),
        "delta_mean": float(np.mean(delta)),
        "delta_median": float(np.median(delta)),
        "mae": float(np.mean(abs_delta)),
        "rmse": float(math.sqrt(float(np.mean(delta * delta)))),
        "abs_median": float(np.median(abs_delta)),
        "abs_p95": float(np.quantile(abs_delta, 0.95)),
        "abs_max": float(np.max(abs_delta)),
        "mean_abs_relative_to_ref_floor1e-6": float(np.mean(abs_delta / np.maximum(np.abs(ref), 1.0e-6))),
        "signed_p05": float(np.quantile(delta, 0.05)),
        "signed_p95": float(np.quantile(delta, 0.95)),
    }


def compare_system(
    system_id: str,
    *,
    campaign_root: Path,
    success_dir: Path,
    out_root: Path,
    orca_2mkl: str,
    multiwfn: str,
    workers: int,
    threads_per_multiwfn: int,
    target_points: int,
) -> dict[str, Any]:
    system_dir = campaign_root / "systems" / system_id
    state = read_json(system_dir / "state.json")
    if state.get("status") != "complete":
        raise RuntimeError(f"{system_id}: state is {state.get('status')}, expected complete")
    manifest = read_json(system_dir / "system_manifest.json")
    final_manifest = read_json(system_dir / "final_fmo2_manifest.json")
    data = np.load(system_dir / "system_data.npz")
    coords = np.asarray(data["qm_model_coords"], dtype=np.float32)
    numbers = np.asarray(data["qm_model_z"], dtype=np.int16)
    comp, comp_names = fmo2_component_ids(manifest, len(coords))

    source_manifest_path = Path(manifest["source"]["manifest"])
    bonds = np.zeros((0, 2), dtype=np.int32)
    if source_manifest_path.is_file():
        source_manifest = read_json(source_manifest_path)
        bonds = np.asarray(
            source_manifest.get("qmmm_definition", {}).get("qm_model_bonds", []),
            dtype=np.int32,
        ).reshape((-1, 2))
    if len(bonds) == 0:
        bonds = infer_bonds(coords, numbers)

    rng_seed = int.from_bytes(system_id.encode("utf-8")[:4].ljust(4, b"\0"), "little") + 20260717
    sample = sample_density_regions(
        coords,
        numbers,
        comp,
        bonds,
        target_points=int(target_points),
        rng=np.random.default_rng(rng_seed),
    )
    region_ids = np.asarray(sample.region_ids)
    keep_regions = [REGION_TO_ID[x] for x in ("core_shell", "bond_tube", "contact_nci", "background")]
    keep = np.isin(region_ids, keep_regions)
    points = np.asarray(sample.points_angs[keep], dtype=np.float32)
    region_ids = region_ids[keep]
    if len(points) == 0:
        raise RuntimeError(f"{system_id}: no sample points")

    system_out = out_root / system_id
    molden_dir = system_out / "molden"
    ref_dir = system_out / "reference"
    archive = find_reference_archive(success_dir, system_id)
    ref_gbw, ref_manifest = extract_reference(archive, ref_dir)
    moldens: dict[str, Path] = {}
    moldens["reference"] = gbw_to_molden(ref_gbw, molden_dir, "reference", orca_2mkl)

    jobs = final_manifest["jobs"]
    missing_gbw = [
        job["job_id"]
        for job in jobs
        if not (Path(job["result_dir"]) / "job.gbw").is_file()
    ]
    if missing_gbw:
        raise FileNotFoundError(f"{system_id}: missing final GBW files: {missing_gbw[:5]}")
    for idx, job in enumerate(jobs):
        stem = f"fmo2_{idx:04d}_{safe_name(job['job_id'])}"
        moldens[job["job_id"]] = gbw_to_molden(Path(job["result_dir"]) / "job.gbw", molden_dir, stem, orca_2mkl)

    point_list = points.astype(float).tolist()
    tasks = [
        (key, str(path), point_list, multiwfn, threads_per_multiwfn)
        for key, path in moldens.items()
    ]
    densities: dict[str, np.ndarray] = {}
    errors: dict[str, str] = {}
    max_workers = max(1, min(int(workers), len(tasks)))
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(eval_density_multiwfn, task) for task in tasks]
        for future in as_completed(futures):
            key, vals, err = future.result()
            if err:
                errors[key] = err
            else:
                densities[key] = np.asarray(vals, dtype=np.float64)
    if errors:
        raise RuntimeError(f"{system_id}: Multiwfn failures: {json.dumps(errors, indent=2)[:8000]}")

    rho_ref = densities["reference"]
    rho_fmo2 = np.zeros_like(rho_ref)
    for job in jobs:
        rho_fmo2 += float(job["density_coefficient"]) * densities[job["job_id"]]
    delta = rho_fmo2 - rho_ref

    pair_keys = nearest_fragment_pairs(points, coords, comp)
    pair_names = {}
    for key in pair_keys:
        left, right = key.split("|", 1)
        if right == "NA":
            pair_names[key] = comp_names.get(int(left), left)
        else:
            pair_names[key] = f"{comp_names.get(int(left), left)} / {comp_names.get(int(right), right)}"

    by_region: dict[str, Any] = {}
    for name in ("core_shell", "contact_nci", "bond_tube", "background"):
        mask = region_ids == REGION_TO_ID[name]
        by_region[name] = diff_stats(rho_ref[mask], rho_fmo2[mask]) if np.any(mask) else {"n": 0}
    contact_mask = region_ids == REGION_TO_ID["contact_nci"]
    pair_counter = Counter(np.asarray(pair_keys, dtype=object)[contact_mask])
    contact_pairs: dict[str, Any] = {}
    for pair_key, count in pair_counter.most_common(8):
        mask = contact_mask & (np.asarray(pair_keys, dtype=object) == pair_key)
        if count >= 3:
            contact_pairs[pair_names[pair_key]] = diff_stats(rho_ref[mask], rho_fmo2[mask])

    result = {
        "system_id": system_id,
        "archive": str(archive),
        "reference_gbw": str(ref_gbw),
        "reference_manifest": None if ref_manifest is None else str(ref_manifest),
        "fragment_count": int(final_manifest["fragment_count"]),
        "final_job_count": int(len(jobs)),
        "converged_cycle": state.get("converged_cycle"),
        "sample_point_count": int(len(points)),
        "sampling_stats": sample.stats,
        "region_point_counts": {
            name: int(np.sum(region_ids == REGION_TO_ID[name]))
            for name in ("core_shell", "contact_nci", "bond_tube", "background")
        },
        "density_units": "e/Bohr^3",
        "overall": diff_stats(rho_ref, rho_fmo2),
        "by_region": by_region,
        "contact_pair_stats": contact_pairs,
        "contact_pair_counts": {pair_names[k]: int(v) for k, v in pair_counter.most_common(12)},
        "rho_ref": stats(rho_ref),
        "rho_fmo2": stats(rho_fmo2),
        "delta": stats(delta, ref=rho_ref),
    }
    system_out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        system_out / "density_samples.npz",
        points_angs=points,
        region_ids=region_ids,
        rho_ref=rho_ref,
        rho_fmo2=rho_fmo2,
        delta=delta,
        pair_keys=np.asarray(pair_keys, dtype="U256"),
    )
    (system_out / "summary.json").write_text(
        json.dumps(jsonable(result), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", default=str(DEFAULT_CAMPAIGN_ROOT))
    parser.add_argument("--success-dir", default=str(DEFAULT_SUCCESS_DIR))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--systems", nargs="*", default=["4agl", "1bcu", "1ai7"])
    parser.add_argument("--target-points", type=int, default=240)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--threads-per-multiwfn", type=int, default=4)
    parser.add_argument("--orca-2mkl", default=ORCA_2MKL)
    parser.add_argument("--multiwfn", default=MULTIWFN)
    parser.add_argument("--status-only", action="store_true")
    args = parser.parse_args()

    campaign_root = Path(args.campaign_root).resolve()
    success_dir = Path(args.success_dir).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "created_at_epoch": time.time(),
        "campaign_root": str(campaign_root),
        "success_dir": str(success_dir),
        "status_counts": status_counts(campaign_root),
        "selected_systems": list(args.systems),
        "target_points": int(args.target_points),
        "workers": int(args.workers),
        "threads_per_multiwfn": int(args.threads_per_multiwfn),
        "systems": {},
    }
    if not args.status_only:
        for system_id in args.systems:
            payload["systems"][system_id] = compare_system(
                system_id,
                campaign_root=campaign_root,
                success_dir=success_dir,
                out_root=out_root,
                orca_2mkl=args.orca_2mkl,
                multiwfn=args.multiwfn,
                workers=args.workers,
                threads_per_multiwfn=args.threads_per_multiwfn,
                target_points=args.target_points,
            )
    summary_path = out_root / "summary.json"
    summary_path.write_text(
        json.dumps(jsonable(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(jsonable(payload), indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
