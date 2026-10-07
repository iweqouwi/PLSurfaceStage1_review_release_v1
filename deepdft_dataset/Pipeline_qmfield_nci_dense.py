"""NCI-dense QMField HDF5 原库扩展入口。

具体功能：
  1. 从已经完成的基础 QMField shard 中读取 complete=True 的体系。
  2. 以基础数据中的稀疏 NCI/Hessian 点为 seed，在局部邻域生成 jitter candidates。
  3. 对候选点计算 rho_au、grad_rho_au 和 RDG。
  4. 按 canonical、extended、boundary NCI 三个层次分层选择最多目标数量的点。
  5. 对最终选择点计算 Hessian、lambda2、sign(lambda2)*rho 和多片段 delta_g_inter。
  6. 直接写回原始 QMField_hdf5 体系 group 的 ``nci_dense`` 扩展子组，不再
     复制 QM/MM 原子坐标、元素类型等基础结构数据。

用法示例：
  为基础 QMField_hdf5 原地追加默认 6000 点/体系的 NCI-dense 数据：
    python -u deepdft_dataset/Pipeline_qmfield_nci_dense.py \
      --base_h5_dir /home/hk/project/QMField_hdf5 \
      --gpu 0

  小规模测试 20 个体系：
    python -u deepdft_dataset/Pipeline_qmfield_nci_dense.py \
      --limit 20 --nci_dense_points_per_system 6000 --gpu 0

命令行参数：
  --base_h5_dir:
      基础 QMField_hdf5 shard 目录；只处理 complete=True 且尚未完成
      nci_dense 扩展的体系。
  --base_prefix:
      输入 shard 文件名前缀。
  --overwrite_nci_dense:
      覆盖已经 complete=True 的 nci_dense 扩展；默认跳过已完成体系。
  --cleanup_incomplete_on_resume:
      resume 时删除 complete=False 或 schema 不完整的 nci_dense 子组；默认开启。
  --sto_table:
      free_atom_sto.h5 路径，用于计算 promolecular density 和 delta_g_inter。
  --nci_dense_points_per_system:
      每个体系最多保留的 NCI-dense 点数，当前默认 6000。
  --oversample_factor:
      候选点过采样倍数。越大越容易筛到足够 NCI 点，但 GPU 计算更重。
  --candidate_voxel_angs:
      候选点体素去重尺度，单位 Å。
  --min_candidate_multiplier:
      体素去重后的候选点数下限，相对于 nci_dense_points_per_system。
      默认 0 表示不因为候选点不足而自动提高 oversample；如果显式设为正数，
      脚本会只在 CPU 生成阶段提高 oversample 并重试。
  --pca_neighbors:
      seed 局部 PCA 使用的邻居数。
  --rho_grad_batch_size / --hessian_batch_size:
      GPU 初始 batch size；遇到 OOM 会由 adaptive wrapper 自动下调。
  --min_rho_grad_batch_size / --min_hessian_batch_size:
      自适应下调的最小 batch size。
  --allow_non_nci_fallback:
      默认关闭。开启后，如果 canonical/extended/boundary 合格点不足，会按 RDG
      从低到高补入边界阈值外的候选点以尽量凑满目标点数。
  --gpu / --gpu_ids:
      使用的 GPU 编号。--gpu 保留单卡兼容；--gpu_ids 支持逗号分隔多卡。
  --num_cpu_workers:
      CPU producer 数量，负责读取基础 HDF5 和生成 NCI-dense 候选点。
  --task_queue_size / --ready_queue_size / --write_queue_size:
      生产者-消费者流水线队列长度。
  --sequential:
      使用旧的单进程固化路径，便于小规模调试。
  --preload_wavefunction_in_cpu / --no_preload_wavefunction_in_cpu:
      是否在 CPU producer 中预加载 chk 和 dm_real，默认开启以隐藏 NAS/磁盘 I/O。
  --seed:
      随机种子；脚本会再混入体系名 hash，保证每个体系采样可复现且不同。
  --limit:
      只处理前 N 个待处理体系，0 表示不限制。
  --contact_vdw_scale:
      contact component pair 判断时使用的范德华半径缩放系数。

单位与性能约定：
  坐标保存为 Å；所有电子结构标签保存为原子单位。每个体系只加载一个
  WavefunctionContext，并在候选 rho/grad 与最终 Hessian 两阶段复用，因此
  NCI-dense 增强不会对同一体系重复读取 chk 或重复拷贝 dm_real 到 GPU。
  并行模式下只有单个 writer 进程修改 HDF5；CPU 读取和 writer 追加通过
  进程锁串行化 HDF5 文件访问，避免同一原始 shard 被同时读写。
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
import queue
import traceback
from pathlib import Path
from typing import Any

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
from scipy.spatial import cKDTree

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from deepdft_dataset.Pipeline_qmfield_dataset import (  # noqa: E402
    compute_multi_component_dg_inter,
    contact_component_pairs,
    eval_free_atom_density_gradient,
    load_sto_table,
    nearest_atom_features,
    write_dataset,
    write_string_dataset,
)
from deepdft_dataset.samplers.adaptive_qm_field import REGION_NAMES  # noqa: E402
from deepdft_dataset.utils.wavefunction_data import load_wavefunction_cpu  # noqa: E402
from plsurface_common.surface import ANGS_TO_BOHR, rdg_from_rho_grad  # noqa: E402
from deepdft_dataset.utils.calc_density_property import (  # noqa: E402
    eval_hessian_subset_with_context_adaptive,
    eval_sparse_rho_grad_with_context_adaptive,
    load_wavefunction_context,
    release_wavefunction_context,
)


REASON_CANONICAL = 1
REASON_EXTENDED = 2
REASON_BOUNDARY = 3
NCI_DENSE_GROUP = "nci_dense"
NCI_DENSE_SCHEMA_VERSION = "qmfield-nci-dense-extension-1.0"
NCI_DENSE_REQUIRED_DATASETS = (
    "points/xyz_angs",
    "points/region_id",
    "points/region_membership",
    "points/contact_component_pair",
    "points/source_base_point_index",
    "labels/rho_au",
    "labels/grad_point_index",
    "labels/grad_rho_au",
    "labels/rho_pro_au",
    "labels/rdg_point_index",
    "labels/rdg",
    "nci/point_index",
    "nci/grad_local_index",
    "nci/hessian_rho_au",
    "nci/lambda2_au",
    "nci/delta_g_inter_au",
    "nci/sign_lambda2_rho_au",
    "nci/selection_reason",
)


def _decode_scalar(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode()
    arr = np.asarray(value)
    if arr.shape == ():
        item = arr.item()
        return item.decode() if isinstance(item, bytes) else str(item)
    return str(value)


@contextmanager
def hdf5_access_lock(lock: Any | None):
    """Serialize HDF5 reads/writes inside this pipeline when a multiprocessing lock is provided."""

    if lock is None:
        yield
        return
    with lock:
        yield


def _h5_has_dataset(group: h5py.Group, path: str) -> bool:
    try:
        return isinstance(group[path], h5py.Dataset)
    except KeyError:
        return False


def nci_dense_group_is_complete(system_group: h5py.Group) -> bool:
    if NCI_DENSE_GROUP not in system_group:
        return False
    dense = system_group[NCI_DENSE_GROUP]
    if not isinstance(dense, h5py.Group):
        return False
    if not bool(system_group.attrs.get("nci_dense_complete", False)):
        return False
    if not bool(dense.attrs.get("complete", False)):
        return False
    return all(_h5_has_dataset(dense, name) for name in NCI_DENSE_REQUIRED_DATASETS)


def iter_pending_groups(
    h5_dir: Path,
    prefix: str,
    *,
    overwrite: bool = False,
    cleanup_incomplete: bool = True,
) -> tuple[list[tuple[Path, str]], dict[str, int]]:
    """Scan base shards and return complete QMField groups that need an nci_dense extension."""

    entries: list[tuple[Path, str]] = []
    stats = {
        "files": 0,
        "base_complete": 0,
        "already_done": 0,
        "scheduled": 0,
        "incomplete_seen": 0,
        "incomplete_cleaned": 0,
    }
    for path in sorted(h5_dir.glob(f"{prefix}*.h5")):
        stats["files"] += 1
        mode = "a" if cleanup_incomplete else "r"
        with h5py.File(path, mode, libver="latest") as h5:
            dirty = False
            for name in sorted(h5.keys()):
                obj = h5[name]
                if not isinstance(obj, h5py.Group) or not bool(obj.attrs.get("complete", False)):
                    continue
                stats["base_complete"] += 1
                is_done = nci_dense_group_is_complete(obj)
                if is_done and not overwrite:
                    stats["already_done"] += 1
                    continue
                if NCI_DENSE_GROUP in obj and not is_done:
                    stats["incomplete_seen"] += 1
                    if cleanup_incomplete:
                        print(f"[resume] removing incomplete {path.name}:{name}/{NCI_DENSE_GROUP}", flush=True)
                        del obj[NCI_DENSE_GROUP]
                        obj.attrs["nci_dense_complete"] = False
                        stats["incomplete_cleaned"] += 1
                        dirty = True
                entries.append((path, str(name)))
            if dirty:
                h5.flush()
    stats["scheduled"] = len(entries)
    return entries, stats


def _parse_gpu_ids(value: str | int | list[int] | tuple[int, ...] | None) -> list[int]:
    if value is None:
        return []
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, str):
        return [int(x.strip()) for x in value.replace(";", ",").split(",") if x.strip()]
    return [int(x) for x in value]


def read_base_group(h5_path: Path, system: str, h5_lock: Any | None = None) -> dict[str, Any]:
    with hdf5_access_lock(h5_lock), h5py.File(h5_path, "r", libver="latest") as h5:
        g = h5[system]
        nci_idx = g["nci/point_index"][:].astype(np.int64)
        points = g["points/xyz_angs"][:].astype(np.float32)
        valid = (nci_idx >= 0) & (nci_idx < len(points))
        if not np.any(valid):
            raise ValueError(f"{system}: no valid NCI seed points")
        nci_idx = nci_idx[valid]

        chk_path = _decode_scalar(g["metadata/chk_path"][()])
        return {
            "system": system,
            "source_h5": str(h5_path),
            "chk_path": chk_path,
            "qm_positions": g["qm/positions_angs"][:].astype(np.float32),
            "qm_numbers": g["qm/atomic_numbers"][:].astype(np.int16),
            "qm_component_id": g["qm/component_id"][:].astype(np.int16),
            "points": points,
            "region_id": g["points/region_id"][:].astype(np.uint8),
            "seed_index": nci_idx,
            "seed_points": points[nci_idx],
            "seed_region_id": g["points/region_id"][:].astype(np.uint8)[nci_idx],
        }


def random_unit_vectors(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return (v / np.clip(norm, 1e-12, None)).astype(np.float32)


def local_pca_axes(seed_points: np.ndarray, k_neighbors: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(seed_points)
    if n < 3:
        eye = np.eye(3, dtype=np.float32)
        return (
            np.repeat(eye[0][None, :], n, axis=0),
            np.repeat(eye[1][None, :], n, axis=0),
            np.repeat(eye[2][None, :], n, axis=0),
        )
    tree = cKDTree(seed_points)
    k = min(max(3, int(k_neighbors)), n)
    _, nn = tree.query(seed_points, k=k)
    e1 = np.zeros((n, 3), dtype=np.float32)
    e2 = np.zeros((n, 3), dtype=np.float32)
    normal = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        pts = seed_points[np.atleast_1d(nn[i])]
        centered = pts - pts.mean(axis=0, keepdims=True)
        cov = centered.T @ centered / max(len(pts) - 1, 1)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)
        normal[i] = vecs[:, order[0]]
        e1[i] = vecs[:, order[-1]]
        e2[i] = vecs[:, order[-2]]
    return e1, e2, normal


def voxel_unique(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if len(points) == 0:
        return points
    keys = np.floor(points / float(voxel_size)).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    idx.sort()
    return points[idx]


def generate_candidates(
    seed_points: np.ndarray,
    *,
    target_points: int,
    rng: np.random.Generator,
    radii: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20),
    k_neighbors: int = 24,
    oversample_factor: int = 2,
    voxel_size: float = 0.05,
) -> np.ndarray:
    seed_points = np.asarray(seed_points, dtype=np.float32).reshape((-1, 3))
    if len(seed_points) == 0:
        return np.empty((0, 3), dtype=np.float32)
    e1, e2, normal = local_pca_axes(seed_points, k_neighbors)
    chunks = [seed_points]
    min_candidates = max(int(target_points) * int(oversample_factor), int(target_points))
    cycles = max(1, int(np.ceil(min_candidates / max(len(seed_points) * len(radii) * 6, 1))))
    for _ in range(cycles):
        for radius in radii:
            iso_dirs = random_unit_vectors(rng, len(seed_points) * 2).reshape(len(seed_points), 2, 3)
            chunks.append(seed_points[:, None, :] + float(radius) * iso_dirs)
            theta = rng.uniform(0.0, 2.0 * np.pi, size=(len(seed_points), 4)).astype(np.float32)
            tangent = np.cos(theta)[..., None] * e1[:, None, :] + np.sin(theta)[..., None] * e2[:, None, :]
            normal_jitter = rng.normal(0.0, 0.015, size=(len(seed_points), 4, 1)).astype(np.float32) * normal[:, None, :]
            chunks.append(seed_points[:, None, :] + float(radius) * tangent + normal_jitter)
    candidates = np.concatenate([x.reshape((-1, 3)) for x in chunks], axis=0).astype(np.float32)
    return voxel_unique(candidates, voxel_size)


def generate_candidates_adaptive(
    seed_points: np.ndarray,
    *,
    target_points: int,
    rng_seed: int,
    oversample_factor: int,
    voxel_size: float,
    k_neighbors: int,
    min_candidate_multiplier: float,
    max_oversample_factor: int = 64,
) -> tuple[np.ndarray, int]:
    """Generate candidates; optionally increase oversample when explicitly requested."""
    factor = max(1, int(oversample_factor))
    if float(min_candidate_multiplier) <= 0.0:
        trial_rng = np.random.default_rng(int(rng_seed) + factor * 1009)
        candidates = generate_candidates(
            seed_points,
            target_points=int(target_points),
            rng=trial_rng,
            oversample_factor=int(factor),
            voxel_size=float(voxel_size),
            k_neighbors=int(k_neighbors),
        )
        return candidates, factor

    min_count = int(np.ceil(float(target_points) * float(min_candidate_multiplier)))
    max_factor = max(factor, int(max_oversample_factor))
    best = np.empty((0, 3), dtype=np.float32)
    best_factor = factor
    while True:
        trial_rng = np.random.default_rng(int(rng_seed) + factor * 1009)
        candidates = generate_candidates(
            seed_points,
            target_points=int(target_points),
            rng=trial_rng,
            oversample_factor=int(factor),
            voxel_size=float(voxel_size),
            k_neighbors=int(k_neighbors),
        )
        if len(candidates) > len(best):
            best = candidates
            best_factor = factor
        if len(candidates) >= min_count or factor >= max_factor:
            if len(candidates) >= len(best):
                return candidates, factor
            return best, best_factor
        factor = min(max_factor, max(factor + 1, int(np.ceil(factor * 1.5))))


def choose_from_pool(rng: np.random.Generator, pool: np.ndarray, n: int) -> np.ndarray:
    if n <= 0 or len(pool) == 0:
        return np.empty((0,), dtype=np.int64)
    if len(pool) <= n:
        return pool.astype(np.int64, copy=False)
    return rng.choice(pool.astype(np.int64), size=int(n), replace=False).astype(np.int64)


def select_nci_dense_points(
    rho_au: np.ndarray,
    rdg: np.ndarray,
    *,
    target_points: int,
    rng: np.random.Generator,
    allow_non_nci_fallback: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    canonical = np.where((rho_au <= 0.05) & (rdg <= 0.50))[0]
    extended = np.where((rho_au > 0.05) & (rho_au <= 0.10) & (rdg <= 0.50))[0]
    boundary = np.where((rho_au <= 0.12) & (rdg <= 0.70))[0]
    boundary = np.setdiff1d(boundary, np.concatenate([canonical, extended]), assume_unique=False)

    quotas = [
        (canonical, int(round(target_points * 0.50)), REASON_CANONICAL),
        (extended, int(round(target_points * 0.30)), REASON_EXTENDED),
        (boundary, target_points, REASON_BOUNDARY),
    ]
    quotas[2] = (quotas[2][0], max(0, target_points - quotas[0][1] - quotas[1][1]), quotas[2][2])

    selected: list[np.ndarray] = []
    reasons: list[np.ndarray] = []
    for pool, n, reason in quotas:
        pick = choose_from_pool(rng, pool, n)
        selected.append(pick)
        reasons.append(np.full(len(pick), reason, dtype=np.uint8))

    sel = np.concatenate(selected) if selected else np.empty((0,), dtype=np.int64)
    reason_arr = np.concatenate(reasons) if reasons else np.empty((0,), dtype=np.uint8)
    if len(sel):
        unique_sel, unique_pos = np.unique(sel, return_index=True)
        sel = unique_sel
        reason_arr = reason_arr[unique_pos]

    if len(sel) < target_points:
        accepted = np.where((rho_au <= 0.12) & (rdg <= 0.70))[0]
        accepted = np.setdiff1d(accepted, sel, assume_unique=False)
        fill = choose_from_pool(rng, accepted, target_points - len(sel))
        sel = np.concatenate([sel, fill])
        reason_arr = np.concatenate([reason_arr, np.full(len(fill), REASON_BOUNDARY, dtype=np.uint8)])

    if allow_non_nci_fallback and len(sel) < target_points:
        all_idx = np.setdiff1d(np.arange(len(rho_au)), sel, assume_unique=False)
        order = all_idx[np.argsort(rdg[all_idx])]
        fill = order[: target_points - len(sel)]
        sel = np.concatenate([sel, fill])
        reason_arr = np.concatenate([reason_arr, np.full(len(fill), REASON_BOUNDARY, dtype=np.uint8)])

    if len(sel) > target_points:
        keep = rng.choice(np.arange(len(sel)), size=int(target_points), replace=False)
        sel = sel[keep]
        reason_arr = reason_arr[keep]
    return sel.astype(np.int64), reason_arr.astype(np.uint8)


def compute_promolecular_rho(
    points_angs: np.ndarray,
    atom_coords_angs: np.ndarray,
    atom_z: np.ndarray,
    sto_table: dict[int, dict[str, np.ndarray]],
) -> np.ndarray:
    points_bohr = np.asarray(points_angs, dtype=np.float64) * ANGS_TO_BOHR
    atoms_bohr = np.asarray(atom_coords_angs, dtype=np.float64) * ANGS_TO_BOHR
    rho_pro = np.zeros(len(points_bohr), dtype=np.float64)
    for pos, z in zip(atoms_bohr, atom_z):
        rho_a, _grad_a = eval_free_atom_density_gradient(pos, int(z), points_bohr, sto_table)
        rho_pro += rho_a
    return rho_pro.astype(np.float32)


def write_nci_dense_extension(h5: h5py.File, payload: dict[str, Any], args: argparse.Namespace) -> None:
    system = payload["system"]
    if system not in h5:
        raise KeyError(f"{system}: source group missing from {h5.filename}")
    g = h5[system]
    if not isinstance(g, h5py.Group) or not bool(g.attrs.get("complete", False)):
        raise ValueError(f"{system}: source group is not complete")

    if NCI_DENSE_GROUP in g:
        del g[NCI_DENSE_GROUP]
    g.attrs["nci_dense_complete"] = False
    dense = g.create_group(NCI_DENSE_GROUP)
    dense.attrs["schema_version"] = NCI_DENSE_SCHEMA_VERSION
    dense.attrs["complete"] = False
    dense.attrs["sampling_method"] = "nci_dense_jitter"
    dense.attrs["coordinate_unit"] = "angstrom"
    dense.attrs["quantum_property_unit"] = "atomic_unit"
    dense.attrs["dg_inter_definition"] = "multi_connected_component_igmh"
    dense.attrs["gradient_storage"] = "dense_all_points"
    dense.attrs["dg_inter_storage"] = "dense_all_points"
    dense.attrs["hessian_selection_definition"] = "all nci_dense points"
    dense.attrs["parent_schema"] = str(g.attrs.get("schema_version", ""))

    n = len(payload["points"])
    pg = dense.create_group("points")
    write_dataset(pg, "xyz_angs", payload["points"].astype(np.float32))
    write_dataset(pg, "region_id", payload["region_id"].astype(np.uint8))
    membership = np.asarray([np.uint16(1 << int(r)) for r in payload["region_id"]], dtype=np.uint16)
    write_dataset(pg, "region_membership", membership)
    write_dataset(pg, "source_id", np.full(n, 255, dtype=np.uint8))
    write_dataset(pg, "nearest_atom_index", payload["nearest_atom_index"].astype(np.int32))
    write_dataset(pg, "nearest_distance_angs", payload["nearest_distance_angs"].astype(np.float32))
    write_dataset(pg, "nearest_norm_vdw", payload["nearest_norm_vdw"].astype(np.float32))
    write_dataset(pg, "contact_component_pair", payload["contact_component_pair"].astype(np.int16))
    write_dataset(pg, "source_base_point_index", payload["source_base_point_index"].astype(np.int32))
    write_dataset(pg, "source_seed_local_index", payload["source_seed_local_index"].astype(np.int32))

    idx = np.arange(n, dtype=np.int32)
    lg = dense.create_group("labels")
    write_dataset(lg, "rho_au", payload["rho_au"].astype(np.float32))
    write_dataset(lg, "grad_point_index", idx)
    write_dataset(lg, "grad_rho_au", payload["grad_au"].astype(np.float32))
    write_dataset(lg, "rho_pro_au", payload["rho_pro_au"].astype(np.float32))
    write_dataset(lg, "rdg_point_index", idx)
    write_dataset(lg, "rdg", payload["rdg"].astype(np.float32))

    ng = dense.create_group("nci")
    write_dataset(ng, "point_index", idx)
    write_dataset(ng, "grad_local_index", idx)
    write_dataset(ng, "delta_g_inter_au", payload["delta_g_inter_au"].astype(np.float32))
    write_dataset(ng, "hessian_rho_au", payload["hessian_au"].astype(np.float32))
    write_dataset(ng, "lambda2_au", payload["lambda2_au"].astype(np.float32))
    write_dataset(ng, "sign_lambda2_rho_au", payload["sign_lambda2_rho_au"].astype(np.float32))
    write_dataset(ng, "selection_reason", payload["selection_reason"].astype(np.uint8))

    sg = dense.create_group("sampling")
    write_dataset(sg, "region_names", np.asarray([np.bytes_(name) for name in REGION_NAMES]))
    config_payload = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in {"h5_lock"}
    }
    write_string_dataset(sg, "config_json", json.dumps(config_payload, ensure_ascii=False, sort_keys=True))
    write_string_dataset(sg, "stats_json", json.dumps(payload["stats"], ensure_ascii=False, sort_keys=True))

    mg = dense.create_group("metadata")
    write_string_dataset(mg, "source_h5", payload["source_h5"])
    write_string_dataset(mg, "chk_path", payload["chk_path"])
    write_dataset(mg, "candidate_cpu_seconds", np.asarray(payload.get("candidate_cpu_seconds", 0.0), dtype=np.float32), compression=None)
    write_dataset(mg, "cpu_seconds", np.asarray(payload.get("cpu_seconds", 0.0), dtype=np.float32), compression=None)
    write_dataset(mg, "chk_load_cpu_seconds", np.asarray(payload.get("chk_load_cpu_seconds", 0.0), dtype=np.float32), compression=None)
    write_dataset(mg, "dm_real_mb", np.asarray(payload.get("dm_real_mb", 0.0), dtype=np.float32), compression=None)
    write_dataset(mg, "gpu_seconds", np.asarray(payload["gpu_seconds"], dtype=np.float32), compression=None)
    write_dataset(mg, "candidate_count", np.asarray(payload["candidate_count"], dtype=np.int32), compression=None)
    write_dataset(mg, "rho_grad_batch_used", np.asarray(payload["rho_grad_batch_used"], dtype=np.int32), compression=None)
    write_dataset(mg, "hessian_batch_used", np.asarray(payload["hessian_batch_used"], dtype=np.int32), compression=None)

    dense.attrs["complete"] = True
    g.attrs["nci_dense_complete"] = True
    g.attrs["nci_dense_schema_version"] = NCI_DENSE_SCHEMA_VERSION
    g.attrs["nci_dense_points"] = int(n)


def build_cpu_task(
    system_entry: tuple[Path | str, str],
    args: argparse.Namespace,
    cpu_worker_id: int = 0,
    h5_lock: Any | None = None,
) -> dict[str, Any]:
    """CPU producer：读取基础 HDF5，并从基础 NCI seed 生成 jitter candidates。"""

    base = read_base_group(*system_entry, h5_lock=h5_lock)
    stable_hash = int(hashlib.blake2b(base["system"].encode("utf-8"), digest_size=4).hexdigest(), 16)
    rng_seed = int(args.seed) + stable_hash
    t0 = time.perf_counter()
    candidates, actual_oversample_factor = generate_candidates_adaptive(
        base["seed_points"],
        target_points=int(args.nci_dense_points_per_system),
        rng_seed=rng_seed,
        oversample_factor=int(args.oversample_factor),
        voxel_size=float(args.candidate_voxel_angs),
        k_neighbors=int(args.pca_neighbors),
        min_candidate_multiplier=float(args.min_candidate_multiplier),
        max_oversample_factor=int(args.max_oversample_factor),
    )
    if len(candidates) == 0:
        raise ValueError(f"{base['system']}: no generated candidates")
    candidate_cpu_seconds = float(time.perf_counter() - t0)

    cpu_wfn = None
    chk_load_seconds = 0.0
    dm_real_mb = 0.0
    if bool(args.preload_wavefunction_in_cpu):
        cpu_wfn = load_wavefunction_cpu(base["chk_path"])
        chk_load_seconds = float(cpu_wfn.load_seconds)
        dm_real_mb = float(cpu_wfn.dm_real.nbytes / (1024 * 1024))

    base.pop("points", None)
    base.pop("region_id", None)
    task = {
        **base,
        "candidates": candidates,
        "rng_seed": int(rng_seed),
        "actual_oversample_factor": int(actual_oversample_factor),
        "cpu_wavefunction": cpu_wfn,
        "chk_load_cpu_seconds": chk_load_seconds,
        "dm_real_mb": dm_real_mb,
        "candidate_cpu_seconds": candidate_cpu_seconds,
        "cpu_seconds": float(time.perf_counter() - t0),
    }
    print(
        f"[cpu-{cpu_worker_id}] {base['system']}: seeds={len(base['seed_points'])} "
        f"candidates={len(candidates)} oversample={actual_oversample_factor} "
        f"chk_load={chk_load_seconds:.2f}s dm_real_mb={dm_real_mb:.1f} "
        f"candidate_time={candidate_cpu_seconds:.2f}s total_time={task['cpu_seconds']:.2f}s",
        flush=True,
    )
    return task


def build_gpu_payload(
    task: dict[str, Any],
    args: argparse.Namespace,
    sto_table: dict[int, dict[str, np.ndarray]],
    gpu_id: int,
) -> dict[str, Any]:
    """GPU consumer：复用单个 WavefunctionContext，完成筛选、Hessian 和写盘 payload 组装。"""

    rng = np.random.default_rng(int(task["rng_seed"]))
    candidates = np.asarray(task["candidates"], dtype=np.float32)
    ctx = None
    cpu_data = task.pop("cpu_wavefunction", None)
    t0 = time.perf_counter()
    try:
        # 每个体系只创建一个 context，并在候选 rho/grad 与最终 Hessian 两阶段复用。
        # 这样昂贵的 chk/NAS 读取和 dm_real GPU 拷贝不会出现在内层 NCI-dense 循环中。
        ctx = load_wavefunction_context(task["chk_path"], int(gpu_id), cpu_data=cpu_data)
        all_idx = np.arange(len(candidates), dtype=np.int32)
        rho_au, grad_au, rho_batch_used = eval_sparse_rho_grad_with_context_adaptive(
            candidates,
            all_idx,
            ctx,
            int(args.rho_grad_batch_size),
            min_batch_size=int(args.min_rho_grad_batch_size),
        )
        rdg = rdg_from_rho_grad(rho_au.astype(np.float64), grad_au.astype(np.float64)).astype(np.float32)
        chosen, reason = select_nci_dense_points(
            rho_au,
            rdg,
            target_points=int(args.nci_dense_points_per_system),
            rng=rng,
            allow_non_nci_fallback=bool(args.allow_non_nci_fallback),
        )
        points = candidates[chosen]
        rho_sel = rho_au[chosen]
        grad_sel = grad_au[chosen]
        rdg_sel = rdg[chosen]
        hessian, lambda2, sl2rho, hessian_batch_used = eval_hessian_subset_with_context_adaptive(
            points,
            ctx,
            int(args.hessian_batch_size),
            min_batch_size=int(args.min_hessian_batch_size),
        )
    finally:
        if ctx is not None:
            try:
                release_wavefunction_context(ctx)
            except Exception:
                print("[warn] failed to release wavefunction context", file=sys.stderr, flush=True)
                traceback.print_exc()
        task.pop("cpu_wavefunction", None)

    delta_g = compute_multi_component_dg_inter(
        rho_sel,
        grad_sel,
        task["qm_positions"] * ANGS_TO_BOHR,
        task["qm_numbers"],
        task["qm_component_id"],
        points * ANGS_TO_BOHR,
        sto_table,
    )
    rho_pro = compute_promolecular_rho(points, task["qm_positions"], task["qm_numbers"], sto_table)
    seed_tree = cKDTree(task["seed_points"])
    _dist, seed_nn = seed_tree.query(points, k=1)
    seed_nn = np.asarray(seed_nn, dtype=np.int64)
    region_id = task["seed_region_id"][seed_nn]
    source_base_point_index = np.asarray(task["seed_index"], dtype=np.int64)[seed_nn].astype(np.int32)
    contact_pair = contact_component_pairs(
        points,
        task["qm_positions"],
        task["qm_numbers"],
        task["qm_component_id"],
        scale=float(args.contact_vdw_scale),
    )
    nearest_idx, nearest_dist, nearest_norm = nearest_atom_features(points, task["qm_positions"], task["qm_numbers"])

    stats = {
        "target_points": int(args.nci_dense_points_per_system),
        "candidate_count": int(len(candidates)),
        "requested_oversample_factor": int(args.oversample_factor),
        "actual_oversample_factor": int(task["actual_oversample_factor"]),
        "min_candidate_multiplier": float(args.min_candidate_multiplier),
        "allow_non_nci_fallback": bool(args.allow_non_nci_fallback),
        "candidate_cpu_seconds": float(task.get("candidate_cpu_seconds", 0.0)),
        "cpu_seconds": float(task.get("cpu_seconds", 0.0)),
        "chk_load_cpu_seconds": float(task.get("chk_load_cpu_seconds", 0.0)),
        "dm_real_mb": float(task.get("dm_real_mb", 0.0)),
        "selected_count": int(len(points)),
        "underfilled_count": int(max(0, int(args.nci_dense_points_per_system) - len(points))),
        "canonical_count": int(np.sum(reason == REASON_CANONICAL)),
        "extended_count": int(np.sum(reason == REASON_EXTENDED)),
        "boundary_count": int(np.sum(reason == REASON_BOUNDARY)),
        "rho_min_au": float(np.min(rho_sel)) if len(rho_sel) else 0.0,
        "rho_max_au": float(np.max(rho_sel)) if len(rho_sel) else 0.0,
        "rdg_min": float(np.min(rdg_sel)) if len(rdg_sel) else 0.0,
        "rdg_max": float(np.max(rdg_sel)) if len(rdg_sel) else 0.0,
    }
    payload = {
        "system": task["system"],
        "source_h5": task["source_h5"],
        "chk_path": task["chk_path"],
        "points": points,
        "region_id": region_id,
        "rho_au": rho_sel,
        "grad_au": grad_sel,
        "rdg": rdg_sel,
        "rho_pro_au": rho_pro,
        "hessian_au": hessian,
        "lambda2_au": lambda2,
        "sign_lambda2_rho_au": sl2rho,
        "delta_g_inter_au": delta_g,
        "selection_reason": reason,
        "contact_component_pair": contact_pair,
        "nearest_atom_index": nearest_idx,
        "nearest_distance_angs": nearest_dist,
        "nearest_norm_vdw": nearest_norm,
        "source_base_point_index": source_base_point_index,
        "source_seed_local_index": seed_nn.astype(np.int32),
        "candidate_count": int(len(candidates)),
        "candidate_cpu_seconds": float(task.get("candidate_cpu_seconds", 0.0)),
        "cpu_seconds": float(task.get("cpu_seconds", 0.0)),
        "chk_load_cpu_seconds": float(task.get("chk_load_cpu_seconds", 0.0)),
        "dm_real_mb": float(task.get("dm_real_mb", 0.0)),
        "rho_grad_batch_used": int(rho_batch_used),
        "hessian_batch_used": int(hessian_batch_used),
        "gpu_seconds": float(time.perf_counter() - t0),
        "stats": stats,
    }
    print(
        f"[gpu-{gpu_id}] {task['system']}: selected={len(points)} candidates={len(candidates)} "
        f"rho_batch={rho_batch_used} hessian_batch={hessian_batch_used} "
        f"chk_load_cpu={payload['chk_load_cpu_seconds']:.2f}s time={payload['gpu_seconds']:.2f}s",
        flush=True,
    )
    return payload


def build_one(system_entry: tuple[Path, str], args: argparse.Namespace, sto_table: dict[int, dict[str, np.ndarray]]) -> dict[str, Any]:
    """单进程兼容路径，便于小规模调试。"""

    task = build_cpu_task(system_entry, args, cpu_worker_id=0)
    return build_gpu_payload(task, args, sto_table, int(args.gpu))


def _cleanup_failed_nci_dense_write(h5: h5py.File, system: str) -> None:
    if system not in h5 or not isinstance(h5[system], h5py.Group):
        return
    g = h5[system]
    if NCI_DENSE_GROUP in g:
        del g[NCI_DENSE_GROUP]
    g.attrs["nci_dense_complete"] = False
    h5.flush()


def writer_loop(
    write_q: mp.Queue,
    args: argparse.Namespace,
    stop_event: Any | None = None,
    h5_lock: Any | None = None,
) -> None:
    """单进程 HDF5 writer：把 payload 原地追加到其 source_h5 的体系 group。"""

    written_total = 0
    try:
        while True:
            item = write_q.get()
            if item is None:
                print("[writer] received stop signal", flush=True)
                break
            if not item.get("ok", True):
                print(f"[writer] upstream failed system={item.get('system')} error={item.get('error')}", flush=True)
                continue
            payload = item["payload"]
            system = payload["system"]
            source_h5 = Path(payload["source_h5"])
            try:
                with hdf5_access_lock(h5_lock), h5py.File(source_h5, "a", libver="latest") as h5:
                    write_nci_dense_extension(h5, payload, args)
                    h5.flush()
                print(
                    f"[writer] written_total={written_total + 1} shard={source_h5.name} "
                    f"system={system} points={len(payload['points'])} "
                    f"candidates={payload['candidate_count']} wrote={NCI_DENSE_GROUP}",
                    flush=True,
                )
                written_total += 1
            except Exception as exc:
                try:
                    with hdf5_access_lock(h5_lock), h5py.File(source_h5, "a", libver="latest") as h5:
                        _cleanup_failed_nci_dense_write(h5, system)
                except Exception:
                    print(f"[writer-cleanup-fail] {system}", file=sys.stderr, flush=True)
                    traceback.print_exc()
                print(f"[writer-fail] {system}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc()
    except BaseException:
        if stop_event is not None:
            stop_event.set()
        print("[writer-fatal]", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise


def _put_with_monitor(
    q: mp.Queue,
    item: Any,
    stop_event: Any,
    label: str,
    timeout: float = 5.0,
    alive_processes: list[mp.Process] | None = None,
) -> None:
    """带失败事件检查的 Queue.put，防止下游退出后上游永久阻塞。"""

    while True:
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError(f"{label}: downstream worker failed")
        if alive_processes is not None and alive_processes and not any(p.is_alive() for p in alive_processes):
            raise RuntimeError(f"{label}: all downstream workers exited")
        try:
            q.put(item, timeout=timeout)
            return
        except queue.Full:
            print(f"[queue-wait] {label}: queue full", flush=True)


def cpu_worker_loop(
    worker_id: int,
    job_q: mp.Queue,
    ready_q: mp.Queue,
    write_q: mp.Queue,
    args: argparse.Namespace,
    stop_event: Any,
    h5_lock: Any | None = None,
) -> None:
    """CPU producer worker。"""

    try:
        while True:
            item = job_q.get()
            if item is None:
                break
            h5_path, system = item
            try:
                task = build_cpu_task((Path(h5_path), str(system)), args, cpu_worker_id=worker_id, h5_lock=h5_lock)
                _put_with_monitor(ready_q, task, stop_event, f"cpu-{worker_id} ready_q")
            except Exception as exc:
                print(f"[cpu-fail] {system}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc()
                _put_with_monitor(
                    write_q,
                    {"ok": False, "system": system, "error": f"{type(exc).__name__}: {exc}"},
                    stop_event,
                    f"cpu-{worker_id} write_q failure",
                )
    except BaseException:
        if stop_event is not None:
            stop_event.set()
        print(f"[cpu-{worker_id}-fatal]", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise


def gpu_worker_loop(
    worker_id: int,
    gpu_id: int,
    ready_q: mp.Queue,
    write_q: mp.Queue,
    args: argparse.Namespace,
    stop_event: Any,
) -> None:
    """GPU consumer worker。"""

    try:
        sto_table = load_sto_table(args.sto_table)
        while True:
            task = ready_q.get()
            if task is None:
                print(f"[gpu-{gpu_id}] stop", flush=True)
                break
            system = task.get("system", "<unknown>")
            try:
                payload = build_gpu_payload(task, args, sto_table, int(gpu_id))
                _put_with_monitor(write_q, {"ok": True, "payload": payload}, stop_event, f"gpu-{gpu_id} write_q")
            except Exception as exc:
                print(f"[gpu-fail] {system}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc()
                _put_with_monitor(
                    write_q,
                    {"ok": False, "system": system, "error": f"{type(exc).__name__}: {exc}"},
                    stop_event,
                    f"gpu-{gpu_id} write_q failure",
                )
    except BaseException:
        if stop_event is not None:
            stop_event.set()
        print(f"[gpu-{gpu_id}-fatal]", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise


def run_sequential(entries: list[tuple[Path, str]], args: argparse.Namespace) -> None:
    """旧式单进程路径：CPU/GPU/写盘串行执行。"""

    sto_table = load_sto_table(args.sto_table)
    for i, entry in enumerate(entries, 1):
        system = entry[1]
        source_h5 = Path(entry[0])
        try:
            payload = build_one(entry, args, sto_table)
            source_h5 = Path(payload["source_h5"])
            with h5py.File(source_h5, "a", libver="latest") as h5:
                write_nci_dense_extension(h5, payload, args)
                h5.flush()
            print(
                f"[seq] {i}/{len(entries)} {system}: points={len(payload['points'])} "
                f"candidates={payload['candidate_count']} time={payload['gpu_seconds']:.2f}s "
                f"wrote={source_h5.name}/{NCI_DENSE_GROUP}",
                flush=True,
            )
        except Exception as exc:
            try:
                with h5py.File(source_h5, "a", libver="latest") as h5:
                    _cleanup_failed_nci_dense_write(h5, system)
            except Exception:
                print(f"[cleanup-fail] {system}", file=sys.stderr, flush=True)
                traceback.print_exc()
            print(f"[fail] {system}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()


def run_parallel(entries: list[tuple[Path, str]], args: argparse.Namespace) -> None:
    """生产者-消费者并行固化流程。"""

    # CUDA/CuPy contexts are not fork-safe. Use spawn so GPU workers initialize
    # CUDA in a fresh interpreter instead of inheriting a half-initialized runtime.
    ctx = mp.get_context("spawn")
    job_q = ctx.Queue(maxsize=max(1, int(args.task_queue_size)))
    ready_q = ctx.Queue(maxsize=max(1, int(args.ready_queue_size)))
    write_q = ctx.Queue(maxsize=max(1, int(args.write_queue_size)))
    stop_event = ctx.Event()
    h5_lock = ctx.Lock()

    writer = ctx.Process(target=writer_loop, args=(write_q, args, stop_event, h5_lock), name="nci-dense-writer")
    writer.start()

    cpu_workers = []
    for i in range(max(1, int(args.num_cpu_workers))):
        p = ctx.Process(
            target=cpu_worker_loop,
            args=(i, job_q, ready_q, write_q, args, stop_event, h5_lock),
            name=f"nci-dense-cpu-{i}",
        )
        p.start()
        cpu_workers.append(p)

    gpu_workers = []
    for i, gpu_id in enumerate(args.gpu_ids):
        p = ctx.Process(
            target=gpu_worker_loop,
            args=(i, int(gpu_id), ready_q, write_q, args, stop_event),
            name=f"nci-dense-gpu-{gpu_id}",
        )
        p.start()
        gpu_workers.append(p)

    for h5_path, system in entries:
        _put_with_monitor(job_q, (str(h5_path), str(system)), stop_event, "main job_q", alive_processes=cpu_workers)
    for _ in cpu_workers:
        _put_with_monitor(job_q, None, stop_event, "main job_q stop", alive_processes=cpu_workers)

    for p in cpu_workers:
        p.join()
    for _ in gpu_workers:
        _put_with_monitor(ready_q, None, stop_event, "main ready_q stop", alive_processes=gpu_workers)
    for p in gpu_workers:
        p.join()
    _put_with_monitor(write_q, None, stop_event, "main write_q stop", alive_processes=[writer])
    writer.join()

    failed = [p for p in cpu_workers + gpu_workers + [writer] if p.exitcode not in (0, None)]
    if failed:
        raise RuntimeError("Some NCI-dense worker processes failed: " + ", ".join(f"{p.name}={p.exitcode}" for p in failed))


def main() -> None:
    parser = argparse.ArgumentParser(description="在原始 QMField HDF5 group 内追加 NCI-dense 扩展子组。")
    parser.add_argument(
        "--base_h5_dir",
        type=Path,
        default=Path("/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1/hdf5/r2scan3c_base"),
    )
    parser.add_argument("--output_dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--base_prefix", default="qmfield_")
    parser.add_argument("--output_prefix", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--sto_table", default="/home/hk/project/PLSurfaceStage1/data/free_atom_sto.h5")
    parser.add_argument("--nci_dense_points_per_system", type=int, default=6000)
    parser.add_argument("--oversample_factor", type=int, default=2)
    parser.add_argument("--min_candidate_multiplier", type=float, default=0.0)
    parser.add_argument("--max_oversample_factor", type=int, default=64)
    parser.add_argument("--candidate_voxel_angs", type=float, default=0.05)
    parser.add_argument("--pca_neighbors", type=int, default=24)
    parser.add_argument("--rho_grad_batch_size", type=int, default=30000)
    parser.add_argument("--hessian_batch_size", type=int, default=4096)
    parser.add_argument("--min_rho_grad_batch_size", type=int, default=1024)
    parser.add_argument("--min_hessian_batch_size", type=int, default=256)
    parser.add_argument("--max_items_per_file", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--allow_non_nci_fallback", action="store_true")
    parser.add_argument("--overwrite_nci_dense", action="store_true", help="重算并覆盖已经 complete=True 的 nci_dense 子组。")
    parser.add_argument("--cleanup_incomplete_on_resume", dest="cleanup_incomplete_on_resume", action="store_true", default=True)
    parser.add_argument("--no_cleanup_incomplete_on_resume", dest="cleanup_incomplete_on_resume", action="store_false")
    parser.add_argument("--gpu", default="0,1,2,3", help="单卡兼容参数；也兼容逗号分隔多卡，如 0,1,2。")
    parser.add_argument("--gpu_ids", default=None, help="逗号分隔 GPU 列表，如 0,1,2。优先级高于 --gpu。")
    parser.add_argument("--num_cpu_workers", type=int, default=4)
    parser.add_argument("--task_queue_size", type=int, default=64)
    parser.add_argument("--ready_queue_size", type=int, default=6)
    parser.add_argument("--write_queue_size", type=int, default=16)
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--preload_wavefunction_in_cpu", dest="preload_wavefunction_in_cpu", action="store_true", default=True)
    parser.add_argument("--no_preload_wavefunction_in_cpu", dest="preload_wavefunction_in_cpu", action="store_false")
    parser.add_argument("--seed", type=int, default=20260613)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--contact_vdw_scale", type=float, default=1.5)
    args = parser.parse_args()
    args.gpu_ids = _parse_gpu_ids(args.gpu_ids if args.gpu_ids is not None else args.gpu)
    if not args.gpu_ids:
        raise ValueError("No GPU specified; use --gpu 0 or --gpu_ids 0,1")
    args.gpu = int(args.gpu_ids[0])

    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    if args.output_dir is not None:
        print(
            "[warn] --output_dir is deprecated and ignored; "
            f"{NCI_DENSE_GROUP} is written in-place under --base_h5_dir.",
            flush=True,
        )
    entries, scan_stats = iter_pending_groups(
        args.base_h5_dir,
        args.base_prefix,
        overwrite=bool(args.overwrite_nci_dense),
        cleanup_incomplete=bool(args.cleanup_incomplete_on_resume),
    )
    if args.limit > 0:
        entries = entries[: int(args.limit)]
    print(
        f"[main] base_complete={scan_stats['base_complete']} pending={len(entries)} "
        f"already_done={scan_stats['already_done']} incomplete_cleaned={scan_stats['incomplete_cleaned']} "
        f"gpu_ids={args.gpu_ids} cpu_workers={args.num_cpu_workers} "
        f"mode={'sequential' if args.sequential else 'parallel'} write_mode=inplace",
        flush=True,
    )
    if not entries:
        return

    if args.sequential:
        run_sequential(entries, args)
    else:
        run_parallel(entries, args)


if __name__ == "__main__":
    main()
