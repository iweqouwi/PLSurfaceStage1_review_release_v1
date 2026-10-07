"""QMField 自适应探针点采样器。

具体功能：
  1. 从 qmmm_region.json 读取 QM 原子、MM 点电荷和 QM connected component 信息。
  2. 按物理区域生成探针点：原子核附近、化学键管道、片段接触区、QM 表面、QM 体相和背景壳层。
  3. 对候选点做体素去重，避免大量近重合点浪费 GPU 电子密度求值。
  4. 返回 Pipeline_qmfield_dataset.py 可直接写入 HDF5 的点云和区域标签。

单位约定：
  输入和输出坐标均为 Å；电子结构性质不在本文件中计算。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from plsurface_common.surface import VDW_RADII_ANGS
from qmmm_region import load_qmmm_manifest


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

DEFAULT_VDW = 2.0
DEFAULT_COVALENT = {
    1: 0.31, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
    14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20, 53: 1.39,
}


@dataclass
class AdaptiveQMFieldSamplingResult:
    """单个体系的 QMField 采样结果。"""

    points_angs: np.ndarray
    region_ids: np.ndarray
    region_membership: np.ndarray
    atom_coords_angs: np.ndarray
    atom_z: np.ndarray
    atom_fragment_ids: np.ndarray
    bonds: np.ndarray
    atom_role: np.ndarray
    stats: dict[str, Any]


def load_manifest(path: str | Path) -> dict[str, Any]:
    """读取 qmmm_region.json。"""

    return load_qmmm_manifest(path)


def _as_array(value: Any, shape_tail: tuple[int, ...] = ()) -> np.ndarray:
    arr = np.asarray(value)
    if shape_tail and arr.size == 0:
        return np.zeros((0, *shape_tail), dtype=np.float32)
    return arr


def parsed_data_from_manifest(
    manifest: dict[str, Any],
    *,
    component_policy: str = "fragment_mask",
) -> dict[str, Any]:
    """
    将 qmmm_region manifest 转换为采样器需要的 numpy 字典。

    优先使用 ``model_inputs`` 中的 QM model 坐标、原子序数和 MM 点电荷；这与训练
    图构建阶段看到的坐标语义一致。``fragment_mask`` 固定为当前 QM connected
    component id 或已有片段 id。
    """

    model = manifest.get("model_inputs", {})
    source = manifest.get("source_files", {})
    qmmm_def = manifest.get("qmmm_definition", {})
    qm_positions = _as_array(model.get("qm_model_coords", []), (3,)).astype(np.float32)
    qm_numbers = _as_array(model.get("qm_model_z", [])).astype(np.int16)
    fragment_mask = _as_array(model.get("fragment_mask", np.zeros(len(qm_numbers), dtype=np.int16))).astype(np.int16)
    if len(fragment_mask) != len(qm_numbers):
        fragment_mask = np.zeros(len(qm_numbers), dtype=np.int16)
    link_atom_mask = _as_array(model.get("link_atom_mask", np.zeros(len(qm_numbers), dtype=np.uint8))).astype(np.uint8)
    mm_positions = _as_array(model.get("mm_point_coords", []), (3,)).astype(np.float32)
    mm_charges = _as_array(model.get("mm_point_charges", [])).astype(np.float32)
    bonds = np.asarray(qmmm_def.get("qm_model_bonds", []), dtype=np.int32)
    if bonds.size == 0:
        bonds = infer_bonds(qm_positions, qm_numbers)
    bonds = bonds.reshape((-1, 2)).astype(np.int32)

    policy = str(component_policy).strip().lower()
    if policy in {"fragment_mask", "manifest", "ligand_environment"}:
        component_id = fragment_mask
        policy = "fragment_mask"
    elif policy in {"connected_components", "connected_component", "topology"}:
        component_id = connected_component_ids(len(qm_numbers), bonds)
        policy = "connected_components"
    else:
        raise ValueError(
            f"unsupported sampling.component_policy={component_policy!r}; "
            "expected 'fragment_mask' or 'connected_components'"
        )
    return {
        "system_id": str(manifest.get("system_id", "")),
        "qm_positions": qm_positions,
        "qm_numbers": qm_numbers,
        "qm_component_id": component_id.astype(np.int16, copy=False),
        "qm_fragment_mask": fragment_mask,
        "component_policy": policy,
        "qm_bonds": bonds,
        "qm_atom_role": np.where(link_atom_mask > 0, 2, 1).astype(np.uint8),
        "mm_positions": mm_positions,
        "mm_charges": mm_charges,
        "chk_path": str(source.get("chk", "")),
        "source_files": source,
        "manifest": manifest,
    }


def _vdw_radius(z: np.ndarray | int) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.int32)
    return np.vectorize(lambda x: float(VDW_RADII_ANGS.get(int(x), DEFAULT_VDW)), otypes=[np.float32])(z_arr)


def _cov_radius(z: np.ndarray | int) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.int32)
    return np.vectorize(lambda x: float(DEFAULT_COVALENT.get(int(x), 0.77)), otypes=[np.float32])(z_arr)


def infer_bonds(coords: np.ndarray, numbers: np.ndarray, scale: float = 1.25, slack: float = 0.25) -> np.ndarray:
    """用共价半径启发式推断 QM-QM 键，作为 manifest 未保存 bond 时的保底。"""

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


def connected_component_ids(n_atoms: int, bonds: np.ndarray) -> np.ndarray:
    """由 QM model 键图生成确定性的连续 connected-component id。"""

    n = int(n_atoms)
    if n <= 0:
        return np.zeros((0,), dtype=np.int16)
    parent = np.arange(n, dtype=np.int32)

    def find(i: int) -> int:
        while int(parent[i]) != i:
            parent[i] = parent[int(parent[i])]
            i = int(parent[i])
        return i

    for a_raw, b_raw in np.asarray(bonds, dtype=np.int32).reshape((-1, 2)):
        a, b = int(a_raw), int(b_raw)
        if a < 0 or b < 0 or a >= n or b >= n:
            continue
        ra, rb = find(a), find(b)
        if ra != rb:
            # 固定把较大的 root 接到较小的 root，保证 id 不依赖 bond 遍历顺序。
            lo, hi = (ra, rb) if ra < rb else (rb, ra)
            parent[hi] = lo

    roots = np.asarray([find(i) for i in range(n)], dtype=np.int32)
    unique_roots = sorted(int(x) for x in np.unique(roots))
    root_to_component = {root: i for i, root in enumerate(unique_roots)}
    if len(unique_roots) > np.iinfo(np.int16).max:
        raise ValueError(f"too many QM connected components: {len(unique_roots)}")
    return np.asarray([root_to_component[int(root)] for root in roots], dtype=np.int16)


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
    if atom_weights is None:
        prob = None
    else:
        w = np.asarray(atom_weights, dtype=np.float64)
        prob = w / w.sum() if np.isfinite(w).all() and w.sum() > 0 else None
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


def _component_contact_pairs(coords: np.ndarray, numbers: np.ndarray, comp: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    comps = np.unique(comp)
    comps = comps[comps >= 0]
    if len(comps) < 2 or len(coords) == 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)
    radii = _vdw_radius(numbers)
    pairs_a: list[int] = []
    pairs_b: list[int] = []
    tree = cKDTree(coords)
    max_r = float(radii.max() * scale * 2.0 + 0.5)
    for i, j in tree.query_pairs(max_r):
        if comp[i] == comp[j]:
            continue
        d = float(np.linalg.norm(coords[i] - coords[j]))
        if d <= float(scale) * (float(radii[i]) + float(radii[j])):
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
        # 单片段体系没有真正片段界面时，退化为 QM 表面采样。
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


def _sample_qm_body(coords: np.ndarray, numbers: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0 or len(coords) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    radii = _vdw_radius(numbers)
    out: list[np.ndarray] = []
    attempts = 0
    lo = coords.min(axis=0) - radii.max() * 0.25
    hi = coords.max(axis=0) + radii.max() * 0.25
    tree = cKDTree(coords)
    while sum(len(x) for x in out) < n and attempts < 40:
        attempts += 1
        m = max(n - sum(len(x) for x in out), n // 2, 512)
        cand = rng.uniform(lo, hi, size=(m, 3)).astype(np.float32)
        dist, idx = tree.query(cand, k=1)
        mask = dist <= radii[idx] * 1.05
        if np.any(mask):
            out.append(cand[mask])
    if not out:
        return _sample_near_atoms(coords, numbers, n, rng, 0.0, 1.0)
    pts = np.concatenate(out, axis=0)[:n]
    return pts.astype(np.float32, copy=False)


def _voxel_unique(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if len(points) == 0 or voxel_size <= 0:
        return np.arange(len(points), dtype=np.int64)
    key = np.floor(points / float(voxel_size)).astype(np.int64)
    _uniq, idx = np.unique(key, axis=0, return_index=True)
    return np.sort(idx).astype(np.int64)


def _allocate_counts(total: int, fractions: dict[str, float]) -> dict[str, int]:
    names = list(REGION_NAMES)
    raw = np.asarray([float(fractions.get(name, 0.0)) for name in names], dtype=np.float64)
    if raw.sum() <= 0:
        raw[:] = 1.0 / len(raw)
    raw = raw / raw.sum() * int(total)
    counts = np.floor(raw).astype(int)
    remain = int(total) - int(counts.sum())
    if remain > 0:
        order = np.argsort(-(raw - counts))
        counts[order[:remain]] += 1
    return {name: int(counts[i]) for i, name in enumerate(names)}


def adaptive_qm_field_sampling(
    qm_positions: np.ndarray,
    qm_numbers: np.ndarray,
    qm_component_id: np.ndarray,
    bonds: np.ndarray | None,
    cfg: dict[str, Any],
    rng: np.random.Generator | None = None,
) -> AdaptiveQMFieldSamplingResult:
    """
    生成单个体系的 QMField 探针点云。

    返回点数会尽量接近 ``target_total_points``。体素去重或某些区域候选不足时，
    会按 ``shortfall_fill_regions`` 从其它区域补点。
    """

    rng = np.random.default_rng() if rng is None else rng
    coords = np.asarray(qm_positions, dtype=np.float32).reshape((-1, 3))
    numbers = np.asarray(qm_numbers, dtype=np.int16).reshape((-1,))
    comp = np.asarray(qm_component_id, dtype=np.int16).reshape((-1,))
    if len(comp) != len(numbers):
        comp = np.zeros(len(numbers), dtype=np.int16)
    bonds_arr = infer_bonds(coords, numbers) if bonds is None or len(bonds) == 0 else np.asarray(bonds, dtype=np.int32).reshape((-1, 2))
    target = int(cfg.get("target_total_points", 30000))
    voxel = float(cfg.get("voxel_size_angs", 0.12))
    counts = _allocate_counts(target, cfg.get("region_fractions", {}))
    contact_scale = float(cfg.get("contact_vdw_scale", 1.5))

    generated: list[np.ndarray] = []
    region_ids: list[np.ndarray] = []
    region_membership: list[np.ndarray] = []

    def add_region(name: str, pts: np.ndarray) -> None:
        if len(pts) == 0:
            return
        # region_membership 使用 bitset 保存区域成员关系。当前基础采样每个点只属于
        # 一个主区域，因此 membership 等于 1 << region_id；未来若需要交叠区域，可在
        # 这里继续 OR 上其它区域位。
        region_id = REGION_TO_ID[name]
        generated.append(pts.astype(np.float32, copy=False))
        region_ids.append(np.full(len(pts), region_id, dtype=np.uint8))
        region_membership.append(np.full(len(pts), 1 << region_id, dtype=np.uint16))

    add_region("core_shell", _sample_near_atoms(coords, numbers, counts["core_shell"], rng, 0.04, 0.45, atom_weights=np.maximum(numbers, 1)))
    add_region("bond_tube", _sample_bond_tubes(coords, bonds_arr, counts["bond_tube"], rng))
    add_region("contact_nci", _sample_contact_points(coords, numbers, comp, counts["contact_nci"], rng, contact_scale))
    add_region("qm_surface", _sample_near_atoms(coords, numbers, counts["qm_surface"], rng, 0.85, 1.25))
    add_region("qm_body", _sample_qm_body(coords, numbers, counts["qm_body"], rng))
    bg_low = float(cfg.get("background_min_norm_vdw", 1.35))
    bg_high = float(cfg.get("background_max_norm_vdw", 1.8))
    add_region("background", _sample_near_atoms(coords, numbers, counts["background"], rng, bg_low, bg_high))

    if generated:
        points = np.concatenate(generated, axis=0)
        rid = np.concatenate(region_ids, axis=0)
        membership = np.concatenate(region_membership, axis=0)
    else:
        points = np.zeros((0, 3), dtype=np.float32)
        rid = np.zeros((0,), dtype=np.uint8)
        membership = np.zeros((0,), dtype=np.int16)

    keep = _voxel_unique(points, voxel)
    points = points[keep]
    rid = rid[keep]
    membership = membership[keep]

    if bool(cfg.get("fill_shortfall", True)) and len(points) < target:
        fill_regions = list(cfg.get("shortfall_fill_regions", ["contact_nci", "qm_body", "qm_surface", "bond_tube", "core_shell"]))
        while len(points) < target and fill_regions:
            need = target - len(points)
            name = fill_regions.pop(0)
            if name == "contact_nci":
                extra = _sample_contact_points(coords, numbers, comp, need * 2, rng, contact_scale)
            elif name == "qm_body":
                extra = _sample_qm_body(coords, numbers, need * 2, rng)
            elif name == "bond_tube":
                extra = _sample_bond_tubes(coords, bonds_arr, need * 2, rng)
            elif name == "core_shell":
                extra = _sample_near_atoms(coords, numbers, need * 2, rng, 0.04, 0.45)
            else:
                extra = _sample_near_atoms(coords, numbers, need * 2, rng, 0.85, 1.35)
            if len(extra) == 0:
                continue
            cand = np.concatenate([points, extra], axis=0)
            extra_region_id = REGION_TO_ID.get(name, REGION_TO_ID["qm_surface"])
            cand_rid = np.concatenate([rid, np.full(len(extra), extra_region_id, dtype=np.uint8)], axis=0)
            cand_mem = np.concatenate([membership, np.full(len(extra), 1 << extra_region_id, dtype=np.uint16)], axis=0)
            keep = _voxel_unique(cand, voxel)
            points = cand[keep]
            rid = cand_rid[keep]
            membership = cand_mem[keep]
        if len(points) > target:
            sel = rng.choice(len(points), size=target, replace=False)
            sel.sort()
            points = points[sel]
            rid = rid[sel]
            membership = membership[sel]

    stats = {
        "target_total_points": int(target),
        "final_count": int(len(points)),
        "region_counts": {name: int(np.sum(rid == REGION_TO_ID[name])) for name in REGION_NAMES},
        "voxel_size_angs": float(voxel),
        "inferred_bonds": int(len(bonds_arr)),
        "component_count": int(len(np.unique(comp))) if len(comp) else 0,
    }
    return AdaptiveQMFieldSamplingResult(
        points_angs=points.astype(np.float32, copy=False),
        region_ids=rid.astype(np.uint8, copy=False),
        region_membership=membership.astype(np.uint16, copy=False),
        atom_coords_angs=coords.astype(np.float32, copy=False),
        atom_z=numbers.astype(np.int16, copy=False),
        atom_fragment_ids=comp.astype(np.int16, copy=False),
        bonds=bonds_arr.astype(np.int32, copy=False),
        atom_role=np.ones(len(numbers), dtype=np.uint8),
        stats=stats,
    )
