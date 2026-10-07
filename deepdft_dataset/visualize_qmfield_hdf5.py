"""QMField HDF5 可视化入口。

从基础 QMField HDF5 shard 读取 ``complete=True`` 的体系，
生成一个自包含 HTML。页面采用和 ``reports/qmfield_hdf5_visualization``
示例一致的 canvas 交互风格：左侧是数据摘要、显示控制和 NCI scatter 小图，
右侧是可旋转缩放的 3D 点云。

如果体系 group 下存在 in-place ``nci_dense`` 扩展子组，脚本会自动把
NCI-dense 点并入同一个页面，并提供 nci-base / nci-dense 以及
Canonical / Extended / Boundary 分区开关。

用法示例：

  python deepdft_dataset/visualize_qmfield_hdf5.py \
    --hdf5 /home/hk/project/QMField_hdf5 \
    --system 1a7t_61_221_complex \
    --out_dir reports/qmfield_hdf5_visualization

  只看基础 QMField，不叠加 in-place NCI-dense：

  python deepdft_dataset/visualize_qmfield_hdf5.py \
    --hdf5 /home/hk/project/QMField_hdf5 \
    --system 1a7t_61_221_complex \
    --no_dense

``--hdf5`` 也可以传入目录，脚本会扫描其中的 ``*.h5`` / ``*.hdf5``。
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from deepdft_dataset.samplers.adaptive_qm_field import REGION_NAMES
except Exception:
    REGION_NAMES = [
        "core_shell",
        "bond_tube",
        "contact_nci",
        "qm_surface",
        "qm_body",
        "background",
    ]


REGION_COLORS = {
    "core_shell": "#ef4444",
    "bond_tube": "#f97316",
    "contact_nci": "#22c55e",
    "qm_surface": "#3b82f6",
    "qm_body": "#a855f7",
    "background": "#94a3b8",
}

ELEMENT_COLORS = {
    1: "#d1d5db",
    5: "#f59e0b",
    6: "#334155",
    7: "#2563eb",
    8: "#dc2626",
    9: "#16a34a",
    14: "#64748b",
    15: "#f59e0b",
    16: "#eab308",
    17: "#22c55e",
    35: "#92400e",
    53: "#7c3aed",
}

SELECTION_REASON_LABELS = {
    0: "unknown",
    1: "rho/RDG Hessian threshold or canonical",
    2: "extended",
    3: "boundary",
}

NCI_SOURCE_LABELS = {
    "base": "nci-base",
    "dense": "nci-dense",
}

NCI_PARTITION_NAMES = {
    0: "Unknown",
    1: "Canonical",
    2: "Extended",
    3: "Boundary",
}

NCI_PARTITION_DEFINITIONS = {
    0: "does not match the NCI partition rules",
    1: "rho <= 0.05 and RDG <= 0.50",
    2: "0.05 < rho <= 0.10 and RDG <= 0.50",
    3: "rho <= 0.12 and RDG <= 0.70, excluding Canonical/Extended",
}


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    arr = np.asarray(value)
    if arr.shape == ():
        item = arr.item()
        return item.decode("utf-8") if isinstance(item, bytes) else str(item)
    return str(value)


def _hdf5_files(path_or_dir: Path) -> list[Path]:
    root = Path(path_or_dir)
    if root.is_dir():
        return sorted(root.glob("*.h5")) + sorted(root.glob("*.hdf5"))
    return [root]


def _find_system(path_or_dir: Path, system: str | None) -> tuple[Path, str]:
    files = _hdf5_files(path_or_dir)
    if not files:
        raise FileNotFoundError(f"{path_or_dir}: 没有找到 HDF5 文件")

    first_complete: tuple[Path, str] | None = None
    for path in files:
        try:
            with h5py.File(path, "r", libver="latest") as h5:
                if system is not None:
                    if system in h5 and isinstance(h5[system], h5py.Group) and bool(h5[system].attrs.get("complete", False)):
                        return path, system
                    continue
                for key in sorted(h5.keys()):
                    obj = h5[key]
                    if isinstance(obj, h5py.Group) and bool(obj.attrs.get("complete", False)):
                        first_complete = (path, str(key))
                        break
        except OSError:
            continue
        if first_complete is not None and system is None:
            return first_complete

    if system is None:
        raise KeyError(f"{path_or_dir}: 没有 complete=True 的 QMField 体系")
    raise KeyError(f"{path_or_dir}: 找不到 complete=True 的体系 {system}")


def _sample_indices(n: int, limit: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.zeros((0,), dtype=np.int64)
    if int(limit) <= 0 or n <= int(limit):
        return np.arange(n, dtype=np.int64)
    idx = rng.choice(n, size=int(limit), replace=False)
    idx.sort()
    return idx.astype(np.int64)


def _jsonable_float(x: Any, digits: int = 6) -> float | None:
    value = float(x)
    if not np.isfinite(value):
        return None
    return round(value, digits)


def _jsonable_array(arr: np.ndarray, digits: int = 6) -> list[Any]:
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return [_jsonable_float(x, digits) for x in arr]
    return [[_jsonable_float(x, digits) for x in row] for row in arr]


def _safe_log10(values: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    finite = np.isfinite(arr)
    out[finite] = np.log10(np.clip(arr[finite], floor, None)).astype(np.float32)
    return out


def _dense_from_sparse(n: int, idx: np.ndarray, values: np.ndarray, fill: float = np.nan) -> np.ndarray:
    values = np.asarray(values)
    shape = (n,) if values.ndim == 1 else (n,) + values.shape[1:]
    out = np.full(shape, fill, dtype=np.float32)
    idx = np.asarray(idx, dtype=np.int64).reshape((-1,))
    usable = min(len(idx), len(values))
    if usable == 0:
        return out
    idx = idx[:usable]
    vals = values[:usable]
    valid = (idx >= 0) & (idx < n)
    out[idx[valid]] = vals[valid]
    return out


def _read_sparse_label(g: h5py.Group, n: int, idx_path: str, value_path: str, *, dim: int = 1) -> np.ndarray:
    if idx_path not in g or value_path not in g:
        return np.full((n,) if dim == 1 else (n, dim), np.nan, dtype=np.float32)
    return _dense_from_sparse(n, g[idx_path][:].astype(np.int64), g[value_path][:].astype(np.float32))


def _partition_from_rho_rdg(rho: np.ndarray, rdg: np.ndarray) -> np.ndarray:
    """按 NCI 可视化常用 rho/RDG 阈值给点分区。"""

    part = np.zeros(len(rho), dtype=np.uint8)
    finite = np.isfinite(rho) & np.isfinite(rdg)
    part[finite & (rho <= 0.05) & (rdg <= 0.50)] = 1
    part[finite & (rho > 0.05) & (rho <= 0.10) & (rdg <= 0.50)] = 2
    part[finite & (part == 0) & (rho <= 0.12) & (rdg <= 0.70)] = 3
    return part


def _read_nci_row_values(
    g: h5py.Group,
    path: str,
    raw_nci_idx: np.ndarray,
    valid_nci: np.ndarray,
    fill: float = np.nan,
) -> np.ndarray:
    """读取 nci/* 行标签，并按有效 point_index 对齐。"""

    if path not in g:
        return np.full(int(np.sum(valid_nci)), fill, dtype=np.float32)
    vals = g[path][:].astype(np.float32)
    expanded = np.full(len(raw_nci_idx), fill, dtype=np.float32)
    usable = min(len(raw_nci_idx), len(vals))
    expanded[:usable] = vals[:usable]
    return expanded[valid_nci]


def _read_nci_reason_values(g: h5py.Group, raw_nci_idx: np.ndarray, valid_nci: np.ndarray) -> np.ndarray:
    """读取 nci/selection_reason，并按有效 point_index 对齐。"""

    if "nci/selection_reason" not in g:
        return np.zeros(int(np.sum(valid_nci)), dtype=np.uint8)
    vals = g["nci/selection_reason"][:].astype(np.uint8)
    expanded = np.zeros(len(raw_nci_idx), dtype=np.uint8)
    usable = min(len(raw_nci_idx), len(vals))
    expanded[:usable] = vals[:usable]
    return expanded[valid_nci]


def _finite_values(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape((-1,))
    return arr[np.isfinite(arr)]


def _range(
    values: np.ndarray,
    *,
    p_lo: float = 1.0,
    p_hi: float = 99.0,
    fallback: tuple[float, float] = (0.0, 1.0),
    symmetric: bool = False,
) -> list[float]:
    arr = _finite_values(values)
    if len(arr) == 0:
        return [float(fallback[0]), float(fallback[1])]
    if symmetric:
        mag = float(np.percentile(np.abs(arr), p_hi))
        mag = max(mag, 1e-8)
        return [-mag, mag]
    lo = float(np.percentile(arr, p_lo))
    hi = float(np.percentile(arr, p_hi))
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
        lo = float(np.nanmin(arr))
        hi = float(np.nanmax(arr))
    if abs(hi - lo) < 1e-12:
        hi = lo + 1.0
    return [lo, hi]


def _scalar_summary(name: str, unit: str, values: np.ndarray) -> dict[str, Any]:
    arr = _finite_values(values)
    if len(arr) == 0:
        return {
            "name": name,
            "unit": unit,
            "min": None,
            "p01": None,
            "p05": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "name": name,
        "unit": unit,
        "min": float(np.min(arr)),
        "p01": float(np.percentile(arr, 1)),
        "p05": float(np.percentile(arr, 5)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def _fmt(x: Any) -> str:
    if x is None:
        return "n/a"
    try:
        value = float(x)
    except Exception:
        return html.escape(str(x))
    if not np.isfinite(value):
        return "n/a"
    if abs(value) >= 1e3 or (abs(value) < 1e-3 and value != 0.0):
        return f"{value:.4g}"
    return f"{value:.4g}"


def _read_json_dataset(g: h5py.Group, path: str) -> dict[str, Any]:
    if path not in g:
        return {}
    try:
        value = _decode(g[path][()])
        return json.loads(value)
    except Exception:
        return {}


def _read_region_names(g: h5py.Group) -> list[str]:
    if "sampling/region_names" in g:
        names = [_decode(x) for x in g["sampling/region_names"][:]]
        if names:
            return names
    return list(REGION_NAMES)


def _decode_metadata(g: h5py.Group, h5_path: Path) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "h5_path": str(h5_path),
        "schema_version": str(g.attrs.get("schema_version", "")),
        "sampling_method": str(g.attrs.get("sampling_method", "")),
        "hessian_selection_definition": str(g.attrs.get("hessian_selection_definition", "")),
        "coordinate_unit": str(g.attrs.get("coordinate_unit", "angstrom")),
        "quantum_property_unit": str(g.attrs.get("quantum_property_unit", "atomic_unit")),
    }
    for key, path in [
        ("source_dir", "metadata/system_dir"),
        ("chk_path", "metadata/chk_path"),
        ("gradient_selection_definition", "metadata/gradient_selection_definition"),
    ]:
        if path in g:
            metadata[key] = _decode(g[path][()])
    for key, path in [
        ("hessian_rho_max_au", "metadata/hessian_rho_max_au"),
        ("hessian_rdg_max", "metadata/hessian_rdg_max"),
        ("gpu_seconds", "metadata/gpu_seconds"),
        ("candidate_count", "metadata/candidate_count"),
        ("rho_grad_batch_used", "metadata/rho_grad_batch_used"),
        ("hessian_batch_used", "metadata/hessian_batch_used"),
    ]:
        if path in g:
            value = np.asarray(g[path][()]).item()
            metadata[key] = float(value) if isinstance(value, (float, np.floating)) else int(value)
    return metadata


def _selection_reason_labels(reason: np.ndarray) -> dict[str, str]:
    labels = {str(k): v for k, v in SELECTION_REASON_LABELS.items()}
    for value in sorted(np.unique(np.asarray(reason, dtype=np.uint8)).astype(int).tolist()):
        labels.setdefault(str(value), str(value))
    return labels


def _build_points_payload(
    *,
    points: np.ndarray,
    sample_idx: np.ndarray,
    region_id: np.ndarray,
    rho: np.ndarray,
    rho_pro: np.ndarray,
    rdg: np.ndarray,
    grad: np.ndarray,
    nci_rows_by_point: dict[int, int],
    source_id: np.ndarray,
    pair: np.ndarray,
    point_source: str,
) -> list[list[Any]]:
    log_rho = _safe_log10(rho)
    grad_norm = np.linalg.norm(grad.astype(np.float64), axis=1)
    log_grad = _safe_log10(grad_norm)
    log_rho_pro = _safe_log10(rho_pro)
    rho_diff = np.asarray(rho, dtype=np.float64) - np.asarray(rho_pro, dtype=np.float64)

    rows: list[list[Any]] = []
    for i in sample_idx.astype(np.int64):
        rows.append(
            [
                _jsonable_float(points[i, 0], 4),
                _jsonable_float(points[i, 1], 4),
                _jsonable_float(points[i, 2], 4),
                int(region_id[i]),
                int(nci_rows_by_point.get(int(i), -1)),
                _jsonable_float(log_rho[i], 6),
                _jsonable_float(rdg[i], 6),
                _jsonable_float(log_grad[i], 6),
                _jsonable_float(log_rho_pro[i], 6),
                _jsonable_float(rho_diff[i], 6),
                int(source_id[i]),
                int(pair[i, 0]) if len(pair) else -1,
                int(pair[i, 1]) if len(pair) else -1,
                int(i),
                str(point_source),
            ]
        )
    return rows


def _build_nci_payload(
    *,
    nci_idx: np.ndarray,
    nci_pick: np.ndarray,
    rdg: np.ndarray,
    dg: np.ndarray,
    sl2rho: np.ndarray,
    lambda2: np.ndarray,
    reason: np.ndarray,
    partition: np.ndarray,
    source: str,
    nci_row_offset: int = 0,
) -> tuple[list[list[Any]], list[list[Any]], dict[int, int]]:
    rows: list[list[Any]] = []
    scatter: list[list[Any]] = []
    by_point: dict[int, int] = {}
    if len(nci_idx) == 0 or len(nci_pick) == 0:
        return rows, scatter, by_point

    log_dg = _safe_log10(dg)
    for local_out, source_row in enumerate(nci_pick.astype(np.int64)):
        point_index = int(nci_idx[source_row])
        reason_id = int(reason[source_row]) if source_row < len(reason) else 0
        partition_id = int(partition[source_row]) if source_row < len(partition) else 0
        rows.append(
            [
                point_index,
                _jsonable_float(dg[source_row], 8),
                _jsonable_float(log_dg[source_row], 6),
                _jsonable_float(sl2rho[source_row], 8),
                _jsonable_float(lambda2[source_row], 8),
                reason_id,
                str(source),
                partition_id,
            ]
        )
        scatter.append(
            [
                _jsonable_float(sl2rho[source_row], 8),
                _jsonable_float(rdg[point_index], 6) if 0 <= point_index < len(rdg) else None,
                _jsonable_float(log_dg[source_row], 6),
                reason_id,
                str(source),
                partition_id,
            ]
        )
        by_point[point_index] = int(nci_row_offset) + local_out
    return rows, scatter, by_point


def _sample_mm_points(g: h5py.Group, max_mm_points: int, rng: np.random.Generator) -> tuple[list[list[Any]], int, int]:
    if "mm/positions_angs" not in g or "mm/charges_e" not in g:
        return [], 0, 0
    positions = g["mm/positions_angs"][:].astype(np.float32)
    charges = g["mm/charges_e"][:].astype(np.float32)
    virtual = g["mm/is_virtual_charge"][:].astype(np.uint8) if "mm/is_virtual_charge" in g else np.zeros(len(positions), dtype=np.uint8)
    idx = _sample_indices(len(positions), max_mm_points, rng)
    rows = [
        [
            _jsonable_float(positions[i, 0], 4),
            _jsonable_float(positions[i, 1], 4),
            _jsonable_float(positions[i, 2], 4),
            _jsonable_float(charges[i], 5),
            int(virtual[i]),
        ]
        for i in idx
    ]
    return rows, int(len(positions)), int(len(idx))


def _read_atoms(g: h5py.Group) -> list[list[Any]]:
    if "qm/positions_angs" not in g or "qm/atomic_numbers" not in g:
        return []
    positions = g["qm/positions_angs"][:].astype(np.float32)
    numbers = g["qm/atomic_numbers"][:].astype(np.int16)
    component = g["qm/component_id"][:].astype(np.int16) if "qm/component_id" in g else np.full(len(numbers), -1, dtype=np.int16)
    role = g["qm/atom_role"][:].astype(np.uint8) if "qm/atom_role" in g else np.ones(len(numbers), dtype=np.uint8)
    link = g["qm/link_atom_mask"][:].astype(np.uint8) if "qm/link_atom_mask" in g else (role == 2).astype(np.uint8)
    return [
        [
            _jsonable_float(positions[i, 0], 4),
            _jsonable_float(positions[i, 1], 4),
            _jsonable_float(positions[i, 2], 4),
            int(numbers[i]),
            int(component[i]),
            int(role[i]),
            int(link[i]),
        ]
        for i in range(len(positions))
    ]


def _read_bonds(g: h5py.Group, n_atoms: int) -> list[list[int]]:
    if "qm/bonds" not in g:
        return []
    bonds = g["qm/bonds"][:].astype(np.int64).reshape((-1, 2))
    out: list[list[int]] = []
    for a, b in bonds:
        if 0 <= int(a) < n_atoms and 0 <= int(b) < n_atoms:
            out.append([int(a), int(b)])
    return out


def _sample_gradient_arrows(
    points: np.ndarray,
    grad_idx: np.ndarray,
    grad_values: np.ndarray,
    max_arrows: int,
    rng: np.random.Generator,
) -> list[list[Any]]:
    grad_idx = np.asarray(grad_idx, dtype=np.int64).reshape((-1,))
    grad_values = np.asarray(grad_values, dtype=np.float32).reshape((-1, 3))
    usable = min(len(grad_idx), len(grad_values))
    if usable == 0:
        return []
    grad_idx = grad_idx[:usable]
    grad_values = grad_values[:usable]
    valid = (grad_idx >= 0) & (grad_idx < len(points))
    norms = np.linalg.norm(grad_values, axis=1)
    valid &= np.isfinite(norms) & (norms > 1e-12)
    local = np.where(valid)[0]
    if len(local) == 0:
        return []
    pick = local[_sample_indices(len(local), max_arrows, rng)]
    rows: list[list[Any]] = []
    for j in pick:
        i = int(grad_idx[j])
        vec = grad_values[j] / max(float(norms[j]), 1e-12)
        rows.append(
            [
                _jsonable_float(points[i, 0], 4),
                _jsonable_float(points[i, 1], 4),
                _jsonable_float(points[i, 2], 4),
                _jsonable_float(vec[0], 5),
                _jsonable_float(vec[1], 5),
                _jsonable_float(vec[2], 5),
            ]
        )
    return rows


def _read_point_source(
    g: h5py.Group,
    *,
    source: str,
    max_nci: int,
    rng: np.random.Generator,
    prefer_reason_partition: bool,
) -> dict[str, Any]:
    """读取 base group 或 nci_dense group，并整理成统一的点/NCI数组。"""

    points = g["points/xyz_angs"][:].astype(np.float32)
    n = len(points)
    rho = g["labels/rho_au"][:].astype(np.float32)
    rho_pro = g["labels/rho_pro_au"][:].astype(np.float32) if "labels/rho_pro_au" in g else np.full(n, np.nan, dtype=np.float32)
    region_id = g["points/region_id"][:].astype(np.uint8) if "points/region_id" in g else np.zeros(n, dtype=np.uint8)
    source_id = g["points/source_id"][:].astype(np.uint8) if "points/source_id" in g else np.zeros(n, dtype=np.uint8)
    pair = g["points/contact_component_pair"][:].astype(np.int16) if "points/contact_component_pair" in g else np.full((n, 2), -1, dtype=np.int16)

    rdg = _read_sparse_label(g, n, "labels/rdg_point_index", "labels/rdg")
    grad = _read_sparse_label(g, n, "labels/grad_point_index", "labels/grad_rho_au", dim=3)

    raw_nci_idx = g["nci/point_index"][:].astype(np.int64) if "nci/point_index" in g else np.zeros((0,), dtype=np.int64)
    valid_nci = (raw_nci_idx >= 0) & (raw_nci_idx < n)
    nci_idx = raw_nci_idx[valid_nci]
    nci_pick = _sample_indices(len(nci_idx), max_nci, rng)

    dg = _read_nci_row_values(g, "nci/delta_g_inter_au", raw_nci_idx, valid_nci)
    lambda2 = _read_nci_row_values(g, "nci/lambda2_au", raw_nci_idx, valid_nci)
    if "nci/sign_lambda2_rho_au" in g:
        sl2rho = _read_nci_row_values(g, "nci/sign_lambda2_rho_au", raw_nci_idx, valid_nci)
    else:
        sl2rho = np.sign(lambda2) * rho[nci_idx]
    reason = _read_nci_reason_values(g, raw_nci_idx, valid_nci)
    partition_rules = _partition_from_rho_rdg(rho, rdg)[nci_idx]
    if prefer_reason_partition and np.any(reason > 0):
        partition = np.where(reason > 0, reason, partition_rules).astype(np.uint8)
    else:
        partition = partition_rules.astype(np.uint8, copy=False)

    return {
        "source": source,
        "points": points,
        "n": int(n),
        "rho": rho,
        "rho_pro": rho_pro,
        "region_id": region_id,
        "source_id": source_id,
        "pair": pair,
        "rdg": rdg,
        "grad": grad,
        "raw_nci_idx": raw_nci_idx,
        "valid_nci": valid_nci,
        "nci_idx": nci_idx,
        "nci_pick": nci_pick,
        "dg": dg,
        "lambda2": lambda2,
        "sl2rho": sl2rho,
        "reason": reason,
        "partition": partition,
    }


def read_system(
    hdf5: Path,
    system: str | None,
    max_points: int,
    max_nci: int,
    max_dense_nci: int,
    max_mm_points: int,
    max_gradient_arrows: int,
    seed: int,
    include_dense: bool = True,
    dense_hdf5: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    rng = np.random.default_rng(int(seed))
    h5_path, name = _find_system(hdf5, system)
    dense_source: dict[str, Any] | None = None
    dense_metadata: dict[str, Any] = {}
    with h5py.File(h5_path, "r", libver="latest") as h5:
        g = h5[name]
        base = _read_point_source(
            g,
            source=NCI_SOURCE_LABELS["base"],
            max_nci=max_nci,
            rng=rng,
            prefer_reason_partition=False,
        )

        nci_rows, scatter_rows, nci_rows_by_point = _build_nci_payload(
            nci_idx=base["nci_idx"],
            nci_pick=base["nci_pick"],
            rdg=base["rdg"],
            dg=base["dg"],
            sl2rho=base["sl2rho"],
            lambda2=base["lambda2"],
            reason=base["reason"],
            partition=base["partition"],
            source=base["source"],
        )

        sample_idx = _sample_indices(base["n"], max_points, rng)
        if len(base["nci_idx"]) and len(base["nci_pick"]):
            sample_idx = np.unique(np.concatenate([sample_idx, base["nci_idx"][base["nci_pick"]]])).astype(np.int64)
            sample_idx.sort()

        point_rows = _build_points_payload(
            points=base["points"],
            sample_idx=sample_idx,
            region_id=base["region_id"],
            rho=base["rho"],
            rho_pro=base["rho_pro"],
            rdg=base["rdg"],
            grad=base["grad"],
            nci_rows_by_point=nci_rows_by_point,
            source_id=base["source_id"],
            pair=base["pair"],
            point_source=base["source"],
        )

        region_names = _read_region_names(g)
        region_counts = {
            region_names[i] if i < len(region_names) else str(i): int(np.sum(base["region_id"] == i))
            for i in sorted(np.unique(base["region_id"]).astype(int).tolist())
        }
        shown_region_counts = {
            region_names[i] if i < len(region_names) else str(i): int(np.sum(base["region_id"][sample_idx] == i))
            for i in sorted(np.unique(base["region_id"][sample_idx]).astype(int).tolist())
        }

        atoms = _read_atoms(g)
        bonds = _read_bonds(g, len(atoms))
        mm_points, mm_total, mm_shown = _sample_mm_points(g, max_mm_points, rng)
        grad_idx = g["labels/grad_point_index"][:].astype(np.int64) if "labels/grad_point_index" in g else np.zeros((0,), dtype=np.int64)
        grad_values = g["labels/grad_rho_au"][:].astype(np.float32) if "labels/grad_rho_au" in g else np.zeros((0, 3), dtype=np.float32)
        gradient_arrows = _sample_gradient_arrows(base["points"], grad_idx, grad_values, max_gradient_arrows, rng)

        rho_diff = base["rho"].astype(np.float64) - base["rho_pro"].astype(np.float64)
        grad_norm = np.linalg.norm(base["grad"].astype(np.float64), axis=1)
        scalar_stats = [
            _scalar_summary("rho_au", "e/Bohr^3", base["rho"]),
            _scalar_summary("|grad_rho|_au", "e/Bohr^4", grad_norm),
            _scalar_summary("rho_pro_au", "e/Bohr^3", base["rho_pro"]),
            _scalar_summary("rho_minus_rho_pro_au", "e/Bohr^3", rho_diff),
            _scalar_summary("rdg", "dimensionless", base["rdg"]),
            _scalar_summary("nci_base_delta_g_inter_au", "a.u.", base["dg"]),
            _scalar_summary("nci_base_lambda2_au", "a.u.", base["lambda2"]),
            _scalar_summary("nci_base_sign_lambda2_rho_au", "e/Bohr^3", base["sl2rho"]),
        ]

        metadata = _decode_metadata(g, h5_path)
        rho_max = float(metadata.get("hessian_rho_max_au", 0.10))
        rdg_max = float(metadata.get("hessian_rdg_max", 0.50))
        threshold_mask = np.isfinite(base["rdg"]) & (base["rho"] <= rho_max) & (base["rdg"] <= rdg_max)
        nci_point_set = set(map(int, base["nci_idx"].tolist()))
        threshold_set = set(map(int, np.where(threshold_mask)[0].tolist()))

        sampler_stats = _read_json_dataset(g, "sampling/stats_json")

        if include_dense and dense_hdf5 is None and "nci_dense" in g:
            dense_group = g["nci_dense"]
            if isinstance(dense_group, h5py.Group) and bool(dense_group.attrs.get("complete", False)):
                dense_source = _read_point_source(
                    dense_group,
                    source=NCI_SOURCE_LABELS["dense"],
                    max_nci=max_dense_nci,
                    rng=rng,
                    prefer_reason_partition=True,
                )
                dense_metadata = {
                    "location": f"{h5_path}:{name}/nci_dense",
                    "schema_version": str(dense_group.attrs.get("schema_version", "")),
                    "sampling_method": str(dense_group.attrs.get("sampling_method", "")),
                    "points_total": int(dense_source["n"]),
                    "nci_points_total": int(len(dense_source["nci_idx"])),
                    "nci_points_shown": int(len(dense_source["nci_pick"])),
                }
                for key, path in [
                    ("gpu_seconds", "metadata/gpu_seconds"),
                    ("candidate_count", "metadata/candidate_count"),
                    ("rho_grad_batch_used", "metadata/rho_grad_batch_used"),
                    ("hessian_batch_used", "metadata/hessian_batch_used"),
                ]:
                    if path in dense_group:
                        value = np.asarray(dense_group[path][()]).item()
                        dense_metadata[key] = float(value) if isinstance(value, (float, np.floating)) else int(value)

    if include_dense and dense_hdf5 is not None:
        dense_h5_path, dense_name = _find_system(dense_hdf5, name)
        with h5py.File(dense_h5_path, "r", libver="latest") as h5:
            dense_group = h5[dense_name]
            dense_source = _read_point_source(
                dense_group,
                source=NCI_SOURCE_LABELS["dense"],
                max_nci=max_dense_nci,
                rng=rng,
                prefer_reason_partition=True,
            )
            dense_metadata = {
                "location": f"{dense_h5_path}:{dense_name}",
                "schema_version": str(dense_group.attrs.get("schema_version", "")),
                "sampling_method": str(dense_group.attrs.get("sampling_method", "")),
                "points_total": int(dense_source["n"]),
                "nci_points_total": int(len(dense_source["nci_idx"])),
                "nci_points_shown": int(len(dense_source["nci_pick"])),
            }

    if dense_source is not None:
        nci_offset = len(nci_rows)
        dense_nci_rows, dense_scatter_rows, dense_rows_by_point = _build_nci_payload(
            nci_idx=dense_source["nci_idx"],
            nci_pick=dense_source["nci_pick"],
            rdg=dense_source["rdg"],
            dg=dense_source["dg"],
            sl2rho=dense_source["sl2rho"],
            lambda2=dense_source["lambda2"],
            reason=dense_source["reason"],
            partition=dense_source["partition"],
            source=dense_source["source"],
            nci_row_offset=nci_offset,
        )
        dense_sample_idx = dense_source["nci_idx"][dense_source["nci_pick"]] if len(dense_source["nci_pick"]) else np.zeros((0,), dtype=np.int64)
        dense_sample_idx = np.unique(dense_sample_idx).astype(np.int64)
        dense_point_rows = _build_points_payload(
            points=dense_source["points"],
            sample_idx=dense_sample_idx,
            region_id=dense_source["region_id"],
            rho=dense_source["rho"],
            rho_pro=dense_source["rho_pro"],
            rdg=dense_source["rdg"],
            grad=dense_source["grad"],
            nci_rows_by_point=dense_rows_by_point,
            source_id=dense_source["source_id"],
            pair=dense_source["pair"],
            point_source=dense_source["source"],
        )
        point_rows.extend(dense_point_rows)
        nci_rows.extend(dense_nci_rows)
        scatter_rows.extend(dense_scatter_rows)
        dense_grad_norm = np.linalg.norm(dense_source["grad"].astype(np.float64), axis=1)
        dense_rho_diff = dense_source["rho"].astype(np.float64) - dense_source["rho_pro"].astype(np.float64)
        scalar_stats.extend(
            [
                _scalar_summary("nci_dense_rho_au", "e/Bohr^3", dense_source["rho"]),
                _scalar_summary("nci_dense_rdg", "dimensionless", dense_source["rdg"]),
                _scalar_summary("nci_dense_|grad_rho|_au", "e/Bohr^4", dense_grad_norm),
                _scalar_summary("nci_dense_rho_minus_rho_pro_au", "e/Bohr^3", dense_rho_diff),
                _scalar_summary("nci_dense_delta_g_inter_au", "a.u.", dense_source["dg"]),
                _scalar_summary("nci_dense_lambda2_au", "a.u.", dense_source["lambda2"]),
                _scalar_summary("nci_dense_sign_lambda2_rho_au", "e/Bohr^3", dense_source["sl2rho"]),
            ]
        )
        metadata["nci_dense"] = dense_metadata

    def concat_arrays(chunks: list[np.ndarray]) -> np.ndarray:
        usable = [np.asarray(x).reshape((-1,)) for x in chunks if len(np.asarray(x).reshape((-1,))) > 0]
        return np.concatenate(usable, axis=0) if usable else np.zeros((0,), dtype=np.float32)

    all_rho = concat_arrays([base["rho"], dense_source["rho"] if dense_source is not None else np.zeros((0,), dtype=np.float32)])
    all_rho_pro = concat_arrays([base["rho_pro"], dense_source["rho_pro"] if dense_source is not None else np.zeros((0,), dtype=np.float32)])
    all_rdg = concat_arrays([base["rdg"], dense_source["rdg"] if dense_source is not None else np.zeros((0,), dtype=np.float32)])
    all_grad_norm = concat_arrays([
        np.linalg.norm(base["grad"].astype(np.float64), axis=1),
        np.linalg.norm(dense_source["grad"].astype(np.float64), axis=1) if dense_source is not None else np.zeros((0,), dtype=np.float32),
    ])
    all_rho_diff = all_rho.astype(np.float64) - all_rho_pro.astype(np.float64)
    all_dg = concat_arrays([base["dg"], dense_source["dg"] if dense_source is not None else np.zeros((0,), dtype=np.float32)])
    all_lambda2 = concat_arrays([base["lambda2"], dense_source["lambda2"] if dense_source is not None else np.zeros((0,), dtype=np.float32)])
    all_sl2rho = concat_arrays([base["sl2rho"], dense_source["sl2rho"] if dense_source is not None else np.zeros((0,), dtype=np.float32)])
    all_reason = concat_arrays([base["reason"], dense_source["reason"] if dense_source is not None else np.zeros((0,), dtype=np.uint8)]).astype(np.uint8)
    all_partition = concat_arrays([base["partition"], dense_source["partition"] if dense_source is not None else np.zeros((0,), dtype=np.uint8)]).astype(np.uint8)

    nci_by_source = {
        NCI_SOURCE_LABELS["base"]: int(len(base["nci_pick"])),
        NCI_SOURCE_LABELS["dense"]: int(len(dense_source["nci_pick"])) if dense_source is not None else 0,
    }
    nci_total_by_source = {
        NCI_SOURCE_LABELS["base"]: int(len(base["nci_idx"])),
        NCI_SOURCE_LABELS["dense"]: int(len(dense_source["nci_idx"])) if dense_source is not None else 0,
    }
    partition_counts = {
        NCI_PARTITION_NAMES.get(int(v), str(int(v))): int(np.sum(all_partition == v))
        for v in sorted(np.unique(all_partition).astype(int).tolist())
    }

    data = {
        "system": name,
        "metadata": metadata,
        "points": point_rows,
        "nci": nci_rows,
        "atoms": atoms,
        "bonds": bonds,
        "mmPoints": mm_points,
        "gradientArrows": gradient_arrows,
        "scatter": scatter_rows,
        "regionNames": region_names,
        "regionColors": {name: REGION_COLORS.get(name, "#64748b") for name in region_names},
        "elementColors": {str(k): v for k, v in ELEMENT_COLORS.items()},
        "selectionReasonLabels": _selection_reason_labels(all_reason),
        "nciSourceLabels": [NCI_SOURCE_LABELS["base"], NCI_SOURCE_LABELS["dense"]],
        "nciPartitionNames": {str(k): v for k, v in NCI_PARTITION_NAMES.items()},
        "nciPartitionDefinitions": {str(k): v for k, v in NCI_PARTITION_DEFINITIONS.items()},
        "ranges": {
            "rhoLog": _range(_safe_log10(all_rho), fallback=(-4.0, 0.0)),
            "gradLog": _range(_safe_log10(all_grad_norm), fallback=(-4.0, 0.0)),
            "rhoProLog": _range(_safe_log10(all_rho_pro), fallback=(-4.0, 0.0)),
            "rhoDiff": _range(all_rho_diff, fallback=(-1.0, 1.0), symmetric=True),
            "rdg": _range(all_rdg, fallback=(0.0, 1.0)),
            "sl2rho": _range(all_sl2rho, fallback=(-0.01, 0.01), symmetric=True),
            "deltaGLog": _range(_safe_log10(all_dg), fallback=(-8.0, -1.0)),
            "lambda2": _range(all_lambda2, fallback=(-0.01, 0.01), symmetric=True),
            "scatterX": _range(all_sl2rho, fallback=(-0.01, 0.01), symmetric=True),
            "scatterY": [0.0, max(float(rdg_max), 0.7 if dense_source is not None else 0.0, 1e-6)],
        },
        "nciCriteria": {
            "rhoMaxAu": rho_max,
            "rdgMax": rdg_max,
            "definition": f"rho<={rho_max:g} AND RDG<={rdg_max:g}",
        },
        "counts": {
            "qmAtoms": len(atoms),
            "qmBonds": len(bonds),
            "mmPointsTotal": mm_total,
            "mmPointsShown": mm_shown,
            "pointsTotal": int(base["n"] + (dense_source["n"] if dense_source is not None else 0)),
            "pointsShown": int(len(point_rows)),
            "basePointsTotal": int(base["n"]),
            "basePointsShown": int(len(sample_idx)),
            "densePointsTotal": int(dense_source["n"]) if dense_source is not None else 0,
            "densePointsShown": int(len(dense_source["nci_pick"])) if dense_source is not None else 0,
            "nciPoints": int(len(base["nci_idx"]) + (len(dense_source["nci_idx"]) if dense_source is not None else 0)),
            "shownNci": int(len(nci_rows)),
            "hessianRowsTotal": int(len(base["raw_nci_idx"]) + (len(dense_source["raw_nci_idx"]) if dense_source is not None else 0)),
            "nciBySource": nci_by_source,
            "nciTotalBySource": nci_total_by_source,
            "nciByPartition": partition_counts,
            "rhoRdgThresholdPoints": int(len(threshold_set)),
            "thresholdWithoutHessian": int(len(threshold_set - nci_point_set)),
            "hessianOutsideThreshold": int(len(nci_point_set - threshold_set)),
            "hessianMatchesThreshold": threshold_set == nci_point_set if len(threshold_set) or len(nci_point_set) else True,
            "gradientArrows": int(len(gradient_arrows)),
            "regionCounts": region_counts,
            "shownRegionCounts": shown_region_counts,
            "selectionReasonCounts": {
                SELECTION_REASON_LABELS.get(int(v), str(int(v))): int(np.sum(all_reason == v))
                for v in sorted(np.unique(all_reason).astype(int).tolist())
            },
        },
        "scalarStats": scalar_stats,
        "samplerStats": sampler_stats,
    }
    return name, data


def _region_rows(data: dict[str, Any]) -> str:
    region_counts = data["counts"]["regionCounts"]
    rows = []
    for name in data["regionNames"]:
        if name not in region_counts:
            continue
        color = html.escape(data["regionColors"].get(name, "#64748b"))
        rows.append(
            "<tr><td><span class='swatch' style='background:"
            + color
            + "'></span>"
            + html.escape(name)
            + "</td><td>"
            + f"{int(region_counts[name]):,}"
            + "</td></tr>"
        )
    return "\n".join(rows)


def _scalar_rows(data: dict[str, Any]) -> str:
    rows = []
    for item in data["scalarStats"]:
        rows.append(
            "<tr><td>"
            + html.escape(str(item["name"]))
            + "</td><td>"
            + _fmt(item.get("p05"))
            + "</td><td>"
            + _fmt(item.get("median"))
            + "</td><td>"
            + _fmt(item.get("p95"))
            + "</td><td>"
            + html.escape(str(item.get("unit", "")))
            + "</td></tr>"
        )
    return "\n".join(rows)


def render_html(system: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    title = html.escape(system)
    metadata_json = html.escape(json.dumps(data["metadata"], ensure_ascii=False, indent=2, allow_nan=False))
    sampler_json = html.escape(json.dumps(data["samplerStats"], ensure_ascii=False, indent=2, allow_nan=False))
    region_table = _region_rows(data)
    scalar_table = _scalar_rows(data)

    doc = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QMField HDF5 - __TITLE__</title>
<style>
  :root {
    color-scheme: light;
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: #f6f8fb;
    color: #111827;
  }
  * { box-sizing: border-box; }
  body { margin: 0; }
  header {
    min-height: 64px;
    padding: 14px 18px 12px;
    border-bottom: 1px solid #dbe3ee;
    background: #ffffff;
  }
  h1 { font-size: 18px; margin: 0 0 4px; font-weight: 680; letter-spacing: 0; }
  .subtitle { color: #4b5563; font-size: 13px; }
  .layout {
    display: grid;
    grid-template-columns: 372px minmax(0, 1fr);
    height: calc(100vh - 64px);
    min-height: 560px;
  }
  aside {
    overflow: auto;
    padding: 14px 16px 20px;
    border-right: 1px solid #dbe3ee;
    background: #ffffff;
  }
  main { position: relative; overflow: hidden; background: #e9eef5; }
  canvas { display: block; }
  #viewer { width: 100%; height: 100%; cursor: grab; }
  #viewer:active { cursor: grabbing; }
  .panel { margin-bottom: 16px; }
  .panel h2 {
    margin: 0 0 8px;
    color: #334155;
    font-size: 13px;
    font-weight: 690;
  }
  label {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 7px 0;
    color: #1f2937;
    font-size: 13px;
  }
  input[type="checkbox"] { width: 15px; height: 15px; }
  input[type="number"], select {
    width: 100%;
    min-height: 30px;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 4px 8px;
    background: #ffffff;
    color: #111827;
    font: inherit;
    font-size: 13px;
  }
  input[type="range"] { width: 100%; }
  .row2 {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    gap: 8px;
  }
  .swatch {
    display: inline-block;
    flex: 0 0 auto;
    width: 11px;
    height: 11px;
    border: 1px solid rgba(15, 23, 42, 0.18);
    border-radius: 2px;
    vertical-align: -1px;
    margin-right: 6px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  td, th {
    text-align: left;
    border-bottom: 1px solid #e2e8f0;
    padding: 5px 4px;
    vertical-align: top;
  }
  th { color: #475569; font-weight: 680; }
  pre {
    max-height: 220px;
    overflow: auto;
    padding: 10px;
    border-radius: 6px;
    background: #111827;
    color: #dbeafe;
    font-size: 11px;
    line-height: 1.35;
  }
  .legend {
    min-height: 28px;
    color: #334155;
    font-size: 12px;
    line-height: 1.45;
  }
  .gradient {
    width: 100%;
    height: 12px;
    margin: 4px 0;
    border: 1px solid rgba(15, 23, 42, 0.14);
    border-radius: 2px;
  }
  .legend-row {
    display: flex;
    justify-content: space-between;
    gap: 8px;
  }
  .metric {
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 8px;
    color: #334155;
    font-size: 12px;
    line-height: 1.55;
  }
  .hoverbox {
    position: absolute;
    left: 14px;
    bottom: 12px;
    max-width: min(420px, calc(100% - 28px));
    padding: 8px 10px;
    border: 1px solid rgba(148, 163, 184, 0.65);
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.9);
    color: #1f2937;
    font-size: 12px;
    line-height: 1.42;
    pointer-events: none;
  }
  #scatter {
    width: 100%;
    height: 170px;
    border: 1px solid #dbe3ee;
    border-radius: 6px;
    background: #f8fafc;
  }
  code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.96em; }
  @media (max-width: 860px) {
    .layout { grid-template-columns: 1fr; height: auto; }
    aside {
      border-right: 0;
      border-bottom: 1px solid #dbe3ee;
      max-height: 48vh;
    }
    main { height: 64vh; min-height: 420px; }
  }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <div class="subtitle">QMField HDF5 electronic-structure point cloud</div>
</header>
<div class="layout">
  <aside>
    <div class="panel">
      <h2>View</h2>
      <label>
        <span style="min-width:70px">Mode</span>
        <select id="modeSelect">
          <option value="sl2rho" selected>NCI/Hessian sign(lambda2)rho</option>
          <option value="region">Region</option>
          <option value="rho">log10 rho</option>
          <option value="rdg">RDG</option>
          <option value="grad">log10 |grad rho|</option>
          <option value="rhoPro">log10 rho_pro</option>
          <option value="rhoDiff">rho - rho_pro</option>
          <option value="deltaG">NCI/Hessian log10 delta_g_inter</option>
          <option value="lambda2">NCI/Hessian lambda2</option>
        </select>
      </label>
      <label><input type="checkbox" id="showAtoms" checked> QM atoms</label>
      <label><input type="checkbox" id="showBonds" checked> QM bonds</label>
      <label><input type="checkbox" id="showMM"> MM point charges</label>
      <label><input type="checkbox" id="showNciOnly"> NCI/Hessian region only</label>
      <label><input type="checkbox" id="showBaseSource" checked> nci-base / base points</label>
      <label><input type="checkbox" id="showDenseSource" checked> nci-dense points</label>
      <label><input type="checkbox" id="showCanonical" checked> Canonical NCI</label>
      <label><input type="checkbox" id="showExtended" checked> Extended NCI</label>
      <label><input type="checkbox" id="showBoundary" checked> Boundary NCI</label>
      <label><input type="checkbox" id="showGradientArrows"> gradient directions</label>
      <label><input type="checkbox" id="applyRdgFilter"> rho/RDG threshold filter</label>
      <div class="row2">
        <label style="display:block">rho max
          <input type="number" id="rhoCutoff" min="0" step="0.01">
        </label>
        <label style="display:block">RDG max
          <input type="number" id="rdgCutoff" min="0" step="0.05">
        </label>
      </div>
      <label style="display:block">sample point size <code id="pointSizeValue">1.5</code>
        <input type="range" id="pointSize" min="0.4" max="6.0" step="0.1" value="1.5">
      </label>
    </div>
    <div class="panel">
      <h2>Regions</h2>
      <div id="regionControls"></div>
      <table>
        <thead><tr><th>region</th><th>points</th></tr></thead>
        <tbody>__REGION_TABLE__</tbody>
      </table>
    </div>
    <div class="panel">
      <h2>Legend</h2>
      <div id="legend" class="legend"></div>
    </div>
    <div class="panel">
      <h2>NCI/Hessian Criteria</h2>
      <div class="metric" id="nciCriteria"></div>
    </div>
    <div class="panel">
      <h2>RDG vs sign(lambda2)rho</h2>
      <canvas id="scatter"></canvas>
    </div>
    <div class="panel">
      <h2>Counts</h2>
      <div id="counts" class="metric"></div>
    </div>
    <div class="panel">
      <h2>Scalar Summary</h2>
      <table>
        <thead><tr><th>name</th><th>p05</th><th>median</th><th>p95</th><th>unit</th></tr></thead>
        <tbody>__SCALAR_TABLE__</tbody>
      </table>
    </div>
    <div class="panel">
      <h2>Metadata</h2>
      <pre>__METADATA_JSON__</pre>
    </div>
    <div class="panel">
      <h2>Sampler Stats</h2>
      <pre>__SAMPLER_JSON__</pre>
    </div>
  </aside>
  <main>
    <canvas id="viewer"></canvas>
    <div id="hoverInfo" class="hoverbox"></div>
  </main>
</div>
<script>
const DATA = __PAYLOAD__;
const P_X = 0, P_Y = 1, P_Z = 2, P_REGION = 3, P_NCI = 4, P_LOG_RHO = 5;
const P_RDG = 6, P_LOG_GRAD = 7, P_LOG_RHO_PRO = 8, P_RHO_DIFF = 9;
const P_SOURCE = 10, P_PAIR0 = 11, P_PAIR1 = 12, P_INDEX = 13, P_KIND = 14;
const N_POINT = 0, N_DG = 1, N_LOG_DG = 2, N_SL2RHO = 3, N_LAMBDA2 = 4, N_REASON = 5;
const N_SOURCE = 6, N_PARTITION = 7;

const canvas = document.getElementById('viewer');
const ctx = canvas.getContext('2d');
const scatterCanvas = document.getElementById('scatter');
const scatterCtx = scatterCanvas.getContext('2d');
const modeSelect = document.getElementById('modeSelect');
const legend = document.getElementById('legend');
const hoverInfo = document.getElementById('hoverInfo');
const regionControls = document.getElementById('regionControls');
const showRegion = {};

function hasNumber(x) {
  return typeof x === 'number' && Number.isFinite(x);
}

function esc(x) {
  return String(x).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

for (let i = 0; i < DATA.regionNames.length; i++) {
  const name = DATA.regionNames[i];
  showRegion[i] = true;
  const label = document.createElement('label');
  const cb = document.createElement('input');
  cb.type = 'checkbox';
  cb.checked = true;
  cb.addEventListener('change', () => { showRegion[i] = cb.checked; draw(); });
  const sw = document.createElement('span');
  sw.className = 'swatch';
  sw.style.background = DATA.regionColors[name] || '#64748b';
  label.appendChild(cb);
  label.appendChild(sw);
  label.appendChild(document.createTextNode(name));
  regionControls.appendChild(label);
}

document.getElementById('rhoCutoff').value = Number(DATA.nciCriteria.rhoMaxAu || 0.10).toFixed(2);
document.getElementById('rdgCutoff').value = Number(DATA.nciCriteria.rdgMax || 0.50).toFixed(2);
for (const id of [
  'showAtoms', 'showBonds', 'showMM', 'showNciOnly', 'showBaseSource', 'showDenseSource',
  'showCanonical', 'showExtended', 'showBoundary', 'showGradientArrows', 'applyRdgFilter'
]) {
  document.getElementById(id).addEventListener('change', draw);
}
document.getElementById('pointSize').addEventListener('input', () => {
  document.getElementById('pointSizeValue').textContent = Number(document.getElementById('pointSize').value || 1.5).toFixed(1);
  draw();
});
document.getElementById('rhoCutoff').addEventListener('input', draw);
document.getElementById('rdgCutoff').addEventListener('input', draw);
modeSelect.addEventListener('change', draw);

document.getElementById('counts').innerHTML = [
  ['QM atoms', DATA.counts.qmAtoms],
  ['QM bonds', DATA.counts.qmBonds],
  ['MM charges shown', `${DATA.counts.mmPointsShown} / ${DATA.counts.mmPointsTotal}`],
  ['points shown', `${DATA.counts.pointsShown} / ${DATA.counts.pointsTotal}`],
  ['base points shown', `${DATA.counts.basePointsShown} / ${DATA.counts.basePointsTotal}`],
  ['dense points shown', `${DATA.counts.densePointsShown} / ${DATA.counts.densePointsTotal}`],
  ['NCI/Hessian rows shown', `${DATA.counts.shownNci} / ${DATA.counts.nciPoints}`],
  ['nci-base shown', `${(DATA.counts.nciBySource || {})['nci-base'] || 0} / ${(DATA.counts.nciTotalBySource || {})['nci-base'] || 0}`],
  ['nci-dense shown', `${(DATA.counts.nciBySource || {})['nci-dense'] || 0} / ${(DATA.counts.nciTotalBySource || {})['nci-dense'] || 0}`],
  ['NCI partitions', Object.entries(DATA.counts.nciByPartition || {}).map(([k, v]) => `${k}:${v}`).join(' ') || 'n/a'],
  ['Hessian rows in HDF5', DATA.counts.hessianRowsTotal],
  ['rho/RDG threshold points', DATA.counts.rhoRdgThresholdPoints],
  ['threshold without Hessian', DATA.counts.thresholdWithoutHessian],
  ['Hessian outside threshold', DATA.counts.hessianOutsideThreshold],
  ['gradient arrows', DATA.counts.gradientArrows],
].map(([k, v]) => `<div>${esc(k)}</div><div><code>${esc(v)}</code></div>`).join('');

document.getElementById('nciCriteria').innerHTML = [
  ['definition', DATA.nciCriteria.definition],
  ['HDF5 matches threshold', DATA.counts.hessianMatchesThreshold ? 'yes' : 'no'],
  ['color', 'blue: negative, green: near zero, red: positive'],
].map(([k, v]) => `<div>${esc(k)}</div><div><code>${esc(v)}</code></div>`).join('');

let width = 0, height = 0;
let rotX = -0.55, rotY = 0.72, zoom = 1.0;
let dragging = false, lastX = 0, lastY = 0;
let lastMouse = null;
let drawCache = [];

const coords = [];
for (const p of DATA.points || []) coords.push([p[P_X], p[P_Y], p[P_Z]]);
for (const a of DATA.atoms || []) coords.push([a[0], a[1], a[2]]);
for (const m of DATA.mmPoints || []) coords.push([m[0], m[1], m[2]]);
let minV = [Infinity, Infinity, Infinity], maxV = [-Infinity, -Infinity, -Infinity];
for (const p of coords) {
  for (let k = 0; k < 3; k++) {
    if (!hasNumber(p[k])) continue;
    minV[k] = Math.min(minV[k], p[k]);
    maxV[k] = Math.max(maxV[k], p[k]);
  }
}
if (!coords.length || !Number.isFinite(minV[0])) {
  minV = [-1, -1, -1];
  maxV = [1, 1, 1];
}
const center = minV.map((v, k) => 0.5 * (v + maxV[k]));
const extent = Math.max(...maxV.map((v, k) => Math.max(1e-3, v - minV[k])));

function resizeCanvas(c, context) {
  const rect = c.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(240, Math.floor(rect.width));
  const h = Math.max(160, Math.floor(rect.height));
  c.width = Math.floor(w * dpr);
  c.height = Math.floor(h * dpr);
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [w, h];
}

function resize() {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  width = Math.max(320, Math.floor(rect.width));
  height = Math.max(320, Math.floor(rect.height));
  canvas.width = Math.floor(width * dpr);
  canvas.height = Math.floor(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}
window.addEventListener('resize', resize);

function transform(x, y, z) {
  x -= center[0]; y -= center[1]; z -= center[2];
  const cy = Math.cos(rotY), sy = Math.sin(rotY);
  const cx = Math.cos(rotX), sx = Math.sin(rotX);
  let x1 = cy * x + sy * z;
  let z1 = -sy * x + cy * z;
  let y1 = cx * y - sx * z1;
  let z2 = sx * y + cx * z1;
  const s = zoom * Math.min(width, height) / (extent * 1.55);
  return [width * 0.5 + x1 * s, height * 0.5 - y1 * s, z2];
}

function clamp01(x) { return Math.max(0, Math.min(1, x)); }
function hexToRgb(hex) {
  const v = hex.replace('#', '');
  return [parseInt(v.slice(0, 2), 16), parseInt(v.slice(2, 4), 16), parseInt(v.slice(4, 6), 16)];
}
function rgbToCss(rgb, alpha = 1) {
  return `rgba(${Math.round(rgb[0])},${Math.round(rgb[1])},${Math.round(rgb[2])},${alpha})`;
}
function lerpColor(a, b, t) {
  const ca = hexToRgb(a), cb = hexToRgb(b);
  return [
    ca[0] + (cb[0] - ca[0]) * t,
    ca[1] + (cb[1] - ca[1]) * t,
    ca[2] + (cb[2] - ca[2]) * t,
  ];
}
function multiColor(value, range, palette) {
  if (!hasNumber(value)) return 'rgba(100,116,139,0.36)';
  const t = clamp01((value - range[0]) / Math.max(1e-12, range[1] - range[0]));
  const x = t * (palette.length - 1);
  const i = Math.min(palette.length - 2, Math.max(0, Math.floor(x)));
  return rgbToCss(lerpColor(palette[i], palette[i + 1], x - i), 0.78);
}
function divergingColor(value, range, neg = '#2563eb', mid = '#f8fafc', pos = '#dc2626', alpha = 0.80) {
  if (!hasNumber(value)) return 'rgba(100,116,139,0.36)';
  const lo = range[0], hi = range[1];
  if (value < 0) {
    const t = clamp01((value - lo) / Math.max(1e-12, 0 - lo));
    return rgbToCss(lerpColor(neg, mid, t), alpha);
  }
  const t = clamp01(value / Math.max(1e-12, hi));
  return rgbToCss(lerpColor(mid, pos, t), alpha);
}
function nciColor(value) {
  if (!hasNumber(value)) return 'rgba(100,116,139,0.36)';
  if (value < 0) {
    const t = clamp01(value / Math.min(-1e-12, DATA.ranges.sl2rho[0]));
    return rgbToCss(lerpColor('#22c55e', '#2563eb', t), 0.84);
  }
  const t = clamp01(value / Math.max(1e-12, DATA.ranges.sl2rho[1]));
  return rgbToCss(lerpColor('#22c55e', '#dc2626', t), 0.84);
}

function sourceVisible(source) {
  if (source === 'nci-dense') return document.getElementById('showDenseSource').checked;
  return document.getElementById('showBaseSource').checked;
}

function partitionVisible(partition) {
  const p = Number(partition || 0);
  if (p === 1) return document.getElementById('showCanonical').checked;
  if (p === 2) return document.getElementById('showExtended').checked;
  if (p === 3) return document.getElementById('showBoundary').checked;
  return true;
}

function modeNeedsNci(mode) {
  return mode === 'sl2rho' || mode === 'deltaG' || mode === 'lambda2';
}

function passesFilters(p, mode) {
  if (!sourceVisible(p[P_KIND])) return false;
  if (!showRegion[p[P_REGION]]) return false;
  const nciRow = p[P_NCI];
  if (document.getElementById('showNciOnly').checked && nciRow < 0) return false;
  if (modeNeedsNci(mode) && nciRow < 0) return false;
  if (nciRow >= 0) {
    const nci = DATA.nci[nciRow];
    if (nci && !partitionVisible(nci[N_PARTITION])) return false;
  }
  if (document.getElementById('applyRdgFilter').checked) {
    const rhoCut = Number(document.getElementById('rhoCutoff').value || 0);
    const rdgCut = Number(document.getElementById('rdgCutoff').value || 0);
    if (!hasNumber(p[P_LOG_RHO]) || !hasNumber(p[P_RDG])) return false;
    if (Math.pow(10, p[P_LOG_RHO]) > rhoCut || p[P_RDG] > rdgCut) return false;
  }
  return true;
}

function pointColor(p, mode) {
  if (mode === 'region') {
    const name = DATA.regionNames[p[P_REGION]];
    return DATA.regionColors[name] || '#64748b';
  }
  if (mode === 'rho') return multiColor(p[P_LOG_RHO], DATA.ranges.rhoLog, ['#27316b', '#1e88a8', '#37a86b', '#e7c84b', '#d9483b']);
  if (mode === 'rdg') return multiColor(p[P_RDG], DATA.ranges.rdg, ['#20366f', '#2b8cbe', '#55a868', '#f2cc59', '#d9483b']);
  if (mode === 'grad') return multiColor(p[P_LOG_GRAD], DATA.ranges.gradLog, ['#1f2937', '#277da1', '#43aa8b', '#f9c74f', '#c2410c']);
  if (mode === 'rhoPro') return multiColor(p[P_LOG_RHO_PRO], DATA.ranges.rhoProLog, ['#27316b', '#1e88a8', '#37a86b', '#e7c84b', '#d9483b']);
  if (mode === 'rhoDiff') return divergingColor(p[P_RHO_DIFF], DATA.ranges.rhoDiff, '#0f766e', '#f8fafc', '#ea580c', 0.82);
  const nci = DATA.nci[p[P_NCI]];
  if (!nci) return 'rgba(100,116,139,0.36)';
  if (mode === 'sl2rho') return nciColor(nci[N_SL2RHO]);
  if (mode === 'deltaG') return multiColor(nci[N_LOG_DG], DATA.ranges.deltaGLog, ['#f0fdf4', '#86efac', '#facc15', '#f97316', '#b91c1c']);
  if (mode === 'lambda2') return divergingColor(nci[N_LAMBDA2], DATA.ranges.lambda2, '#2563eb', '#f8fafc', '#dc2626', 0.82);
  return '#64748b';
}

function updateLegend(mode) {
  if (mode === 'region') {
    legend.innerHTML = DATA.regionNames.map(name => {
      const c = DATA.regionColors[name] || '#64748b';
      return `<div><span class="swatch" style="background:${c}"></span>${esc(name)}</div>`;
    }).join('');
    return;
  }
  const legends = {
    rho: ['log10 rho', DATA.ranges.rhoLog, 'linear-gradient(90deg,#27316b,#1e88a8,#37a86b,#e7c84b,#d9483b)'],
    rdg: ['RDG', DATA.ranges.rdg, 'linear-gradient(90deg,#20366f,#2b8cbe,#55a868,#f2cc59,#d9483b)'],
    grad: ['log10 |grad rho|', DATA.ranges.gradLog, 'linear-gradient(90deg,#1f2937,#277da1,#43aa8b,#f9c74f,#c2410c)'],
    rhoPro: ['log10 rho_pro', DATA.ranges.rhoProLog, 'linear-gradient(90deg,#27316b,#1e88a8,#37a86b,#e7c84b,#d9483b)'],
    rhoDiff: ['rho - rho_pro', DATA.ranges.rhoDiff, 'linear-gradient(90deg,#0f766e,#f8fafc,#ea580c)'],
    sl2rho: ['sign(lambda2)rho', DATA.ranges.sl2rho, 'linear-gradient(90deg,#2563eb,#22c55e,#dc2626)'],
    deltaG: ['log10 delta_g_inter', DATA.ranges.deltaGLog, 'linear-gradient(90deg,#f0fdf4,#86efac,#facc15,#f97316,#b91c1c)'],
    lambda2: ['lambda2', DATA.ranges.lambda2, 'linear-gradient(90deg,#2563eb,#f8fafc,#dc2626)'],
  };
  const item = legends[mode] || legends.sl2rho;
  legend.innerHTML = `<div>${esc(item[0])}</div><div class="gradient" style="background:${item[2]}"></div>` +
    `<div class="legend-row"><code>${Number(item[1][0]).toPrecision(4)}</code><code>${Number(item[1][1]).toPrecision(4)}</code></div>`;
}

function atomRadius(z) {
  if (z === 1) return 3.0;
  if (z === 6) return 4.2;
  if (z === 7 || z === 8) return 4.6;
  if (z >= 15) return 5.4;
  return 4.0;
}

function drawBonds() {
  ctx.lineWidth = 1.0;
  ctx.strokeStyle = 'rgba(51,65,85,0.42)';
  for (const b of DATA.bonds || []) {
    const a0 = DATA.atoms[b[0]], a1 = DATA.atoms[b[1]];
    if (!a0 || !a1) continue;
    const p0 = transform(a0[0], a0[1], a0[2]);
    const p1 = transform(a1[0], a1[1], a1[2]);
    ctx.beginPath();
    ctx.moveTo(p0[0], p0[1]);
    ctx.lineTo(p1[0], p1[1]);
    ctx.stroke();
  }
}

function drawMM() {
  const drawList = [];
  for (const m of DATA.mmPoints || []) {
    const pp = transform(m[0], m[1], m[2]);
    drawList.push([pp[2], pp[0], pp[1], m[3], m[4]]);
  }
  drawList.sort((a, b) => a[0] - b[0]);
  for (const m of drawList) {
    const q = m[3] || 0;
    ctx.fillStyle = m[4] ? 'rgba(100,116,139,0.24)' : (q >= 0 ? 'rgba(220,38,38,0.28)' : 'rgba(37,99,235,0.28)');
    ctx.beginPath();
    ctx.arc(m[1], m[2], 1.25 + Math.min(1.2, Math.abs(q)), 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawGradientArrows() {
  ctx.lineWidth = 1.0;
  ctx.strokeStyle = 'rgba(15,23,42,0.38)';
  const arrowLen = extent * 0.012;
  for (const a of DATA.gradientArrows || []) {
    const p0 = transform(a[0], a[1], a[2]);
    const p1 = transform(a[0] + a[3] * arrowLen, a[1] + a[4] * arrowLen, a[2] + a[5] * arrowLen);
    ctx.beginPath();
    ctx.moveTo(p0[0], p0[1]);
    ctx.lineTo(p1[0], p1[1]);
    ctx.stroke();
  }
}

function drawAtoms() {
  const atomDraw = [];
  for (let i = 0; i < (DATA.atoms || []).length; i++) {
    const a = DATA.atoms[i];
    const pp = transform(a[0], a[1], a[2]);
    atomDraw.push([pp[2], pp[0], pp[1], a[3], a[4], a[5], a[6]]);
  }
  atomDraw.sort((a, b) => a[0] - b[0]);
  for (const a of atomDraw) {
    ctx.fillStyle = DATA.elementColors[String(a[3])] || '#64748b';
    ctx.strokeStyle = a[6] ? 'rgba(15,23,42,0.95)' : (a[5] === 0 ? 'rgba(34,197,94,0.95)' : 'rgba(255,255,255,0.88)');
    ctx.lineWidth = a[6] ? 1.7 : 1.0;
    ctx.beginPath();
    ctx.arc(a[1], a[2], atomRadius(a[3]), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
}

function drawScatter() {
  const [w, h] = resizeCanvas(scatterCanvas, scatterCtx);
  scatterCtx.clearRect(0, 0, w, h);
  scatterCtx.fillStyle = '#f8fafc';
  scatterCtx.fillRect(0, 0, w, h);
  const padL = 38, padR = 12, padT = 12, padB = 26;
  const xRange = DATA.ranges.scatterX;
  const yRange = DATA.ranges.scatterY;
  function sx(x) { return padL + (x - xRange[0]) / Math.max(1e-12, xRange[1] - xRange[0]) * (w - padL - padR); }
  function sy(y) { return h - padB - (y - yRange[0]) / Math.max(1e-12, yRange[1] - yRange[0]) * (h - padT - padB); }
  scatterCtx.strokeStyle = '#cbd5e1';
  scatterCtx.lineWidth = 1;
  scatterCtx.beginPath();
  scatterCtx.moveTo(padL, padT);
  scatterCtx.lineTo(padL, h - padB);
  scatterCtx.lineTo(w - padR, h - padB);
  scatterCtx.stroke();
  const x0 = sx(0);
  if (x0 >= padL && x0 <= w - padR) {
    scatterCtx.strokeStyle = 'rgba(100,116,139,0.35)';
    scatterCtx.beginPath();
    scatterCtx.moveTo(x0, padT);
    scatterCtx.lineTo(x0, h - padB);
    scatterCtx.stroke();
  }
  for (const r of DATA.scatter || []) {
    if (!hasNumber(r[0]) || !hasNumber(r[1])) continue;
    if (!sourceVisible(r[4]) || !partitionVisible(r[5])) continue;
    const x = sx(r[0]), y = sy(r[1]);
    if (x < padL || x > w - padR || y < padT || y > h - padB) continue;
    scatterCtx.fillStyle = nciColor(r[0]);
    scatterCtx.beginPath();
    scatterCtx.arc(x, y, r[4] === 'nci-dense' ? 1.35 : 1.9, 0, Math.PI * 2);
    scatterCtx.fill();
  }
  scatterCtx.fillStyle = '#475569';
  scatterCtx.font = '11px system-ui, sans-serif';
  scatterCtx.fillText('sign(lambda2)rho', padL, h - 7);
  scatterCtx.save();
  scatterCtx.translate(12, h - padB);
  scatterCtx.rotate(-Math.PI / 2);
  scatterCtx.fillText('RDG', 0, 0);
  scatterCtx.restore();
}

function draw() {
  if (!width || !height) return;
  const mode = modeSelect.value;
  updateLegend(mode);
  drawScatter();
  drawCache = [];
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#e9eef5';
  ctx.fillRect(0, 0, width, height);

  if (document.getElementById('showBonds').checked) drawBonds();
  if (document.getElementById('showMM').checked) drawMM();
  if (document.getElementById('showGradientArrows').checked) drawGradientArrows();

  const baseSize = Number(document.getElementById('pointSize').value || 1.5);
  const pointDraw = [];
  for (const p of DATA.points || []) {
    if (!passesFilters(p, mode)) continue;
    const pp = transform(p[P_X], p[P_Y], p[P_Z]);
    pointDraw.push([pp[2], pp[0], pp[1], p, pointColor(p, mode)]);
  }
  pointDraw.sort((a, b) => a[0] - b[0]);
  for (const item of pointDraw) {
    const p = item[3];
    const region = DATA.regionNames[p[P_REGION]];
    const radius = baseSize + (p[P_NCI] >= 0 ? 0.35 : 0) + (p[P_KIND] === 'nci-dense' ? 0.45 : 0) + (region === 'contact_nci' ? 0.25 : 0);
    ctx.fillStyle = item[4];
    ctx.beginPath();
    ctx.arc(item[1], item[2], radius, 0, Math.PI * 2);
    ctx.fill();
    drawCache.push([item[1], item[2], p]);
  }

  if (document.getElementById('showAtoms').checked) drawAtoms();
  if (lastMouse) updateHover(lastMouse[0], lastMouse[1]);
}

function formatSci(x) {
  if (!hasNumber(x)) return 'n/a';
  if (Math.abs(x) >= 1e3 || (Math.abs(x) < 1e-3 && x !== 0)) return x.toExponential(3);
  return x.toPrecision(4);
}

function updateHover(x, y) {
  let best = null;
  let bestD2 = 10 * 10;
  for (let i = drawCache.length - 1; i >= 0; i--) {
    const d = drawCache[i];
    const dx = d[0] - x, dy = d[1] - y;
    const d2 = dx * dx + dy * dy;
    if (d2 < bestD2) {
      bestD2 = d2;
      best = d[2];
    }
  }
  if (!best) {
    hoverInfo.innerHTML = `<strong>${esc(DATA.system)}</strong><br>visible points: <code>${drawCache.length}</code>`;
    return;
  }
  const rho = hasNumber(best[P_LOG_RHO]) ? Math.pow(10, best[P_LOG_RHO]) : null;
  const grad = hasNumber(best[P_LOG_GRAD]) ? Math.pow(10, best[P_LOG_GRAD]) : null;
  const rhoPro = hasNumber(best[P_LOG_RHO_PRO]) ? Math.pow(10, best[P_LOG_RHO_PRO]) : null;
  let lines = [
    `<strong>point ${esc(best[P_INDEX])}</strong>`,
    `source: <code>${esc(best[P_KIND] || 'nci-base')}</code>`,
    `region: <code>${esc(DATA.regionNames[best[P_REGION]] || best[P_REGION])}</code>`,
    `xyz: <code>${esc(best[P_X])}, ${esc(best[P_Y])}, ${esc(best[P_Z])}</code> A`,
    `rho: <code>${formatSci(rho)}</code> e/Bohr^3`,
    `rho_pro: <code>${formatSci(rhoPro)}</code> e/Bohr^3`,
    `RDG: <code>${formatSci(best[P_RDG])}</code>`,
    `|grad rho|: <code>${formatSci(grad)}</code> e/Bohr^4`,
  ];
  if (best[P_PAIR0] >= 0 && best[P_PAIR1] >= 0) {
    lines.push(`component pair: <code>${best[P_PAIR0]}-${best[P_PAIR1]}</code>`);
  }
  if (best[P_NCI] >= 0) {
    const n = DATA.nci[best[P_NCI]];
    const reason = DATA.selectionReasonLabels[String(n[N_REASON])] || String(n[N_REASON]);
    const part = (DATA.nciPartitionNames || {})[String(n[N_PARTITION])] || String(n[N_PARTITION]);
    lines.push(`delta_g_inter: <code>${formatSci(n[N_DG])}</code>`);
    lines.push(`lambda2: <code>${formatSci(n[N_LAMBDA2])}</code>`);
    lines.push(`sign(lambda2)rho: <code>${formatSci(n[N_SL2RHO])}</code>`);
    lines.push(`NCI partition: <code>${esc(part)}</code>`);
    lines.push(`NCI reason: <code>${esc(reason)}</code>`);
  }
  hoverInfo.innerHTML = lines.join('<br>');
}

canvas.addEventListener('mousedown', e => {
  dragging = true; lastX = e.clientX; lastY = e.clientY;
});
window.addEventListener('mouseup', () => { dragging = false; });
window.addEventListener('mousemove', e => {
  const rect = canvas.getBoundingClientRect();
  lastMouse = [e.clientX - rect.left, e.clientY - rect.top];
  if (dragging) {
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    rotY += dx * 0.008;
    rotX += dy * 0.008;
    draw();
  } else {
    updateHover(lastMouse[0], lastMouse[1]);
  }
});
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  zoom *= Math.exp(-e.deltaY * 0.001);
  zoom = Math.max(0.25, Math.min(8.0, zoom));
  draw();
}, { passive: false });

resize();
</script>
</body>
</html>
"""
    return (
        doc.replace("__TITLE__", title)
        .replace("__REGION_TABLE__", region_table)
        .replace("__SCALAR_TABLE__", scalar_table)
        .replace("__METADATA_JSON__", metadata_json)
        .replace("__SAMPLER_JSON__", sampler_json)
        .replace("__PAYLOAD__", payload)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="导出 QMField HDF5 体系 HTML 可视化。")
    parser.add_argument("--hdf5", type=Path, required=True, help="QMField HDF5 shard 文件或目录。")
    parser.add_argument("--system", default=None, help="体系名；不填时使用第一个 complete=True 体系。")
    parser.add_argument("--out_dir", type=Path, default=Path("reports/qmfield_hdf5_visualization"))
    parser.add_argument("--max_points", type=int, default=30000, help="主点云最多展示的采样点数；<=0 表示不限制。")
    parser.add_argument("--max_nci", type=int, default=5000, help="NCI/Hessian rows 最多展示数；<=0 表示不限制。")
    parser.add_argument("--max_dense_nci", type=int, default=12000, help="NCI-dense rows 最多展示数；<=0 表示不限制。")
    parser.add_argument("--max_mm_points", type=int, default=8000, help="MM point charges 最多展示数；<=0 表示不限制。")
    parser.add_argument("--max_gradient_arrows", type=int, default=600)
    parser.add_argument("--no_dense", action="store_true", help="不读取 in-place nci_dense 扩展。")
    parser.add_argument("--dense_hdf5", "--dense_h5", dest="dense_hdf5", type=Path, default=None, help="兼容旧版独立 NCI-dense HDF5 文件或目录。")
    parser.add_argument("--seed", type=int, default=20260613)
    args = parser.parse_args()

    system, data = read_system(
        args.hdf5,
        args.system,
        args.max_points,
        args.max_nci,
        args.max_dense_nci,
        args.max_mm_points,
        args.max_gradient_arrows,
        args.seed,
        include_dense=not args.no_dense,
        dense_hdf5=args.dense_hdf5,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{system}_qmfield.html"
    out_path.write_text(render_html(system, data), encoding="utf-8")
    print(f"[visualize] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
