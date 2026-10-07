#!/usr/bin/env python3
"""QMField NCI HDF5 可视化脚本。

直接读取已经固化在 HDF5 文件中的 NCI 点，生成一个自包含 Plotly HTML：

  1. 显示基础 QMField 的 nci-base 点和二次增强采样的 nci-dense 点。
  2. HTML 内可独立开关 nci-base、nci-dense、Canonical、Extended、Boundary。
  3. 使用 ``sign(lambda2) * rho`` 着色，蓝色偏吸引，绿色接近零，红色偏排斥。
  4. 按 NCI 分区拆分 trace：
       Canonical: rho <= 0.05 且 RDG <= 0.50
       Extended : 0.05 < rho <= 0.10 且 RDG <= 0.50
       Boundary : rho <= 0.12 且 RDG <= 0.70 的边界补充区域
  5. hover 面板显示 source、partition、point_index、xyz、rho、RDG、
     lambda2、sign(lambda2)*rho、delta_g_inter、grad_norm、region_id 和 contact_pair。

基本用法：

  python deepdft_dataset/visualize_nci_hdf5.py \
    --base_h5 /home/hk/project/QMField_hdf5 \
    --dense_h5 reports/nci_dense_param_sweep_3000/out_mid_o2_v005/qmfield_nci_dense_001.h5 \
    --system_id 1a7t_61_221_complex \
    --out_dir reports/nci_hdf5_visualization
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


PARTITION_NAMES = {
    0: "Unknown",
    1: "Canonical",
    2: "Extended",
    3: "Boundary",
}

PARTITION_DEFINITIONS = {
    1: "rho <= 0.05 and RDG <= 0.50",
    2: "0.05 < rho <= 0.10 and RDG <= 0.50",
    3: "rho <= 0.12 and RDG <= 0.70, excluding Canonical/Extended",
    0: "does not match the NCI partition rules",
}

PARTITION_ORDER = [1, 2, 3, 0]

PARTITION_BADGE_COLORS = {
    1: "#2563eb",
    2: "#0f766e",
    3: "#f97316",
    0: "#64748b",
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

SL2RHO_COLORSCALE = [
    [0.0, "#2563eb"],
    [0.5, "#22c55e"],
    [1.0, "#dc2626"],
]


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


def _hdf5_files(path_or_dir: str | Path) -> list[Path]:
    root = Path(path_or_dir)
    if root.is_dir():
        return sorted(root.glob("*.h5")) + sorted(root.glob("*.hdf5"))
    return [root]


def _find_system(h5_path_or_dir: str | Path, system_id: str) -> tuple[Path, str]:
    root = Path(h5_path_or_dir)
    for path in _hdf5_files(root):
        try:
            with h5py.File(path, "r", libver="latest") as h5:
                if system_id in h5 and isinstance(h5[system_id], h5py.Group):
                    if bool(h5[system_id].attrs.get("complete", False)):
                        return path, system_id
        except OSError:
            continue
    raise FileNotFoundError(f"Cannot find complete system {system_id!r} in {root}")


def _first_complete_system(h5_path_or_dir: str | Path) -> str:
    root = Path(h5_path_or_dir)
    for path in _hdf5_files(root):
        try:
            with h5py.File(path, "r", libver="latest") as h5:
                for key in sorted(h5.keys()):
                    if isinstance(h5[key], h5py.Group) and bool(h5[key].attrs.get("complete", False)):
                        return str(key)
        except OSError:
            continue
    raise FileNotFoundError(f"No complete system found in {root}")


def _sample_indices(n: int, limit: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.zeros((0,), dtype=np.int64)
    if int(limit) <= 0 or n <= int(limit):
        return np.arange(n, dtype=np.int64)
    idx = rng.choice(n, size=int(limit), replace=False)
    idx.sort()
    return idx.astype(np.int64)


def _json_float(x: Any, digits: int = 8) -> float | None:
    value = float(x)
    if not np.isfinite(value):
        return None
    return round(value, digits)


def _json_array(arr: np.ndarray, digits: int = 8) -> list[Any]:
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return [_json_float(x, digits) for x in arr]
    return [[_json_float(x, digits) for x in row] for row in arr]


def _finite_values(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape((-1,))
    return arr[np.isfinite(arr)]


def _summary(values: np.ndarray) -> dict[str, float | None]:
    arr = _finite_values(values)
    if len(arr) == 0:
        return {"min": None, "p05": None, "median": None, "p95": None, "max": None}
    return {
        "min": float(np.min(arr)),
        "p05": float(np.percentile(arr, 5)),
        "median": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def _fmt(x: Any) -> str:
    if x is None:
        return "n/a"
    value = float(x)
    if not np.isfinite(value):
        return "n/a"
    if abs(value) >= 1e3 or (abs(value) < 1e-3 and value != 0.0):
        return f"{value:.4g}"
    return f"{value:.4g}"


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


def _read_sparse_label(group: h5py.Group, n: int, idx_path: str, value_path: str, *, dim: int = 1) -> np.ndarray:
    if idx_path not in group or value_path not in group:
        return np.full((n,) if dim == 1 else (n, dim), np.nan, dtype=np.float32)
    idx = group[idx_path][:].astype(np.int64)
    values = group[value_path][:].astype(np.float32)
    return _dense_from_sparse(n, idx, values)


def _partition_from_rho_rdg(rho: np.ndarray, rdg: np.ndarray) -> np.ndarray:
    part = np.zeros(len(rho), dtype=np.uint8)
    finite = np.isfinite(rho) & np.isfinite(rdg)
    part[finite & (rho <= 0.05) & (rdg <= 0.50)] = 1
    part[finite & (rho > 0.05) & (rho <= 0.10) & (rdg <= 0.50)] = 2
    part[finite & (part == 0) & (rho <= 0.12) & (rdg <= 0.70)] = 3
    return part


def _read_json_dataset(g: h5py.Group, path: str) -> dict[str, Any]:
    if path not in g:
        return {}
    try:
        return json.loads(_decode(g[path][()]))
    except Exception:
        return {}


def _decode_metadata(g: h5py.Group, h5_path: Path, source: str, shown: int, total: int, partition_source: str) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "source": source,
        "h5": str(h5_path),
        "schema_version": str(g.attrs.get("schema_version", "")),
        "sampling_method": str(g.attrs.get("sampling_method", "")),
        "hessian_selection_definition": str(g.attrs.get("hessian_selection_definition", "")),
        "coordinate_unit": str(g.attrs.get("coordinate_unit", "angstrom")),
        "quantum_property_unit": str(g.attrs.get("quantum_property_unit", "atomic_unit")),
        "nci_points_total": int(total),
        "nci_points_shown": int(shown),
        "partition_source": partition_source,
        "stats": _read_json_dataset(g, "sampling/stats_json"),
    }
    for key, path in [
        ("source_h5", "metadata/source_h5"),
        ("source_dir", "metadata/system_dir"),
        ("chk_path", "metadata/chk_path"),
    ]:
        if path in g:
            metadata[key] = _decode(g[path][()])
    return metadata


def _read_structure(g: h5py.Group) -> dict[str, Any]:
    if "qm/positions_angs" not in g or "qm/atomic_numbers" not in g:
        return {"atoms": [], "bonds": []}
    positions = g["qm/positions_angs"][:].astype(np.float32)
    numbers = g["qm/atomic_numbers"][:].astype(np.int16)
    component = g["qm/component_id"][:].astype(np.int16) if "qm/component_id" in g else np.full(len(numbers), -1, dtype=np.int16)
    role = g["qm/atom_role"][:].astype(np.uint8) if "qm/atom_role" in g else np.ones(len(numbers), dtype=np.uint8)
    atoms = [
        [
            _json_float(positions[i, 0], 4),
            _json_float(positions[i, 1], 4),
            _json_float(positions[i, 2], 4),
            int(numbers[i]),
            int(component[i]),
            int(role[i]),
        ]
        for i in range(len(numbers))
    ]
    bonds: list[list[int]] = []
    if "qm/bonds" in g:
        raw = g["qm/bonds"][:].astype(np.int64).reshape((-1, 2))
        for a, b in raw:
            if 0 <= int(a) < len(atoms) and 0 <= int(b) < len(atoms):
                bonds.append([int(a), int(b)])
    return {"atoms": atoms, "bonds": bonds}


def _nci_row_values(g: h5py.Group, path: str, raw_nci_idx: np.ndarray, valid_nci: np.ndarray, fill: float = np.nan) -> np.ndarray:
    if path not in g:
        return np.full(int(np.sum(valid_nci)), fill, dtype=np.float32)
    vals = g[path][:].astype(np.float32)
    expanded = np.full(len(raw_nci_idx), fill, dtype=np.float32)
    usable = min(len(vals), len(expanded))
    expanded[:usable] = vals[:usable]
    return expanded[valid_nci]


def _nci_reason_values(g: h5py.Group, raw_nci_idx: np.ndarray, valid_nci: np.ndarray) -> np.ndarray:
    if "nci/selection_reason" not in g:
        return np.zeros(int(np.sum(valid_nci)), dtype=np.uint8)
    vals = g["nci/selection_reason"][:].astype(np.uint8)
    expanded = np.zeros(len(raw_nci_idx), dtype=np.uint8)
    usable = min(len(vals), len(expanded))
    expanded[:usable] = vals[:usable]
    return expanded[valid_nci]


def read_nci_points(
    h5_path_or_dir: str | Path,
    system_id: str,
    source: str,
    max_points: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    h5_path, key = _find_system(h5_path_or_dir, system_id)
    rng = np.random.default_rng(int(seed) + (17 if source == "nci-base" else 31))
    with h5py.File(h5_path, "r", libver="latest") as h5:
        g = h5[key]
        xyz_all = g["points/xyz_angs"][:].astype(np.float32)
        n = len(xyz_all)
        rho_all = g["labels/rho_au"][:].astype(np.float32)

        grad_all = _read_sparse_label(g, n, "labels/grad_point_index", "labels/grad_rho_au", dim=3)
        grad_norm_all = np.linalg.norm(grad_all.astype(np.float64), axis=1).astype(np.float32)
        rdg_all = _read_sparse_label(g, n, "labels/rdg_point_index", "labels/rdg")

        if "nci/point_index" in g:
            raw_nci_idx = g["nci/point_index"][:].astype(np.int64)
        else:
            raw_nci_idx = np.arange(n, dtype=np.int64)
        valid_nci = (raw_nci_idx >= 0) & (raw_nci_idx < n)
        nci_idx = raw_nci_idx[valid_nci]

        lambda2 = _nci_row_values(g, "nci/lambda2_au", raw_nci_idx, valid_nci)
        if "nci/sign_lambda2_rho_au" in g:
            sl2rho = _nci_row_values(g, "nci/sign_lambda2_rho_au", raw_nci_idx, valid_nci)
        else:
            sl2rho = np.sign(lambda2) * rho_all[nci_idx]
        delta_g = _nci_row_values(g, "nci/delta_g_inter_au", raw_nci_idx, valid_nci)
        selection_reason = _nci_reason_values(g, raw_nci_idx, valid_nci)

        partition_by_rules = _partition_from_rho_rdg(rho_all, rdg_all)[nci_idx]
        if source == "nci-dense" and np.any(selection_reason > 0):
            partition = selection_reason.copy()
            partition_source = "nci/selection_reason"
        else:
            partition = partition_by_rules
            partition_source = "rho/RDG rules"

        region_id_all = (
            g["points/region_id"][:].astype(np.int16)
            if "points/region_id" in g
            else np.zeros(n, dtype=np.int16)
        )
        pair_all = (
            g["points/contact_component_pair"][:].astype(np.int16)
            if "points/contact_component_pair" in g
            else np.full((n, 2), -1, dtype=np.int16)
        )
        structure = _read_structure(g)

        local_pick = _sample_indices(len(nci_idx), max_points, rng)
        picked_point_idx = nci_idx[local_pick]

        data = {
            "source": source,
            "point_index": picked_point_idx,
            "xyz": xyz_all[picked_point_idx],
            "rho": rho_all[picked_point_idx],
            "rdg": rdg_all[picked_point_idx],
            "lambda2": lambda2[local_pick],
            "sl2rho": sl2rho[local_pick],
            "delta_g": delta_g[local_pick],
            "grad_norm": grad_norm_all[picked_point_idx],
            "region_id": region_id_all[picked_point_idx],
            "pair": pair_all[picked_point_idx],
            "partition": partition[local_pick],
            "selection_reason": selection_reason[local_pick],
            "total_nci": int(len(nci_idx)),
            "shown_nci": int(len(local_pick)),
        }
        metadata = _decode_metadata(g, h5_path, source, len(local_pick), len(nci_idx), partition_source)
    return data, metadata, structure


def _custom_rows(data: dict[str, Any], idx: np.ndarray) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for i in idx.astype(np.int64):
        pair = data["pair"][i]
        rows.append(
            [
                str(data["source"]),
                PARTITION_NAMES.get(int(data["partition"][i]), "Unknown"),
                int(data["point_index"][i]),
                _json_float(data["rho"][i]),
                _json_float(data["rdg"][i]),
                _json_float(data["lambda2"][i]),
                _json_float(data["sl2rho"][i]),
                _json_float(data["delta_g"][i]),
                _json_float(data["grad_norm"][i]),
                int(data["region_id"][i]),
                int(pair[0]),
                int(pair[1]),
            ]
        )
    return rows


def _plotly_text_rows(data: dict[str, Any], idx: np.ndarray) -> list[str]:
    rows: list[str] = []
    for custom in _custom_rows(data, idx):
        rows.append(
            "<br>".join(
                [
                    f"<b>{html.escape(custom[0])} / {html.escape(custom[1])}</b>",
                    f"point_index: {custom[2]}",
                    f"rho: {_fmt(custom[3])} au",
                    f"RDG: {_fmt(custom[4])}",
                    f"lambda2: {_fmt(custom[5])} au",
                    f"sign(lambda2)rho: {_fmt(custom[6])} au",
                    f"delta_g_inter: {_fmt(custom[7])} au",
                    f"grad_norm: {_fmt(custom[8])}",
                    f"region_id: {custom[9]}",
                    f"contact_pair: ({custom[10]}, {custom[11]})",
                ]
            )
        )
    return rows


def _color_cmax(datasets: list[dict[str, Any]]) -> float:
    chunks = []
    for data in datasets:
        vals = _finite_values(data["sl2rho"])
        if len(vals):
            chunks.append(vals)
    if not chunks:
        return 1e-8
    merged = np.concatenate(chunks)
    return float(max(np.percentile(np.abs(merged), 98), 1e-8))


def make_nci_traces(datasets: list[dict[str, Any]], point_size: float) -> tuple[list[dict[str, Any]], float]:
    cmax = _color_cmax(datasets)
    traces: list[dict[str, Any]] = []
    colorbar_done = False
    symbols = {1: "circle", 2: "diamond", 3: "square", 0: "x"}

    for data in datasets:
        source = str(data["source"])
        for part_id in PARTITION_ORDER:
            mask = np.asarray(data["partition"], dtype=np.uint8) == part_id
            if not np.any(mask):
                continue
            idx = np.where(mask)[0]
            xyz = data["xyz"][idx]
            traces.append(
                {
                    "type": "scatter3d",
                    "mode": "markers",
                    "name": f"{source} / {PARTITION_NAMES.get(part_id, 'Unknown')} ({len(idx)})",
                    "x": _json_array(xyz[:, 0], 4),
                    "y": _json_array(xyz[:, 1], 4),
                    "z": _json_array(xyz[:, 2], 4),
                    "text": _plotly_text_rows(data, idx),
                    "customdata": _custom_rows(data, idx),
                    "hoverinfo": "text",
                    "meta": {
                        "kind": "nci",
                        "source": source,
                        "partition": int(part_id),
                        "basePointSize": float(point_size),
                        "sourceOffset": 0.7 if source == "nci-base" else 0.0,
                    },
                    "marker": {
                        "size": float(point_size) + (0.7 if source == "nci-base" else 0.0),
                        "opacity": 0.82 if source == "nci-base" else 0.58,
                        "symbol": symbols.get(part_id, "circle"),
                        "color": _json_array(data["sl2rho"][idx]),
                        "colorscale": SL2RHO_COLORSCALE,
                        "cmin": -cmax,
                        "cmax": cmax,
                        "colorbar": {"title": "sign(lambda2) rho"} if not colorbar_done else None,
                    },
                }
            )
            colorbar_done = True
    return traces, cmax


def make_structure_traces(structure: dict[str, Any]) -> list[dict[str, Any]]:
    atoms = structure.get("atoms", [])
    bonds = structure.get("bonds", [])
    traces: list[dict[str, Any]] = []
    if bonds and atoms:
        x: list[Any] = []
        y: list[Any] = []
        z: list[Any] = []
        for a, b in bonds:
            a0 = atoms[a]
            a1 = atoms[b]
            x.extend([a0[0], a1[0], None])
            y.extend([a0[1], a1[1], None])
            z.extend([a0[2], a1[2], None])
        traces.append(
            {
                "type": "scatter3d",
                "mode": "lines",
                "name": f"QM bonds ({len(bonds)})",
                "x": x,
                "y": y,
                "z": z,
                "hoverinfo": "skip",
                "meta": {"kind": "bonds"},
                "line": {"color": "rgba(51,65,85,0.42)", "width": 3},
            }
        )
    if atoms:
        colors = [ELEMENT_COLORS.get(int(a[3]), "#64748b") for a in atoms]
        custom = [[i, int(a[3]), int(a[4]), int(a[5])] for i, a in enumerate(atoms)]
        traces.append(
            {
                "type": "scatter3d",
                "mode": "markers",
                "name": f"QM atoms ({len(atoms)})",
                "x": [a[0] for a in atoms],
                "y": [a[1] for a in atoms],
                "z": [a[2] for a in atoms],
                "customdata": custom,
                "hovertemplate": "atom %{customdata[0]}<br>Z: %{customdata[1]}<br>component: %{customdata[2]}<extra></extra>",
                "meta": {"kind": "atoms"},
                "marker": {
                    "size": [4.0 if int(a[3]) == 1 else 5.4 for a in atoms],
                    "color": colors,
                    "line": {"color": "rgba(255,255,255,0.9)", "width": 1},
                    "opacity": 0.96,
                },
            }
        )
    return traces


def summarize_datasets(datasets: list[dict[str, Any]], metadata: list[dict[str, Any]], cmax: float, structure: dict[str, Any]) -> dict[str, Any]:
    by_source: dict[str, int] = {}
    by_partition: dict[str, int] = {PARTITION_NAMES[p]: 0 for p in PARTITION_ORDER}
    by_source_partition: dict[str, dict[str, int]] = {}
    scalar_rows: list[dict[str, Any]] = []

    for data in datasets:
        source = str(data["source"])
        by_source[source] = int(data["shown_nci"])
        by_source_partition[source] = {}
        for part_id in PARTITION_ORDER:
            name = PARTITION_NAMES[part_id]
            count = int(np.sum(np.asarray(data["partition"], dtype=np.uint8) == part_id))
            by_partition[name] = by_partition.get(name, 0) + count
            by_source_partition[source][name] = count
        for metric, unit, values in [
            ("rho_au", "e/Bohr^3", data["rho"]),
            ("rdg", "dimensionless", data["rdg"]),
            ("lambda2_au", "a.u.", data["lambda2"]),
            ("sign_lambda2_rho_au", "e/Bohr^3", data["sl2rho"]),
            ("delta_g_inter_au", "a.u.", data["delta_g"]),
            ("grad_norm_au", "e/Bohr^4", data["grad_norm"]),
        ]:
            row = _summary(values)
            scalar_rows.append({"source": source, "name": metric, "unit": unit, **row})

    return {
        "sources": [str(d["source"]) for d in datasets],
        "partitions": [
            {
                "id": int(p),
                "name": PARTITION_NAMES[p],
                "definition": PARTITION_DEFINITIONS[p],
                "color": PARTITION_BADGE_COLORS[p],
            }
            for p in PARTITION_ORDER
        ],
        "counts": {
            "nciShown": int(sum(int(d["shown_nci"]) for d in datasets)),
            "nciTotal": int(sum(int(d["total_nci"]) for d in datasets)),
            "bySource": by_source,
            "byPartition": by_partition,
            "bySourcePartition": by_source_partition,
            "qmAtoms": int(len(structure.get("atoms", []))),
            "qmBonds": int(len(structure.get("bonds", []))),
        },
        "scalarStats": scalar_rows,
        "metadata": metadata,
        "cmax": float(cmax),
    }


def _counts_table(summary: dict[str, Any]) -> str:
    rows: list[str] = []
    for source, parts in summary["counts"]["bySourcePartition"].items():
        for part in [PARTITION_NAMES[p] for p in PARTITION_ORDER]:
            count = int(parts.get(part, 0))
            rows.append(
                "<tr><td>"
                + html.escape(source)
                + "</td><td>"
                + html.escape(part)
                + "</td><td>"
                + f"{count:,}"
                + "</td></tr>"
            )
    return "\n".join(rows)


def _partition_table(summary: dict[str, Any]) -> str:
    rows: list[str] = []
    for part in summary["partitions"]:
        rows.append(
            "<tr><td><span class='swatch' style='background:"
            + html.escape(part["color"])
            + "'></span>"
            + html.escape(part["name"])
            + "</td><td>"
            + html.escape(part["definition"])
            + "</td></tr>"
        )
    return "\n".join(rows)


def _scalar_table(summary: dict[str, Any]) -> str:
    rows: list[str] = []
    for item in summary["scalarStats"]:
        rows.append(
            "<tr><td>"
            + html.escape(str(item["source"]))
            + "</td><td>"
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


def render_html(system_id: str, traces: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    title = html.escape(system_id)
    payload = json.dumps(traces, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    summary_json = json.dumps(summary, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    metadata_pre = html.escape(json.dumps(summary["metadata"], ensure_ascii=False, indent=2, allow_nan=False))

    doc = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NCI HDF5 - __TITLE__</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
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
  #plot { width: 100%; height: 100%; }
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
  input[type="range"] { width: 100%; }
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
  .gradient {
    width: 100%;
    height: 12px;
    margin: 4px 0;
    border: 1px solid rgba(15, 23, 42, 0.14);
    border-radius: 2px;
    background: linear-gradient(90deg,#2563eb,#22c55e,#dc2626);
  }
  .legend-row {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    color: #334155;
    font-size: 12px;
  }
  .metric {
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 8px;
    color: #334155;
    font-size: 12px;
    line-height: 1.55;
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
    max-height: 240px;
    overflow: auto;
    padding: 10px;
    border-radius: 6px;
    background: #111827;
    color: #dbeafe;
    font-size: 11px;
    line-height: 1.35;
  }
  .hoverbox {
    position: absolute;
    left: 14px;
    bottom: 12px;
    max-width: min(460px, calc(100% - 28px));
    padding: 8px 10px;
    border: 1px solid rgba(148, 163, 184, 0.65);
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.9);
    color: #1f2937;
    font-size: 12px;
    line-height: 1.42;
    pointer-events: none;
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
  <div class="subtitle">NCI base/dense electronic-structure point cloud</div>
</header>
<div class="layout">
  <aside>
    <div class="panel">
      <h2>View</h2>
      <label><input type="checkbox" id="showAtoms" checked> QM atoms</label>
      <label><input type="checkbox" id="showBonds" checked> QM bonds</label>
      <label style="display:block">sample point size <code id="pointSizeValue">2.6</code>
        <input type="range" id="pointSize" min="0.6" max="8.0" step="0.1" value="2.6">
      </label>
      <div id="sourceControls"></div>
      <div id="partitionControls"></div>
    </div>
    <div class="panel">
      <h2>Legend</h2>
      <div>sign(lambda2) rho</div>
      <div class="gradient"></div>
      <div class="legend-row"><code id="legendMin"></code><code>0</code><code id="legendMax"></code></div>
    </div>
    <div class="panel">
      <h2>Counts</h2>
      <div id="counts" class="metric"></div>
      <table>
        <thead><tr><th>source</th><th>partition</th><th>points</th></tr></thead>
        <tbody>__COUNTS_TABLE__</tbody>
      </table>
    </div>
    <div class="panel">
      <h2>NCI Partitions</h2>
      <table>
        <thead><tr><th>partition</th><th>definition</th></tr></thead>
        <tbody>__PARTITION_TABLE__</tbody>
      </table>
    </div>
    <div class="panel">
      <h2>Scalar Summary</h2>
      <table>
        <thead><tr><th>source</th><th>name</th><th>p05</th><th>median</th><th>p95</th><th>unit</th></tr></thead>
        <tbody>__SCALAR_TABLE__</tbody>
      </table>
    </div>
    <div class="panel">
      <h2>Metadata</h2>
      <pre>__METADATA__</pre>
    </div>
  </aside>
  <main>
    <div id="plot"></div>
    <div id="hoverInfo" class="hoverbox"></div>
  </main>
</div>
<script>
const TRACES = __TRACES__;
const SUMMARY = __SUMMARY__;
const sourceControls = document.getElementById('sourceControls');
const partitionControls = document.getElementById('partitionControls');
const hoverInfo = document.getElementById('hoverInfo');
const sourceVisible = {};
const partitionVisible = {};

function esc(x) {
  return String(x).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function formatSci(x) {
  if (typeof x !== 'number' || !Number.isFinite(x)) return 'n/a';
  if (Math.abs(x) >= 1e3 || (Math.abs(x) < 1e-3 && x !== 0)) return x.toExponential(3);
  return x.toPrecision(4);
}

function addCheckbox(parent, key, labelText, checked, onChange, color) {
  const label = document.createElement('label');
  const cb = document.createElement('input');
  cb.type = 'checkbox';
  cb.checked = checked;
  cb.addEventListener('change', () => onChange(cb.checked));
  label.appendChild(cb);
  if (color) {
    const sw = document.createElement('span');
    sw.className = 'swatch';
    sw.style.background = color;
    label.appendChild(sw);
  }
  label.appendChild(document.createTextNode(labelText));
  parent.appendChild(label);
}

for (const source of SUMMARY.sources) {
  sourceVisible[source] = true;
  addCheckbox(sourceControls, source, source, true, value => {
    sourceVisible[source] = value;
    updateVisibility();
  });
}
for (const part of SUMMARY.partitions) {
  partitionVisible[String(part.id)] = true;
  addCheckbox(partitionControls, String(part.id), part.name, true, value => {
    partitionVisible[String(part.id)] = value;
    updateVisibility();
  }, part.color);
}

document.getElementById('showAtoms').addEventListener('change', updateVisibility);
document.getElementById('showBonds').addEventListener('change', updateVisibility);
document.getElementById('pointSize').addEventListener('input', updatePointSizes);
document.getElementById('legendMin').textContent = (-SUMMARY.cmax).toPrecision(4);
document.getElementById('legendMax').textContent = SUMMARY.cmax.toPrecision(4);
const firstNciTrace = TRACES.find(trace => trace.meta && trace.meta.kind === 'nci');
if (firstNciTrace && firstNciTrace.meta && typeof firstNciTrace.meta.basePointSize === 'number') {
  document.getElementById('pointSize').value = firstNciTrace.meta.basePointSize;
  document.getElementById('pointSizeValue').textContent = firstNciTrace.meta.basePointSize.toFixed(1);
}

document.getElementById('counts').innerHTML = [
  ['NCI points shown', `${SUMMARY.counts.nciShown} / ${SUMMARY.counts.nciTotal}`],
  ['QM atoms', SUMMARY.counts.qmAtoms],
  ['QM bonds', SUMMARY.counts.qmBonds],
].map(([k, v]) => `<div>${esc(k)}</div><div><code>${esc(v)}</code></div>`).join('');

const layout = {
  margin: {l: 0, r: 0, b: 0, t: 22},
  paper_bgcolor: '#e9eef5',
  plot_bgcolor: '#e9eef5',
  legend: {
    bgcolor: 'rgba(255,255,255,0.82)',
    bordercolor: 'rgba(148,163,184,0.45)',
    borderwidth: 1,
    itemsizing: 'constant',
    font: {size: 11, color: '#334155'}
  },
  scene: {
    aspectmode: 'data',
    xaxis: {title: 'x (A)', backgroundcolor: '#eef3f8', gridcolor: '#cbd5e1', zerolinecolor: '#94a3b8'},
    yaxis: {title: 'y (A)', backgroundcolor: '#eef3f8', gridcolor: '#cbd5e1', zerolinecolor: '#94a3b8'},
    zaxis: {title: 'z (A)', backgroundcolor: '#eef3f8', gridcolor: '#cbd5e1', zerolinecolor: '#94a3b8'}
  }
};

function traceVisible(trace) {
  const meta = trace.meta || {};
  if (meta.kind === 'atoms') return document.getElementById('showAtoms').checked;
  if (meta.kind === 'bonds') return document.getElementById('showBonds').checked;
  if (meta.kind === 'nci') {
    return Boolean(sourceVisible[meta.source]) && Boolean(partitionVisible[String(meta.partition)]);
  }
  return true;
}

function updateVisibility() {
  if (!window.Plotly) return;
  for (let i = 0; i < TRACES.length; i++) {
    Plotly.restyle('plot', {visible: [traceVisible(TRACES[i]) ? true : 'legendonly']}, [i]);
  }
}

function updatePointSizes() {
  const value = Number(document.getElementById('pointSize').value || 2.6);
  document.getElementById('pointSizeValue').textContent = value.toFixed(1);
  if (!window.Plotly) return;
  for (let i = 0; i < TRACES.length; i++) {
    const trace = TRACES[i];
    if (!trace.meta || trace.meta.kind !== 'nci') continue;
    const offset = Number(trace.meta.sourceOffset || 0);
    const newSize = value + offset;
    trace.marker.size = newSize;
    Plotly.restyle('plot', {'marker.size': [newSize]}, [i]);
  }
}

function updateHover(custom) {
  if (!custom) {
    hoverInfo.innerHTML = `<strong>${esc('__TITLE__')}</strong><br>NCI points shown: <code>${SUMMARY.counts.nciShown}</code>`;
    return;
  }
  hoverInfo.innerHTML = [
    `<strong>${esc(custom[0])} / ${esc(custom[1])}</strong>`,
    `point_index: <code>${esc(custom[2])}</code>`,
    `rho: <code>${formatSci(custom[3])}</code> au`,
    `RDG: <code>${formatSci(custom[4])}</code>`,
    `lambda2: <code>${formatSci(custom[5])}</code> au`,
    `sign(lambda2)rho: <code>${formatSci(custom[6])}</code> au`,
    `delta_g_inter: <code>${formatSci(custom[7])}</code> au`,
    `grad_norm: <code>${formatSci(custom[8])}</code>`,
    `region_id: <code>${esc(custom[9])}</code>`,
    `contact_pair: <code>${esc(custom[10])}-${esc(custom[11])}</code>`,
  ].join('<br>');
}

if (window.Plotly) {
  Plotly.newPlot('plot', TRACES, layout, {responsive: true, displaylogo: false}).then(() => {
    updateVisibility();
    updatePointSizes();
    updateHover(null);
    const plot = document.getElementById('plot');
    plot.on('plotly_hover', event => {
      const point = event.points && event.points[0];
      if (!point || !point.data || !point.data.meta || point.data.meta.kind !== 'nci') return;
      updateHover(point.customdata);
    });
    plot.on('plotly_unhover', () => updateHover(null));
  });
} else {
  updateHover(null);
}
</script>
</body>
</html>
"""

    return (
        doc.replace("__TITLE__", title)
        .replace("__COUNTS_TABLE__", _counts_table(summary))
        .replace("__PARTITION_TABLE__", _partition_table(summary))
        .replace("__SCALAR_TABLE__", _scalar_table(summary))
        .replace("__METADATA__", metadata_pre)
        .replace("__TRACES__", payload)
        .replace("__SUMMARY__", summary_json)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_h5", default="/home/hk/project/QMField_hdf5", help="Base QMField HDF5 file or directory.")
    parser.add_argument("--dense_h5", default=None, help="NCI-dense HDF5 file or directory.")
    parser.add_argument("--system_id", "--system", dest="system_id", default=None)
    parser.add_argument("--out_dir", default="reports/nci_hdf5_visualization")
    parser.add_argument("--no_base", action="store_true")
    parser.add_argument("--no_dense", action="store_true")
    parser.add_argument("--point_size", type=float, default=2.6)
    parser.add_argument("--max_points_per_source", type=int, default=12000, help="每个 source 最多展示多少 NCI 点；<=0 表示不限制。")
    parser.add_argument("--seed", type=int, default=20260613)
    args = parser.parse_args()

    if args.no_base and args.no_dense:
        raise SystemExit("Both --no_base and --no_dense were set; nothing to visualize.")

    system_id = args.system_id
    if system_id is None:
        probe_root = args.dense_h5 if args.no_base else args.base_h5
        if probe_root is None:
            raise SystemExit("--system_id is required when no input can be probed.")
        system_id = _first_complete_system(probe_root)

    datasets: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    structure: dict[str, Any] = {"atoms": [], "bonds": []}

    if not args.no_base:
        data, meta, struct = read_nci_points(args.base_h5, system_id, "nci-base", args.max_points_per_source, args.seed)
        datasets.append(data)
        metadata.append(meta)
        if struct.get("atoms"):
            structure = struct
    if not args.no_dense:
        if args.dense_h5 is None:
            raise SystemExit("--dense_h5 is required unless --no_dense is set.")
        data, meta, struct = read_nci_points(args.dense_h5, system_id, "nci-dense", args.max_points_per_source, args.seed)
        datasets.append(data)
        metadata.append(meta)
        if not structure.get("atoms") and struct.get("atoms"):
            structure = struct

    nci_traces, cmax = make_nci_traces(datasets, float(args.point_size))
    traces = make_structure_traces(structure) + nci_traces
    summary = summarize_datasets(datasets, metadata, cmax, structure)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "base_dense"
    if args.no_base:
        suffix = "dense"
    elif args.no_dense:
        suffix = "base"
    out_path = out_dir / f"{system_id}_nci_{suffix}.html"
    out_path.write_text(render_html(system_id, traces, summary), encoding="utf-8")
    print(f"[ok] wrote {out_path}")


if __name__ == "__main__":
    main()
