"""QMField 基础 HDF5 数据固化入口。

具体功能：
  1. 扫描 ORCA/QM-MM 体系目录中的 ``qmmm_region.json`` 和 PySCF ``chk`` 文件。
  2. 按当前 QM connected components 生成基础 QMField 探针点，包括片段内部、片段界面、
     QM 表面和背景区域。
  3. 在 CPU producer 中完成采样、可选的 chk 预加载、前分子密度 rho_pro 计算等 CPU/I/O
     工作，避免 GPU worker 等待 NAS 读取。
  4. 在 GPU worker 中对每个体系只创建一个 ``WavefunctionContext``；rho/grad 与 Hessian
     子集共用同一份 mol 和同一份 GPU 上的 dm_real，因此不会重复读取 chk，也不会重复把
     dm_real 拷贝到 GPU。
  5. 遇到显存不足、CuPy pinned-memory 申请失败或 ``cudaErrorInvalidValue`` 时，调用
     ``calc_density_property.py`` 中的 adaptive wrapper 自动减小 batch size 重试。
  6. 写出 QMField nested-schema HDF5。每个体系先以 ``complete=False`` 写入，全部字段
     成功写完并 flush 后才置为 ``complete=True``，训练集读取器只会读取完整体系。

用法示例：
  使用配置文件运行完整固化流程：

    python -u deepdft_dataset/Pipeline_qmfield_dataset.py \
      --config deepdft_dataset/configs/config_qmfield_dataset.json

  只测试 1 个体系、每个体系采样 512 个点，并写到临时目录：

    python -u deepdft_dataset/Pipeline_qmfield_dataset.py \
      --limit 1 \
      --target_total_points 512 \
      --output_dir /tmp/qmfield_smoke \
      --gpu_ids 0 \
      --num_cpu_workers 1 \
      --rho_grad_batch_size 512 \
      --hessian_batch_size 128

常用命令行参数：
  --config:
      JSON 配置文件路径。默认优先使用 ``deepdft_dataset/configs/config_qmfield_dataset.json``。
  --data_dir:
      ORCA/QM-MM 体系根目录，子目录中应有 ``qmmm_region.json`` 和 ``*.chk``。
  --output_dir:
      HDF5 shard 输出目录。已存在且 ``complete=True`` 的体系会被自动跳过。
  --gpu_ids:
      逗号分隔 GPU 列表，例如 ``0,2,3``。每个 GPU 启动一个 worker。
  --num_cpu_workers:
      CPU producer 数量。CPU 侧 chk 读取成为瓶颈时可以提高，但要注意内存占用。
  --preload_wavefunction_in_cpu / --no_preload_wavefunction_in_cpu:
      是否在 CPU producer 中读取 chk 和 dm_real。默认由配置文件控制，推荐开启。
  --target_total_points:
      每个体系的基础 QMField 采样点数。
  --rho_grad_batch_size / --hessian_batch_size:
      GPU 初始 batch size；实际失败时会自动下调，最终 batch 会记录到 metadata。
  --limit:
      仅处理前 N 个待处理体系，0 表示不限制。也兼容旧参数名 ``--limit_systems``。

单位约定：
  坐标全部保存为 Å；电子结构性质全部保存为原子单位：
    rho_au=e/Bohr^3，grad_rho_au=e/Bohr^4，hessian_rho_au=e/Bohr^5。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.spatial import cKDTree

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from deepdft_dataset.orca_qmmm_manifest import ensure_qmmm_manifest  # noqa: E402
from deepdft_dataset.samplers.adaptive_qm_field import (  # noqa: E402
    REGION_NAMES,
    REGION_TO_ID,
    adaptive_qm_field_sampling,
    load_manifest,
    parsed_data_from_manifest,
)
from deepdft_dataset.utils.calc_density_property import (  # noqa: E402
    eval_hessian_subset_with_context_adaptive,
    eval_sparse_rho_grad_with_context_adaptive,
    load_wavefunction_context,
    release_wavefunction_context,
)
from deepdft_dataset.utils.wavefunction_data import (  # noqa: E402
    load_wavefunction_cpu,
    validate_wavefunction_structure,
)
from plsurface_common.surface import ANGS_TO_BOHR, VDW_RADII_ANGS, load_sto_table, rdg_from_rho_grad  # noqa: E402


HESSIAN_REASON_RHO_RDG_THRESHOLD = np.uint8(1)
DEFAULT_CONFIG_PATH = _SCRIPT_DIR / "configs" / "config_qmfield_dataset.json"
FALLBACK_CONFIG_PATH = _SCRIPT_DIR / "config_qmfield_dataset.json"


DEFAULT_CONFIG: dict[str, Any] = {
    "paths": {
        "data_dir": "/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1/orca_raw/MD_gas_r2scan3c_complex_dir",
        "output_dir": "/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1/hdf5/r2scan3c_base",
        "file_prefix": "qmfield_",
        "manifest_name": "qmmm_region.json",
        "build_missing_manifests": True,
        "sto_table": "/home/hk/project/PLSurfaceStage1/data/free_atom_sto.h5",
    },
    "hardware": {
        "num_cpu_workers": 6,
        "gpu_ids": [0, 1, 2, 3],
        "task_queue_size": 64,
        "preloaded_task_queue_size": 6,
        "write_queue_size": 16,
        "preload_wavefunction_in_cpu": True,
        "precompute_rho_pro_in_cpu": True,
        "rho_grad_batch_size": 30000,
        "hessian_batch_size": 10000,
        "min_rho_grad_batch_size": 1024,
        "min_hessian_batch_size": 256,
    },
    "storage": {
        "max_items_per_file": 1000,
        "overwrite_existing_groups": False,
        "cleanup_incomplete_on_resume": True,
    },
    "sampling": {
        "target_total_points": 60000,
        "voxel_size_angs": 0.12,
        "seed": 20260855,
        "component_policy": "connected_components",
        "region_fractions": {
            "core_shell": 0.12,
            "bond_tube": 0.13,
            "contact_nci": 0.30,
            "qm_surface": 0.10,
            "qm_body": 0.30,
            "background": 0.05,
        },
        "contact_vdw_scale": 1.5,
        "contact_rho_pro_max_au": 0.15,
        "background_min_norm_vdw": 1.35,
        "background_max_norm_vdw": 1.8,
        "background_max_nearest_angs": 3.4,
        "background_strategy": "near_field_low_density_shell",
        "fill_shortfall": True,
        "shortfall_fill_regions": ["contact_nci", "qm_body", "qm_surface", "bond_tube", "core_shell"],
        "exclude_link_atoms_from_contact": False,
    },
    "gradient_selection": {
        "regions": ["contact_nci", "qm_surface"],
        "definition": "region in {contact_nci, qm_surface}",
        "applies_to": ["grad_rho", "rdg", "hessian_prescreen"],
    },
    "hessian_selection": {
        "rho_max_au": 0.10,
        "rdg_max": 0.50,
        "definition": "sparse gradient points with rho<=0.10 AND RDG<=0.50",
        "applies_to": ["delta_g_inter", "hessian", "lambda2", "sign_lambda2_rho"],
    },
    "validation": {
        "require_orca_count_match": True,
        "wavefunction_manifest_coord_tolerance_angs": 1e-3,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并配置；用户 JSON 中只需要写需要覆盖的字段。"""

    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _jsonable(value: Any) -> Any:
    """把 numpy/path 等对象转换成 JSON 可序列化对象。"""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _stable_seed(text: str, base_seed: int) -> int:
    """用体系名生成稳定随机种子，保证 resume 后采样可复现。"""

    digest = hashlib.blake2b(str(text).encode("utf-8"), digest_size=4).hexdigest()
    return (int(base_seed) + int(digest, 16)) % (2**32 - 1)


def _parse_gpu_ids(value: str | list[int] | tuple[int, ...]) -> list[int]:
    if isinstance(value, str):
        return [int(x) for x in value.replace(";", ",").split(",") if x.strip() != ""]
    return [int(x) for x in value]


def load_config(path: str | Path | None) -> dict[str, Any]:
    """加载配置文件并与默认配置合并。"""

    if path is None:
        cfg_path = DEFAULT_CONFIG_PATH if DEFAULT_CONFIG_PATH.exists() else FALLBACK_CONFIG_PATH
    else:
        cfg_path = Path(path)
    cfg = DEFAULT_CONFIG
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = _deep_merge(DEFAULT_CONFIG, json.load(f))
    return cfg


def apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """将命令行覆盖项写入配置字典，便于 HDF5 metadata 记录最终运行参数。"""

    cfg = _deep_merge(DEFAULT_CONFIG, cfg)
    if args.data_dir is not None:
        cfg["paths"]["data_dir"] = str(args.data_dir)
    if args.output_dir is not None:
        cfg["paths"]["output_dir"] = str(args.output_dir)
    if args.file_prefix is not None:
        cfg["paths"]["file_prefix"] = str(args.file_prefix)
    if args.manifest_name is not None:
        cfg["paths"]["manifest_name"] = str(args.manifest_name)
    if getattr(args, "build_missing_manifests", None) is not None:
        cfg["paths"]["build_missing_manifests"] = bool(args.build_missing_manifests)
    if args.sto_table is not None:
        cfg["paths"]["sto_table"] = str(args.sto_table)
    if args.gpu_ids is not None:
        cfg["hardware"]["gpu_ids"] = _parse_gpu_ids(args.gpu_ids)
    if args.num_cpu_workers is not None:
        cfg["hardware"]["num_cpu_workers"] = int(args.num_cpu_workers)
    if args.rho_grad_batch_size is not None:
        cfg["hardware"]["rho_grad_batch_size"] = int(args.rho_grad_batch_size)
    if args.hessian_batch_size is not None:
        cfg["hardware"]["hessian_batch_size"] = int(args.hessian_batch_size)
    if args.min_rho_grad_batch_size is not None:
        cfg["hardware"]["min_rho_grad_batch_size"] = int(args.min_rho_grad_batch_size)
    if args.min_hessian_batch_size is not None:
        cfg["hardware"]["min_hessian_batch_size"] = int(args.min_hessian_batch_size)
    if args.max_items_per_file is not None:
        cfg["storage"]["max_items_per_file"] = int(args.max_items_per_file)
    if args.target_total_points is not None:
        cfg["sampling"]["target_total_points"] = int(args.target_total_points)
    if args.seed is not None:
        cfg["sampling"]["seed"] = int(args.seed)
    if getattr(args, "component_policy", None) is not None:
        cfg["sampling"]["component_policy"] = str(args.component_policy)
    if args.preload_wavefunction_in_cpu is not None:
        cfg["hardware"]["preload_wavefunction_in_cpu"] = bool(args.preload_wavefunction_in_cpu)
    return cfg


def write_dataset(group: h5py.Group, name: str, data: Any, compression: str | None = "lzf") -> h5py.Dataset:
    """
    写入 HDF5 dataset。

    标量不能使用压缩；数组默认使用 LZF，读写速度适合本项目这种大规模顺序固化。
    如果同名 dataset 已存在，先删除再写入，避免 resume 覆盖时残留旧 shape。
    """

    if name in group:
        del group[name]
    arr = np.asarray(data)
    comp = None if arr.shape == () else compression
    return group.create_dataset(name, data=arr, compression=comp)


def write_string_dataset(group: h5py.Group, name: str, value: str) -> h5py.Dataset:
    """写入 UTF-8 字符串标量。读取时可用 ``dataset[()].decode()`` 还原。"""

    if name in group:
        del group[name]
    return group.create_dataset(name, data=np.bytes_(str(value).encode("utf-8")))


def _vdw_radius_array(numbers: np.ndarray) -> np.ndarray:
    """返回每个原子的范德华半径，单位 Å。"""

    return np.asarray([float(VDW_RADII_ANGS.get(int(z), 2.0)) for z in numbers], dtype=np.float32)


def nearest_atom_features(points_angs: np.ndarray, atom_coords_angs: np.ndarray, atom_z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算每个采样点最近 QM 原子、最近距离和按 vdW 半径归一化的距离。"""

    n = len(points_angs)
    if n == 0 or len(atom_coords_angs) == 0:
        return (
            np.full(n, -1, dtype=np.int32),
            np.zeros(n, dtype=np.float32),
            np.zeros(n, dtype=np.float32),
        )
    tree = cKDTree(np.asarray(atom_coords_angs, dtype=np.float32))
    dist, idx = tree.query(np.asarray(points_angs, dtype=np.float32), k=1)
    idx = np.asarray(idx, dtype=np.int32)
    dist = np.asarray(dist, dtype=np.float32)
    radii = _vdw_radius_array(atom_z)
    norm = dist / np.maximum(radii[idx], 1e-6)
    return idx, dist, norm.astype(np.float32)


def contact_component_pairs(
    points_angs: np.ndarray,
    atom_coords_angs: np.ndarray,
    atom_z: np.ndarray,
    component_id: np.ndarray,
    scale: float = 1.5,
) -> np.ndarray:
    """
    为每个点找出覆盖它的两个 QM connected components。

    一个点若同时落在两个不同 component 的 scaled vdW 球内，就记为这两个片段的接触
    pair；否则记为 ``[-1, -1]``。该字段主要用于可视化、NCI-dense 二次采样和质量审计。
    """

    points = np.asarray(points_angs, dtype=np.float32).reshape((-1, 3))
    coords = np.asarray(atom_coords_angs, dtype=np.float32).reshape((-1, 3))
    numbers = np.asarray(atom_z, dtype=np.int32).reshape((-1,))
    comp = np.asarray(component_id, dtype=np.int16).reshape((-1,))
    out = np.full((len(points), 2), -1, dtype=np.int16)
    if len(points) == 0 or len(coords) == 0 or len(comp) != len(coords):
        return out

    radii = _vdw_radius_array(numbers)
    tree = cKDTree(coords)
    max_cutoff = float(scale) * float(np.max(radii)) if len(radii) else 0.0
    neighbors = tree.query_ball_point(points, r=max_cutoff)
    for i, atom_idx in enumerate(neighbors):
        best: dict[int, float] = {}
        p = points[i]
        for a in atom_idx:
            c = int(comp[a])
            if c < 0:
                continue
            d = float(np.linalg.norm(p - coords[a]))
            cutoff = float(scale) * float(radii[a])
            if d > cutoff:
                continue
            score = d / max(float(radii[a]), 1e-6)
            if c not in best or score < best[c]:
                best[c] = score
        if len(best) >= 2:
            pair = sorted(best.items(), key=lambda kv: (kv[1], kv[0]))[:2]
            out[i, 0] = np.int16(pair[0][0])
            out[i, 1] = np.int16(pair[1][0])
    return out


def eval_free_atom_density_gradient(
    atom_pos_bohr: np.ndarray,
    atom_z: int,
    grid_points_bohr: np.ndarray,
    sto_table: dict[int, dict[str, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """
    计算单个自由原子对一批点的 STO 密度和梯度。

    公式与 ``src/models/loss.py::ProMolecularField`` 一致：
      rho(r) = sum_i C_i * exp(-alpha_i * r)
      grad_k = -sum_i C_i * alpha_i * exp(-alpha_i*r) / r * (x_k - x_atom,k)

    输入坐标单位为 Bohr，返回 rho=e/Bohr^3、grad=e/Bohr^4。
    """

    points = np.asarray(grid_points_bohr, dtype=np.float64).reshape((-1, 3))
    rho = np.zeros(len(points), dtype=np.float64)
    grad = np.zeros((len(points), 3), dtype=np.float64)
    if int(atom_z) not in sto_table or len(points) == 0:
        return rho, grad

    sto = sto_table[int(atom_z)]
    coeffs = np.asarray(sto["coefficients"], dtype=np.float64)
    exps = np.asarray(sto["exponents"], dtype=np.float64)
    cutoff_sq = float(sto["cutoff_bohr"]) ** 2
    dr = points - np.asarray(atom_pos_bohr, dtype=np.float64).reshape((1, 3))
    r2 = np.sum(dr * dr, axis=1)
    mask = r2 < cutoff_sq
    if not np.any(mask):
        return rho, grad

    r = np.sqrt(r2[mask])
    exp_terms = np.exp(-exps[:, None] * r[None, :])
    rho_m = np.sum(coeffs[:, None] * exp_terms, axis=0)
    rho[mask] = rho_m

    nonzero = r > 1e-20
    if np.any(nonzero):
        radial = np.sum((coeffs * exps)[:, None] * exp_terms[:, nonzero], axis=0)
        radial = radial / r[nonzero]
        grad_mask = np.zeros((len(r), 3), dtype=np.float64)
        grad_mask[nonzero] = -radial[:, None] * dr[mask][nonzero]
        grad[mask] = grad_mask
    return rho, grad


def compute_promolecular_rho(
    points_angs: np.ndarray,
    atom_coords_angs: np.ndarray,
    atom_z: np.ndarray,
    sto_table: dict[int, dict[str, np.ndarray]],
) -> np.ndarray:
    """计算全体 QM 原子的前分子密度 rho_pro，输入 Å，输出 a.u.。"""

    points_bohr = np.asarray(points_angs, dtype=np.float64) * ANGS_TO_BOHR
    atoms_bohr = np.asarray(atom_coords_angs, dtype=np.float64) * ANGS_TO_BOHR
    out = np.zeros(len(points_bohr), dtype=np.float64)
    for pos, z in zip(atoms_bohr, np.asarray(atom_z, dtype=np.int32)):
        rho_a, _grad_a = eval_free_atom_density_gradient(pos, int(z), points_bohr, sto_table)
        out += rho_a
    return out.astype(np.float32)


def compute_multi_component_dg_inter(
    rho_real_au: np.ndarray,
    grad_real_au: np.ndarray,
    atom_coords_bohr: np.ndarray,
    atom_z: np.ndarray,
    component_id: np.ndarray,
    points_bohr: np.ndarray,
    sto_table: dict[int, dict[str, np.ndarray]],
    eps: float = 1e-30,
) -> np.ndarray:
    """
    计算多 connected-component Hirshfeld/IGMH ``delta_g_inter``。

    这个 CPU 实现逐字对应当前训练损失 ``IGMHMultiTaskLoss._multi_component_dg_from_promol``：
    先用自由原子 STO 得到 rho_atom/grad_atom，再用真实 rho/grad 进行 Hirshfeld 分片，
    最后计算片段间梯度模长亏损：
      delta_g = sum_frag |grad_frag| - |sum_frag grad_frag|

    输入坐标为 Bohr；rho/grad 和输出均为原子单位。
    """

    rho_real = np.asarray(rho_real_au, dtype=np.float64).reshape((-1,))
    grad_real = np.asarray(grad_real_au, dtype=np.float64).reshape((-1, 3))
    points = np.asarray(points_bohr, dtype=np.float64).reshape((-1, 3))
    atoms = np.asarray(atom_coords_bohr, dtype=np.float64).reshape((-1, 3))
    numbers = np.asarray(atom_z, dtype=np.int32).reshape((-1,))
    comp = np.asarray(component_id, dtype=np.int16).reshape((-1,))
    n_points = len(points)
    if n_points == 0 or len(atoms) == 0 or len(comp) != len(atoms):
        return np.zeros(n_points, dtype=np.float32)

    comps = np.unique(comp)
    comps = comps[comps >= 0]
    if len(comps) < 2:
        return np.zeros(n_points, dtype=np.float32)

    rho_atom = np.zeros((n_points, len(atoms)), dtype=np.float64)
    grad_atom = np.zeros((n_points, len(atoms), 3), dtype=np.float64)
    for a, (pos, z) in enumerate(zip(atoms, numbers)):
        rho_a, grad_a = eval_free_atom_density_gradient(pos, int(z), points, sto_table)
        rho_atom[:, a] = rho_a
        grad_atom[:, a, :] = grad_a

    rho_pro = rho_atom.sum(axis=1)
    grad_pro = grad_atom.sum(axis=1)
    safe_rho_pro = np.maximum(rho_pro, float(eps))
    rho_ratio = rho_real / safe_rho_pro
    grad_inter = np.zeros((n_points, 3), dtype=np.float64)
    igm_norm_inter = np.zeros(n_points, dtype=np.float64)

    for c in comps:
        atom_mask = comp == int(c)
        rho_frag = rho_atom[:, atom_mask].sum(axis=1)
        grad_frag_free = grad_atom[:, atom_mask, :].sum(axis=1)
        h_frag = rho_frag / safe_rho_pro
        grad_frag = (
            h_frag[:, None] * grad_real
            - rho_ratio[:, None] * grad_frag_free
            + (rho_ratio * h_frag)[:, None] * grad_pro
        )
        grad_inter += grad_frag
        igm_norm_inter += np.linalg.norm(grad_frag, axis=1)

    dg = np.maximum(igm_norm_inter - np.linalg.norm(grad_inter, axis=1), 0.0)
    dg *= (rho_pro > float(eps)).astype(np.float64)
    return dg.astype(np.float32)


def _region_membership_from_id(region_id: np.ndarray, existing: np.ndarray | None = None) -> np.ndarray:
    """生成 bitset 形式的区域 membership。"""

    if existing is not None:
        arr = np.asarray(existing)
        if len(arr) == len(region_id) and np.any(arr):
            return arr.astype(np.uint16, copy=False)
    rid = np.asarray(region_id, dtype=np.uint8)
    return np.asarray([np.uint16(1 << int(r)) for r in rid], dtype=np.uint16)


def _manifest_extra_arrays(manifest: dict[str, Any], n_qm: int, n_mm: int) -> dict[str, np.ndarray]:
    """从 manifest 中恢复 link atom、global index 和虚拟点电荷标记。"""

    model = manifest.get("model_inputs", {})
    qdef = manifest.get("qmmm_definition", {})
    link_mask = np.asarray(model.get("link_atom_mask", np.zeros(n_qm, dtype=np.uint8)), dtype=np.uint8)
    if len(link_mask) != n_qm:
        link_mask = np.zeros(n_qm, dtype=np.uint8)

    model_to_global = np.full(n_qm, -1, dtype=np.int32)
    real_global = np.asarray(qdef.get("qm_real_global_idx", []), dtype=np.int32)
    real_slots = np.where(link_mask == 0)[0]
    m = min(len(real_slots), len(real_global))
    if m:
        model_to_global[real_slots[:m]] = real_global[:m]

    global_to_local = {int(g): int(i) for i, g in enumerate(model_to_global) if int(g) >= 0}
    link_anchor: list[int] = []
    link_boundary: list[int] = []
    for rec in qdef.get("link_atoms", []) or []:
        anchor_global = int(rec.get("anchor_qm_index", -1))
        link_anchor.append(int(global_to_local.get(anchor_global, -1)))
        link_boundary.append(int(rec.get("boundary_mm1_index", -1)))

    atom_role = np.asarray(model.get("atom_role", []), dtype=np.uint8)
    if len(atom_role) != n_qm:
        comp = np.asarray(model.get("fragment_mask", np.zeros(n_qm, dtype=np.int16)), dtype=np.int16)
        if len(comp) != n_qm:
            comp = np.zeros(n_qm, dtype=np.int16)
        # 约定：0=口袋/其它 QM 片段，1=主片段，2=link atom。训练当前不依赖该字段，
        # 但保存它有利于可视化和后续审计。
        atom_role = np.where(comp == 0, 1, 0).astype(np.uint8)
        atom_role[link_mask > 0] = 2

    mm_global = np.full(n_mm, -1, dtype=np.int32)
    mm_real_global = np.asarray(qdef.get("mm_real_global_idx", []), dtype=np.int32)
    m = min(n_mm, len(mm_real_global))
    if m:
        mm_global[:m] = mm_real_global[:m]
    is_virtual = np.zeros(n_mm, dtype=np.uint8)
    if n_mm > len(mm_real_global):
        is_virtual[len(mm_real_global):] = 1
    virtual_count = int((qdef.get("charge_shift", {}) or {}).get("virtual_charge_count", 0) or 0)
    if virtual_count > 0:
        is_virtual[max(0, n_mm - virtual_count):] = 1
        mm_global[max(0, n_mm - virtual_count):] = -1

    return {
        "qm_link_atom_mask": link_mask.astype(np.uint8),
        "qm_atom_role": atom_role.astype(np.uint8),
        "qm_model_to_global_index": model_to_global.astype(np.int32),
        "qm_link_anchor_local_index": np.asarray(link_anchor, dtype=np.int32),
        "qm_link_boundary_mm_index": np.asarray(link_boundary, dtype=np.int32),
        "mm_global_atom_index": mm_global.astype(np.int32),
        "mm_is_virtual_charge": is_virtual.astype(np.uint8),
    }


def select_gradient_indices(region_id: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """按配置选择需要监督 grad/RDG 的稀疏点。"""

    names = cfg.get("gradient_selection", {}).get("regions", ["contact_nci", "qm_surface"])
    selected_ids = [REGION_TO_ID[name] for name in names if name in REGION_TO_ID]
    rid = np.asarray(region_id, dtype=np.uint8)
    if selected_ids:
        mask = np.isin(rid, np.asarray(selected_ids, dtype=np.uint8))
        idx = np.where(mask)[0].astype(np.int32)
    else:
        idx = np.arange(len(rid), dtype=np.int32)
    if len(idx) == 0:
        # 极端异常体系不应丢掉梯度监督；退化为全点梯度，方便暴露数据问题。
        idx = np.arange(len(rid), dtype=np.int32)
    return idx


def build_system_task(
    system_dir: str | Path,
    cfg: dict[str, Any],
    sto_table: dict[int, dict[str, np.ndarray]] | None = None,
    *,
    preload_wavefunction: bool = True,
    precompute_rho_pro: bool = True,
    cpu_worker_id: int = 0,
) -> dict[str, Any]:
    """
    CPU producer 构造单体系任务。

    这里完成 NAS manifest 读取、探针点采样、最近原子/contact pair、可选 rho_pro 和可选
    chk 预加载。GPU worker 拿到任务后只需要拷贝一次 dm_real 并执行电子结构求值。
    """

    t0 = time.perf_counter()
    system_dir = Path(system_dir)
    manifest_path = ensure_qmmm_manifest(system_dir, cfg["paths"].get("manifest_name", "qmmm_region.json"))
    manifest = load_manifest(manifest_path)
    if bool(cfg.get("validation", {}).get("require_orca_count_match", True)):
        validation_ok = manifest.get("validation", {}).get("ok")
        if validation_ok is False:
            raise ValueError(f"{system_dir.name}: ORCA manifest count validation failed: {manifest_path}")

    sampling_cfg = dict(cfg.get("sampling", {}))
    component_policy = str(sampling_cfg.get("component_policy", "fragment_mask"))
    parsed = parsed_data_from_manifest(manifest, component_policy=component_policy)
    system = str(parsed.get("system_id") or manifest.get("system_id") or system_dir.name)
    chk_path = str(parsed.get("chk_path") or "")
    if not chk_path:
        candidate = system_dir / f"{system}.chk"
        if candidate.exists():
            chk_path = str(candidate)
    if not chk_path or not Path(chk_path).exists():
        raise FileNotFoundError(f"{system}: cannot find chk file from manifest={manifest_path}")

    seed = _stable_seed(system, int(sampling_cfg.get("seed", 20260855)))
    sampling_cfg["seed"] = seed
    rng = np.random.default_rng(seed)
    sample = adaptive_qm_field_sampling(
        parsed["qm_positions"],
        parsed["qm_numbers"],
        parsed["qm_component_id"],
        parsed.get("qm_bonds"),
        sampling_cfg,
        rng=rng,
    )

    points = np.asarray(sample.points_angs, dtype=np.float32)
    region_id = np.asarray(sample.region_ids, dtype=np.uint8)
    membership = _region_membership_from_id(region_id, sample.region_membership)
    nearest_idx, nearest_dist, nearest_norm = nearest_atom_features(points, sample.atom_coords_angs, sample.atom_z)
    contact_pair = contact_component_pairs(
        points,
        sample.atom_coords_angs,
        sample.atom_z,
        sample.atom_fragment_ids,
        scale=float(sampling_cfg.get("contact_vdw_scale", 1.5)),
    )
    grad_idx = select_gradient_indices(region_id, cfg)
    extra = _manifest_extra_arrays(manifest, len(sample.atom_z), len(parsed["mm_positions"]))

    rho_pro = None
    if precompute_rho_pro:
        if sto_table is None:
            sto_table = load_sto_table(cfg["paths"]["sto_table"])
        rho_pro = compute_promolecular_rho(points, sample.atom_coords_angs, sample.atom_z, sto_table)

    cpu_wfn = None
    chk_load_seconds = 0.0
    dm_real_mb = 0.0
    wavefunction_validation = {
        "atom_count": 0,
        "coord_max_error_angs": np.nan,
        "coord_rms_error_angs": np.nan,
    }
    if preload_wavefunction:
        cpu_wfn = load_wavefunction_cpu(chk_path)
        chk_load_seconds = float(cpu_wfn.load_seconds)
        dm_real_mb = float(cpu_wfn.dm_real.nbytes / (1024 * 1024))
        wavefunction_validation = validate_wavefunction_structure(
            cpu_wfn.mol,
            sample.atom_coords_angs,
            sample.atom_z,
            coord_tolerance_angs=float(
                cfg.get("validation", {}).get("wavefunction_manifest_coord_tolerance_angs", 1e-3)
            ),
        )

    manifest_json = json.dumps(manifest, ensure_ascii=False, sort_keys=True)
    task = {
        "system": system,
        "system_dir": str(system_dir),
        "manifest_path": str(manifest_path),
        "manifest_json": manifest_json,
        "chk_path": chk_path,
        "qm_positions": np.asarray(sample.atom_coords_angs, dtype=np.float32),
        "qm_numbers": np.asarray(sample.atom_z, dtype=np.int16),
        "qm_component_id": np.asarray(sample.atom_fragment_ids, dtype=np.int16),
        "qm_bonds": np.asarray(sample.bonds, dtype=np.int32).reshape((-1, 2)),
        "mm_positions": np.asarray(parsed["mm_positions"], dtype=np.float32),
        "mm_charges": np.asarray(parsed["mm_charges"], dtype=np.float32),
        "points": points,
        "region_id": region_id,
        "region_membership": membership,
        "source_id": region_id.astype(np.uint8, copy=False),
        "nearest_atom_index": nearest_idx,
        "nearest_distance_angs": nearest_dist,
        "nearest_norm_vdw": nearest_norm,
        "contact_component_pair": contact_pair,
        "grad_point_index": grad_idx,
        "rho_pro_au": rho_pro,
        "cpu_wavefunction": cpu_wfn,
        "cpu_seconds": float(time.perf_counter() - t0),
        "chk_load_cpu_seconds": chk_load_seconds,
        "dm_real_mb": dm_real_mb,
        "sampling_stats": sample.stats,
        "sampling_config": sampling_cfg,
        "component_policy": str(parsed.get("component_policy", component_policy)),
        "wavefunction_validation": wavefunction_validation,
        **extra,
    }
    region_counts = {name: int(np.sum(region_id == REGION_TO_ID[name])) for name in REGION_NAMES}
    print(
        f"[cpu-{cpu_worker_id}] {system}: points={len(points)} regions={region_counts} "
        f"chk_load={chk_load_seconds:.2f}s dm_real_mb={dm_real_mb:.1f}",
        flush=True,
    )
    return task


def build_gpu_payload(
    task: dict[str, Any],
    cfg: dict[str, Any],
    sto_table: dict[int, dict[str, np.ndarray]],
    gpu_id: int,
) -> dict[str, Any]:
    """GPU worker 对单个体系完成 rho/grad/Hessian/dg_inter 求值并组装写盘 payload。"""

    system = task["system"]
    t0 = time.perf_counter()
    ctx = None
    cpu_data = task.pop("cpu_wavefunction", None)
    try:
        ctx = load_wavefunction_context(task["chk_path"], gpu_id, cpu_data=cpu_data)
        validation_metrics = task.get("wavefunction_validation", {})
        if int(validation_metrics.get("atom_count", 0) or 0) <= 0:
            task["wavefunction_validation"] = validate_wavefunction_structure(
                ctx.mol,
                task["qm_positions"],
                task["qm_numbers"],
                coord_tolerance_angs=float(
                    cfg.get("validation", {}).get("wavefunction_manifest_coord_tolerance_angs", 1e-3)
                ),
            )
        points = np.asarray(task["points"], dtype=np.float32)
        grad_idx = np.asarray(task["grad_point_index"], dtype=np.int32)
        rho_au, grad_au, rho_batch_used = eval_sparse_rho_grad_with_context_adaptive(
            points,
            grad_idx,
            ctx,
            int(cfg["hardware"].get("rho_grad_batch_size", 30000)),
            min_batch_size=int(cfg["hardware"].get("min_rho_grad_batch_size", 1024)),
        )
        if len(grad_idx):
            rdg = rdg_from_rho_grad(rho_au[grad_idx].astype(np.float64), grad_au.astype(np.float64)).astype(np.float32)
        else:
            rdg = np.zeros((0,), dtype=np.float32)

        hcfg = cfg.get("hessian_selection", {})
        rho_max = float(hcfg.get("rho_max_au", 0.10))
        rdg_max = float(hcfg.get("rdg_max", 0.50))
        hessian_mask = (rho_au[grad_idx] <= rho_max) & (rdg <= rdg_max) if len(grad_idx) else np.zeros((0,), dtype=bool)
        hessian_grad_local_idx = np.where(hessian_mask)[0].astype(np.int32)
        nci_idx = grad_idx[hessian_grad_local_idx].astype(np.int32)
        hessian, lambda2, sl2rho, hessian_batch_used = eval_hessian_subset_with_context_adaptive(
            points[nci_idx],
            ctx,
            int(cfg["hardware"].get("hessian_batch_size", 10000)),
            min_batch_size=int(cfg["hardware"].get("min_hessian_batch_size", 256)),
        )
    finally:
        release_wavefunction_context(ctx)
        task.pop("cpu_wavefunction", None)

    rho_pro = task.get("rho_pro_au")
    if rho_pro is None:
        rho_pro = compute_promolecular_rho(task["points"], task["qm_positions"], task["qm_numbers"], sto_table)

    if len(nci_idx):
        delta_g = compute_multi_component_dg_inter(
            rho_au[nci_idx],
            grad_au[hessian_grad_local_idx],
            np.asarray(task["qm_positions"], dtype=np.float64) * ANGS_TO_BOHR,
            task["qm_numbers"],
            task["qm_component_id"],
            np.asarray(task["points"], dtype=np.float64)[nci_idx] * ANGS_TO_BOHR,
            sto_table,
        )
    else:
        delta_g = np.zeros((0,), dtype=np.float32)

    gpu_seconds = float(time.perf_counter() - t0)
    payload = {
        **task,
        "rho_au": rho_au.astype(np.float32, copy=False),
        "grad_rho_au": grad_au.astype(np.float32, copy=False),
        "rdg": rdg.astype(np.float32, copy=False),
        "rdg_point_index": np.asarray(grad_idx, dtype=np.int32),
        "rho_pro_au": np.asarray(rho_pro, dtype=np.float32),
        "nci_point_index": nci_idx.astype(np.int32),
        "nci_grad_local_index": hessian_grad_local_idx.astype(np.int32),
        "delta_g_inter_au": delta_g.astype(np.float32, copy=False),
        "hessian_rho_au": hessian.astype(np.float32, copy=False),
        "lambda2_au": lambda2.astype(np.float32, copy=False),
        "sign_lambda2_rho_au": sl2rho.astype(np.float32, copy=False),
        "selection_reason": np.full(len(nci_idx), HESSIAN_REASON_RHO_RDG_THRESHOLD, dtype=np.uint8),
        "gpu_seconds": gpu_seconds,
        "rho_grad_batch_used": int(rho_batch_used),
        "hessian_batch_used": int(hessian_batch_used),
        "hessian_rho_max_au": float(cfg["hessian_selection"].get("rho_max_au", 0.10)),
        "hessian_rdg_max": float(cfg["hessian_selection"].get("rdg_max", 0.50)),
        "gradient_selection_definition": str(cfg.get("gradient_selection", {}).get("definition", "")),
    }
    print(
        f"[gpu-{gpu_id}] {system}: points={len(payload['points'])} grad_subset={len(grad_idx)} "
        f"nci_subset={len(nci_idx)} rho_batch={rho_batch_used} hessian_batch={hessian_batch_used} "
        f"chk_load_cpu={payload.get('chk_load_cpu_seconds', 0.0):.2f}s time={gpu_seconds:.2f}s",
        flush=True,
    )
    return payload


def _stats_json(payload: dict[str, Any], cfg: dict[str, Any]) -> str:
    """生成写入 HDF5 的轻量统计信息，方便后续审计。"""

    region_id = np.asarray(payload["region_id"], dtype=np.uint8)
    stats = {
        "system": payload["system"],
        "points": int(len(payload["points"])),
        "grad_subset": int(len(payload["grad_point_index"])),
        "nci_subset": int(len(payload["nci_point_index"])),
        "region_counts": {name: int(np.sum(region_id == REGION_TO_ID[name])) for name in REGION_NAMES},
        "rho_min_au": float(np.nanmin(payload["rho_au"])) if len(payload["rho_au"]) else 0.0,
        "rho_max_au": float(np.nanmax(payload["rho_au"])) if len(payload["rho_au"]) else 0.0,
        "rho_pro_min_au": float(np.nanmin(payload["rho_pro_au"])) if len(payload["rho_pro_au"]) else 0.0,
        "rho_pro_max_au": float(np.nanmax(payload["rho_pro_au"])) if len(payload["rho_pro_au"]) else 0.0,
        "rdg_min": float(np.nanmin(payload["rdg"])) if len(payload["rdg"]) else 0.0,
        "rdg_max": float(np.nanmax(payload["rdg"])) if len(payload["rdg"]) else 0.0,
        "delta_g_max_au": float(np.nanmax(payload["delta_g_inter_au"])) if len(payload["delta_g_inter_au"]) else 0.0,
        "sampling": _jsonable(payload.get("sampling_stats", {})),
        "config": _jsonable(cfg.get("sampling", {})),
    }
    return json.dumps(stats, ensure_ascii=False, sort_keys=True)


def write_qmfield_group(h5: h5py.File, payload: dict[str, Any], cfg: dict[str, Any]) -> None:
    """
    原子化写入单个体系。

    若写入中途失败，group 会保持 ``complete=False`` 或被删除；下次 resume 会清理未完成
    group。训练 Dataset 也只接受 ``complete=True``，因此不会读到半成品体系。
    """

    system = payload["system"]
    if system in h5:
        del h5[system]
    g = h5.create_group(system)
    g.attrs["schema_version"] = "qmfield-1.2"
    g.attrs["complete"] = False
    g.attrs["sampling_method"] = "adaptive_whole_qm"
    g.attrs["component_policy"] = str(payload.get("component_policy", "fragment_mask"))
    g.attrs["coordinate_unit"] = "angstrom"
    g.attrs["quantum_property_unit"] = "atomic_unit"
    g.attrs["gradient_storage"] = "sparse_region_subset"
    g.attrs["gradient_selection_definition"] = payload.get("gradient_selection_definition", "")
    g.attrs["rdg_storage"] = "sparse_gradient_subset"
    g.attrs["dg_inter_definition"] = "multi_connected_component_igmh"
    g.attrs["dg_inter_storage"] = "sparse_nci_subset"
    g.attrs["hessian_selection_definition"] = "contact/surface sparse gradient points with rho<=0.10 AND RDG<=0.50"

    qmg = g.create_group("qm")
    write_dataset(qmg, "positions_angs", np.asarray(payload["qm_positions"], dtype=np.float32))
    write_dataset(qmg, "atomic_numbers", np.asarray(payload["qm_numbers"], dtype=np.int16))
    write_dataset(qmg, "bonds", np.asarray(payload["qm_bonds"], dtype=np.int32).reshape((-1, 2)))
    write_dataset(qmg, "component_id", np.asarray(payload["qm_component_id"], dtype=np.int16))
    write_dataset(qmg, "atom_role", np.asarray(payload["qm_atom_role"], dtype=np.uint8))
    write_dataset(qmg, "link_atom_mask", np.asarray(payload["qm_link_atom_mask"], dtype=np.uint8))
    write_dataset(qmg, "model_to_global_index", np.asarray(payload["qm_model_to_global_index"], dtype=np.int32))
    write_dataset(qmg, "link_anchor_local_index", np.asarray(payload["qm_link_anchor_local_index"], dtype=np.int32))
    write_dataset(qmg, "link_boundary_mm_index", np.asarray(payload["qm_link_boundary_mm_index"], dtype=np.int32))

    mmg = g.create_group("mm")
    write_dataset(mmg, "positions_angs", np.asarray(payload["mm_positions"], dtype=np.float32))
    write_dataset(mmg, "charges_e", np.asarray(payload["mm_charges"], dtype=np.float32))
    write_dataset(mmg, "global_atom_index", np.asarray(payload["mm_global_atom_index"], dtype=np.int32))
    write_dataset(mmg, "is_virtual_charge", np.asarray(payload["mm_is_virtual_charge"], dtype=np.uint8))

    pg = g.create_group("points")
    write_dataset(pg, "xyz_angs", np.asarray(payload["points"], dtype=np.float32))
    write_dataset(pg, "region_id", np.asarray(payload["region_id"], dtype=np.uint8))
    write_dataset(pg, "region_membership", np.asarray(payload["region_membership"], dtype=np.uint16))
    write_dataset(pg, "source_id", np.asarray(payload["source_id"], dtype=np.uint8))
    write_dataset(pg, "nearest_atom_index", np.asarray(payload["nearest_atom_index"], dtype=np.int32))
    write_dataset(pg, "nearest_distance_angs", np.asarray(payload["nearest_distance_angs"], dtype=np.float32))
    write_dataset(pg, "nearest_norm_vdw", np.asarray(payload["nearest_norm_vdw"], dtype=np.float32))
    write_dataset(pg, "contact_component_pair", np.asarray(payload["contact_component_pair"], dtype=np.int16))

    lg = g.create_group("labels")
    write_dataset(lg, "rho_au", np.asarray(payload["rho_au"], dtype=np.float32))
    write_dataset(lg, "rho_pro_au", np.asarray(payload["rho_pro_au"], dtype=np.float32))
    write_dataset(lg, "grad_point_index", np.asarray(payload["grad_point_index"], dtype=np.int32))
    write_dataset(lg, "grad_rho_au", np.asarray(payload["grad_rho_au"], dtype=np.float32))
    write_dataset(lg, "rdg_point_index", np.asarray(payload["rdg_point_index"], dtype=np.int32))
    write_dataset(lg, "rdg", np.asarray(payload["rdg"], dtype=np.float32))

    ng = g.create_group("nci")
    write_dataset(ng, "point_index", np.asarray(payload["nci_point_index"], dtype=np.int32))
    write_dataset(ng, "grad_local_index", np.asarray(payload["nci_grad_local_index"], dtype=np.int32))
    write_dataset(ng, "delta_g_inter_au", np.asarray(payload["delta_g_inter_au"], dtype=np.float32))
    write_dataset(ng, "hessian_rho_au", np.asarray(payload["hessian_rho_au"], dtype=np.float32))
    write_dataset(ng, "lambda2_au", np.asarray(payload["lambda2_au"], dtype=np.float32))
    write_dataset(ng, "sign_lambda2_rho_au", np.asarray(payload["sign_lambda2_rho_au"], dtype=np.float32))
    write_dataset(ng, "selection_reason", np.asarray(payload["selection_reason"], dtype=np.uint8))

    sg = g.create_group("sampling")
    write_dataset(sg, "region_names", np.asarray([np.bytes_(name) for name in REGION_NAMES]))
    candidate_counts = [int(payload.get("sampling_stats", {}).get("region_counts", {}).get(name, 0)) for name in REGION_NAMES]
    final_counts = [int(np.sum(np.asarray(payload["region_id"]) == REGION_TO_ID[name])) for name in REGION_NAMES]
    write_dataset(sg, "candidate_counts", np.asarray(candidate_counts, dtype=np.int32))
    write_dataset(sg, "final_counts", np.asarray(final_counts, dtype=np.int32))
    sampling_cfg = dict(payload.get("sampling_config", cfg.get("sampling", {})))
    sampling_cfg["sto_table"] = cfg["paths"].get("sto_table", "")
    write_string_dataset(sg, "config_json", json.dumps(_jsonable(sampling_cfg), ensure_ascii=False, sort_keys=True))
    write_string_dataset(sg, "stats_json", _stats_json(payload, cfg))

    mg = g.create_group("metadata")
    write_string_dataset(mg, "system_dir", payload["system_dir"])
    write_string_dataset(mg, "chk_path", payload["chk_path"])
    write_string_dataset(mg, "manifest_json", payload["manifest_json"])
    write_dataset(mg, "gpu_seconds", np.asarray(payload["gpu_seconds"], dtype=np.float32), compression=None)
    write_dataset(mg, "cpu_seconds", np.asarray(payload.get("cpu_seconds", 0.0), dtype=np.float32), compression=None)
    write_dataset(mg, "chk_load_cpu_seconds", np.asarray(payload.get("chk_load_cpu_seconds", 0.0), dtype=np.float32), compression=None)
    write_dataset(mg, "dm_real_mb", np.asarray(payload.get("dm_real_mb", 0.0), dtype=np.float32), compression=None)
    wavefunction_validation = payload.get("wavefunction_validation", {}) or {}
    write_dataset(
        mg,
        "wavefunction_atom_count",
        np.asarray(wavefunction_validation.get("atom_count", 0), dtype=np.int32),
        compression=None,
    )
    write_dataset(
        mg,
        "wavefunction_manifest_coord_max_error_angs",
        np.asarray(wavefunction_validation.get("coord_max_error_angs", np.nan), dtype=np.float32),
        compression=None,
    )
    write_dataset(
        mg,
        "wavefunction_manifest_coord_rms_error_angs",
        np.asarray(wavefunction_validation.get("coord_rms_error_angs", np.nan), dtype=np.float32),
        compression=None,
    )
    write_dataset(mg, "rho_grad_batch_used", np.asarray(payload["rho_grad_batch_used"], dtype=np.int32), compression=None)
    write_dataset(mg, "hessian_batch_used", np.asarray(payload["hessian_batch_used"], dtype=np.int32), compression=None)
    write_dataset(mg, "hessian_rho_max_au", np.asarray(payload["hessian_rho_max_au"], dtype=np.float32), compression=None)
    write_dataset(mg, "hessian_rdg_max", np.asarray(payload["hessian_rdg_max"], dtype=np.float32), compression=None)
    write_string_dataset(mg, "gradient_selection_definition", payload.get("gradient_selection_definition", ""))

    g.attrs["complete"] = True


def _group_is_complete(obj: Any) -> bool:
    return isinstance(obj, h5py.Group) and bool(obj.attrs.get("complete", False))


def _load_shard_member_cache(path: Path) -> list[str] | None:
    """Load a validated member-list cache without traversing a large HDF5 shard.

    The training data loader already writes member caches for the release shards.  A
    resume scan only needs the names of complete top-level groups; reopening every
    multi-GB NFS file in append mode can otherwise take many minutes before any GPU
    work starts.  Cache entries are accepted only when their recorded file size
    matches the current shard, so an appended/changed shard falls back to the exact
    HDF5 scan below.
    """

    cache_dir = _PROJECT_ROOT / "manifests" / "qmfield_member_cache"
    if not cache_dir.is_dir():
        return None
    try:
        current_size = int(path.stat().st_size)
    except OSError:
        return None
    candidates = sorted(cache_dir.glob(f"{path.stem}.*.members.json"))
    for cache_path in candidates:
        try:
            with cache_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            if int(payload.get("version", -1)) != 1:
                continue
            if int(payload.get("size", -1)) != current_size:
                continue
            members = payload.get("members")
            if not isinstance(members, list) or not members or not all(isinstance(x, str) for x in members):
                continue
            return [str(x) for x in members]
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
    return None


def scan_completed_and_cleanup(
    output_dir: str | Path,
    prefix: str,
    cleanup_incomplete: bool = True,
) -> set[str]:
    """扫描已有 HDF5 shard，返回 complete=True 的体系，并按需删除未完成 group。"""

    out = Path(output_dir)
    completed: set[str] = set()
    for path in sorted(out.glob(f"{prefix}*.h5")):
        cached_members = _load_shard_member_cache(path)
        if cached_members is not None:
            completed.update(cached_members)
            print(
                f"[scan-cache] {path.name}: complete_groups={len(cached_members)} "
                f"(size-validated; skipped NFS HDF5 traversal)",
                flush=True,
            )
            continue
        with h5py.File(path, "a", libver="latest") as h5:
            for name in list(h5.keys()):
                obj = h5[name]
                if _group_is_complete(obj):
                    completed.add(str(name))
                elif isinstance(obj, h5py.Group) and cleanup_incomplete:
                    print(f"[resume] remove incomplete group {path.name}:{name}", flush=True)
                    del h5[name]
            h5.flush()
    return completed


def _missing_raw_orca_inputs(system_dir: Path) -> list[str]:
    """返回从原始 ORCA 目录重建 manifest/采样所缺少的文件类别。"""

    checks = {
        "*.inp": any(system_dir.glob("*.inp")),
        "*.ORCAFF.prms": any(system_dir.glob("*.ORCAFF.prms")),
        "QMMM coordinates": any(system_dir.glob("*QMMM.xyz"))
        or any(system_dir.glob("*.xyz"))
        or any(system_dir.glob("*QMMM.cif"))
        or any(system_dir.glob("*.cif")),
        "*.chk": any(system_dir.glob("*.chk")),
    }
    return [label for label, present in checks.items() if not present]


def scan_system_dirs(
    data_dir: str | Path,
    manifest_name: str,
    completed: set[str],
    limit: int = 0,
    *,
    build_missing_manifests: bool = True,
    candidate_systems: list[str] | None = None,
) -> list[Path]:
    """扫描待处理体系目录，并按需接纳可重建 manifest 的原始 ORCA 目录。

    旧实现先要求 ``qmmm_region.json`` 已存在，因而永远不会执行
    :func:`ensure_qmmm_manifest` 的自动重建分支。这里在入队前只做便宜的文件级预检；
    具体内容和 ORCA 计数仍由 CPU producer 严格验证。
    """

    root = Path(data_dir)
    t0 = time.perf_counter()
    jobs: list[Path] = []
    skipped_invalid: list[tuple[str, str]] = []
    scanned = 0
    print(f"[scan] scanning NAS systems under {root}", flush=True)
    # ``Path.iterdir()`` followed by ``Path.is_dir()`` can issue an extra stat
    # RPC for every entry on NFS.  ``scandir`` exposes the directory-entry type
    # directly and keeps the initial raw-directory enumeration bounded by one
    # readdir pass plus the few checks needed for genuinely pending systems.
    if candidate_systems is not None:
        # A caller can provide a trusted completed-ORCA snapshot (for example,
        # the converter's progress log).  Avoiding a full NFS readdir here is
        # important for the release tree, which contains tens of thousands of
        # directories.  Per-candidate existence checks remain cheap and make
        # stale log entries harmless.
        system_dirs = [root / str(name) for name in candidate_systems]
    else:
        try:
            with os.scandir(root) as entries:
                system_dirs = [Path(entry.path) for entry in entries if entry.is_dir(follow_symlinks=False)]
        except OSError as exc:
            raise RuntimeError(f"cannot enumerate raw system directory {root}: {exc}") from exc
    trusted_candidates = candidate_systems is not None
    for system_dir in sorted(system_dirs, key=lambda p: p.name):
        scanned += 1
        system = system_dir.name
        if system in completed:
            continue
        if trusted_candidates:
            # The converter progress log only contributes SUCCESS/SKIPPED
            # entries, both of which imply a canonical .chk exists.  Defer any
            # stale-entry failure to the normal CPU-worker validation instead
            # of issuing several NFS glob/stat calls per directory here.
            jobs.append(system_dir)
            if len(jobs) % 100 == 0:
                print(
                    f"[scan] pending={len(jobs)} scanned={scanned} elapsed={time.perf_counter() - t0:.1f}s "
                    f"latest={system}",
                    flush=True,
                )
            if limit > 0 and len(jobs) >= int(limit):
                break
            continue
        manifest_exists = (system_dir / manifest_name).exists()
        if not manifest_exists:
            if not bool(build_missing_manifests):
                skipped_invalid.append((system, f"missing {manifest_name}; auto-build disabled"))
                continue
            missing = _missing_raw_orca_inputs(system_dir)
            if missing:
                skipped_invalid.append((system, "missing " + ", ".join(missing)))
                continue
        jobs.append(system_dir)
        if len(jobs) % 100 == 0:
            print(
                f"[scan] pending={len(jobs)} scanned={scanned} elapsed={time.perf_counter() - t0:.1f}s "
                f"latest={system}",
                flush=True,
            )
        if limit > 0 and len(jobs) >= int(limit):
            break
    print(
        f"[scan] pending={len(jobs)} scanned={scanned} completed={len(completed)} "
        f"skipped_invalid={len(skipped_invalid)}",
        flush=True,
    )
    for system, reason in skipped_invalid[:20]:
        print(f"[scan-skip] {system}: {reason}", flush=True)
    if len(skipped_invalid) > 20:
        print(f"[scan-skip] ... {len(skipped_invalid) - 20} additional invalid directories", flush=True)
    return jobs


def load_candidate_systems_from_progress(path: str | Path) -> list[str]:
    """Read the latest converter status for each folder from a JSONL log."""

    latest: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            folder = record.get("folder")
            status = record.get("status")
            if isinstance(folder, str) and folder and isinstance(status, str):
                latest[folder] = status
    candidates = sorted(name for name, status in latest.items() if status in {"SUCCESS", "SKIPPED"})
    return candidates


def _next_shard_path(output_dir: Path, prefix: str, shard_idx: int) -> Path:
    return output_dir / f"{prefix}{int(shard_idx):03d}.h5"


def _initial_shard(output_dir: str | Path, prefix: str, max_items_per_file: int) -> tuple[int, int]:
    """找到可以继续追加的 shard 编号和当前 group 数。"""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(out.glob(f"{prefix}*.h5"))
    if not paths:
        return 1, 0
    last = paths[-1]
    stem = last.stem
    try:
        idx = int(stem.replace(prefix.rstrip("_"), "").strip("_"))
    except Exception:
        idx = len(paths)
    with h5py.File(last, "a", libver="latest") as h5:
        count = sum(1 for key in h5.keys() if isinstance(h5[key], h5py.Group))
    if count >= int(max_items_per_file):
        return idx + 1, 0
    return idx, count


def writer_loop(write_q: mp.Queue, cfg: dict[str, Any]) -> None:
    """单进程 HDF5 writer，避免多个进程同时写同一个 HDF5 文件。"""

    out_dir = Path(cfg["paths"]["output_dir"])
    prefix = str(cfg["paths"].get("file_prefix", "qmfield_"))
    max_items = int(cfg["storage"].get("max_items_per_file", 1000))
    shard_idx, shard_count = _initial_shard(out_dir, prefix, max_items)
    h5_path = _next_shard_path(out_dir, prefix, shard_idx)
    h5 = h5py.File(h5_path, "a", libver="latest")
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
            if shard_count >= max_items:
                h5.close()
                shard_idx += 1
                shard_count = 0
                h5_path = _next_shard_path(out_dir, prefix, shard_idx)
                h5 = h5py.File(h5_path, "a", libver="latest")
            try:
                write_qmfield_group(h5, payload, cfg)
                h5.flush()
                shard_count += 1
                written_total += 1
                print(
                    f"[writer] written_total={written_total} shard={h5_path.name} "
                    f"shard_count={shard_count}/{max_items} system={system} "
                    f"points={len(payload['points'])} nci_subset={len(payload['nci_point_index'])} wrote=1",
                    flush=True,
                )
            except Exception as exc:
                if system in h5:
                    del h5[system]
                    h5.flush()
                print(f"[writer-fail] {system}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc()
    finally:
        h5.close()


def cpu_worker_loop(worker_id: int, job_q: mp.Queue, ready_q: mp.Queue, cfg: dict[str, Any]) -> None:
    """CPU producer：采样、rho_pro 和可选 chk 预加载。"""

    sto_table = None
    if bool(cfg["hardware"].get("precompute_rho_pro_in_cpu", True)):
        sto_table = load_sto_table(cfg["paths"]["sto_table"])
    preload = bool(cfg["hardware"].get("preload_wavefunction_in_cpu", True))
    precompute_rho_pro = bool(cfg["hardware"].get("precompute_rho_pro_in_cpu", True))
    while True:
        system_dir = job_q.get()
        if system_dir is None:
            break
        try:
            task = build_system_task(
                system_dir,
                cfg,
                sto_table,
                preload_wavefunction=preload,
                precompute_rho_pro=precompute_rho_pro,
                cpu_worker_id=worker_id,
            )
            t_put = time.perf_counter()
            ready_q.put(task)
            put_wait = time.perf_counter() - t_put
            if put_wait > 1.0:
                print(f"[cpu-{worker_id}] put_wait={put_wait:.2f}s system={task['system']}", flush=True)
        except Exception as exc:
            system = Path(system_dir).name
            print(f"[cpu-fail] {system}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()


def gpu_worker_loop(worker_id: int, gpu_id: int, ready_q: mp.Queue, write_q: mp.Queue, cfg: dict[str, Any]) -> None:
    """GPU worker：每个体系复用一个 WavefunctionContext 完成所有电子结构求值。"""

    sto_table = load_sto_table(cfg["paths"]["sto_table"])
    while True:
        task = ready_q.get()
        if task is None:
            print(f"[gpu-{gpu_id}] stop", flush=True)
            break
        system = task.get("system", "<unknown>")
        try:
            payload = build_gpu_payload(task, cfg, sto_table, gpu_id)
            write_q.put({"ok": True, "payload": payload})
        except Exception as exc:
            print(f"[gpu-fail] {system}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()
            write_q.put({"ok": False, "system": system, "error": f"{type(exc).__name__}: {exc}"})


def run_sequential(jobs: list[Path], cfg: dict[str, Any]) -> None:
    """小规模测试用单进程路径，便于定位错误。"""

    sto_table = load_sto_table(cfg["paths"]["sto_table"])
    out_dir = Path(cfg["paths"]["output_dir"])
    prefix = str(cfg["paths"].get("file_prefix", "qmfield_"))
    max_items = int(cfg["storage"].get("max_items_per_file", 1000))
    shard_idx, shard_count = _initial_shard(out_dir, prefix, max_items)
    h5_path = _next_shard_path(out_dir, prefix, shard_idx)
    gpu_id = int(cfg["hardware"]["gpu_ids"][0])
    with h5py.File(h5_path, "a", libver="latest") as h5:
        for i, system_dir in enumerate(jobs, start=1):
            if shard_count >= max_items:
                h5.close()
                shard_idx += 1
                shard_count = 0
                h5_path = _next_shard_path(out_dir, prefix, shard_idx)
                h5 = h5py.File(h5_path, "a", libver="latest")
            task = build_system_task(
                system_dir,
                cfg,
                sto_table,
                preload_wavefunction=bool(cfg["hardware"].get("preload_wavefunction_in_cpu", True)),
                precompute_rho_pro=bool(cfg["hardware"].get("precompute_rho_pro_in_cpu", True)),
            )
            payload = build_gpu_payload(task, cfg, sto_table, gpu_id)
            write_qmfield_group(h5, payload, cfg)
            h5.flush()
            shard_count += 1
            print(f"[seq] {i}/{len(jobs)} wrote {payload['system']} -> {h5_path.name}", flush=True)


def run_parallel(jobs: list[Path], cfg: dict[str, Any]) -> None:
    """生产者-消费者并行固化流程。"""

    # CUDA/CuPy contexts are not fork-safe.  Use spawn so the GPU worker
    # initializes CUDA in a fresh interpreter instead of inheriting a runtime
    # that may have been touched by the parent or by imported modules.
    ctx = mp.get_context("spawn")
    task_q_size = int(cfg["hardware"].get("task_queue_size", 64))
    ready_q_size = int(cfg["hardware"].get("preloaded_task_queue_size", 6))
    write_q_size = int(cfg["hardware"].get("write_queue_size", 16))
    job_q = ctx.Queue(maxsize=max(1, task_q_size))
    ready_q = ctx.Queue(maxsize=max(1, ready_q_size))
    write_q = ctx.Queue(maxsize=max(1, write_q_size))

    writer = ctx.Process(target=writer_loop, args=(write_q, cfg), name="qmfield-writer")
    writer.start()

    cpu_workers = []
    for i in range(int(cfg["hardware"].get("num_cpu_workers", 1))):
        p = ctx.Process(target=cpu_worker_loop, args=(i, job_q, ready_q, cfg), name=f"qmfield-cpu-{i}")
        p.start()
        cpu_workers.append(p)

    gpu_workers = []
    for i, gpu_id in enumerate(_parse_gpu_ids(cfg["hardware"].get("gpu_ids", [0]))):
        p = ctx.Process(target=gpu_worker_loop, args=(i, int(gpu_id), ready_q, write_q, cfg), name=f"qmfield-gpu-{gpu_id}")
        p.start()
        gpu_workers.append(p)

    for job in jobs:
        job_q.put(str(job))
    for _ in cpu_workers:
        job_q.put(None)

    for p in cpu_workers:
        p.join()
    for _ in gpu_workers:
        ready_q.put(None)
    for p in gpu_workers:
        p.join()
    write_q.put(None)
    writer.join()

    failed = [p for p in cpu_workers + gpu_workers + [writer] if p.exitcode not in (0, None)]
    if failed:
        raise RuntimeError("Some QMField worker processes failed: " + ", ".join(f"{p.name}={p.exitcode}" for p in failed))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="生成基础 QMField nested-schema HDF5 数据集。")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--file_prefix", default=None)
    parser.add_argument("--manifest_name", default=None)
    parser.add_argument(
        "--build_missing_manifests",
        dest="build_missing_manifests",
        action="store_true",
        default=None,
        help="接纳缺少 manifest 但原始 ORCA 文件完整的目录，并在 CPU producer 中自动重建。",
    )
    parser.add_argument(
        "--no_build_missing_manifests",
        dest="build_missing_manifests",
        action="store_false",
        help="只处理已经存在 manifest 的目录。",
    )
    parser.add_argument("--sto_table", default=None)
    parser.add_argument("--gpu_ids", default=None)
    parser.add_argument("--num_cpu_workers", type=int, default=None)
    parser.add_argument("--rho_grad_batch_size", type=int, default=None)
    parser.add_argument("--hessian_batch_size", type=int, default=None)
    parser.add_argument("--min_rho_grad_batch_size", type=int, default=None)
    parser.add_argument("--min_hessian_batch_size", type=int, default=None)
    parser.add_argument("--max_items_per_file", type=int, default=None)
    parser.add_argument("--target_total_points", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--candidate_systems_file",
        type=Path,
        default=None,
        help="可选的已完成原始体系名快照（每行一个目录名）；避免大规模 NFS 根目录枚举。",
    )
    parser.add_argument(
        "--candidate_progress_log",
        type=Path,
        default=None,
        help="直接从 ORCA 转换 JSONL 进度日志提取最新 SUCCESS/SKIPPED 体系，避免 NFS 根目录枚举。",
    )
    parser.add_argument(
        "--component_policy",
        choices=["fragment_mask", "connected_components"],
        default=None,
        help="contact/NCI 片段策略；显式水全界面采样建议 connected_components。",
    )
    parser.add_argument("--limit", "--limit_systems", dest="limit", type=int, default=0)
    parser.add_argument("--sequential", action="store_true", help="单进程调试路径，只建议小样本测试使用。")
    parser.add_argument("--preload_wavefunction_in_cpu", dest="preload_wavefunction_in_cpu", action="store_true", default=None)
    parser.add_argument("--no_preload_wavefunction_in_cpu", dest="preload_wavefunction_in_cpu", action="store_false")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    cfg = apply_cli_overrides(load_config(args.config), args)
    cfg["hardware"]["gpu_ids"] = _parse_gpu_ids(cfg["hardware"].get("gpu_ids", [0]))

    completed = scan_completed_and_cleanup(
        cfg["paths"]["output_dir"],
        str(cfg["paths"].get("file_prefix", "qmfield_")),
        cleanup_incomplete=bool(cfg["storage"].get("cleanup_incomplete_on_resume", True)),
    )
    candidate_systems = None
    if args.candidate_systems_file is not None:
        with args.candidate_systems_file.open("r", encoding="utf-8") as f:
            candidate_systems = [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]
        print(f"[scan] using candidate_systems_file={args.candidate_systems_file} entries={len(candidate_systems)}", flush=True)
    if args.candidate_progress_log is not None:
        candidate_systems = load_candidate_systems_from_progress(args.candidate_progress_log)
        print(
            f"[scan] using candidate_progress_log={args.candidate_progress_log} "
            f"latest_complete_entries={len(candidate_systems)}",
            flush=True,
        )
    jobs = scan_system_dirs(
        cfg["paths"]["data_dir"],
        str(cfg["paths"].get("manifest_name", "qmmm_region.json")),
        completed,
        limit=int(args.limit),
        build_missing_manifests=bool(cfg["paths"].get("build_missing_manifests", True)),
        candidate_systems=candidate_systems,
    )
    print(
        f"[main] data_dir={cfg['paths']['data_dir']} output={cfg['paths']['output_dir']} "
        f"gpu_ids={cfg['hardware']['gpu_ids']} cpu_workers={cfg['hardware']['num_cpu_workers']} "
        f"target_points={cfg['sampling']['target_total_points']} "
        f"component_policy={cfg['sampling'].get('component_policy', 'fragment_mask')} "
        f"build_missing_manifests={cfg['paths'].get('build_missing_manifests', True)} "
        f"preload_wavefunction_in_cpu={cfg['hardware']['preload_wavefunction_in_cpu']} "
        f"max_items_per_file={cfg['storage']['max_items_per_file']} "
        f"limit={args.limit if args.limit else 'FULL'}",
        flush=True,
    )
    if not jobs:
        print("[main] no pending systems", flush=True)
        return 0

    if args.sequential or len(cfg["hardware"]["gpu_ids"]) == 1 and int(cfg["hardware"].get("num_cpu_workers", 1)) <= 0:
        run_sequential(jobs, cfg)
    else:
        run_parallel(jobs, cfg)
    print("[main] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
