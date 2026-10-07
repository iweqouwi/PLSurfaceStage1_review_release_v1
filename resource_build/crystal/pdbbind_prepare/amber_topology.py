"""Utilities for reading MISATO AMBER topology/restart files.

The first implementation prefers ParmEd when available. A lightweight parser is
kept as fallback for the fields needed by this project.

Use these helpers only in offline preprocessing. Training should consume the
HDF5 tensors written by pipeline/preprocess_misato_surface.py.
"""

from __future__ import annotations

import gzip
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

# AMBER 拓扑文件中的电荷被乘以了 18.2223 进行存储（为了与旧的能量单位兼容）。
# 在提取时需要除以这个常数，将其转换为标准的基本电荷单位（e）。
AMBER_CHARGE_SCALE = 18.2223

# 标准氨基酸残基名称集合（包含 AMBER 特有的质子化状态变体，如 HID, HIE, HIP 等）
PROTEIN_RESIDUES = {
    "ALA", "ARG", "ASN", "ASP", "ASH", "CYS", "CYX", "CYM", "GLN", "GLU",
    "GLH", "GLY", "HIS", "HID", "HIE", "HIP", "ILE", "LEU", "LYS", "LYN",
    "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}

# 常见的水分子残基名称
WATER_RESIDUES = {"HOH", "WAT", "SOL", "TIP3", "TIP3P", "SPC"}

# 常见的离子残基名称
ION_RESIDUES = {
    "NA", "NA+", "SOD", "K", "K+", "CL", "CL-", "CLA", "MG", "MG2",
    "MG2+", "CA", "CA2", "CA2+", "ZN", "MN", "FE", "CU",
}

# 元素符号到原子序数的映射字典，用于在拓扑文件中缺失原子序数时进行推断
ELEMENT_TO_Z = {
    "H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16,
    "CL": 17, "BR": 35, "I": 53,
}


@dataclass(frozen=True)
class AmberSystem:
    """Full-atom dry/wet AMBER system with coordinates and partial charges.
    
    用于存储解析后的 AMBER 系统的核心数据结构。
    包含原子的名称、残基信息、原子序数、部分电荷以及 3D 坐标。
    """
    atom_names: np.ndarray      # shape: (N,) string
    residue_names: np.ndarray   # shape: (N,) string
    residue_ids: np.ndarray     # shape: (N,) int32，原子所属残基的索引
    atomic_numbers: np.ndarray  # shape: (N,) int16，原子序数 (Z)
    charges: np.ndarray         # shape: (N,) float32，部分电荷
    coords: np.ndarray          # shape: (N, 3) float32，xyz 空间坐标
    bonds: np.ndarray | None = None  # shape: (B, 2) int32，0-based atom index pairs

    @property
    def num_atoms(self) -> int:
        """返回系统中原子的总数"""
        return int(self.coords.shape[0])


def _read_text(path: str) -> str:
    """读取文本文件，自动处理 gzip 压缩格式。"""
    if path.endswith(".gz"):
        with gzip.open(path, "rt", errors="replace") as f:
            return f.read()
    with open(path, "rt", errors="replace") as f:
        return f.read()


def _parse_prmtop_flags(path: str) -> Dict[str, List[str]]:
    """
    解析 AMBER 拓扑 (.prmtop) 文件的分块结构。
    
    AMBER prmtop 是典型的基于 Fortran 格式的文本文件，
    数据被分割在不同的 %FLAG 标记下，之后通常跟着 %FORMAT 标记定义数据格式。
    此函数提取每个 %FLAG 下的所有数据行，并存入字典中。
    """
    text = _read_text(path)
    flags: Dict[str, List[str]] = {}
    current: Optional[str] = None
    skip_format = False
    
    for raw in text.splitlines():
        line = raw.rstrip("\n")
        # 遇到新的 FLAG 开始
        if line.startswith("%FLAG "):
            current = line.split(maxsplit=1)[1].strip()
            flags[current] = []
            skip_format = True # 下一行通常是 %FORMAT，我们需要跳过它
            continue
        
        if current is None:
            continue
        
        # 跳过 %FORMAT 行
        if skip_format:
            skip_format = False
            continue
            
        # 跳过其他以 % 开头的注释/元数据行
        if line.startswith("%"):
            current = None
            continue
            
        # 将数据行归入当前的 FLAG
        flags[current].append(line)
        
    return flags


def _split_fixed_width(lines: Sequence[str], width: int) -> List[str]:
    """
    解析定宽字符串数据（例如每 4 个字符代表一个原子名称）。
    这是因为 Fortran 格式化输出中，字符串没有引号包裹，仅通过位置区分。
    """
    out: List[str] = []
    for line in lines:
        # 按指定宽度 width 对行进行切片
        for i in range(0, len(line), width):
            item = line[i:i + width].strip()
            if item:
                out.append(item)
    return out


def _parse_float_field(lines: Sequence[str]) -> np.ndarray:
    """
    解析浮点数数据块。
    AMBER 有时会使用 'D' 来表示科学计数法 (如 1.0D-03)，需要替换为 Python 可识别的 'E'。
    """
    vals: List[float] = []
    for line in lines:
        vals.extend(float(x.replace("D", "E")) for x in line.split())
    return np.asarray(vals, dtype=np.float64)


def _parse_int_field(lines: Sequence[str]) -> np.ndarray:
    """解析整数数据块。"""
    vals: List[int] = []
    for line in lines:
        vals.extend(int(x) for x in line.split())
    return np.asarray(vals, dtype=np.int64)


def _parse_bonds_from_flags(flags: Dict[str, List[str]]) -> np.ndarray:
    """Parse AMBER bond atom pairs as 0-based atom indices."""
    bonds = set()
    for key in ("BONDS_INC_HYDROGEN", "BONDS_WITHOUT_HYDROGEN"):
        if key not in flags:
            continue
        vals = _parse_int_field(flags[key])
        for i in range(0, len(vals) - 2, 3):
            a = int(vals[i] // 3)
            b = int(vals[i + 1] // 3)
            if a == b:
                continue
            bonds.add((min(a, b), max(a, b)))
    if not bonds:
        return np.zeros((0, 2), dtype=np.int32)
    return np.asarray(sorted(bonds), dtype=np.int32)


def _infer_z_from_name(atom_name: str) -> int:
    """
    通过原子名称推断其原子序数 (Z)。
    用于拓扑文件中缺失 ATOMIC_NUMBER 这一项时的回退策略。
    """
    # 提取所有字母并转为大写（去除非字母字符，如数字）
    s = "".join(ch for ch in atom_name.strip().upper() if ch.isalpha())
    if not s:
        return 6 # 默认回退为碳 (C)
    
    # 首先尝试匹配前两个字母（如 CL, BR, FE）
    if len(s) >= 2 and s[:2] in ELEMENT_TO_Z:
        return ELEMENT_TO_Z[s[:2]]
        
    # 再尝试匹配第一个字母（如 C, H, O, N）
    return ELEMENT_TO_Z.get(s[0], 6)


def _load_coords_with_netcdf(path: str) -> np.ndarray:
    """
    读取 AMBER NetCDF 格式的重启文件/轨迹文件获取坐标。
    NetCDF 是一种跨平台的二进制数据格式。
    为了兼容性，尝试使用 `netCDF4` 库或 `scipy.io` 库。
    """
    errors: List[str] = []
    
    # 首选 netCDF4 库进行解析
    try:
        from netCDF4 import Dataset  # type: ignore

        with Dataset(path, "r") as ds:
            coords = np.asarray(ds.variables["coordinates"][:], dtype=np.float32)
        return coords.reshape(-1, 3) # 确保 shape 为 (N, 3)
    except Exception as exc:
        errors.append(f"netCDF4: {exc}")

    # 如果没有安装 netCDF4，回退到 scipy 内置的解析器
    try:
        from scipy.io import netcdf_file  # type: ignore

        with netcdf_file(path, "r", mmap=False) as ds:
            coords = np.asarray(ds.variables["coordinates"].data, dtype=np.float32)
        return coords.reshape(-1, 3)
    except Exception as exc:
        errors.append(f"scipy.io.netcdf_file: {exc}")

    # 如果两个库都失败，抛出异常
    raise RuntimeError(
        f"Cannot read AMBER NetCDF restart {path}. Install netCDF4 or scipy. "
        + " | ".join(errors)
    )


def _load_with_parmed(top_path: str, rst_path: str) -> Optional[AmberSystem]:
    """
    使用强大的第三方库 ParmEd 加载 AMBER 系统。
    这是最稳妥的方案，因为 ParmEd 能够处理 AMBER 格式的各种边缘情况（Corner cases）。
    """
    try:
        import parmed as pmd  # type: ignore
    except Exception:
        # 如果未安装 ParmEd，返回 None，触发手动解析的降级逻辑
        return None

    struct = pmd.load_file(top_path, xyz=rst_path)
    atom_names, residue_names, residue_ids, atomic_numbers, charges, coords = [], [], [], [], [], []
    
    # 遍历 struct 中的每一个原子进行信息提取
    for atom in struct.atoms:
        atom_names.append(atom.name.strip())
        residue_names.append(atom.residue.name.strip().upper())
        residue_ids.append(int(atom.residue.idx))
        
        # 尝试获取原子序数，如果没有则基于名字推断
        z = int(getattr(atom, "atomic_number", 0) or 0)
        if z <= 0:
            z = _infer_z_from_name(atom.name)
        atomic_numbers.append(z)
        
        charges.append(float(atom.charge))
        coords.append([float(atom.xx), float(atom.xy), float(atom.xz)])

    bonds = np.asarray(
        sorted((min(int(b.atom1.idx), int(b.atom2.idx)), max(int(b.atom1.idx), int(b.atom2.idx)))
               for b in struct.bonds),
        dtype=np.int32,
    )
    if bonds.size == 0:
        bonds = np.zeros((0, 2), dtype=np.int32)

    return AmberSystem(
        atom_names=np.asarray(atom_names, dtype=object),
        residue_names=np.asarray(residue_names, dtype=object),
        residue_ids=np.asarray(residue_ids, dtype=np.int32),
        atomic_numbers=np.asarray(atomic_numbers, dtype=np.int16),
        charges=np.asarray(charges, dtype=np.float32),
        coords=np.asarray(coords, dtype=np.float32),
        bonds=bonds,
    )


def _load_topology_with_parmed(top_path: str) -> Optional[AmberSystem]:
    """Load AMBER topology metadata without using restart coordinates."""
    try:
        import parmed as pmd  # type: ignore
    except Exception:
        return None

    struct = pmd.load_file(top_path)
    atom_names, residue_names, residue_ids, atomic_numbers, charges = [], [], [], [], []

    for atom in struct.atoms:
        atom_names.append(atom.name.strip())
        residue_names.append(atom.residue.name.strip().upper())
        residue_ids.append(int(atom.residue.idx))

        z = int(getattr(atom, "atomic_number", 0) or 0)
        if z <= 0:
            z = _infer_z_from_name(atom.name)
        atomic_numbers.append(z)
        charges.append(float(atom.charge))

    bonds = np.asarray(
        sorted((min(int(b.atom1.idx), int(b.atom2.idx)), max(int(b.atom1.idx), int(b.atom2.idx)))
               for b in struct.bonds),
        dtype=np.int32,
    )
    if bonds.size == 0:
        bonds = np.zeros((0, 2), dtype=np.int32)

    return AmberSystem(
        atom_names=np.asarray(atom_names, dtype=object),
        residue_names=np.asarray(residue_names, dtype=object),
        residue_ids=np.asarray(residue_ids, dtype=np.int32),
        atomic_numbers=np.asarray(atomic_numbers, dtype=np.int16),
        charges=np.asarray(charges, dtype=np.float32),
        coords=np.zeros((len(atom_names), 3), dtype=np.float32),
        bonds=bonds,
    )


def load_amber_topology(top_path: str) -> AmberSystem:
    """Load AMBER topology metadata with placeholder coordinates.

    This is used when coordinates come from another source, such as the first
    frame stored in MISATO MD.hdf5, while charges, residues, atom names, and
    bonds still come from production.top.gz.
    """
    if not os.path.exists(top_path):
        raise FileNotFoundError(top_path)

    parmed_system = _load_topology_with_parmed(top_path)
    if parmed_system is not None:
        return parmed_system

    flags = _parse_prmtop_flags(top_path)
    atom_names = np.asarray(_split_fixed_width(flags["ATOM_NAME"], 4), dtype=object)
    charges = (_parse_float_field(flags["CHARGE"]) / AMBER_CHARGE_SCALE).astype(np.float32)
    residue_names_by_res = np.asarray(_split_fixed_width(flags["RESIDUE_LABEL"], 4), dtype=object)
    residue_pointers = _parse_int_field(flags["RESIDUE_POINTER"]) - 1

    n_atoms = len(atom_names)
    residue_ids = np.zeros(n_atoms, dtype=np.int32)
    residue_names = np.empty(n_atoms, dtype=object)
    for ridx, start in enumerate(residue_pointers):
        end = residue_pointers[ridx + 1] if ridx + 1 < len(residue_pointers) else n_atoms
        residue_ids[start:end] = ridx
        residue_names[start:end] = residue_names_by_res[ridx].strip().upper()

    if "ATOMIC_NUMBER" in flags:
        atomic_numbers = _parse_int_field(flags["ATOMIC_NUMBER"]).astype(np.int16)
    else:
        atomic_numbers = np.asarray([_infer_z_from_name(x) for x in atom_names], dtype=np.int16)

    return AmberSystem(
        atom_names=atom_names,
        residue_names=residue_names,
        residue_ids=residue_ids,
        atomic_numbers=atomic_numbers,
        charges=charges,
        coords=np.zeros((n_atoms, 3), dtype=np.float32),
        bonds=_parse_bonds_from_flags(flags),
    )


def subset_amber_system(system: AmberSystem, indices: np.ndarray, coords: np.ndarray | None = None) -> AmberSystem:
    """Return an AmberSystem containing only selected atoms with remapped bonds."""
    idx = np.asarray(indices, dtype=np.int64)
    if coords is None:
        sub_coords = system.coords[idx]
    else:
        sub_coords = np.asarray(coords, dtype=np.float32)
        if sub_coords.shape != (len(idx), 3):
            raise ValueError(f"Subset coordinates must have shape {(len(idx), 3)}, got {sub_coords.shape}")

    bonds = system.bonds
    if bonds is not None and len(bonds) > 0:
        old_to_new = {int(old): new for new, old in enumerate(idx)}
        remapped = []
        for a_raw, b_raw in np.asarray(bonds, dtype=np.int64):
            a = old_to_new.get(int(a_raw))
            b = old_to_new.get(int(b_raw))
            if a is not None and b is not None:
                remapped.append((a, b))
        sub_bonds = np.asarray(remapped, dtype=np.int32) if remapped else np.zeros((0, 2), dtype=np.int32)
    else:
        sub_bonds = np.zeros((0, 2), dtype=np.int32)

    return AmberSystem(
        atom_names=system.atom_names[idx],
        residue_names=system.residue_names[idx],
        residue_ids=system.residue_ids[idx],
        atomic_numbers=system.atomic_numbers[idx],
        charges=system.charges[idx],
        coords=sub_coords.astype(np.float32, copy=False),
        bonds=sub_bonds,
    )


def load_amber_system(top_path: str, rst_path: str) -> AmberSystem:
    """Load an AMBER full-atom system from topology and restart files.
    
    外部调用的主入口点。传入拓扑(.prmtop)和坐标重启(.rst7/.ncrst)文件的路径，
    返回构建好的 AmberSystem 对象。
    """
    if not os.path.exists(top_path):
        raise FileNotFoundError(top_path)
    if not os.path.exists(rst_path):
        raise FileNotFoundError(rst_path)

    # ParmEd handles AMBER corner cases better. The manual parser below is kept
    # only as a lightweight fallback for environments without ParmEd.
    # 首选 ParmEd 解析
    parmed_system = _load_with_parmed(top_path, rst_path)
    if parmed_system is not None:
        return parmed_system

    # ================= 以下是无 ParmEd 时的纯手工解析降级方案 =================
    
    flags = _parse_prmtop_flags(top_path)
    # 提取原子名称 (定宽 4 字符)
    atom_names = np.asarray(_split_fixed_width(flags["ATOM_NAME"], 4), dtype=object)
    # 提取电荷并除以缩放系数转换单位
    charges = (_parse_float_field(flags["CHARGE"]) / AMBER_CHARGE_SCALE).astype(np.float32)
    
    # 提取每个残基的名称字典
    residue_names_by_res = np.asarray(_split_fixed_width(flags["RESIDUE_LABEL"], 4), dtype=object)
    # 提取残基指针 (该残基包含的起始原子索引，转换为从0开始所以 - 1)
    residue_pointers = _parse_int_field(flags["RESIDUE_POINTER"]) - 1
    
    n_atoms = len(atom_names)

    # 根据残基指针，为每个原子分配其对应的残基 ID 和残基名称
    residue_ids = np.zeros(n_atoms, dtype=np.int32)
    residue_names = np.empty(n_atoms, dtype=object)
    for ridx, start in enumerate(residue_pointers):
        end = residue_pointers[ridx + 1] if ridx + 1 < len(residue_pointers) else n_atoms
        residue_ids[start:end] = ridx
        residue_names[start:end] = residue_names_by_res[ridx].strip().upper()

    # 提取或推断原子序数
    if "ATOMIC_NUMBER" in flags:
        atomic_numbers = _parse_int_field(flags["ATOMIC_NUMBER"]).astype(np.int16)
    else:
        atomic_numbers = np.asarray([_infer_z_from_name(x) for x in atom_names], dtype=np.int16)

    # 读取空间坐标
    coords = _load_coords_with_netcdf(rst_path).astype(np.float32)
    
    # 安全检查：确保坐标文件中的原子数与拓扑文件中的一致
    if coords.shape[0] != n_atoms:
        raise ValueError(
            f"Coordinate/topology atom count mismatch: coords={coords.shape[0]} top={n_atoms}"
        )

    return AmberSystem(
        atom_names=atom_names,
        residue_names=residue_names,
        residue_ids=residue_ids,
        atomic_numbers=atomic_numbers,
        charges=charges,
        coords=coords,
        bonds=_parse_bonds_from_flags(flags),
    )

# ----------------- 以下为掩码(Mask)生成工具，用于筛选特定类型的原子 -----------------
# 均返回与原子数量一致的布尔型 NumPy 数组 (Boolean Array)

def dry_mask(system: AmberSystem) -> np.ndarray:
    """Return atoms excluding water and common ions.
    返回 "干燥" 系统的掩码：排除了水分子和常见的离子，仅留下核心结构（蛋白/配体等）。
    """
    res = np.char.upper(system.residue_names.astype(str))
    water = np.isin(res, list(WATER_RESIDUES))
    ions = np.isin(res, list(ION_RESIDUES))
    return ~(water | ions) # 取反，排除水和离子


def ligand_mask(system: AmberSystem) -> np.ndarray:
    """Return non-protein, non-water, non-ion atoms as ligand atoms.
    返回配体掩码：提取非蛋白、非水、非离子的那部分原子。通常在模拟复合物时这就是小分子药物/配体。
    """
    res = np.char.upper(system.residue_names.astype(str))
    is_protein = np.isin(res, list(PROTEIN_RESIDUES))
    # 在 dry_mask 的基础上，再排除蛋白质
    return dry_mask(system) & ~is_protein


def explicit_ligand_mask(system: AmberSystem, ligand_global_indices: np.ndarray) -> np.ndarray:
    """Return a ligand mask from explicit 0-based global atom indices."""

    idx = np.asarray(ligand_global_indices, dtype=np.int64)
    if len(idx) == 0:
        raise ValueError("Explicit ligand_global_indices is empty")
    if np.any(idx < 0) or np.any(idx >= system.num_atoms):
        raise ValueError(
            f"Explicit ligand_global_indices out of range: "
            f"min={idx.min()} max={idx.max()} num_atoms={system.num_atoms}"
        )
    mask = np.zeros(system.num_atoms, dtype=bool)
    mask[idx] = True
    return mask


def resolve_ligand_mask(
    system: AmberSystem,
    ligand_global_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Resolve ligand atoms, preferring explicit preparation sidecar indices."""

    if ligand_global_indices is not None:
        return explicit_ligand_mask(system, ligand_global_indices), "explicit_ligand_indices"

    res = np.char.upper(system.residue_names.astype(str))
    mol = dry_mask(system) & (res == "MOL")
    if np.any(mol):
        return mol, "residue_name_MOL"

    return ligand_mask(system), "fallback_nonprotein_residue"


def protein_mask(system: AmberSystem) -> np.ndarray:
    """Return protein atoms after removing water and common ions.
    返回受体/蛋白质掩码：属于蛋白残基，且不在水或离子中。
    """
    res = np.char.upper(system.residue_names.astype(str))
    return dry_mask(system) & np.isin(res, list(PROTEIN_RESIDUES))


def heavy_atom_mask(system: AmberSystem) -> np.ndarray:
    """Return non-hydrogen atoms.
    返回重原子掩码：排除氢原子（H 的原子序数 Z = 1，所以筛选 Z > 1 的原子）。
    """
    return system.atomic_numbers.astype(np.int32) > 1
