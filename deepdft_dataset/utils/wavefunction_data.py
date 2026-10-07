"""CPU 侧 PySCF chk 波函数加载工具。

具体功能：
  1. 从 PySCF chk 文件读取 mol 和 dm_real。
  2. 处理自旋极化密度矩阵，把 alpha/beta 两个自旋通道相加为实空间总密度矩阵。
  3. 修复部分 PySCF/gpu4pyscf 对空 basis/ecpbas 数组维度的兼容问题。
  4. 支持 CPU producer 预加载 chk，随后由 GPU worker 只执行一次 dm_real 拷贝。

本文件只做 CPU I/O 和轻量规范化，不触碰 CUDA。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pyscf import lib


@dataclass
class CpuWavefunctionData:
    """CPU 侧已加载的波函数数据。"""

    chk_path: str
    mol: Any
    dm_real: np.ndarray
    load_seconds: float


def fix_mol_basis_arrays(mol: Any) -> Any:
    """
    修复 PySCF mol 中空 basis 数组的形状。

    某些 chk 文件中的 ``mol._bas`` 或 ``mol._ecpbas`` 可能被保存为一维空数组。
    gpu4pyscf 期望它们是二维数组；不修复时可能在 eval_ao 阶段触发形状错误。
    """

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


def normalize_dm_real(dm_real: np.ndarray) -> np.ndarray:
    """
    规范化 dm_real。

    PySCF unrestricted 计算可能保存形状为 [2, nao, nao] 的 alpha/beta 密度矩阵。
    电子密度求值需要总密度矩阵，因此这里把两个自旋通道相加。
    """

    dm_real = np.asarray(dm_real)
    if dm_real.ndim == 3:
        dm_real = dm_real[0] + dm_real[1]
    return np.asarray(dm_real, dtype=np.float64, order="C")


def validate_wavefunction_structure(
    mol: Any,
    atom_coords_angs: np.ndarray,
    atomic_numbers: np.ndarray,
    *,
    coord_tolerance_angs: float = 1e-3,
) -> dict[str, float | int]:
    """校验 chk 中的原子结构与 manifest 中的 QM model 是否逐项一致。

    ORCA Molden 到 PySCF chk 的转换可能产生“文件存在但对应错体系”的情况。电子密度
    求值本身不会识别这种错配，因此必须在进入 GPU 前检查原子数、元素顺序和坐标。

    返回值可直接写入 HDF5 metadata；不一致时抛出 ``ValueError``。
    """

    expected_coords = np.asarray(atom_coords_angs, dtype=np.float64).reshape((-1, 3))
    expected_z = np.asarray(atomic_numbers, dtype=np.int32).reshape((-1,))
    actual_coords = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=np.float64).reshape((-1, 3))
    actual_z = np.asarray(mol.atom_charges(), dtype=np.int32).reshape((-1,))

    if len(actual_z) != len(expected_z):
        raise ValueError(
            f"wavefunction/manifest atom-count mismatch: chk={len(actual_z)} manifest={len(expected_z)}"
        )
    mismatch = np.where(actual_z != expected_z)[0]
    if len(mismatch):
        i = int(mismatch[0])
        raise ValueError(
            "wavefunction/manifest atomic-number mismatch at local atom "
            f"{i}: chk={int(actual_z[i])} manifest={int(expected_z[i])}"
        )

    delta = np.linalg.norm(actual_coords - expected_coords, axis=1)
    max_error = float(delta.max()) if len(delta) else 0.0
    rms_error = float(np.sqrt(np.mean(delta * delta))) if len(delta) else 0.0
    tolerance = float(coord_tolerance_angs)
    if not np.isfinite(max_error) or max_error > tolerance:
        worst = int(np.argmax(delta)) if len(delta) else -1
        raise ValueError(
            "wavefunction/manifest coordinate mismatch: "
            f"max_error={max_error:.6g} Angstrom tolerance={tolerance:.6g} "
            f"worst_local_atom={worst}"
        )
    return {
        "atom_count": int(len(actual_z)),
        "coord_max_error_angs": max_error,
        "coord_rms_error_angs": rms_error,
    }


def load_wavefunction_cpu(chk_path: str | Path) -> CpuWavefunctionData:
    """
    从 chk 文件加载 mol 和 dm_real。

    Parameters
    ----------
    chk_path:
        PySCF chk 文件路径，通常由 ORCA/gbw 转换流程生成。

    Returns
    -------
    CpuWavefunctionData:
        包含 mol、总密度矩阵 dm_real 和加载耗时。该对象可以通过 multiprocessing
        queue 传给 GPU worker。
    """

    t0 = time.perf_counter()
    chk = str(chk_path)
    mol = lib.chkfile.load_mol(chk)
    mol.precision = 1e-14
    fix_mol_basis_arrays(mol)
    dm_real = normalize_dm_real(lib.chkfile.load(chk, "dm_real"))
    return CpuWavefunctionData(
        chk_path=chk,
        mol=mol,
        dm_real=dm_real,
        load_seconds=float(time.perf_counter() - t0),
    )
