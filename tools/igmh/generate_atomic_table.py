"""
generate_atomic_table.py
========================
将 Fortran 源码 atmraddens.f90 中 genatmraddens_STOfitparm 子程序里
硬编码的自由单原子 STO(Slater-Type Orbital) 拟合参数提取出来，
固化到 HDF5 文件 (free_atom_sto.h5) 中，供后续 IGMH 表面渲染使用。

HDF5 文件结构:
  /element_{Z}/
      nSTO        : int,       STO 基函数数目 (1~10)
      coefficients: float64[], STO 系数 C_i
      exponents   : float64[], STO 指数 α_i
      cutoff_bohr : float64,   径向截断距离 (Bohr), ρ_free(r_cut) < 1e-10

STO 自由原子密度公式:
  ρ_free(r) = Σ_i  C_i · exp(−α_i · r)     (球对称, r = |r − R_atom|)

使用方法:
  python generate_atomic_table.py [--fortran_path PATH] [--output_path PATH]
"""

import re
import os
import argparse
import numpy as np

# ============================================================
# 可选依赖: h5py。若不可用则退化为 .npz 格式存储
# ============================================================
try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False


# ============================================================
# 1. 解析 Fortran 源码, 提取 STO 拟合参数
# ============================================================
def parse_sto_from_fortran(fortran_path: str) -> dict:
    """
    解析 atmraddens.f90 中 genatmraddens_STOfitparm 子程序,
    提取各元素的 STO 拟合系数和指数。

    Parameters
    ----------
    fortran_path : str
        atmraddens.f90 文件的绝对路径

    Returns
    -------
    sto_dict : dict
        {Z: {'nSTO': int, 'coefficients': np.ndarray, 'exponents': np.ndarray}}
        Z 为原子序数 (1-103)
    """
    with open(fortran_path, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()

    # ---- 定位 subroutine genatmraddens_STOfitparm 的起止范围 ----
    # 找到子程序入口
    match_start = re.search(
        r'subroutine\s+genatmraddens_STOfitparm', content, re.IGNORECASE
    )
    if match_start is None:
        raise RuntimeError(
            f"在 {fortran_path} 中未找到 genatmraddens_STOfitparm 子程序"
        )
    sub_start = match_start.start()

    # 找到子程序结尾 (end subroutine 或 end select 后的 end subroutine)
    match_end = re.search(
        r'end\s+subroutine', content[sub_start + 100:], re.IGNORECASE
    )
    if match_end is None:
        raise RuntimeError("无法找到 genatmraddens_STOfitparm 子程序的结尾")
    sub_text = content[sub_start: sub_start + 100 + match_end.end()]

    # ---- 逐 case 块解析 ----
    # 正则匹配 case(Z) 块
    # 格式: case( 6) 或 case(6) 等
    case_pattern = re.compile(
        r'case\(\s*(\d+)\s*\)(.*?)(?=case\(\s*\d+\s*\)|end\s+select|end\s+subroutine)',
        re.DOTALL | re.IGNORECASE
    )

    sto_dict = {}
    for m in case_pattern.finditer(sub_text):
        Z = int(m.group(1))
        block = m.group(2)

        # 提取 nSTO
        nsto_match = re.search(r'nSTO\s*=\s*(\d+)', block)
        if nsto_match is None:
            continue
        nSTO = int(nsto_match.group(1))

        # 提取 atomcoeff(i) = value (Fortran D 指数记法 → Python float)
        coeff_pattern = re.compile(
            r'atomcoeff\(\s*(\d+)\s*\)\s*=\s*([+-]?\d+\.\d+[DdEe][+-]?\d+)'
        )
        coefficients = np.zeros(nSTO, dtype=np.float64)
        for cm in coeff_pattern.finditer(block):
            idx = int(cm.group(1)) - 1  # Fortran 1-based → Python 0-based
            val_str = cm.group(2).replace('D', 'E').replace('d', 'e')
            if idx < nSTO:
                coefficients[idx] = float(val_str)

        # 提取 atomexp(i) = value
        exp_pattern = re.compile(
            r'atomexp\(\s*(\d+)\s*\)\s*=\s*([+-]?\d+\.\d+[DdEe][+-]?\d+)'
        )
        exponents = np.zeros(nSTO, dtype=np.float64)
        for em in exp_pattern.finditer(block):
            idx = int(em.group(1)) - 1
            val_str = em.group(2).replace('D', 'E').replace('d', 'e')
            if idx < nSTO:
                exponents[idx] = float(val_str)

        sto_dict[Z] = {
            'nSTO': nSTO,
            'coefficients': coefficients,
            'exponents': exponents
        }

    return sto_dict


# ============================================================
# 2. 计算各元素的径向截断距离
# ============================================================
def compute_cutoff(coefficients: np.ndarray, exponents: np.ndarray,
                   threshold: float = 1e-10, r_max: float = 30.0,
                   dr: float = 0.01) -> float:
    """
    对给定 STO 参数, 找到使 ρ_free(r) < threshold 的最小截断半径。

    STO 密度: ρ(r) = Σ_i C_i · exp(−α_i · r)

    Parameters
    ----------
    coefficients : ndarray, shape (nSTO,)
    exponents    : ndarray, shape (nSTO,)
    threshold    : float, 截断阈值 (默认 1e-10)
    r_max        : float, 搜索上界 (Bohr)
    dr           : float, 搜索步长 (Bohr)

    Returns
    -------
    cutoff : float, 截断距离 (Bohr)
    """
    # 从外向内搜索: 找到最后一个 ρ(r) >= threshold 的 r
    r_arr = np.arange(dr, r_max + dr, dr)
    # 向量化计算: ρ(r) = Σ_i C_i * exp(-α_i * r)
    # shape: (nSTO, len(r_arr))
    rho = np.sum(
        coefficients[:, None] * np.exp(-exponents[:, None] * r_arr[None, :]),
        axis=0
    )
    # 取绝对值 (某些元素的 STO 系数可能为负, 导致密度在远处振荡)
    rho_abs = np.abs(rho)

    # 找到最后一个 |ρ| >= threshold 的索引
    above_mask = rho_abs >= threshold
    if not np.any(above_mask):
        return dr  # 密度极小, 使用最小截断
    last_idx = np.where(above_mask)[0][-1]
    cutoff = r_arr[min(last_idx + 1, len(r_arr) - 1)]
    return float(cutoff)


# ============================================================
# 3. 保存到 HDF5 文件
# ============================================================
def save_to_hdf5(sto_dict: dict, output_path: str):
    """
    将 STO 参数字典保存为 HDF5 文件。

    Parameters
    ----------
    sto_dict : dict
        由 parse_sto_from_fortran() 返回的字典
    output_path : str
        输出 HDF5 文件路径
    """
    if not HAS_H5PY:
        # 退化方案: 使用 numpy npz 格式
        npz_path = output_path.replace('.h5', '.npz').replace('.hdf5', '.npz')
        save_dict = {}
        for Z, data in sorted(sto_dict.items()):
            prefix = f"element_{Z}"
            save_dict[f"{prefix}_nSTO"] = np.array([data['nSTO']])
            save_dict[f"{prefix}_coefficients"] = data['coefficients']
            save_dict[f"{prefix}_exponents"] = data['exponents']
            save_dict[f"{prefix}_cutoff_bohr"] = np.array([data['cutoff_bohr']])
        np.savez(npz_path, **save_dict)
        print(f"[*] h5py 不可用, 已退化保存为 {npz_path}")
        return

    with h5py.File(output_path, 'w') as hf:
        # 全局属性: 记录来源和元素数量
        hf.attrs['source'] = 'atmraddens.f90 / genatmraddens_STOfitparm'
        hf.attrs['description'] = 'Free atom STO fit parameters for IGMH promolecular density'
        hf.attrs['n_elements'] = len(sto_dict)

        for Z in sorted(sto_dict.keys()):
            data = sto_dict[Z]
            grp = hf.create_group(f"element_{Z}")
            grp.attrs['nSTO'] = data['nSTO']
            grp.attrs['cutoff_bohr'] = data['cutoff_bohr']
            grp.create_dataset('coefficients', data=data['coefficients'])
            grp.create_dataset('exponents', data=data['exponents'])

    print(f"[+] 已保存 {len(sto_dict)} 个元素的 STO 参数到 {output_path}")


# ============================================================
# 4. 从 HDF5 文件加载 STO 参数 (供其他模块调用)
# ============================================================
def load_sto_table(h5_path: str) -> dict:
    """
    从 HDF5 文件加载 STO 参数表。

    Parameters
    ----------
    h5_path : str
        free_atom_sto.h5 的路径

    Returns
    -------
    sto_dict : dict
        {Z: {'nSTO': int, 'coefficients': ndarray, 'exponents': ndarray, 'cutoff_bohr': float}}
    """
    if not HAS_H5PY:
        # 退化: 从 npz 加载
        npz_path = h5_path.replace('.h5', '.npz').replace('.hdf5', '.npz')
        loaded = np.load(npz_path)
        sto_dict = {}
        # 找出所有元素编号
        keys = [k for k in loaded.keys() if k.endswith('_nSTO')]
        for k in keys:
            prefix = k.replace('_nSTO', '')
            Z = int(prefix.split('_')[1])
            sto_dict[Z] = {
                'nSTO': int(loaded[f"{prefix}_nSTO"][0]),
                'coefficients': loaded[f"{prefix}_coefficients"],
                'exponents': loaded[f"{prefix}_exponents"],
                'cutoff_bohr': float(loaded[f"{prefix}_cutoff_bohr"][0])
            }
        return sto_dict

    sto_dict = {}
    with h5py.File(h5_path, 'r') as hf:
        for key in hf.keys():
            if not key.startswith('element_'):
                continue
            Z = int(key.split('_')[1])
            grp = hf[key]
            sto_dict[Z] = {
                'nSTO': int(grp.attrs['nSTO']),
                'cutoff_bohr': float(grp.attrs['cutoff_bohr']),
                'coefficients': grp['coefficients'][()],
                'exponents': grp['exponents'][()]
            }
    return sto_dict


# ============================================================
# 主函数
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='从 Fortran 源码提取自由原子 STO 拟合参数并保存为 HDF5'
    )
    parser.add_argument(
        '--fortran_path', type=str,
        default=os.path.join(os.path.dirname(__file__), 'fortran_codes', 'atmraddens.f90'),
        help='atmraddens.f90 的路径'
    )
    parser.add_argument(
        '--output_path', type=str,
        default=os.path.join(os.path.dirname(__file__), 'free_atom_sto.h5'),
        help='输出 HDF5 文件路径'
    )
    args = parser.parse_args()

    print(f"[*] 解析 Fortran 源码: {args.fortran_path}")
    sto_dict = parse_sto_from_fortran(args.fortran_path)
    print(f"[*] 成功提取 {len(sto_dict)} 个元素的 STO 参数")

    # 计算截断距离
    print("[*] 计算各元素径向截断距离...")
    for Z, data in sto_dict.items():
        cutoff = compute_cutoff(data['coefficients'], data['exponents'])
        data['cutoff_bohr'] = cutoff

    # 打印前 18 个元素的摘要 (用于验证)
    print("\n--- 前 18 个元素摘要 ---")
    print(f"{'Z':>4s} {'nSTO':>5s} {'Cutoff(Bohr)':>13s} {'Cutoff(Ang)':>12s}")
    for Z in range(1, 19):
        if Z in sto_dict:
            d = sto_dict[Z]
            print(f"{Z:4d} {d['nSTO']:5d} {d['cutoff_bohr']:13.4f} "
                  f"{d['cutoff_bohr'] * 0.529177210903:12.4f}")

    # 保存
    save_to_hdf5(sto_dict, args.output_path)
    print("[+] 完成!")


if __name__ == '__main__':
    main()
