import os
import sys
import numpy as np
import cupy as cp
import subprocess
from pyscf import lib
import gpu4pyscf.dft.numint as gpu_numint
import re
import math
BOHR_TO_ANGS = 0.529177210903

def calc_density(test_points_angs, gpu_id, chk_path):
    test_points_bohr = test_points_angs / BOHR_TO_ANGS

    # 2. 载入 PySCF 波函数
    cp.cuda.Device(gpu_id).use()
    print(f"\n[*] 载入波函数: {chk_path}")
    mol = lib.chkfile.load_mol(chk_path)
    mol.precision = 1e-14
    
    if hasattr(mol, '_ecpbas') and isinstance(mol._ecpbas, np.ndarray) and mol._ecpbas.ndim == 1:
        if mol._ecpbas.size == 0: mol._ecpbas = np.zeros((0, 8), dtype=np.int32)
        else: mol._ecpbas = mol._ecpbas.reshape(-1, 8)
    if hasattr(mol, '_bas') and isinstance(mol._bas, np.ndarray) and mol._bas.ndim == 1:
        if mol._bas.size == 0: mol._bas = np.zeros((0, 8), dtype=np.int32)
        else: mol._bas = mol._bas.reshape(-1, 8)

    dm_real = lib.chkfile.load(chk_path, 'dm_real')
    if dm_real.ndim == 3: 
        dm_real = dm_real[0] + dm_real[1]
    
    dm_real_cp = cp.asarray(dm_real, dtype=cp.float64)
    coords_cp = cp.asarray(test_points_bohr, dtype=cp.float64)

    # 3. gpu4pyscf 显存内求值
    ni = gpu_numint.NumInt()
    ao_cp = ni.eval_ao(mol, coords_cp, deriv=2)
    
    if ao_cp.shape[-1] == coords_cp.shape[0]:
        ao_cp = ao_cp.transpose(0, 2, 1)

    ao_0 = ao_cp[0]
    ao_x, ao_y, ao_z = ao_cp[1], ao_cp[2], ao_cp[3]
    ao_xx, ao_xy, ao_xz = ao_cp[4], ao_cp[5], ao_cp[6]
    ao_yy, ao_yz = ao_cp[7], ao_cp[8]
    ao_zz = ao_cp[9]

    ao_0_dm = cp.dot(ao_0, dm_real_cp)
    ao_x_dm = cp.dot(ao_x, dm_real_cp)
    ao_y_dm = cp.dot(ao_y, dm_real_cp)
    ao_z_dm = cp.dot(ao_z, dm_real_cp)

    rho_calc = cp.sum(ao_0 * ao_0_dm, axis=1).get()
    
    grad_x = 2.0 * cp.sum(ao_x * ao_0_dm, axis=1)
    grad_y = 2.0 * cp.sum(ao_y * ao_0_dm, axis=1)
    grad_z = 2.0 * cp.sum(ao_z * ao_0_dm, axis=1)
    grad_calc = cp.vstack((grad_x, grad_y, grad_z)).T.get()
    grad_norm = np.linalg.norm(grad_calc, axis=1)

    Hxx = 2.0 * (cp.sum(ao_xx * ao_0_dm, axis=1) + cp.sum(ao_x * ao_x_dm, axis=1))
    Hxy = 2.0 * (cp.sum(ao_xy * ao_0_dm, axis=1) + cp.sum(ao_x * ao_y_dm, axis=1))
    Hxz = 2.0 * (cp.sum(ao_xz * ao_0_dm, axis=1) + cp.sum(ao_x * ao_z_dm, axis=1))
    Hyy = 2.0 * (cp.sum(ao_yy * ao_0_dm, axis=1) + cp.sum(ao_y * ao_y_dm, axis=1))
    Hyz = 2.0 * (cp.sum(ao_yz * ao_0_dm, axis=1) + cp.sum(ao_y * ao_z_dm, axis=1))
    Hzz = 2.0 * (cp.sum(ao_zz * ao_0_dm, axis=1) + cp.sum(ao_z * ao_z_dm, axis=1))
    
    H_calc_frobenius = []
    for i in range(len(test_points_angs)):
        H_mat = np.array([
            [Hxx[i].get(), Hxy[i].get(), Hxz[i].get()],
            [Hxy[i].get(), Hyy[i].get(), Hyz[i].get()],
            [Hxz[i].get(), Hyz[i].get(), Hzz[i].get()]
        ])
        H_calc_frobenius.append(np.linalg.norm(H_mat))
    return rho_calc, grad_calc, grad_norm, H_calc_frobenius


def calc_density_and_hessian(test_points_angs, gpu_id, chk_path):
    """
    计算采样点处的电子密度、梯度以及完整 Hessian 矩阵的 6 个独立分量。
    与 calc_density() 相同的波函数求值流程，但返回 Hessian 分量数组
    而非逐点 Frobenius 范数，以支持批量特征值分解 (用于 sign(λ₂)·ρ)。

    对应 Fortran function.f90 中的 calchessmat_dens(itype=2, ...) 子程序:
      ρ       = Σ_ij D_ij · φ_i · φ_j
      ∂ρ/∂x   = 2 · Σ_ij D_ij · (∂φ_i/∂x) · φ_j
      ∂²ρ/∂x² = 2 · Σ_ij D_ij · [(∂²φ_i/∂x²)·φ_j + (∂φ_i/∂x)·(∂φ_j/∂x)]

    Parameters
    ----------
    test_points_angs : ndarray, shape (N, 3)
        采样点坐标, 单位: Angstrom
    gpu_id : int
        GPU 设备编号
    chk_path : str
        PySCF checkpoint 文件路径 (.chk)

    Returns
    -------
    rho  : ndarray, shape (N,)    — 电子密度 (a.u., e/Bohr³)
    grad : ndarray, shape (N, 3)  — 密度梯度 (a.u., e/Bohr⁴)
    hess_xx, hess_xy, hess_xz, hess_yy, hess_yz, hess_zz : ndarray, shape (N,)
        Hessian 矩阵的 6 个独立分量 (a.u., e/Bohr⁵)
        完整 Hessian 为对称矩阵:
        [[hess_xx, hess_xy, hess_xz],
         [hess_xy, hess_yy, hess_yz],
         [hess_xz, hess_yz, hess_zz]]
    """
    # ---- 1. 坐标单位换算: Angstrom → Bohr ----
    test_points_bohr = test_points_angs / BOHR_TO_ANGS

    # ---- 2. 载入 PySCF 波函数 (与 calc_density 完全一致的逻辑) ----
    cp.cuda.Device(gpu_id).use()
    mol = lib.chkfile.load_mol(chk_path)
    mol.precision = 1e-14

    # 修复 _ecpbas / _bas 维度问题
    if hasattr(mol, '_ecpbas') and isinstance(mol._ecpbas, np.ndarray) and mol._ecpbas.ndim == 1:
        if mol._ecpbas.size == 0: mol._ecpbas = np.zeros((0, 8), dtype=np.int32)
        else: mol._ecpbas = mol._ecpbas.reshape(-1, 8)
    if hasattr(mol, '_bas') and isinstance(mol._bas, np.ndarray) and mol._bas.ndim == 1:
        if mol._bas.size == 0: mol._bas = np.zeros((0, 8), dtype=np.int32)
        else: mol._bas = mol._bas.reshape(-1, 8)

    # 加载密度矩阵 (处理自旋极化情况: alpha + beta)
    dm_real = lib.chkfile.load(chk_path, 'dm_real')
    if dm_real.ndim == 3:
        dm_real = dm_real[0] + dm_real[1]

    dm_real_cp = cp.asarray(dm_real, dtype=cp.float64)
    coords_cp = cp.asarray(test_points_bohr, dtype=cp.float64)

    # ---- 3. GPU 上求值原子轨道及其导数 (deriv=2 包含二阶导数) ----
    # ao_cp[0]  = φ       (原子轨道值)
    # ao_cp[1]  = ∂φ/∂x,  ao_cp[2] = ∂φ/∂y,  ao_cp[3] = ∂φ/∂z
    # ao_cp[4]  = ∂²φ/∂x², ao_cp[5] = ∂²φ/∂x∂y, ao_cp[6] = ∂²φ/∂x∂z
    # ao_cp[7]  = ∂²φ/∂y², ao_cp[8] = ∂²φ/∂y∂z
    # ao_cp[9]  = ∂²φ/∂z²
    ni = gpu_numint.NumInt()
    ao_cp = ni.eval_ao(mol, coords_cp, deriv=2)

    if ao_cp.shape[-1] == coords_cp.shape[0]:
        ao_cp = ao_cp.transpose(0, 2, 1)

    ao_0 = ao_cp[0]
    ao_x, ao_y, ao_z = ao_cp[1], ao_cp[2], ao_cp[3]
    ao_xx, ao_xy, ao_xz = ao_cp[4], ao_cp[5], ao_cp[6]
    ao_yy, ao_yz = ao_cp[7], ao_cp[8]
    ao_zz = ao_cp[9]

    # ---- 4. 密度矩阵收缩: ao_i_dm[p,μ] = Σ_ν φ_i(p,ν) · D(ν,μ) ----
    ao_0_dm = cp.dot(ao_0, dm_real_cp)
    ao_x_dm = cp.dot(ao_x, dm_real_cp)
    ao_y_dm = cp.dot(ao_y, dm_real_cp)
    ao_z_dm = cp.dot(ao_z, dm_real_cp)

    # ---- 5. 计算电子密度 ρ = Σ_μν D_μν · φ_μ · φ_ν ----
    rho_calc = cp.sum(ao_0 * ao_0_dm, axis=1).get()

    # ---- 6. 计算密度梯度 ∂ρ/∂x_i = 2 · Σ_μν D_μν · (∂φ_μ/∂x_i) · φ_ν ----
    grad_x = 2.0 * cp.sum(ao_x * ao_0_dm, axis=1)
    grad_y = 2.0 * cp.sum(ao_y * ao_0_dm, axis=1)
    grad_z = 2.0 * cp.sum(ao_z * ao_0_dm, axis=1)
    grad_calc = cp.vstack((grad_x, grad_y, grad_z)).T.get()

    # ---- 7. 计算 Hessian 6 个独立分量 (向量化, 无逐点循环) ----
    # H_ij = 2 · Σ_μν D_μν · [∂²φ_μ/(∂x_i∂x_j) · φ_ν + ∂φ_μ/∂x_i · ∂φ_ν/∂x_j]
    hess_xx = (2.0 * (cp.sum(ao_xx * ao_0_dm, axis=1) + cp.sum(ao_x * ao_x_dm, axis=1))).get()
    hess_xy = (2.0 * (cp.sum(ao_xy * ao_0_dm, axis=1) + cp.sum(ao_x * ao_y_dm, axis=1))).get()
    hess_xz = (2.0 * (cp.sum(ao_xz * ao_0_dm, axis=1) + cp.sum(ao_x * ao_z_dm, axis=1))).get()
    hess_yy = (2.0 * (cp.sum(ao_yy * ao_0_dm, axis=1) + cp.sum(ao_y * ao_y_dm, axis=1))).get()
    hess_yz = (2.0 * (cp.sum(ao_yz * ao_0_dm, axis=1) + cp.sum(ao_y * ao_z_dm, axis=1))).get()
    hess_zz = (2.0 * (cp.sum(ao_zz * ao_0_dm, axis=1) + cp.sum(ao_z * ao_z_dm, axis=1))).get()

    return rho_calc, grad_calc, hess_xx, hess_xy, hess_xz, hess_yy, hess_yz, hess_zz



def calc_density_and_hessian_by_Multiwfn(molden_path, test_points_angs, multiwfn_exe="Multiwfn"):
    """
    调用 Multiwfn 计算一系列给定点（埃）的电子密度、梯度、Hessian 矩阵和 dg_inter。
    防崩溃加强版。
    """
    commands = ["1"]
    
    for pt in test_points_angs:
        # 【核心修复 1】安全检查：若遇到 NaN 则跳过，防止毒死 Fortran 进程
        if math.isnan(pt[0]) or math.isnan(pt[1]) or math.isnan(pt[2]):
            print("[!] 警告: 检测到输入坐标包含 NaN，已终止该批次 Multiwfn 计算。")
            return []
            
        # 【核心修复 2】强制使用定点小数 (8位精度): 
        # 避免 Python 自动把较小的浮点数转为 '1.2e-5' 等格式，导致 Fortran list-directed I/O 崩溃
        commands.append(f"{float(pt[0]):.8f},{float(pt[1]):.8f},{float(pt[2]):.8f}")
        commands.append("2")  # 单位：Angstrom
        
    commands.append("q")
    commands.append("q")
    input_str = "\n".join(commands) + "\n"
    
    try:
        process = subprocess.Popen(
            [multiwfn_exe, molden_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        stdout, stderr = process.communicate(input=input_str)
    except Exception as e:
        print(f"[!] 启动 Multiwfn 失败: {e}")
        return []
        
    # --- 正则提取部分 ---
    densities = [float(m) for m in re.findall(r"Density of all electrons:\s+([-+]?\d*\.\d+(?:[eE][-+]?\d+)?)", stdout)]
    dg_inters = [float(m) for m in re.findall(r"Delta-g \(under promolecular approximation\):\s+([-+]?\d*\.\d+(?:[eE][-+]?\d+)?)", stdout)]
    
    gradients = []
    grad_pattern = r"Components of gradient in x/y/z are:\s*\n\s*([-+]?\d*\.\d+[eE][-+]?\d+)\s+([-+]?\d*\.\d+[eE][-+]?\d+)\s+([-+]?\d*\.\d+[eE][-+]?\d+)"
    for match in re.finditer(grad_pattern, stdout):
        gradients.append([float(match.group(1)), float(match.group(2)), float(match.group(3))])
        
    hessians = []
    hessian_pattern = (
        r"Hessian matrix:\s*\n"
        r"\s*([-+]?\d*\.\d+[eE][-+]?\d+)\s+([-+]?\d*\.\d+[eE][-+]?\d+)\s+([-+]?\d*\.\d+[eE][-+]?\d+)\s*\n"
        r"\s*([-+]?\d*\.\d+[eE][-+]?\d+)\s+([-+]?\d*\.\d+[eE][-+]?\d+)\s+([-+]?\d*\.\d+[eE][-+]?\d+)\s*\n"
        r"\s*([-+]?\d*\.\d+[eE][-+]?\d+)\s+([-+]?\d*\.\d+[eE][-+]?\d+)\s+([-+]?\d*\.\d+[eE][-+]?\d+)"
    )
    for match in re.finditer(hessian_pattern, stdout):
        h = [float(x) for x in match.groups()]
        hessians.append([
            [h[0], h[1], h[2]],
            [h[3], h[4], h[5]],
            [h[6], h[7], h[8]]
        ])
        
    # --- 组装返回数据 ---
    results = []
    num_points = len(test_points_angs)
    
    # 【核心修复 3】防御性组装：若 Multiwfn 中途崩溃截断了输出，这里也不会触发 IndexError
    for i in range(min(num_points, len(densities))):
        results.append({
            "density": densities[i],
            "gradient": np.array(gradients[i]) if i < len(gradients) else np.zeros(3),
            "hessian": np.array(hessians[i]) if i < len(hessians) else np.zeros((3, 3)),
            "dg_inter": dg_inters[i] if i < len(dg_inters) else None
        })
        
    return results