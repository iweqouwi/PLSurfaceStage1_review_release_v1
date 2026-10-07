"""
igmh_cube_generator.py
======================
根据 Fortran 源码 (visweak.f90 + function.f90) 中 IGMH 算法的核心逻辑，
生成蛋白质所有残基与配体之间 IGMH 区域的 cube 文件 (dg_inter.cube, sl2r.cube)，
供 VMD 等可视化工具渲染 IGMH 等值面。

IGMH (Independent Gradient Model based on Hirshfeld partition):
  - 将真实电子密度通过 Hirshfeld 权重分配到各原子
  - 计算各片段 (配体 vs 蛋白) 的 IGMH 梯度并累加
  - δg_inter 衡量片段间梯度抵消程度 → 揭示非共价相互作用区域
  - sign(λ₂)·ρ 用颜色编码相互作用类型 (蓝=吸引, 绿=vdW, 红=排斥)

代码实现方法：
1. 构建三维网格：在 QM 原子包围盒基础上扩展 aug3D，按 grid_spacing 划分
2. 网格预筛选：仅保留同时靠近两个片段 vdW 区域的格点，显著减少计算量
3. 计算自由原子密度与梯度：基于 STO 拟合，忠实复现 Fortran 的 proatmgrad()
4. 计算 sign(λ₂)·ρ：对 Hessian 矩阵批量对角化，提取 λ₂ 并计算 sl2r
5. 计算 IGMH δg_inter：两趟算法，第一趟累加 promolecular 密度/梯度，第二趟逐片段计算 IGMH 梯度并累加

参考文献:
  T. Lu, Q. Chen, J. Comput. Chem., 43, 539 (2022)

使用方法:
  python igmh_cube_generator.py \
      --source_path /path/to/5vfj_77_131_complex/ \
      --gpu_id 0 \
      --grid_spacing 0.20 \
      --aug3d 2.0 \
      --igm_vdwscl 1.5 \
      --batch_size 2000 \
      --output_dir ./igmh_output/
"""
import pathlib
import os
import sys
import argparse
import time
import numpy as np

# ============================================================
# 常量定义 (与 Fortran 一致的原子单位制)
# ============================================================
BOHR_TO_ANGS = 0.529177210903   # 1 Bohr = 0.529... Å
ANGS_TO_BOHR = 1.0 / BOHR_TO_ANGS  # 1 Å = 1.8897... Bohr

# ============================================================
# Bondi van der Waals 半径表 (单位: Bohr)
# 对应 Fortran 中的全局数组 vdwr(iele), 由 Multiwfn 定义
# 参考: A. Bondi, J. Phys. Chem. 68, 441 (1964)
# 未列出的元素使用 2.0 Å 作为默认值
# ============================================================
_VDW_RADII_ANGS = {
    1: 1.20,   2: 1.40,   3: 1.82,   4: 1.53,   5: 1.92,
    6: 1.70,   7: 1.55,   8: 1.52,   9: 1.47,  10: 1.54,
    11: 2.27,  12: 1.73,  13: 1.84,  14: 2.10,  15: 1.80,
    16: 1.80,  17: 1.75,  18: 1.88,  19: 2.75,  20: 2.31,
    26: 2.04,  29: 1.40,  30: 1.39,  33: 1.85,  34: 1.90,
    35: 1.85,  36: 2.02,  53: 1.98,
}
VDW_RADII_BOHR = {z: r * ANGS_TO_BOHR for z, r in _VDW_RADII_ANGS.items()}
_DEFAULT_VDW_BOHR = 2.0 * ANGS_TO_BOHR  # 未知元素的默认 vdW 半径


def get_vdw_radius_bohr(Z):
    """获取元素 Z 的 van der Waals 半径 (Bohr)"""
    return VDW_RADII_BOHR.get(Z, _DEFAULT_VDW_BOHR)


# ============================================================
# 1. 三维网格构建
#    对应 Fortran visweak.f90 中 setgrid() + aug3D 参数
# ============================================================
def setup_grid(atom_coords_bohr, grid_spacing=0.15, aug3d=2.0):
    """
    在 QM 原子的包围盒基础上，向各方向扩展 aug3D，
    构建正交均匀三维网格。

    对应 Fortran 中的 setgrid(0, igridsel):
      - 计算所有原子的包围盒 (min/max per axis)
      - 向各方向扩展 aug3D (默认 2.0 Bohr)
      - 按 grid_spacing 均匀划分

    Parameters
    ----------
    atom_coords_bohr : ndarray, shape (N_atoms, 3)
        所有 QM 原子的坐标, 单位: Bohr
    grid_spacing : float
        网格间距, 单位: Bohr (默认 0.15 Bohr ≈ 0.08 Å)
    aug3d : float
        包围盒向各方向的扩展距离, 单位: Bohr
        对应 Fortran visweak.f90 line 479: aug3D=2D0

    Returns
    -------
    grid_info : dict
        'origin'    : ndarray(3,)  — 网格原点 (Bohr)
        'gridv1/2/3': ndarray(3,)  — 三个正交网格向量 (Bohr)
        'nx/ny/nz'  : int          — 各维度格点数
        'n_total'   : int          — 总格点数
    """
    # 包围盒
    coord_min = atom_coords_bohr.min(axis=0)  # (3,)
    coord_max = atom_coords_bohr.max(axis=0)  # (3,)

    # 扩展
    origin = coord_min - aug3d
    box_max = coord_max + aug3d

    # 各维度格点数 (向上取整, +1 保证覆盖)
    box_size = box_max - origin
    nx = int(np.ceil(box_size[0] / grid_spacing)) + 1
    ny = int(np.ceil(box_size[1] / grid_spacing)) + 1
    nz = int(np.ceil(box_size[2] / grid_spacing)) + 1

    # 正交网格向量 (沿坐标轴, Fortran 中 gridv1/gridv2/gridv3)
    gridv1 = np.array([grid_spacing, 0.0, 0.0])
    gridv2 = np.array([0.0, grid_spacing, 0.0])
    gridv3 = np.array([0.0, 0.0, grid_spacing])

    n_total = nx * ny * nz
    print(f"[Grid] 原点 = ({origin[0]:.4f}, {origin[1]:.4f}, {origin[2]:.4f}) Bohr")
    print(f"[Grid] 尺寸 = {nx} x {ny} x {nz} = {n_total} 格点")
    print(f"[Grid] 间距 = {grid_spacing:.4f} Bohr ({grid_spacing * BOHR_TO_ANGS:.4f} Å)")

    return {
        'origin': origin,
        'gridv1': gridv1,
        'gridv2': gridv2,
        'gridv3': gridv3,
        'nx': nx, 'ny': ny, 'nz': nz,
        'n_total': n_total,
        'grid_spacing': grid_spacing
    }


def generate_grid_points(grid_info):
    """
    根据 grid_info 生成所有网格点的笛卡尔坐标。

    对应 Fortran visweak.f90 中 getgridxyz(i,j,k, tmpx,tmpy,tmpz):
      r(i,j,k) = origin + i*gridv1 + j*gridv2 + k*gridv3

    遍历顺序: 外层 x (慢轴), 中间 y, 内层 z (快轴) — 与 cube 文件格式一致。

    Parameters
    ----------
    grid_info : dict — 由 setup_grid() 返回

    Returns
    -------
    points_bohr : ndarray, shape (N_total, 3) — 所有网格点坐标 (Bohr)
    """
    origin = grid_info['origin']
    nx, ny, nz = grid_info['nx'], grid_info['ny'], grid_info['nz']
    dx = grid_info['grid_spacing']

    # 利用 meshgrid 向量化生成
    ix = np.arange(nx)
    iy = np.arange(ny)
    iz = np.arange(nz)

    # meshgrid indexing='ij' 保证 shape = (nx, ny, nz)
    gx, gy, gz = np.meshgrid(ix, iy, iz, indexing='ij')

    # 坐标
    points_x = origin[0] + gx * dx
    points_y = origin[1] + gy * dx
    points_z = origin[2] + gz * dx

    # 展平为 (N, 3), 按 (x_slow, y_mid, z_fast) 顺序
    points_bohr = np.column_stack([
        points_x.ravel(),
        points_y.ravel(),
        points_z.ravel()
    ])

    return points_bohr


# ============================================================
# 2. dogrid 网格预筛选
#    对应 Fortran visweak.f90 第 498-527 行
#    核心优化: 仅保留同时靠近两个片段的格点
# ============================================================
def prescreen_grid(grid_points_bohr, atom_coords_bohr, atom_Z_list,
                   ligand_indices, pocket_indices, igm_vdwscl=1.5,
                   grid_info=None):
    """
    网格预筛选 — 仅保留同时位于两个片段 vdW 接触区交集内的格点。

    完全对应 Fortran visweak.f90 第 498-527 行的 dogrid 逻辑:

      do ifrag=1,nIGMfrag                        ! 遍历每个片段
          do idx=1,IGMfragsize(ifrag)             ! 遍历片段内每个原子
              dist = nearest_dist(grid, atom)
              if (dist < IGMvdwscl * vdwr(atom)) then
                  nwithin = nwithin + 1
                  exit                             ! 找到一个即跳到下一片段
              end if
          end do
      end do
      if (nwithin >= 2) dogrid(i,j,k) = .true.   ! 靠近 ≥ 2 个片段才保留

    原理: δg_inter 衡量片段间梯度抵消, 远离任一片段的格点不可能有
    有意义的片段间相互作用, 可安全跳过。

    加速策略: 利用正交均匀网格的规则性, 对每个原子先解析计算其 vdW 球
    覆盖的网格索引包围盒 (bounding box), 然后仅在该子网格内做距离判断。
    每个原子的计算量从 O(N_total) 降至 O(V_sphere),
    其中 V_sphere ≈ (2R/dx)³ ≈ 70³ ≈ 34万, 远小于 N_total ≈ 1000万。

    Parameters
    ----------
    grid_points_bohr  : ndarray (N_total, 3) — 全部网格点坐标 (Bohr)
    atom_coords_bohr  : ndarray (M, 3)       — QM 原子坐标 (Bohr)
    atom_Z_list       : ndarray (M,)         — 原子序数
    ligand_indices    : list[int]            — 配体原子索引
    pocket_indices    : list[int]            — 蛋白口袋原子索引
    igm_vdwscl        : float               — vdW 半径缩放因子 (默认 1.5)
    grid_info         : dict                 — 由 setup_grid() 返回的网格参数
                                               (包含 origin, nx, ny, nz, grid_spacing)

    Returns
    -------
    active_mask : ndarray (N_total,), bool — True = 需要计算的格点
    """
    N = grid_points_bohr.shape[0]
    nx, ny, nz = grid_info['nx'], grid_info['ny'], grid_info['nz']
    origin = grid_info['origin']
    dx = grid_info['grid_spacing']

    fragments = [ligand_indices, pocket_indices]
    frag_names = ["Ligand", "Pocket"]

    # ---- 在 3D 索引空间中标记每个片段的 vdW 接触区 ----
    # 使用 (nx, ny, nz) bool 数组, 每个原子只操作其 vdW 球包围盒内的子数组,
    # 避免对全部 N_total 个格点做广播距离计算
    near_3d = []

    for frag_atoms, frag_name in zip(fragments, frag_names):
        near = np.zeros((nx, ny, nz), dtype=bool)

        for a_idx in frag_atoms:
            # 当前原子的缩放 vdW 截断半径
            cutoff = igm_vdwscl * get_vdw_radius_bohr(int(atom_Z_list[a_idx]))
            cutoff_sq = cutoff * cutoff
            atom_pos = atom_coords_bohr[a_idx]  # (3,)

            # ---- 解析计算 vdW 球在网格中的索引包围盒 ----
            # 球在第 k 轴上覆盖的连续坐标范围: [atom_k - R, atom_k + R]
            # 转换为网格索引: floor/ceil((coord - origin_k) / dx)
            ix_lo = max(0,      int(np.floor((atom_pos[0] - cutoff - origin[0]) / dx)))
            ix_hi = min(nx - 1, int(np.ceil( (atom_pos[0] + cutoff - origin[0]) / dx)))
            iy_lo = max(0,      int(np.floor((atom_pos[1] - cutoff - origin[1]) / dx)))
            iy_hi = min(ny - 1, int(np.ceil( (atom_pos[1] + cutoff - origin[1]) / dx)))
            iz_lo = max(0,      int(np.floor((atom_pos[2] - cutoff - origin[2]) / dx)))
            iz_hi = min(nz - 1, int(np.ceil( (atom_pos[2] + cutoff - origin[2]) / dx)))

            if ix_lo > ix_hi or iy_lo > iy_hi or iz_lo > iz_hi:
                continue

            # ---- 仅在子网格内构建坐标并计算距离平方 ----
            sub_ix = np.arange(ix_lo, ix_hi + 1)
            sub_iy = np.arange(iy_lo, iy_hi + 1)
            sub_iz = np.arange(iz_lo, iz_hi + 1)

            # meshgrid indexing='ij' → shape = (len_x, len_y, len_z)
            gx, gy, gz = np.meshgrid(sub_ix, sub_iy, sub_iz, indexing='ij')

            # 子网格点到原子的位移
            drx = origin[0] + gx * dx - atom_pos[0]
            dry = origin[1] + gy * dx - atom_pos[1]
            drz = origin[2] + gz * dx - atom_pos[2]

            r2 = drx * drx + dry * dry + drz * drz
            within = r2 < cutoff_sq

            # 用 |= 将球内格点标记到 3D 数组的对应子区域
            near[ix_lo:ix_hi + 1, iy_lo:iy_hi + 1, iz_lo:iz_hi + 1] |= within

        near_3d.append(near)
        print(f"  {frag_name} 片段 ({len(frag_atoms)} 原子) 标记完成")

    # ---- nwithin >= 2: 同时靠近两个片段 ----
    # 对应 Fortran line 521: if (nwithin>=2) dogrid(i,j,k)=.true.
    active_3d = near_3d[0] & near_3d[1]

    # 展平为 1D mask, 顺序与 generate_grid_points() 一致 (x慢, y中, z快)
    active_mask = active_3d.ravel()

    n_active = active_mask.sum()
    pct_screened = (1.0 - n_active / N) * 100.0
    print(f"[Prescreen] IGMvdwscl = {igm_vdwscl:.2f}")
    print(f"[Prescreen] 有效格点: {n_active} / {N} ({n_active/N*100:.1f}%)")
    print(f"[Prescreen] 筛除比例: {pct_screened:.1f}%")

    return active_mask


# ============================================================
# 3. STO 自由原子密度与梯度求值
#    对应 Fortran function.f90 中 proatmgrad(itype=2, ...)
# ============================================================
def eval_free_atom_density_gradient(atom_pos_bohr, atom_Z, grid_points_bohr,
                                     sto_table):
    """
    计算单个自由原子在所有网格点处的密度和梯度 (STO 拟合)。

    对应 Fortran function.f90 中 proatmgrad(itype=2, iatm, x,y,z, rho, grad):

      ρ_free(r) = Σ_i C_i · exp(−α_i · r)          (球对称) 一个原子有 nSTO 个 STO 组成 (由这n个STO进行LCAO基函数展开)

      ∂ρ_free/∂x = −Σ_i [C_i · α_i · exp(−α_i · r) / r] · (x − x_atom)

    当 r = 0 时, 梯度置零 (球对称, Fortran line 3980)。
    当 r² > cutoff² 时, 密度和梯度直接置零 (Fortran line 3963: atmrhocutsqr)。

    Parameters
    ----------
    atom_pos_bohr : ndarray (3,)    — 原子坐标 (Bohr)
    atom_Z        : int             — 原子序数
    grid_points_bohr : ndarray (N, 3) — 网格点坐标 (Bohr)
    sto_table     : dict            — STO 参数表

    Returns
    -------
    rho_free  : ndarray (N,)    — 自由原子密度 (a.u.)
    grad_free : ndarray (N, 3)  — 自由原子密度梯度 (a.u.)
    """
    N = grid_points_bohr.shape[0]
    rho_free = np.zeros(N, dtype=np.float64)
    grad_free = np.zeros((N, 3), dtype=np.float64)

    # 查找 STO 参数
    if atom_Z not in sto_table:
        return rho_free, grad_free

    sto = sto_table[atom_Z]
    coeffs = sto['coefficients']   # (nSTO,)
    exps = sto['exponents']        # (nSTO,)
    cutoff_sq = sto['cutoff_bohr'] ** 2

    # 位移向量: (x - x_atom, y - y_atom, z - z_atom)
    dr = grid_points_bohr - atom_pos_bohr[None, :]  # (N, 3)

    # 距离平方与径向截断
    # 对应 Fortran line 3963: if (r2 < atmrhocutsqr(iele)) then
    r2 = np.sum(dr ** 2, axis=1)  # (N,)
    mask = r2 < cutoff_sq
    if not np.any(mask):
        return rho_free, grad_free

    # 只对截断内的点计算
    dr_m = dr[mask]         # (M, 3)
    r2_m = r2[mask]         # (M,)
    r_m = np.sqrt(r2_m)    # (M,)

    # STO 求值: ρ(r) = Σ_i C_i * exp(-α_i * r)
    exp_terms = np.exp(-exps[:, None] * r_m[None, :])     # (nSTO, M)
    weighted_terms = coeffs[:, None] * exp_terms            # (nSTO, M)
    rho_m = np.sum(weighted_terms, axis=0)                  # (M,)

    # 梯度: ∂ρ/∂x_k = -Σ_i C_i * α_i * exp(-α_i * r) / r * dr_k
    # 对应 Fortran lines 3981-3984
    # 避免 r=0 处除以零 (Fortran line 3980: if (r/=0) then)
    safe_r = np.where(r_m > 1e-30, r_m, 1.0)
    r_nonzero = r_m > 1e-30

    grad_radial = np.sum(coeffs[:, None] * exps[:, None] * exp_terms / safe_r[None, :],
                         axis=0)  # (M,)
    grad_radial = np.where(r_nonzero, grad_radial, 0.0)
    grad_m = -grad_radial[:, None] * dr_m  # (M, 3)

    # 写回完整数组
    rho_free[mask] = rho_m
    grad_free[mask] = grad_m

    return rho_free, grad_free


# ============================================================
# 4. sign(λ₂)·ρ 计算
#    对应 Fortran function.f90 中 signlambda2rho_RDG()
# ============================================================
def compute_sign_lambda2_rho(rho, hess_xx, hess_xy, hess_xz,
                              hess_yy, hess_yz, hess_zz):
    """
    从电子密度和 Hessian 矩阵计算 sign(λ₂)·ρ。

    对应 Fortran function.f90 lines 3077-3102 (signlambda2rho_RDG):
      1. 构建 Hessian 矩阵 H(3×3)
      2. 对角化 → 特征值 λ₁ ≤ λ₂ ≤ λ₃
      3. sl2r = ρ · sign(λ₂)
         特殊情况: λ₂ = 0 时, sl2r = ρ (Fortran line 3086)

    sign(λ₂) 的物理意义:
      - λ₂ < 0: 吸引性相互作用 (氢键等) → sl2r < 0 (蓝色)
      - λ₂ ≈ 0: van der Waals 作用       → sl2r ≈ 0 (绿色)
      - λ₂ > 0: 排斥性相互作用 (位阻)     → sl2r > 0 (红色)

    Parameters
    ----------
    rho     : ndarray (N,)
    hess_xx ... hess_zz : ndarray (N,) — Hessian 的 6 个独立分量

    Returns
    -------
    sl2r : ndarray (N,) — sign(λ₂)·ρ (a.u.)
    """
    N = len(rho)

    # 构建 (N, 3, 3) 对称 Hessian 矩阵
    hess_matrices = np.zeros((N, 3, 3), dtype=np.float64)
    hess_matrices[:, 0, 0] = hess_xx
    hess_matrices[:, 0, 1] = hess_xy
    hess_matrices[:, 0, 2] = hess_xz
    hess_matrices[:, 1, 0] = hess_xy
    hess_matrices[:, 1, 1] = hess_yy
    hess_matrices[:, 1, 2] = hess_yz
    hess_matrices[:, 2, 0] = hess_xz
    hess_matrices[:, 2, 1] = hess_yz
    hess_matrices[:, 2, 2] = hess_zz

    # 批量对角化: eigvalsh 返回升序排列的特征值
    # 对应 Fortran: call diagmat → call sort → eigval(1) ≤ eigval(2) ≤ eigval(3)
    eigvals = np.linalg.eigvalsh(hess_matrices)  # (N, 3)
    lambda2 = eigvals[:, 1]

    # sign(λ₂)·ρ
    # 对应 Fortran lines 3086-3090
    sl2r = np.where(lambda2 == 0.0, rho, rho * np.sign(lambda2))

    return sl2r


# ============================================================
# 5. IGMH 核心计算: Promolecular → Hirshfeld → δg_inter
#    对应 Fortran function.f90 中 IGMgrad_Hirsh() +
#    visweak.f90 中 IGM() 的 dg_inter 循环
# ============================================================
def compute_igmh_dg_inter(rho_real, grad_real, atom_coords_bohr, atom_Z_list,
                           ligand_indices, pocket_indices, grid_points_bohr,
                           sto_table):
    """
    计算 IGMH δg_inter (片段间非共价相互作用指标)。

    算法分两趟 (Two-Pass), 忠实复现 Fortran 逻辑:

    Pass 1: 累加 promolecular 密度/梯度 (Fortran IGMgrad_Hirsh lines 4087-4095)
    Pass 2: 逐片段计算 IGMH 梯度 (Fortran visweak.f90 lines 591-603)

    Parameters
    ----------
    rho_real         : ndarray (N,)    — 真实电子密度 (a.u.)
    grad_real        : ndarray (N, 3)  — 真实密度梯度 (a.u.)
    atom_coords_bohr : ndarray (M, 3)  — QM 原子坐标 (Bohr)
    atom_Z_list      : ndarray (M,)    — 原子序数
    ligand_indices   : list[int]       — 配体原子索引
    pocket_indices   : list[int]       — 蛋白口袋原子索引
    grid_points_bohr : ndarray (N, 3)  — 有效格点坐标 (Bohr)
    sto_table        : dict            — STO 参数表

    Returns
    -------
    dg_inter : ndarray (N,) — δg_inter (a.u.)
    """
    N = grid_points_bohr.shape[0]
    M = len(atom_Z_list)

    # ==========================================================
    # Pass 1: 累加 promolecular 密度和梯度
    # ==========================================================
    print("[IGMH] Pass 1: 计算 promolecular 密度与梯度...")
    rho_pro = np.zeros(N, dtype=np.float64)
    grad_pro = np.zeros((N, 3), dtype=np.float64)

    for a in range(M):
        rho_a, grad_a = eval_free_atom_density_gradient(
            atom_coords_bohr[a], int(atom_Z_list[a]),
            grid_points_bohr, sto_table
        )
        rho_pro += rho_a
        grad_pro += grad_a

    print(f"  ρ_pro 范围: [{rho_pro.min():.6e}, {rho_pro.max():.6e}]")

    # ==========================================================
    # Pass 2: 逐片段计算 IGMH 梯度
    # ==========================================================
    print("[IGMH] Pass 2: 逐片段计算 IGMH 梯度...")

    fragments = [ligand_indices, pocket_indices]
    frag_names = ["Ligand", "Pocket"]

    # 对应 Fortran visweak.f90 line 589-590
    grad_inter = np.zeros((N, 3), dtype=np.float64)
    igm_norm_inter = np.zeros(N, dtype=np.float64)

    # 预计算: 避免重复除法
    # 对应 Fortran line 4099: if (prorho==0) then Hirshwei=0
    safe_rho_pro = np.where(rho_pro > 1e-30, rho_pro, 1.0)
    pro_is_zero = rho_pro <= 1e-30
    rho_ratio = np.where(pro_is_zero, 0.0, rho_real / safe_rho_pro)  # (N,)

    for frag_idx, (frag_atoms, frag_name) in enumerate(zip(fragments, frag_names)):
        print(f"  片段 {frag_idx + 1} ({frag_name}): {len(frag_atoms)} 个原子")

        # 对应 Fortran IGMgrad_Hirsh line 4108: grad=0D0
        grad_frag = np.zeros((N, 3), dtype=np.float64)

        for a_local_idx in frag_atoms:
            atom_pos = atom_coords_bohr[a_local_idx]
            atom_z = int(atom_Z_list[a_local_idx])

            # 重新计算自由态密度/梯度 (两趟策略, 省内存)
            rho_free_a, grad_free_a = eval_free_atom_density_gradient(
                atom_pos, atom_z, grid_points_bohr, sto_table
            )

            # Hirshfeld 权重 (Fortran lines 4098-4103)
            w_a = np.where(pro_is_zero, 0.0, rho_free_a / safe_rho_pro)

            # IGMH "特殊自由态原子梯度" (Fortran lines 4116-4127)
            # t1 = w_a · ∇ρ_real
            # t2 = (ρ_real / ρ_pro) · ∇ρ_free_a
            # t3 = -(ρ_real · ρ_free_a / ρ_pro²) · ∇ρ_pro
            # atmgrad = t1 - t2 - t3 = t1 - t2 + (ρ·ρ_free_a/ρ_pro²)·∇ρ_pro
            t1 = w_a[:, None] * grad_real
            t2 = rho_ratio[:, None] * grad_free_a
            rho_free_a_ratio = np.where(
                pro_is_zero, 0.0,
                rho_real * rho_free_a / (safe_rho_pro ** 2)
            )
            t3_pos = rho_free_a_ratio[:, None] * grad_pro

            grad_atom_igmh = t1 - t2 + t3_pos
            grad_frag += grad_atom_igmh

        # 片段梯度范数 (Fortran line 600)
        grad_frag_norm = np.sqrt(np.sum(grad_frag ** 2, axis=1))

        # 累加 (Fortran lines 599, 601)
        grad_inter += grad_frag
        igm_norm_inter += grad_frag_norm

        print(f"    |grad_{frag_name}| 最大值: {grad_frag_norm.max():.6e}")

    # δg_inter = Σ|grad_frag| − |Σ grad_frag| (Fortran line 603)
    grad_inter_norm = np.sqrt(np.sum(grad_inter ** 2, axis=1))
    dg_inter = igm_norm_inter - grad_inter_norm

    # 三角不等式保证 dg_inter ≥ 0, 数值误差可能产生极小负值
    dg_inter = np.maximum(dg_inter, 0.0)

    print(f"[IGMH] δg_inter 范围: [{dg_inter.min():.6e}, {dg_inter.max():.6e}]")

    return dg_inter


# ============================================================
# 6. Cube 文件输出
#    对应 Fortran visweak.f90 中 outcube()
# ============================================================
def write_cube_file(filepath, comment1, comment2, atom_coords_bohr, atom_Z,
                    grid_info, data_3d):
    """
    将三维标量场数据写入 Gaussian cube 格式文件。

    对应 Fortran visweak.f90 对 outcube() 的调用 (lines 711-717)。
    未被 dogrid 选中的格点保持 0, 与 Fortran 行为一致。

    Parameters
    ----------
    filepath  : str
    comment1, comment2 : str — 头部注释
    atom_coords_bohr   : ndarray (M, 3)
    atom_Z    : ndarray (M,)
    grid_info : dict (来自 setup_grid)
    data_3d   : ndarray (nx*ny*nz,) — 展平后的标量场数据 (含 0 填充)
    """
    nx, ny, nz = grid_info['nx'], grid_info['ny'], grid_info['nz']
    origin = grid_info['origin']
    gv1, gv2, gv3 = grid_info['gridv1'], grid_info['gridv2'], grid_info['gridv3']
    n_atoms = len(atom_Z)

    with open(filepath, 'w') as f:
        f.write(f" {comment1}\n")
        f.write(f" {comment2}\n")
        f.write(f"{n_atoms:5d}{origin[0]:12.6f}{origin[1]:12.6f}{origin[2]:12.6f}\n")
        f.write(f"{nx:5d}{gv1[0]:12.6f}{gv1[1]:12.6f}{gv1[2]:12.6f}\n")
        f.write(f"{ny:5d}{gv2[0]:12.6f}{gv2[1]:12.6f}{gv2[2]:12.6f}\n")
        f.write(f"{nz:5d}{gv3[0]:12.6f}{gv3[1]:12.6f}{gv3[2]:12.6f}\n")

        for i in range(n_atoms):
            Z = int(atom_Z[i])
            x, y, z = atom_coords_bohr[i]
            f.write(f"{Z:5d}{0.0:12.6f}{x:12.6f}{y:12.6f}{z:12.6f}\n")

        # 数据段: 外层 x (慢), 中间 y, 内层 z (快), 每行 6 个值
        for ix in range(nx):
            for iy in range(ny):
                start = (ix * ny + iy) * nz
                line_data = data_3d[start: start + nz]
                for iz_start in range(0, nz, 6):
                    chunk = line_data[iz_start: iz_start + 6]
                    line_str = "".join(f"{v:13.5E}" for v in chunk)
                    f.write(line_str + "\n")

    print(f"[Output] 已写入 {filepath}")


# ============================================================
# 7. 批量 GPU 计算调度
# ============================================================
def batch_compute_density_hessian(grid_points_bohr, gpu_id, chk_path,
                                   batch_size=20000):
    """
    将网格点分批送入 GPU 计算电子密度、梯度和 Hessian 分量。
    输入 Bohr 坐标, 内部转换为 Angstrom 后调用 calc_density_and_hessian。

    Parameters
    ----------
    grid_points_bohr : ndarray (N, 3), Bohr
    gpu_id, chk_path, batch_size : ...

    Returns
    -------
    rho, grad, hess_xx, hess_xy, hess_xz, hess_yy, hess_yz, hess_zz
    """
    from calc_density_property import calc_density_and_hessian

    N = grid_points_bohr.shape[0]
    grid_points_angs = grid_points_bohr * BOHR_TO_ANGS

    rho_all = np.zeros(N, dtype=np.float64)
    grad_all = np.zeros((N, 3), dtype=np.float64)
    hxx_all = np.zeros(N, dtype=np.float64)
    hxy_all = np.zeros(N, dtype=np.float64)
    hxz_all = np.zeros(N, dtype=np.float64)
    hyy_all = np.zeros(N, dtype=np.float64)
    hyz_all = np.zeros(N, dtype=np.float64)
    hzz_all = np.zeros(N, dtype=np.float64)

    n_batches = (N + batch_size - 1) // batch_size
    print(f"[GPU] 共 {N} 个有效格点, 分 {n_batches} 批 (每批 {batch_size})...")

    for b in range(n_batches):
        i0 = b * batch_size
        i1 = min(i0 + batch_size, N)
        pts = grid_points_angs[i0:i1]

        print(f"  批次 {b + 1}/{n_batches}: 点 [{i0}, {i1}) ...")
        rho, grad, hxx, hxy, hxz, hyy, hyz, hzz = \
            calc_density_and_hessian(pts, gpu_id, chk_path)

        rho_all[i0:i1] = rho
        grad_all[i0:i1] = grad
        hxx_all[i0:i1] = hxx
        hxy_all[i0:i1] = hxy
        hxz_all[i0:i1] = hxz
        hyy_all[i0:i1] = hyy
        hyz_all[i0:i1] = hyz
        hzz_all[i0:i1] = hzz

    return rho_all, grad_all, hxx_all, hxy_all, hxz_all, hyy_all, hyz_all, hzz_all


# ============================================================
# 8. 主函数
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='IGMH Cube 文件生成器 — '
                    '生成蛋白残基与配体间 δg_inter / sign(λ₂)·ρ cube 文件'
    )
    parser.add_argument('--source_path', type=str, required=True,
                        help='QM/MM 体系目录 (或 .tar.gz)')
    parser.add_argument('--gpu_id', type=int, default=3,
                        help='GPU 设备编号')
    parser.add_argument('--grid_spacing', type=float, default=0.20,
                        help='网格间距 (Bohr), 默认 0.15')
    parser.add_argument('--aug3d', type=float, default=2.0,
                        help='包围盒扩展距离 (Bohr), 默认 2.0')
    parser.add_argument('--igm_vdwscl', type=float, default=1.5,
                        help='vdW 半径缩放因子, 用于网格预筛选 (默认 1.5, 对应 Fortran IGMvdwscl)')
    parser.add_argument('--batch_size', type=int, default=10000,
                        help='GPU 每批点数 (默认 15000)')
    parser.add_argument('--output_dir', type=str, default='.',
                        help='输出目录')
    parser.add_argument('--sto_table', type=str, default=None,
                        help='STO 参数 HDF5 文件路径 (默认自动查找 free_atom_sto.h5)')
    args = parser.parse_args()

    t_start = time.time()
    os.makedirs(args.output_dir, exist_ok=True)

    # ================================================================
    # Step 1: 解析 QM 区域结构
    # ================================================================
    print("=" * 60)
    print("Step 1: 解析 QM 区域结构")
    print("=" * 60)
    from parse_struct_file import parse_qm_pdb_source

    parsed = parse_qm_pdb_source(args.source_path)
    # 查找 chk 文件
    source_path = args.source_path
    system_name = os.path.basename(source_path.rstrip('/'))
    chk_path = None
    for file in pathlib.Path(source_path).iterdir():
        if file.is_file() and file.suffix == '.chk':
            chk_path = file
            break

    qm_coords_angs = parsed['qm_coords']
    qm_Z = parsed['qm_Z']
    ligand_coords_angs = parsed['ligand_coords']
    ligand_Z = parsed['ligand_Z']

    n_qm = len(qm_Z)
    n_lig = len(ligand_Z)
    n_poc = len(parsed['pocket_Z'])
    print(f"  QM 原子总数: {n_qm} (配体: {n_lig}, 蛋白口袋: {n_poc})")

    # ---- 构建片段索引 (通过坐标匹配确定哪些是配体原子) ----
    ligand_indices = []
    pocket_indices = []
    for i in range(n_qm):
        is_ligand = False
        for j in range(n_lig):
            if np.allclose(qm_coords_angs[i], ligand_coords_angs[j], atol=1e-3):
                is_ligand = True
                break
        if is_ligand:
            ligand_indices.append(i)
        else:
            pocket_indices.append(i)

    print(f"  配体片段: {len(ligand_indices)} 原子, 蛋白口袋片段: {len(pocket_indices)} 原子")

    # 坐标 Å → Bohr
    qm_coords_bohr = qm_coords_angs * ANGS_TO_BOHR

    # ================================================================
    # Step 2: 加载 STO 参数表
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 2: 加载自由原子 STO 参数表")
    print("=" * 60)
    from generate_atomic_table import load_sto_table

    sto_path = args.sto_table or os.path.join(os.path.dirname(__file__), 'free_atom_sto.h5')
    if not os.path.exists(sto_path):
        print(f"[!] STO 参数文件不存在: {sto_path}")
        print("[!] 请先运行: python generate_atomic_table.py")
        sys.exit(1)

    sto_table = load_sto_table(sto_path)
    print(f"  已加载 {len(sto_table)} 个元素的 STO 参数")

    unique_Z = set(int(z) for z in qm_Z)
    missing = unique_Z - set(sto_table.keys())
    if missing:
        print(f"[!] 警告: 缺少 STO 参数的原子序数: {missing}")

    # ================================================================
    # Step 3: 构建三维网格
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 3: 构建三维网格")
    print("=" * 60)
    grid_info = setup_grid(qm_coords_bohr,
                           grid_spacing=args.grid_spacing,
                           aug3d=args.aug3d)
    n_total = grid_info['n_total']

    # 生成全部网格点坐标
    all_grid_points = generate_grid_points(grid_info)  # (N_total, 3)

    # ================================================================
    # Step 4: dogrid 网格预筛选 (对应 Fortran IGMvdwscl)
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 4: 网格预筛选 (IGMvdwscl)")
    print("=" * 60)
    active_mask = prescreen_grid(
        all_grid_points, qm_coords_bohr, qm_Z,
        ligand_indices, pocket_indices,
        igm_vdwscl=args.igm_vdwscl,
        grid_info=grid_info
    )

    # 提取有效格点坐标 (仅对这些点做昂贵的 GPU 计算)
    active_indices = np.where(active_mask)[0]
    active_points = all_grid_points[active_indices]  # (N_active, 3)
    n_active = len(active_indices)

    # ================================================================
    # Step 5: GPU 批量计算真实电子密度与 Hessian (仅有效格点)
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 5: GPU 批量计算电子密度与 Hessian (仅有效格点)")
    print("=" * 60)
    rho_active, grad_active, hxx, hxy, hxz, hyy, hyz, hzz = \
        batch_compute_density_hessian(
            active_points, args.gpu_id, chk_path, args.batch_size
        )
    print(f"  ρ_real 范围: [{rho_active.min():.6e}, {rho_active.max():.6e}]")

    # ================================================================
    # Step 6: 计算 sign(λ₂)·ρ (仅有效格点)
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 6: 计算 sign(λ₂)·ρ")
    print("=" * 60)
    sl2r_active = compute_sign_lambda2_rho(rho_active, hxx, hxy, hxz, hyy, hyz, hzz)
    print(f"  sl2r 范围: [{sl2r_active.min():.6e}, {sl2r_active.max():.6e}]")

    # ================================================================
    # Step 7: 计算 IGMH δg_inter (仅有效格点)
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 7: 计算 IGMH δg_inter")
    print("=" * 60)
    dg_inter_active = compute_igmh_dg_inter(
        rho_active, grad_active,
        qm_coords_bohr, qm_Z,
        ligand_indices, pocket_indices,
        active_points, sto_table
    )

    # 体元积分 (Fortran visweak.f90 lines 624-626)
    dvol = args.grid_spacing ** 3
    dg_inter_integral = dvol * np.sum(dg_inter_active)
    print(f"\n  δg_inter 空间积分: {dg_inter_integral:.6f} a.u.")

    # ================================================================
    # Step 8: 回填完整网格 + 输出 cube 文件
    #         未通过预筛选的格点保持 0, 与 Fortran 行为一致
    #         (Fortran: dg_inter 初始化为 0, cycle 跳过的点不被修改)
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 8: 回填网格并输出 cube 文件")
    print("=" * 60)

    # 回填: 将有效格点的结果写入完整网格数组
    sl2r_full = np.zeros(n_total, dtype=np.float64)
    dg_inter_full = np.zeros(n_total, dtype=np.float64)
    sl2r_full[active_indices] = sl2r_active
    dg_inter_full[active_indices] = dg_inter_active

    # 输出 sl2r.cube
    sl2r_path = os.path.join(args.output_dir, f"{system_name}_sl2r.cube")
    write_cube_file(
        sl2r_path,
        "sign(lambda2)*rho generated by IGMH cube generator",
        "Based on actual electron density (IGMH, isl2r=1)",
        qm_coords_bohr, qm_Z, grid_info, sl2r_full
    )

    # 输出 dg_inter.cube
    dg_inter_path = os.path.join(args.output_dir, f"{system_name}_dg_inter.cube")
    write_cube_file(
        dg_inter_path,
        "delta-g_inter generated by IGMH cube generator",
        "IGMH inter-fragment interaction (Ligand vs Protein pocket)",
        qm_coords_bohr, qm_Z, grid_info, dg_inter_full
    )

    t_end = time.time()
    print("\n" + "=" * 60)
    print(f"全部完成! 耗时 {t_end - t_start:.1f} 秒")
    print(f"  sl2r.cube     → {sl2r_path}")
    print(f"  dg_inter.cube → {dg_inter_path}")
    print("=" * 60)
    print("  蓝色 = 强吸引 (氢键), 绿色 = vdW, 红色 = 位阻排斥")
    print("\n[VMD 可视化建议]")
    print(f"""
mol new E:/Desktop/{system_name}_sl2r.cube
mol addfile E:/Desktop/{system_name}_dg_inter.cube
mol delrep 0 top
mol representation CPK 1.0 0.3 18.0 16.0
mol addrep top
mol representation Isosurface 0.01000 1 0 0 1 1
mol color Volume 0
mol addrep top
mol scaleminmax top 1 -0.05 0.05
color scale method BGR
color Display Background white
axes location Off
display depthcue off
display rendermode GLSL
light 3 on
material change specular Opaque 0.300000
""")

if __name__ == '__main__':
    main()
