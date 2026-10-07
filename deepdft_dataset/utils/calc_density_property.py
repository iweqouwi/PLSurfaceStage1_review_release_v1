"""GPU 电子密度、梯度和 Hessian 求值工具。

具体功能：
  1. 从 PySCF chk 数据构建 WavefunctionContext，并把 dm_real 只拷贝一次到 GPU。
  2. 在同一个 WavefunctionContext 上复用 gpu4pyscf NumInt，计算 rho、grad、Hessian、
     lambda2 和 sign(lambda2)*rho。
  3. 为 rho/grad 和 Hessian 子集求值提供 OOM 自适应 batch-size 重试逻辑。
  4. 保留少量旧 Multiwfn 对照函数，但新的 QMField_hdf5 固化流程不使用这些旧接口。

单位约定：
  输入坐标为 Å；gpu4pyscf 内部使用 Bohr；返回的新流程标签均为原子单位：
  rho_au=e/Bohr^3，grad_rho_au=e/Bohr^4，hessian_rho_au=e/Bohr^5。
"""

from __future__ import annotations

import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cupy as cp
import gpu4pyscf.dft.numint as gpu_numint
import numpy as np

from .wavefunction_data import CpuWavefunctionData, fix_mol_basis_arrays, load_wavefunction_cpu

BOHR_TO_ANGS = 0.529177210903


@dataclass
class WavefunctionContext:
    """
    GPU worker 内复用的波函数上下文。

    一个体系的 chk 文件只应该在进入 GPU 求值前加载一次；密度矩阵 dm_real
    也只应该拷贝到 GPU 一次。rho/grad 与 Hessian 子集求值共享同一个
    WavefunctionContext，从而避免：
      1. CPU 重复从 NAS 读取同一个 chk；
      2. 重复构造 PySCF mol；
      3. 重复把 dm_real 传到 GPU。
    """

    chk_path: str
    gpu_id: int
    mol: Any
    dm_real_cp: Any
    ni: Any


def _free_cupy_pools() -> None:
    """释放 CuPy 普通显存池和 pinned-memory 池，供 OOM 自适应重试使用。"""

    cp.get_default_memory_pool().free_all_blocks()
    try:
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def _dm_real_to_gpu(dm_real: np.ndarray):
    """
    将 CPU 上的密度矩阵 dm_real 拷贝到当前 CuPy 设备。

    这里不用 ``cp.asarray(dm_real)``，而是先在 GPU 上分配目标数组，再用
    cudaMemcpy 做同步 Host->Device 拷贝。这样可以绕开 CuPy 某些版本在
    大数组 asarray 时申请 pinned host buffer 失败导致的 cudaErrorInvalidValue。
    """

    dm_real = np.asarray(dm_real, dtype=np.float64, order="C")
    dm_real_cp = cp.empty(dm_real.shape, dtype=cp.float64, order="C")
    cp.cuda.runtime.memcpy(
        dm_real_cp.data.ptr,
        dm_real.ctypes.data,
        dm_real.nbytes,
        cp.cuda.runtime.memcpyHostToDevice,
    )
    return dm_real_cp


def load_wavefunction_context(
    chk_path: str | Path,
    gpu_id: int,
    cpu_data: CpuWavefunctionData | dict[str, Any] | None = None,
) -> WavefunctionContext:
    """
    加载一个体系的 mol/dm_real，并把 dm_real 常驻到指定 GPU。

    cpu_data 可由 CPU producer 预加载；若为空，则在 GPU worker 中同步读取 chk。
    无论哪条路径，后续 rho/grad/Hessian 都共享同一份 GPU dm_real。
    """

    cp.cuda.Device(int(gpu_id)).use()
    if cpu_data is None:
        cpu_data = load_wavefunction_cpu(chk_path)
    if isinstance(cpu_data, dict):
        mol = cpu_data["mol"]
        dm_real = cpu_data["dm_real"]
        chk = str(cpu_data.get("chk_path", chk_path))
    else:
        mol = cpu_data.mol
        dm_real = cpu_data.dm_real
        chk = str(cpu_data.chk_path)
    mol.precision = 1e-14
    fix_mol_basis_arrays(mol)
    try:
        dm_real_cp = _dm_real_to_gpu(dm_real)
    except Exception:
        _free_cupy_pools()
        dm_real_cp = _dm_real_to_gpu(dm_real)
    del dm_real
    return WavefunctionContext(
        chk_path=chk,
        gpu_id=int(gpu_id),
        mol=mol,
        dm_real_cp=dm_real_cp,
        ni=gpu_numint.NumInt(),
    )


def release_wavefunction_context(ctx: WavefunctionContext | None) -> None:
    """显式丢弃一个体系的 GPU 上下文，并归还 CuPy 内存池。"""

    if ctx is not None:
        ctx.dm_real_cp = None
        ctx.mol = None
        ctx.ni = None
    _free_cupy_pools()


def _ao_for_eval_rho(ao_values, n_points: int):
    """把 AO 数组整理成 gpu4pyscf NumInt.eval_rho 需要的轴顺序。"""

    if ao_values.ndim == 2:
        if ao_values.shape[1] == n_points:
            return ao_values
        if ao_values.shape[0] == n_points:
            return ao_values.T
    elif ao_values.ndim == 3:
        if ao_values.shape[2] == n_points:
            return ao_values
        if ao_values.shape[1] == n_points:
            return ao_values.transpose(0, 2, 1)
    raise RuntimeError(f"Cannot orient AO array for eval_rho: ao={ao_values.shape}, n={n_points}")


def _ao_grid_major(ao_values, n_points: int):
    """把 AO 数组整理成 grid-major 形式，便于手写密度/Hessian 收缩。"""

    if ao_values.ndim == 2:
        if ao_values.shape[0] == n_points:
            return ao_values
        if ao_values.shape[1] == n_points:
            return ao_values.T
    elif ao_values.ndim == 3:
        if ao_values.shape[1] == n_points:
            return ao_values
        if ao_values.shape[2] == n_points:
            return ao_values.transpose(0, 2, 1)
    raise RuntimeError(f"Cannot orient AO array as grid-major: ao={ao_values.shape}, n={n_points}")


def _is_gpu_memory_error(exc: BaseException) -> bool:
    """识别可通过减小 batch size 重试的 GPU/CUDA 内存类错误。"""

    if isinstance(exc, cp.cuda.memory.OutOfMemoryError):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return (
        "outofmemory" in text
        or "out of memory" in text
        or "cudaerrormemoryallocation" in text
        or "cudaerrorinvalidvalue" in text
        or "failed to allocate" in text
    )


def _retry_batch_size(batch_size: int, min_batch_size: int) -> int:
    """OOM 自适应重试策略：每次减半，但不低于配置的最小 batch。"""

    return max(int(min_batch_size), max(1, int(batch_size) // 2))


def eval_sparse_rho_grad_with_context_adaptive(
    points_angs: np.ndarray,
    grad_point_idx: np.ndarray,
    ctx: WavefunctionContext,
    batch_size: int,
    min_batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    在共享 WavefunctionContext 上计算全量 rho 与稀疏 grad，并自动处理 OOM。

    points_angs 中所有点都会得到 rho_au；只有 grad_point_idx 指定的点会计算
    grad_rho_au。这是 QMField 主流程的默认路径：坐标输入是 Å，输出电子结构
    标签保持原子单位。
    """

    batch = max(1, int(batch_size))
    min_batch = max(1, int(min_batch_size))
    while True:
        try:
            rho_au, grad_au = eval_sparse_rho_grad_with_context(points_angs, grad_point_idx, ctx, batch)
            return rho_au, grad_au, batch
        except Exception as exc:
            new_batch = _retry_batch_size(batch, min_batch)
            if new_batch >= batch or not _is_gpu_memory_error(exc):
                raise
            print(
                f"[gpu-adapt] sparse rho/grad failed with batch={batch}: {exc}; retry batch={new_batch}",
                flush=True,
            )
            _free_cupy_pools()
            batch = new_batch


def eval_hessian_subset_with_context_adaptive(
    points_angs: np.ndarray,
    ctx: WavefunctionContext,
    batch_size: int,
    min_batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    在共享 WavefunctionContext 上计算 Hessian/lambda2 子集，并自动处理 OOM。

    该函数不会重新加载 chk，也不会重新拷贝 dm_real；它复用前面 rho/grad
    求值时同一个 ctx。遇到 CuPy OOM 或 cudaErrorInvalidValue 时逐步减小
    Hessian batch size，直到成功或达到最小 batch。
    """

    batch = max(1, int(batch_size))
    min_batch = max(1, int(min_batch_size))
    while True:
        try:
            hessian, lambda2, sign_lambda2_rho = eval_hessian_subset_with_context(points_angs, ctx, batch)
            return hessian, lambda2, sign_lambda2_rho, batch
        except Exception as exc:
            new_batch = _retry_batch_size(batch, min_batch)
            if new_batch >= batch or not _is_gpu_memory_error(exc):
                raise
            print(
                f"[gpu-adapt] Hessian failed with batch={batch}: {exc}; retry batch={new_batch}",
                flush=True,
            )
            _free_cupy_pools()
            batch = new_batch


def eval_rho_with_context(points_angs: np.ndarray, ctx: WavefunctionContext, batch_size: int) -> np.ndarray:
    """计算指定点的电子密度；输入坐标 Å，输出 rho_au (e/Bohr^3)。"""

    if len(points_angs) == 0:
        return np.zeros((0,), dtype=np.float32)

    cp.cuda.Device(int(ctx.gpu_id)).use()
    points_bohr = np.asarray(points_angs, dtype=np.float64) / BOHR_TO_ANGS
    rho_chunks: list[np.ndarray] = []
    step = max(1, int(batch_size))
    for start in range(0, len(points_bohr), step):
        point_chunk = points_bohr[start:start + step]
        coords_cp = cp.asarray(point_chunk, dtype=cp.float64)
        ao_values = ctx.ni.eval_ao(ctx.mol, coords_cp, deriv=0)
        ao_values = cp.ascontiguousarray(_ao_for_eval_rho(ao_values, len(point_chunk)))
        rho_real = ctx.ni.eval_rho(ctx.mol, ao_values, ctx.dm_real_cp, xctype="LDA")
        rho_np = rho_real.get()
        if rho_np.ndim > 1:
            rho_np = rho_np[0]
        rho_chunks.append(np.asarray(rho_np, dtype=np.float32))
        del coords_cp, ao_values, rho_real
    return np.concatenate(rho_chunks, axis=0).astype(np.float32, copy=False)


def eval_rho_grad_with_context(
    points_angs: np.ndarray,
    ctx: WavefunctionContext,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """计算指定点的电子密度与梯度；输入坐标 Å，输出 a.u. 标签。"""

    if len(points_angs) == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    cp.cuda.Device(int(ctx.gpu_id)).use()
    points_bohr = np.asarray(points_angs, dtype=np.float64) / BOHR_TO_ANGS
    rho_chunks: list[np.ndarray] = []
    grad_chunks: list[np.ndarray] = []
    step = max(1, int(batch_size))
    for start in range(0, len(points_bohr), step):
        point_chunk = points_bohr[start:start + step]
        coords_cp = cp.asarray(point_chunk, dtype=cp.float64)
        ao_values = ctx.ni.eval_ao(ctx.mol, coords_cp, deriv=1)
        ao_values = cp.ascontiguousarray(_ao_for_eval_rho(ao_values, len(point_chunk)))
        rho_real = ctx.ni.eval_rho(ctx.mol, ao_values, ctx.dm_real_cp, xctype="GGA")
        rho_chunks.append(rho_real[0].get().astype(np.float32, copy=False))
        grad_chunks.append(rho_real[1:4].get().T.astype(np.float32, copy=False))
        del coords_cp, ao_values, rho_real
    return (
        np.concatenate(rho_chunks, axis=0).astype(np.float32, copy=False),
        np.concatenate(grad_chunks, axis=0).astype(np.float32, copy=False),
    )


def eval_sparse_rho_grad_with_context(
    points_angs: np.ndarray,
    grad_point_idx: np.ndarray,
    ctx: WavefunctionContext,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    非自适应版本：全点 rho + 稀疏点 grad。

    新流程通常调用 adaptive 包装函数；保留本函数是为了让 batch-size 重试
    逻辑保持清晰。输出单位固定为 rho_au=e/Bohr^3、grad_au=e/Bohr^4。
    """

    cp.cuda.Device(int(ctx.gpu_id)).use()
    points_bohr = np.asarray(points_angs, dtype=np.float64) / BOHR_TO_ANGS
    n_points = len(points_bohr)
    grad_point_idx = np.asarray(grad_point_idx, dtype=np.int32)
    rho_au = np.zeros(n_points, dtype=np.float32)
    grad_au = np.zeros((len(grad_point_idx), 3), dtype=np.float32)
    step = max(1, int(batch_size))

    for start in range(0, len(grad_point_idx), step):
        point_idx = grad_point_idx[start:start + step]
        coords_cp = cp.asarray(points_bohr[point_idx], dtype=cp.float64)
        ao_values = ctx.ni.eval_ao(ctx.mol, coords_cp, deriv=1)
        ao_values = cp.ascontiguousarray(_ao_for_eval_rho(ao_values, len(point_idx)))
        rho_real = ctx.ni.eval_rho(ctx.mol, ao_values, ctx.dm_real_cp, xctype="GGA")
        rho_au[point_idx] = rho_real[0].get().astype(np.float32, copy=False)
        grad_au[start:start + len(point_idx)] = rho_real[1:4].get().T.astype(np.float32, copy=False)
        del coords_cp, ao_values, rho_real

    if len(grad_point_idx) < n_points:
        grad_mask = np.zeros(n_points, dtype=bool)
        grad_mask[grad_point_idx] = True
        rho_only_idx = np.where(~grad_mask)[0].astype(np.int32)
        for start in range(0, len(rho_only_idx), step):
            point_idx = rho_only_idx[start:start + step]
            coords_cp = cp.asarray(points_bohr[point_idx], dtype=cp.float64)
            ao_values = ctx.ni.eval_ao(ctx.mol, coords_cp, deriv=0)
            ao_values = cp.ascontiguousarray(_ao_for_eval_rho(ao_values, len(point_idx)))
            rho_real = ctx.ni.eval_rho(ctx.mol, ao_values, ctx.dm_real_cp, xctype="LDA")
            rho_np = rho_real.get()
            if rho_np.ndim > 1:
                rho_np = rho_np[0]
            rho_au[point_idx] = np.asarray(rho_np, dtype=np.float32)
            del coords_cp, ao_values, rho_real
    return rho_au.astype(np.float32, copy=False), grad_au.astype(np.float32, copy=False)


def calc_density_and_hessian_with_context(
    test_points_angs: np.ndarray,
    ctx: WavefunctionContext,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """使用已加载的 GPU context 计算 rho、grad 和 Hessian。"""

    cp.cuda.Device(int(ctx.gpu_id)).use()
    test_points_bohr = np.asarray(test_points_angs, dtype=np.float64) / BOHR_TO_ANGS
    coords_cp = cp.asarray(test_points_bohr, dtype=cp.float64)
    ao_cp = ctx.ni.eval_ao(ctx.mol, coords_cp, deriv=2)
    ao_cp = _ao_grid_major(ao_cp, len(test_points_bohr))

    ao_0 = ao_cp[0]
    ao_x, ao_y, ao_z = ao_cp[1], ao_cp[2], ao_cp[3]
    ao_xx, ao_xy, ao_xz = ao_cp[4], ao_cp[5], ao_cp[6]
    ao_yy, ao_yz = ao_cp[7], ao_cp[8]
    ao_zz = ao_cp[9]

    ao_0_dm = cp.dot(ao_0, ctx.dm_real_cp)
    ao_x_dm = cp.dot(ao_x, ctx.dm_real_cp)
    ao_y_dm = cp.dot(ao_y, ctx.dm_real_cp)
    ao_z_dm = cp.dot(ao_z, ctx.dm_real_cp)

    rho_calc = cp.sum(ao_0 * ao_0_dm, axis=1).get()
    grad_x = 2.0 * cp.sum(ao_x * ao_0_dm, axis=1)
    grad_y = 2.0 * cp.sum(ao_y * ao_0_dm, axis=1)
    grad_z = 2.0 * cp.sum(ao_z * ao_0_dm, axis=1)
    grad_calc = cp.vstack((grad_x, grad_y, grad_z)).T.get()

    hess_xx = (2.0 * (cp.sum(ao_xx * ao_0_dm, axis=1) + cp.sum(ao_x * ao_x_dm, axis=1))).get()
    hess_xy = (2.0 * (cp.sum(ao_xy * ao_0_dm, axis=1) + cp.sum(ao_x * ao_y_dm, axis=1))).get()
    hess_xz = (2.0 * (cp.sum(ao_xz * ao_0_dm, axis=1) + cp.sum(ao_x * ao_z_dm, axis=1))).get()
    hess_yy = (2.0 * (cp.sum(ao_yy * ao_0_dm, axis=1) + cp.sum(ao_y * ao_y_dm, axis=1))).get()
    hess_yz = (2.0 * (cp.sum(ao_yz * ao_0_dm, axis=1) + cp.sum(ao_y * ao_z_dm, axis=1))).get()
    hess_zz = (2.0 * (cp.sum(ao_zz * ao_0_dm, axis=1) + cp.sum(ao_z * ao_z_dm, axis=1))).get()
    del coords_cp, ao_cp, ao_0, ao_x, ao_y, ao_z, ao_xx, ao_xy, ao_xz, ao_yy, ao_yz, ao_zz
    del ao_0_dm, ao_x_dm, ao_y_dm, ao_z_dm
    return rho_calc, grad_calc, hess_xx, hess_xy, hess_xz, hess_yy, hess_yz, hess_zz


def calc_rho_hessian_with_context(
    test_points_angs: np.ndarray,
    ctx: WavefunctionContext,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """只计算 rho 和 Hessian，跳过当前路径不需要的梯度材料化。"""

    cp.cuda.Device(int(ctx.gpu_id)).use()
    test_points_bohr = np.asarray(test_points_angs, dtype=np.float64) / BOHR_TO_ANGS
    coords_cp = cp.asarray(test_points_bohr, dtype=cp.float64)
    ao_cp = ctx.ni.eval_ao(ctx.mol, coords_cp, deriv=2)
    ao_cp = _ao_grid_major(ao_cp, len(test_points_bohr))

    ao_0 = ao_cp[0]
    ao_x, ao_y, ao_z = ao_cp[1], ao_cp[2], ao_cp[3]
    ao_xx, ao_xy, ao_xz = ao_cp[4], ao_cp[5], ao_cp[6]
    ao_yy, ao_yz = ao_cp[7], ao_cp[8]
    ao_zz = ao_cp[9]

    ao_0_dm = cp.dot(ao_0, ctx.dm_real_cp)
    ao_x_dm = cp.dot(ao_x, ctx.dm_real_cp)
    ao_y_dm = cp.dot(ao_y, ctx.dm_real_cp)
    ao_z_dm = cp.dot(ao_z, ctx.dm_real_cp)

    rho_calc = cp.sum(ao_0 * ao_0_dm, axis=1).get()
    hess_xx = (2.0 * (cp.sum(ao_xx * ao_0_dm, axis=1) + cp.sum(ao_x * ao_x_dm, axis=1))).get()
    hess_xy = (2.0 * (cp.sum(ao_xy * ao_0_dm, axis=1) + cp.sum(ao_x * ao_y_dm, axis=1))).get()
    hess_xz = (2.0 * (cp.sum(ao_xz * ao_0_dm, axis=1) + cp.sum(ao_x * ao_z_dm, axis=1))).get()
    hess_yy = (2.0 * (cp.sum(ao_yy * ao_0_dm, axis=1) + cp.sum(ao_y * ao_y_dm, axis=1))).get()
    hess_yz = (2.0 * (cp.sum(ao_yz * ao_0_dm, axis=1) + cp.sum(ao_y * ao_z_dm, axis=1))).get()
    hess_zz = (2.0 * (cp.sum(ao_zz * ao_0_dm, axis=1) + cp.sum(ao_z * ao_z_dm, axis=1))).get()
    del coords_cp, ao_cp, ao_0, ao_x, ao_y, ao_z, ao_xx, ao_xy, ao_xz, ao_yy, ao_yz, ao_zz
    del ao_0_dm, ao_x_dm, ao_y_dm, ao_z_dm
    return rho_calc, hess_xx, hess_xy, hess_xz, hess_yy, hess_yz, hess_zz


def batch_qm_evaluation_with_context(
    test_points_angs: np.ndarray,
    ctx: WavefunctionContext,
    batch_size: int = 10000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """GPU 分批计算 rho/grad/Hessian；输入坐标 Å，输出全部为原子单位。"""

    n_points = test_points_angs.shape[0]
    rho_all = np.zeros(n_points, dtype=np.float64)
    grad_all = np.zeros((n_points, 3), dtype=np.float64)
    hxx_all, hxy_all, hxz_all = np.zeros(n_points), np.zeros(n_points), np.zeros(n_points)
    hyy_all, hyz_all, hzz_all = np.zeros(n_points), np.zeros(n_points), np.zeros(n_points)
    step = max(1, int(batch_size))
    for start in range(0, n_points, step):
        end = min(start + step, n_points)
        rho, grad, hxx, hxy, hxz, hyy, hyz, hzz = calc_density_and_hessian_with_context(
            test_points_angs[start:end],
            ctx,
        )
        rho_all[start:end] = rho
        grad_all[start:end] = grad
        hxx_all[start:end], hxy_all[start:end], hxz_all[start:end] = hxx, hxy, hxz
        hyy_all[start:end], hyz_all[start:end], hzz_all[start:end] = hyy, hyz, hzz
    return rho_all, grad_all, hxx_all, hxy_all, hxz_all, hyy_all, hyz_all, hzz_all


def batch_rho_hessian_with_context(
    test_points_angs: np.ndarray,
    ctx: WavefunctionContext,
    batch_size: int = 10000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """GPU 分批计算 Hessian 子集所需的 rho/Hessian；输入坐标 Å，输出 a.u.。"""

    n_points = test_points_angs.shape[0]
    rho_all = np.zeros(n_points, dtype=np.float64)
    hxx_all, hxy_all, hxz_all = np.zeros(n_points), np.zeros(n_points), np.zeros(n_points)
    hyy_all, hyz_all, hzz_all = np.zeros(n_points), np.zeros(n_points), np.zeros(n_points)
    step = max(1, int(batch_size))
    for start in range(0, n_points, step):
        end = min(start + step, n_points)
        rho, hxx, hxy, hxz, hyy, hyz, hzz = calc_rho_hessian_with_context(
            test_points_angs[start:end],
            ctx,
        )
        rho_all[start:end] = rho
        hxx_all[start:end], hxy_all[start:end], hxz_all[start:end] = hxx, hxy, hxz
        hyy_all[start:end], hyz_all[start:end], hzz_all[start:end] = hyy, hyz, hzz
    return rho_all, hxx_all, hxy_all, hxz_all, hyy_all, hyz_all, hzz_all


def batch_qm_evaluation(
    test_points_angs: np.ndarray,
    gpu_id: int,
    chk_path: str | Path,
    batch_size: int = 10000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """简单封装：加载一次 chk，计算一批点，然后释放上下文。"""

    ctx = load_wavefunction_context(chk_path, gpu_id)
    try:
        return batch_qm_evaluation_with_context(test_points_angs, ctx, batch_size=batch_size)
    finally:
        release_wavefunction_context(ctx)


def eval_hessian_subset_with_context(
    points_angs: np.ndarray,
    ctx: WavefunctionContext,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算 NCI/Hessian 子集；输入坐标 Å，输出 Hessian、lambda2、sign(lambda2)*rho 均为 a.u.。"""

    if len(points_angs) == 0:
        return (
            np.zeros((0, 6), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    rho_h, hxx, hxy, hxz, hyy, hyz, hzz = batch_rho_hessian_with_context(
        np.asarray(points_angs, dtype=np.float32),
        ctx,
        batch_size=int(batch_size),
    )
    hessian = np.stack([hxx, hxy, hxz, hyy, hyz, hzz], axis=-1).astype(np.float32)
    mats = np.zeros((len(hessian), 3, 3), dtype=np.float64)
    mats[:, 0, 0] = hessian[:, 0]
    mats[:, 0, 1] = mats[:, 1, 0] = hessian[:, 1]
    mats[:, 0, 2] = mats[:, 2, 0] = hessian[:, 2]
    mats[:, 1, 1] = hessian[:, 3]
    mats[:, 1, 2] = mats[:, 2, 1] = hessian[:, 4]
    mats[:, 2, 2] = hessian[:, 5]
    lambda2 = np.linalg.eigvalsh(mats)[:, 1].astype(np.float32)
    sign_lambda2_rho = (np.sign(lambda2) * np.asarray(rho_h, dtype=np.float32)).astype(np.float32)
    return hessian, lambda2, sign_lambda2_rho


def eval_hessian_subset(
    points_angs: np.ndarray,
    chk_path: str | Path,
    local_gpu_id: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """加载一次 chk 并计算 Hessian 子集。主要用于验证脚本。"""

    ctx = load_wavefunction_context(chk_path, local_gpu_id)
    try:
        return eval_hessian_subset_with_context(points_angs, ctx, batch_size)
    finally:
        release_wavefunction_context(ctx)


def calc_density_and_hessian_by_Multiwfn(molden_path, test_points_angs, multiwfn_exe="Multiwfn"):
    """
    遗留辅助函数：调用 Multiwfn 计算给定点的电子密度/梯度/Hessian/dg_inter。

    注意：新 QMField HDF5 固化流程不使用本函数；训练数据强制保存原子单位。
    本函数保留在这里只为旧脚本或人工对照使用。
    """

    commands = ["1"]
    for pt in test_points_angs:
        if math.isnan(pt[0]) or math.isnan(pt[1]) or math.isnan(pt[2]):
            print("[!] 警告: 检测到输入坐标包含 NaN，已终止该批次 Multiwfn 计算。")
            return []
        commands.append(f"{float(pt[0]):.8f},{float(pt[1]):.8f},{float(pt[2]):.8f}")
        commands.append("2")
    commands.extend(["q", "q"])
    input_str = "\n".join(commands) + "\n"

    try:
        process = subprocess.Popen(
            [multiwfn_exe, molden_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stdout, _stderr = process.communicate(input=input_str)
    except Exception as exc:
        print(f"[!] 启动 Multiwfn 失败: {exc}")
        return []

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
        hessians.append([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], h[8]]])
    results = []
    for i in range(min(len(test_points_angs), len(densities))):
        results.append({
            "density": densities[i],
            "gradient": np.array(gradients[i]) if i < len(gradients) else np.zeros(3),
            "hessian": np.array(hessians[i]) if i < len(hessians) else np.zeros((3, 3)),
            "dg_inter": dg_inters[i] if i < len(dg_inters) else None,
        })
    return results

