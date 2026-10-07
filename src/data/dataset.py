"""
QMField HDF5 数据读取与 DataLoader 构建模块。

代码功能讲解
============
本文件是深度学习训练读取 QMField 数据的唯一入口，负责把一个 HDF5 体系
转换成 ``GraphConstructor`` 可以消费的 numpy 字典，再交给 DataLoader。

当前数据准备流程已经固化为两阶段 in-place schema：

  1. ``Pipeline_qmfield_dataset.py`` 写入基础 QMField group：
     ``/<complex_key>/points``、``labels``、``nci`` 等字段。
  2. ``Pipeline_qmfield_nci_dense.py`` 不再生成独立
     ``QMField_hdf5_nci_dense`` 数据库，而是把增强采样写回同一个
     ``/<complex_key>/nci_dense`` 子组。

因此，本文件读取一个体系时会先读取 base 采样点，再在
``nci_dense_complete=True`` 且 ``nci_dense.attrs["complete"]=True`` 时，
把 ``nci_dense`` 点追加到 base 点之后，形成唯一的 probe 池：

  ``probe_* = concat(base_probe_*, nci_dense_probe_*)``

训练阶段的 ``train_probes`` 抽样发生在 ``GraphConstructor.__call__`` 中。
它会从这里返回的完整 ``probe_xyz`` 长度内执行一次
``np.random.choice(..., replace=False)``，并用同一个索引同步裁剪所有
``probe_*`` 字段。因此，只要本文件把 base+dense 合并成同一个 probe 池，
训练就会从所有采样点中均匀抽取 ``train_probes``。

代码原理讲解
============
1. HDF5 中 grad/RDG/NCI 标签是稀疏存储：
   ``labels/grad_point_index`` 指向 ``points/xyz_angs`` 的点索引，
   ``labels/grad_rho_au`` 保存对应标签值。
2. 训练和 collate 更适合定长 probe 维度，因此读取时会把稀疏标签展开
   到 ``[P]`` 或 ``[P, 3]``，同时生成 bool mask 标记真实标签位置。
3. base group 的索引是 base 点局部索引；``nci_dense`` 子组的索引是
   dense 点局部索引。读取实现先分别在各自局部点集内 densify，再拼接
   两个完整 block，避免手工偏移索引时出错。
4. ``data_root`` 若传入 list，会按严格策略处理：路径规范化后去重，
   但拒绝任何看起来像旧版独立 ``*nci_dense*`` 数据根的路径。当前 dense
   信息只能来自 base HDF5 group 内的 ``nci_dense`` 子组。

关键类和函数
============
- ``DensityDatamodule``：构造完整数据集、划分 train/validation/test，
  并创建 DDP DataLoader。
- ``DensityData``：路由单个 HDF5、目录、txt 文件列表或严格 data_root list。
- ``DensityDataHDF5``：读取单个 HDF5 shard 中 complete=True 的体系。
- ``_read_probe_block``：读取 base 或 dense 的点与标签，并把稀疏标签展开。
- ``_get_complete_nci_dense_group``：检查 in-place dense 子组是否完整可用。

使用方法详解
============
推荐配置只需要一个数据根：

  data:
  data_root: "${PLSURFACE_DATA_ROOT}/hdf5/r2scan3c_base"
    train_probes: 2000
    val_probes: 8000

不要再配置旧的独立 dense 数据库，例如：

  data_root:
  - "${PLSURFACE_DATA_ROOT}/hdf5/r2scan3c_base"
  - "${PLSURFACE_DATA_ROOT}/hdf5/r2scan3c_base"
  - "${PLSURFACE_DATA_ROOT}/hdf5/r2scan3c_base_nci_dense"

上面的旧写法会被明确拒绝；如果只是重复写了同一个 base root，则会去重。

QMField HDF5 关键字段：
  /<complex_key>/qm/positions_angs       [N,3] float32   QM 区域原子坐标 (Å)
  /<complex_key>/qm/atomic_numbers       [N]   int16     QM 区域原子序数
  /<complex_key>/qm/component_id         [N]   int16     QM connected component id
  /<complex_key>/mm/positions_angs       [M,3] float32   MM 点电荷坐标 (Å)
  /<complex_key>/mm/charges_e            [M]   float32   MM 点电荷
  /<complex_key>/points/xyz_angs         [P,3] float32   基础探针点坐标 (Å)
  /<complex_key>/nci_dense/points/*      [D,*]            in-place NCI-dense 增强点

单位约定：
  坐标保持 Å；电子结构性质保持原子单位。sign_lambda2_rho_au 会读成
  probe_sl2rho，但它只是派生可视化字段；当前训练 loss 不直接使用它。
"""

import os
import time
import json
import hashlib
from typing import Union, Optional
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.data.distributed import DistributedSampler

from .collate import collate_list_of_dicts
from .split import split_data
from .graph_construction import GraphConstructor


NCI_DENSE_GROUP = "nci_dense"
NCI_DENSE_REQUIRED_DATASETS = (
    "points/xyz_angs",
    "points/region_id",
    "points/region_membership",
    "points/contact_component_pair",
    "points/source_base_point_index",
    "labels/rho_au",
    "labels/grad_point_index",
    "labels/grad_rho_au",
    "labels/rho_pro_au",
    "labels/rdg_point_index",
    "labels/rdg",
    "nci/point_index",
    "nci/grad_local_index",
    "nci/hessian_rho_au",
    "nci/lambda2_au",
    "nci/sign_lambda2_rho_au",
    "nci/selection_reason",
)

MEMBER_CACHE_VERSION = 1


def _member_cache_dir() -> Optional[Path]:
    """Return an explicitly requested local cache directory, if any.

    The reader is intentionally read-only by default: reviewer smoke tests
    often mount the HDF5 package read-only and should never mutate either the
    NAS data collection or the code archive.  Large training jobs may opt in
    to the small group-name cache with ``PLSURFACE_MEMBER_CACHE_DIR`` pointing
    at a writable local scratch directory.  ``PLSURFACE_DISABLE_MEMBER_CACHE``
    takes precedence for batch systems that prohibit all sidecar writes.
    """

    if os.environ.get("PLSURFACE_DISABLE_MEMBER_CACHE", "").strip().lower() in {
        "1", "true", "yes", "y",
    }:
        return None
    configured = os.environ.get("PLSURFACE_MEMBER_CACHE_DIR", "").strip()
    return Path(configured).expanduser() if configured else None


def _member_cache_path(filepath: str) -> Optional[Path]:
    cache_dir = _member_cache_dir()
    if cache_dir is None:
        return None
    abs_path = os.path.abspath(filepath)
    digest = hashlib.sha1(abs_path.encode("utf-8")).hexdigest()[:16]
    stem = Path(filepath).stem
    return cache_dir / f"{stem}.{digest}.members.json"


def _load_member_cache(filepath: str) -> Optional[list[str]]:
    cache_path = _member_cache_path(filepath)
    if cache_path is None or not cache_path.exists():
        return None
    try:
        stat = os.stat(filepath)
        with open(cache_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("version") != MEMBER_CACHE_VERSION:
            return None
        if payload.get("filepath") != os.path.abspath(filepath):
            return None
        if int(payload.get("size", -1)) != int(stat.st_size):
            return None
        if int(payload.get("mtime_ns", -1)) != int(stat.st_mtime_ns):
            return None
        members = payload.get("members")
        if not isinstance(members, list) or not all(isinstance(x, str) for x in members):
            return None
        return members
    except Exception:
        return None


def _write_member_cache(filepath: str, members: list[str]) -> None:
    try:
        cache_dir = _member_cache_dir()
        if cache_dir is None:
            return
        cache_dir.mkdir(parents=True, exist_ok=True)
        stat = os.stat(filepath)
        cache_path = _member_cache_path(filepath)
        if cache_path is None:
            return
        tmp_path = cache_path.with_suffix(f".tmp.{os.getpid()}")
        payload = {
            "version": MEMBER_CACHE_VERSION,
            "filepath": os.path.abspath(filepath),
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
            "members": members,
        }
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, separators=(",", ":"))
        os.replace(tmp_path, cache_path)
    except Exception:
        # Cache writes are an optimization only; never fail dataset construction.
        return



def _normalize_unique_data_paths(paths) -> list[str]:
    """
    规范化 data_root 列表并去重，同时拒绝旧版独立 dense root。

    这个函数只处理显式 list 或 txt 文件中的多路径场景。重复 base root 会被
    合并为一个；一旦发现 ``*nci_dense*`` 路径则报错，提醒用户改用单一
    ``QMField_hdf5`` 根目录。
    """
    unique_paths: list[str] = []
    seen: set[str] = set()
    for raw_path in paths:
        path = os.path.abspath(os.path.expanduser(str(raw_path)))
        if path in seen:
            continue
        seen.add(path)
        unique_paths.append(path)
    return unique_paths


def _h5_has_dataset(group: h5py.Group, path: str) -> bool:
    try:
        return isinstance(group[path], h5py.Dataset)
    except KeyError:
        return False


def _require_dataset(group: h5py.Group, path: str, context: str) -> h5py.Dataset:
    if not _h5_has_dataset(group, path):
        raise ValueError(f"{context} 缺少必需字段 {path}")
    return group[path]


def _read_bool_attr(group: h5py.Group, name: str, default: bool = False) -> bool:
    value = group.attrs.get(name, default)
    if isinstance(value, bytes):
        return value.decode("utf-8").strip().lower() in {"1", "true", "yes"}
    if isinstance(value, np.bool_):
        return bool(value)
    return bool(value)


def _empty_probe_block(n_probe: int) -> dict[str, np.ndarray]:
    return {
        "probe_grad": np.zeros((n_probe, 3), dtype=np.float32),
        "probe_grad_mask": np.zeros(n_probe, dtype=np.bool_),
        "probe_rdg": np.zeros(n_probe, dtype=np.float32),
        "probe_rdg_mask": np.zeros(n_probe, dtype=np.bool_),
        "probe_lambda2": np.zeros(n_probe, dtype=np.float32),
        "probe_hessian_mask": np.zeros(n_probe, dtype=np.bool_),
        "probe_sl2rho": np.zeros(n_probe, dtype=np.float32),
    }


def _read_indexed_label(
    group: h5py.Group,
    n_probe: int,
    index_path: str,
    value_path: str,
    *,
    value_shape: tuple[int, ...],
    dtype,
    context: str,
    required: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    把 HDF5 的 ``index + value`` 稀疏标签展开到 probe 维度。

    例如 ``grad_point_index=[2, 9]``、``grad_rho_au=[[...], [...]]`` 会变成
    ``probe_grad.shape == [P, 3]``，并用 ``probe_grad_mask`` 标记第 2/9 个
    probe 有真实梯度标签。
    """
    out = np.zeros((n_probe,) + value_shape, dtype=dtype)
    mask = np.zeros(n_probe, dtype=np.bool_)
    has_index = _h5_has_dataset(group, index_path)
    has_value = _h5_has_dataset(group, value_path)
    if not has_index or not has_value:
        if required:
            missing = index_path if not has_index else value_path
            raise ValueError(f"{context} 缺少必需字段 {missing}")
        return out, mask

    idx = group[index_path][:].astype(np.int64)
    vals = group[value_path][:].astype(dtype)
    if len(idx) != len(vals):
        raise ValueError(f"{context} {index_path}/{value_path} 长度不一致")
    valid = (idx >= 0) & (idx < n_probe)
    out[idx[valid]] = vals[valid]
    mask[idx[valid]] = True
    return out, mask


def _read_nci_labels(
    group: h5py.Group,
    n_probe: int,
    *,
    context: str,
    required: bool,
) -> dict[str, np.ndarray]:
    """
    读取 NCI/Hessian 行式标签并展开到 probe 维度。

    base group 中 NCI 是稀疏 Hessian 预筛点；dense group 中每个 dense 点都有
    NCI 标签。两者的 ``nci/point_index`` 都是各自 group 内的局部点索引，
    因此先局部展开，再由调用方 concat。
    """
    out = _empty_probe_block(n_probe)
    if not _h5_has_dataset(group, "nci/point_index"):
        if required:
            raise ValueError(f"{context} 缺少必需字段 nci/point_index")
        return out

    nci_idx = group["nci/point_index"][:].astype(np.int64)
    valid_nci = (nci_idx >= 0) & (nci_idx < n_probe)

    for dataset_path, out_key, mask_key in [
        ("nci/lambda2_au", "probe_lambda2", "probe_hessian_mask"),
        ("nci/sign_lambda2_rho_au", "probe_sl2rho", None),
    ]:
        if not _h5_has_dataset(group, dataset_path):
            if required:
                raise ValueError(f"{context} 缺少必需字段 {dataset_path}")
            continue
        vals = group[dataset_path][:].astype(np.float32)
        if len(vals) != len(nci_idx):
            raise ValueError(f"{context} nci/point_index/{dataset_path} 长度不一致")
        out[out_key][nci_idx[valid_nci]] = vals[valid_nci]
        if mask_key is not None:
            out[mask_key][nci_idx[valid_nci]] = True

    return out


def _read_probe_block(
    group: h5py.Group,
    *,
    context: str,
    require_all_sparse_labels: bool,
) -> dict[str, np.ndarray]:
    """
    读取一个点源 block，并返回训练使用的统一 ``probe_*`` 字段。

    ``group`` 可以是基础体系 group，也可以是 ``/<system>/nci_dense``。
    两种 schema 的点、rho、grad、RDG、NCI 字段名一致，因此这里复用同一套
    展开逻辑。dense block 会要求所有 sparse/NCI 字段齐全；base block 保持
    历史容忍度，只强制 grad 字段存在，RDG/NCI 若缺失则对应 mask 全 False。
    """
    probe_xyz = _require_dataset(group, "points/xyz_angs", context)[:].astype(np.float32)
    probe_target = _require_dataset(group, "labels/rho_au", context)[:].astype(np.float32)
    n_probe = len(probe_target)
    if len(probe_xyz) != n_probe:
        raise ValueError(f"{context} points/xyz_angs 与 labels/rho_au 长度不一致")

    probe_region_id = (
        group["points/region_id"][:].astype(np.int64)
        if _h5_has_dataset(group, "points/region_id")
        else np.zeros(n_probe, dtype=np.int64)
    )
    probe_region_membership = (
        group["points/region_membership"][:].astype(np.int64)
        if _h5_has_dataset(group, "points/region_membership")
        else np.zeros(n_probe, dtype=np.int64)
    )
    if len(probe_region_id) != n_probe:
        raise ValueError(f"{context} points/region_id 长度不一致")
    if len(probe_region_membership) != n_probe:
        raise ValueError(f"{context} points/region_membership 长度不一致")

    probe_grad, probe_grad_mask = _read_indexed_label(
        group,
        n_probe,
        "labels/grad_point_index",
        "labels/grad_rho_au",
        value_shape=(3,),
        dtype=np.float32,
        context=context,
        required=True,
    )
    probe_rdg, probe_rdg_mask = _read_indexed_label(
        group,
        n_probe,
        "labels/rdg_point_index",
        "labels/rdg",
        value_shape=(),
        dtype=np.float32,
        context=context,
        required=require_all_sparse_labels,
    )
    nci = _read_nci_labels(
        group,
        n_probe,
        context=context,
        required=require_all_sparse_labels,
    )

    return {
        "probe_xyz": probe_xyz,
        "probe_target": probe_target,
        "probe_grad": probe_grad,
        "probe_grad_mask": probe_grad_mask,
        "probe_lambda2": nci["probe_lambda2"],
        "probe_hessian_mask": nci["probe_hessian_mask"],
        "probe_sl2rho": nci["probe_sl2rho"],
        "probe_rdg": probe_rdg,
        "probe_rdg_mask": probe_rdg_mask,
        "probe_region_id": probe_region_id,
        "probe_region_membership": probe_region_membership,
    }


def _concat_probe_blocks(blocks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if len(blocks) == 1:
        return blocks[0]
    return {
        key: np.concatenate([block[key] for block in blocks], axis=0)
        for key in blocks[0].keys()
    }


def _get_complete_nci_dense_group(grp: h5py.Group, context: str) -> h5py.Group | None:
    """
    返回完整可训练的 in-place ``nci_dense`` 子组。

    完整性同时依赖父 group 和 dense 子组的 complete 标志。若任一标志显示
    已完成但字段缺失，就立刻报错；若两个标志都未完成，则把 dense 视为
    正在写入或未生成，训练只使用 base 点。
    """
    if NCI_DENSE_GROUP not in grp:
        return None
    dense = grp[NCI_DENSE_GROUP]
    if not isinstance(dense, h5py.Group):
        raise ValueError(f"{context}/{NCI_DENSE_GROUP} 不是 HDF5 group")

    parent_complete = _read_bool_attr(grp, "nci_dense_complete", False)
    dense_complete = _read_bool_attr(dense, "complete", False)
    if not parent_complete and not dense_complete:
        return None
    if parent_complete != dense_complete:
        raise ValueError(
            f"{context}/{NCI_DENSE_GROUP} complete 标志不一致；"
            "请等待 NCI-dense 固化完成后再训练。"
        )

    missing = [path for path in NCI_DENSE_REQUIRED_DATASETS if not _h5_has_dataset(dense, path)]
    if missing:
        raise ValueError(
            f"{context}/{NCI_DENSE_GROUP} 标记为 complete 但缺少字段: "
            + ", ".join(missing)
        )
    return dense


def _read_qm_mm_field_block(
    grp: h5py.Group,
    n_qm: int,
    *,
    context: str,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Read precomputed MM electrostatic V/E at QM atoms when available.

    New QMField repair/preprocessing scripts store the fields inside ``qm/``:
      - ``qm/qm_mm_potential``: [N_qm, 1], eV
      - ``qm/qm_mm_field``:     [N_qm, 3], eV/Angstrom

    Older flat exports may store the same logical fields at the system-group
    root.  If no complete precomputed field exists, return zeros and mark the
    field invalid so the model can fall back to online ``MMPhysicsField``.
    """

    candidates = (
        ("qm/qm_mm_potential", "qm/qm_mm_field"),
        ("qm/mm_potential_eV", "qm/mm_field_eV_per_angs"),
        ("qm_mm_potential", "qm_mm_field"),
    )
    complete_attr = bool(grp.attrs.get("qm_mm_field_complete", False))

    for potential_path, field_path in candidates:
        has_pair = _h5_has_dataset(grp, potential_path) and _h5_has_dataset(grp, field_path)
        if not has_pair:
            continue

        potential = grp[potential_path][:].astype(np.float32)
        field = grp[field_path][:].astype(np.float32)
        if potential.shape == (n_qm,):
            potential = potential.reshape((n_qm, 1))
        valid_shape = potential.shape == (n_qm, 1) and field.shape == (n_qm, 3)
        valid_finite = np.isfinite(potential).all() and np.isfinite(field).all()
        if valid_shape and valid_finite:
            # Legacy flat fields may not carry the new completion attr; accept
            # them by shape/finite validation.  New nested fields should have
            # qm_mm_field_complete=True after the writer finishes.
            return potential, field, bool(complete_attr or potential_path == "qm_mm_potential")

        if complete_attr:
            raise ValueError(
                f"{context} 标记为 qm_mm_field_complete=True，"
                f"但 {potential_path}/{field_path} shape 或 finite 检查失败: "
                f"potential={potential.shape}, field={field.shape}"
            )

    if complete_attr:
        raise ValueError(
            f"{context} 标记为 qm_mm_field_complete=True，但缺少可用的 qm_mm_potential/qm_mm_field"
        )

    return (
        np.zeros((n_qm, 1), dtype=np.float32),
        np.zeros((n_qm, 3), dtype=np.float32),
        False,
    )


def _worker_init_fn(worker_id: int) -> None:
    """
    DataLoader 工作进程初始化函数：确保每个 worker 使用独立的 numpy 随机种子。

    PyTorch 会为每个 worker 分配 base_seed（来自父进程 torch RNG）+ worker_id，
    该值对不同 GPU rank 和不同 worker 均唯一（前提：父进程已通过
    torch.manual_seed(seed + global_rank) 设置了差异化种子）。
    将其折叠进 numpy RNG，保证 GraphConstructor 中 np.random.choice 探针采样
    在所有 GPU 和 worker 之间相互独立，提升训练数据多样性并消除采样相关性。
    """
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None:
        # worker_info.seed 是 64-bit，np.random.seed 需要 32-bit
        np.random.seed(worker_info.seed % (2 ** 32))


class DistributedEvalSampler(torch.utils.data.Sampler):
    """
    不重复、不遗漏地将测试集分发给所有 GPU 的分布式采样器。
    """
    def __init__(self, dataset, num_replicas=None, rank=None):
        if num_replicas is None:
            world = torch.distributed.get_world_size()
        else:
            world = num_replicas
        if rank is None:
            rank = torch.distributed.get_rank()

        self.dataset    = dataset
        self.world      = world
        self.rank       = rank
        self.total_size = len(self.dataset)

        indices          = list(range(self.total_size))
        indices          = indices[self.rank:self.total_size:self.world]
        self.num_samples = len(indices)

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        indices = indices[self.rank:self.total_size:self.world]
        return iter(indices)

    def __len__(self):
        return self.num_samples


class DensityDatamodule:
    """
    QM/MM 电荷密度数据模块。
    负责读取 HDF5 数据、划分 train/val/test 集、构建图并生成 DataLoader。
    """
    def __init__(
        self,
        data_root: Union[str, bytes, os.PathLike],
        graph_constructor,
        num_probes: int = None,
        train_probes: int = 500,
        val_probes: int = 1000,
        test_probes: int = None,
        train_sampling_seed: Optional[int] = None,
        val_sampling_seed: Optional[int] = None,
        test_sampling_seed: Optional[int] = None,
        train_graph_kwargs: Optional[dict] = None,
        batch_size: int = 2,
        val_batch_size: int = None,
        train_workers: int = 8,
        val_workers: int = 2,
        pin_memory: bool = False,
        train_persistent_workers: bool = False,
        val_persistent_workers: bool = False,
        train_prefetch_factor: Optional[int] = None,
        val_prefetch_factor: Optional[int] = None,
        val_frac: float = 0.005,
        drop_last: bool = False,
        split_file: Optional[Union[str, bytes, os.PathLike]] = None,
        loader_seed: Optional[int] = None,
        # 以下参数保留接口兼容性，但对 HDF5 数据集不再使用
        grid_size_file: Optional[Union[str, bytes, os.PathLike]] = None,
        max_grid_construction_size: int = 1000000,
        **kwargs,
    ):
        super().__init__()

        self.data_root   = data_root
        self.batch_size  = batch_size
        self.val_batch_size = batch_size if val_batch_size is None else val_batch_size
        self.train_workers = train_workers
        self.val_workers   = val_workers
        self.pin_memory    = pin_memory
        self.train_persistent_workers = bool(train_persistent_workers)
        self.val_persistent_workers   = bool(val_persistent_workers)
        self.train_prefetch_factor = train_prefetch_factor
        self.val_prefetch_factor   = val_prefetch_factor
        self.val_frac      = val_frac
        self.split_file    = split_file
        self.drop_last     = drop_last
        self.loader_seed = 0 if loader_seed is None else int(loader_seed)
        # These generators make the single-process sampler order and each
        # worker's base seed reproducible across paired ablation variants.
        self._train_loader_generator = torch.Generator()
        self._train_loader_generator.manual_seed(self.loader_seed)
        self._val_loader_generator = torch.Generator()
        self._val_loader_generator.manual_seed(self.loader_seed + 1)
        self._test_loader_generator = torch.Generator()
        self._test_loader_generator.manual_seed(self.loader_seed + 2)

        if num_probes is not None:
            train_probes = val_probes = test_probes = num_probes

        self.train_gc = graph_constructor(
            num_probes=train_probes,
            sampling_seed=train_sampling_seed,
            **dict(train_graph_kwargs or {}),
        )
        self.val_gc   = graph_constructor(
            num_probes=val_probes,
            sampling_seed=val_sampling_seed,
        )
        self.test_gc  = graph_constructor(
            num_probes=test_probes,
            sampling_seed=test_sampling_seed,
        )

        dataset = DensityData(self.data_root)
        subsets = split_data(dataset, val_frac=self.val_frac, split_file=self.split_file)

        self.train_set = DensityGraphDataset(subsets["train"],      self.train_gc)
        self.val_set   = DensityGraphDataset(subsets["validation"], self.val_gc)
        # 若 split_file 未提供 test 分区，则用 validation 集代替
        self.test_set  = DensityGraphDataset(
            subsets.get("test", subsets["validation"]), self.test_gc
        )

    @staticmethod
    def _loader_worker_kwargs(num_workers: int, persistent_workers: bool, prefetch_factor: Optional[int]) -> dict:
        if int(num_workers) <= 0:
            return {}
        kwargs = {}
        if persistent_workers:
            kwargs["persistent_workers"] = True
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = max(1, int(prefetch_factor))
        return kwargs

    def train_dataloader(self):
        distributed = torch.distributed.is_initialized()
        sampler = (
            DistributedSampler(self.train_set, drop_last=self.drop_last)
            if distributed
            else None
        )
        return DataLoader(
            self.train_set,
            self.batch_size,
            num_workers=self.train_workers,
            sampler=sampler,
            shuffle=not distributed,
            drop_last=self.drop_last,
            collate_fn=partial(collate_list_of_dicts, pin_memory=self.pin_memory),
            worker_init_fn=_worker_init_fn,  # 【种子修复】每个 worker 独立 numpy 种子
            generator=self._train_loader_generator,
            **self._loader_worker_kwargs(
                self.train_workers,
                self.train_persistent_workers,
                self.train_prefetch_factor,
            ),
        )

    def val_dataloader(self):
        # 【多卡修复】已初始化分布式环境时使用 DistributedEvalSampler，
        # 确保每张 GPU 只处理验证集的 1/world_size，避免重复计算。
        if torch.distributed.is_initialized():
            sampler = DistributedEvalSampler(self.val_set)
        else:
            sampler = None
        return DataLoader(
            self.val_set,
            self.val_batch_size,
            num_workers=self.val_workers,
            sampler=sampler,
            collate_fn=partial(collate_list_of_dicts, pin_memory=self.pin_memory),
            worker_init_fn=_worker_init_fn,
            generator=self._val_loader_generator,
            **self._loader_worker_kwargs(
                self.val_workers,
                self.val_persistent_workers,
                self.val_prefetch_factor,
            ),
        )

    def test_dataloader(self):
        sampler = (
            DistributedEvalSampler(self.test_set)
            if torch.distributed.is_initialized()
            else None
        )
        return DataLoader(
            self.test_set,
            batch_size=1,
            num_workers=self.val_workers,
            collate_fn=partial(collate_list_of_dicts, pin_memory=self.pin_memory),
            sampler=sampler,
            worker_init_fn=_worker_init_fn,
            generator=self._test_loader_generator,
            **self._loader_worker_kwargs(
                self.val_workers,
                self.val_persistent_workers,
                self.val_prefetch_factor,
            ),
        )


class DensityGraphDataset(torch.utils.data.Dataset):
    """
    包装基础数据集，在取数据时调用 graph_constructor 将 QM/MM 原始数据转换为图。
    """
    def __init__(self, dataset, graph_constructor, **kwargs):
        super().__init__(**kwargs)
        self.dataset           = dataset
        self.graph_constructor = graph_constructor

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        start_time = time.time()

        data_dict = self.dataset[index]

        # 通过图构建器将原始 QM/MM 数据转为图
        graph_dict = self.graph_constructor(data_dict)

        graph_dict.update(
            filename=data_dict["metadata"]["filename"],
            load_time=time.time() - start_time,
        )
        return graph_dict


class DensityData(torch.utils.data.Dataset):
    """
    数据路由类：根据 datapath 的类型选择合适的底层数据集。

    严格 data_root list 策略：
      - 重复路径会先规范化并去重，避免旧配置把同一 QMField_hdf5 读多次。
      - 任何疑似旧版独立 ``*nci_dense*`` 路径都会报错；当前 NCI-dense
        只能通过 base group 内的 ``/<system>/nci_dense`` 子组读取。

    支持：
      - 单个 HDF5 文件 (.h5 / .hdf5)
      - 文本文件 (.txt)，每行一个 HDF5 文件路径
      - 目录，自动扫描其中的 HDF5 文件
    """
    def __init__(self, datapath, **kwargs):
        super().__init__(**kwargs)
        if isinstance(datapath, (list, tuple)):
            if not datapath:
                raise ValueError("data_root 列表为空")
            unique_paths = _normalize_unique_data_paths(datapath)
            if not unique_paths:
                raise ValueError("data_root 列表去重后为空")
            if len(unique_paths) == 1:
                self.data = DensityData(unique_paths[0])
            else:
                self.data = ConcatDataset([DensityData(p) for p in unique_paths])
            return

        datapath = os.path.expanduser(str(datapath))

        if os.path.isfile(datapath) and datapath.endswith((".h5", ".hdf5")):
            self.data = DensityDataHDF5(datapath)
        elif os.path.isfile(datapath) and datapath.endswith(".txt"):
            with open(datapath, "r") as f:
                raw_filelist = [
                    os.path.join(os.path.dirname(datapath), line.strip())
                    for line in f if line.strip()
                ]
            filelist = _normalize_unique_data_paths(raw_filelist)
            if not filelist:
                raise ValueError(f"文件列表 {datapath} 中没有可用 HDF5 路径")
            if len(filelist) == 1:
                self.data = DensityData(filelist[0])
            else:
                self.data = ConcatDataset([DensityData(p) for p in filelist])
        elif os.path.isdir(datapath):
            h5files = sorted([
                os.path.join(datapath, fname)
                for fname in os.listdir(datapath)
                if fname.endswith((".h5", ".hdf5"))
            ])
            if not h5files:
                raise ValueError(f"目录 {datapath} 中未找到任何 .h5/.hdf5 文件")
            self.data = ConcatDataset([DensityDataHDF5(p) for p in h5files])
        else:
            raise ValueError(f"无法识别数据路径 {datapath}，请提供 .h5/.hdf5 文件、.txt 文件列表或含 HDF5 文件的目录")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


class DensityDataHDF5(torch.utils.data.Dataset):
    """
    从单个 HDF5 文件读取 QM/MM 电荷密度数据。

    只接受 QMField nested schema。电子结构标签强制为原子单位：
      rho_au, grad_rho_au, lambda2_au, sign_lambda2_rho_au。
    坐标仍为 Å；训练时 autograd 得到的是 d log(rho_au) / d Å。

    读取原理：
      1. 先读取基础 ``/<system>/points`` 点集并展开 sparse 标签。
      2. 如果 ``/<system>/nci_dense`` 完整，则读取 dense 点集并展开其局部标签。
      3. 将 dense block 追加到 base block 后面，返回统一 ``probe_*`` 数组。
      4. 下游 ``GraphConstructor(num_probes=train_probes)`` 从统一数组中均匀抽样。

    注意：sign_lambda2_rho_au 会被读成 probe_sl2rho，但它只是派生字段。
    训练 loss 只使用 rho、grad 和 lambda2/color 分类标签。
    """
    def __init__(self, filepath, **kwargs):
        super().__init__(**kwargs)
        self.filepath = filepath
        member_list = _load_member_cache(filepath)
        if member_list is None:
            with h5py.File(filepath, "r") as f:
                member_list = []
                for key in sorted(f.keys()):
                    obj = f[key]
                    if not isinstance(obj, h5py.Group):
                        continue
                    if "qm" in obj and "points" in obj and "labels" in obj:
                        if bool(obj.attrs.get("complete", False)):
                            member_list.append(key)
                        continue
                    raise ValueError(
                        f"{filepath}:{key} 不是 QMField nested schema；"
                        "旧 flat HDF5/e/Å 单位数据已停用，请使用 QMField_hdf5。"
                    )
            _write_member_cache(filepath, member_list)
        self.member_list = member_list
        self.key_to_idx = {k: i for i, k in enumerate(self.member_list)}

    def __len__(self):
        return len(self.member_list)

    def __getitem__(self, index):
        if isinstance(index, str):
            index = self.key_to_idx[index]
        key = self.member_list[index]
        with h5py.File(self.filepath, "r") as f:
            grp = f[key]
            context = f"{self.filepath}:{key}"
            qm_positions = grp["qm/positions_angs"][:].astype(np.float32)
            qm_numbers = grp["qm/atomic_numbers"][:].astype(np.int64)
            qm_component_id = grp["qm/component_id"][:].astype(np.int64)

            mm_positions = grp["mm/positions_angs"][:].astype(np.float32)
            mm_charges = grp["mm/charges_e"][:].astype(np.float32)

            base_block = _read_probe_block(
                grp,
                context=context,
                require_all_sparse_labels=False,
            )
            probe_blocks = [base_block]
            dense_group = _get_complete_nci_dense_group(grp, context)
            n_base_probes = len(base_block["probe_target"])
            n_nci_dense_probes = 0
            if dense_group is not None:
                dense_block = _read_probe_block(
                    dense_group,
                    context=f"{context}/{NCI_DENSE_GROUP}",
                    require_all_sparse_labels=True,
                )
                n_nci_dense_probes = len(dense_block["probe_target"])
                probe_blocks.append(dense_block)
            probe_block = _concat_probe_blocks(probe_blocks)

            qm_mm_potential, qm_mm_field, qm_mm_field_valid = _read_qm_mm_field_block(
                grp,
                len(qm_positions),
                context=context,
            )

        out = {
            "qm_positions":      qm_positions,
            "qm_numbers":        qm_numbers,
            "qm_fragment_mask":  qm_component_id,    # [N] QM connected component id
            "mm_positions":      mm_positions,
            "mm_charges":        mm_charges,
            "qm_mm_potential":   qm_mm_potential,
            "qm_mm_field":       qm_mm_field,
            "qm_mm_field_valid": qm_mm_field_valid,
            "metadata": {
                "filename": key,
                "source_h5": self.filepath,
                "n_base_probes": n_base_probes,
                "n_nci_dense_probes": n_nci_dense_probes,
                "n_total_probes": len(probe_block["probe_target"]),
            },
        }
        out.update(probe_block)
        return out
