"""
QM/MM 体系图构建模块。

具体功能：
  1. 将 DensityDataHDF5 读出的 numpy 字典转换为模型可直接消费的 torch 图字典。
  2. 为 QM 原子构建 QM-QM 边，为探针点构建 probe-QM 边。
  3. 按 num_probes 对所有 probe_* 字段做同步子采样：训练默认逐次随机，验证可按
     体系固定 seed；两种模式都保证坐标、rho、grad、lambda2 和 mask 一一对应。
  4. 保留 probe_sl2rho 派生字段用于可视化/检查，但当前 loss 不使用它。

单位约定：
  输入和输出坐标均为 Å；电子结构标签保持原子单位。模型的 autograd 梯度
  是对 Å 坐标求导，loss.py 会做必要的 Bohr/Å 换算。
"""
from scipy.spatial import KDTree
import hashlib
import json
import math
from pathlib import Path
import torch
import numpy as np


class GraphConstructor(object):
    """
    图构建器：将 QM/MM 体系数据转换为图结构（节点和边）。
    - QM 区域原子作为节点
    - QM-QM 原子间边：基于截断半径
    - 探针-QM 边：每个探针点连接其截断半径内的 QM 原子
    - 无周期性边界条件（非晶体体系）
    """

    def __init__(
        self,
        cutoff,
        num_probes=None,
        sampling_seed=None,
        controlled_probe_manifest=None,
        controlled_probes=0,
        controlled_element_repeat_factors=None,
        controlled_shell_repeat_factors=None,
        controlled_loss_weight=1.0,
    ):
        """
        - cutoff (float): 截断半径（单位 Å）
        - num_probes (int, 可选): 采样的探针数量；None 表示使用全部探针
        - sampling_seed (int, 可选): 为每个体系生成固定 probe 子集。训练时保持
          None 以便每次访问随机扩增；验证时设置固定 seed，避免跨 epoch 指标漂移。
        - controlled_probe_manifest: 可选的原始波函数近核心壳层 manifest，仅供训练重放。
        - controlled_probes: 命中 manifest 的体系在每批中强制加入的受控点数。
        - controlled_element_repeat_factors: 受控点内部的元素采样权重；不改变模型结构。
        - controlled_shell_repeat_factors: `元素:归一化半径` 级别的采样权重。
        - controlled_loss_weight: 受控点相对普通 HDF5 点的 density 监督权重。
        """
        super().__init__()
        self.cutoff = cutoff
        self.num_probes = num_probes
        self.sampling_seed = None if sampling_seed is None else int(sampling_seed)
        self.default_type = torch.get_default_dtype()
        self.controlled_probes = max(0, int(controlled_probes or 0))
        self.controlled_element_repeat_factors = {
            int(key): float(value)
            for key, value in (controlled_element_repeat_factors or {}).items()
        }
        for element, factor in self.controlled_element_repeat_factors.items():
            if not math.isfinite(factor) or factor <= 0.0:
                raise ValueError(
                    "controlled element repeat factors must be finite and positive; "
                    f"got element {element}: {factor}"
                )
        self.controlled_shell_repeat_factors = {}
        for key, value in (controlled_shell_repeat_factors or {}).items():
            element, radius = str(key).replace("@", ":").split(":", 1)
            parsed_radius = float(radius)
            factor = float(value)
            if not math.isfinite(parsed_radius):
                raise ValueError(f"controlled shell radius must be finite: {key}")
            if not math.isfinite(factor) or factor <= 0.0:
                raise ValueError(
                    "controlled shell repeat factors must be finite and positive; "
                    f"got {key}: {factor}"
                )
            self.controlled_shell_repeat_factors[(int(element), parsed_radius)] = factor
        self.controlled_loss_weight = float(controlled_loss_weight)
        if not math.isfinite(self.controlled_loss_weight) or self.controlled_loss_weight <= 0.0:
            raise ValueError("controlled_loss_weight must be finite and positive")
        self._controlled_records = {}
        self._controlled_cache = {}
        if controlled_probe_manifest is not None:
            manifest_path = Path(controlled_probe_manifest).expanduser().resolve()
            manifest = json.loads(manifest_path.read_text())
            for record in manifest.get("records", []):
                system = str(record["system"])
                if system in self._controlled_records:
                    raise ValueError(
                        f"controlled probe manifest contains duplicate system: {system}"
                    )
                self._controlled_records[system] = Path(record["npz"]).expanduser().resolve()
        if self.controlled_probes > 0 and not self._controlled_records:
            raise ValueError(
                "controlled_probes > 0 requires a non-empty controlled_probe_manifest"
            )

    def _sample_controlled_probes(self, data_dict, size: int):
        """Sample wavefunction-labelled core points for the current system.

        Only density and coordinates are available for these points. The
        caller therefore appends false gradient/Hessian masks so the ordinary
        multitask loss still receives physically valid supervision.
        """
        if size <= 0:
            return None
        system = str(data_dict.get("metadata", {}).get("filename", ""))
        path = self._controlled_records.get(system)
        if path is None:
            return None
        if system not in self._controlled_cache:
            with np.load(path) as archive:
                self._controlled_cache[system] = {
                    "probe_xyz": archive["probe_xyz"].astype(np.float32),
                    "probe_target": archive["probe_target"].astype(np.float32),
                    "element": archive["element"].astype(np.int64),
                    "r_norm": archive["r_norm"].astype(np.float64),
                }
        controlled = self._controlled_cache[system]
        count = len(controlled["probe_xyz"])
        if count == 0:
            return None
        weights = np.asarray([
            self.controlled_element_repeat_factors.get(int(element), 1.0)
            for element in controlled["element"]
        ], dtype=np.float64)
        for (element, radius), factor in self.controlled_shell_repeat_factors.items():
            mask = (
                (controlled["element"] == element)
                & np.isclose(controlled["r_norm"], radius, atol=5.0e-5)
            )
            weights[mask] *= factor
        weights /= weights.sum()
        indices = np.random.choice(
            count,
            size=size,
            replace=count < size,
            p=weights,
        )
        return {
            "probe_xyz": controlled["probe_xyz"][indices],
            "probe_target": controlled["probe_target"][indices],
        }

    def _sample_probe_indices(self, data_dict, total: int, size: int) -> np.ndarray:
        """Return random training indices or stable per-system validation indices."""
        if size >= total:
            # Full validation: preserve the canonical HDF5 order and avoid an
            # unnecessary O(P) random permutation when every point is used.
            return np.arange(total, dtype=np.int64)
        if self.sampling_seed is None:
            return np.random.choice(total, size=size, replace=False)

        metadata = data_dict.get("metadata", {})
        system_id = str(metadata.get("filename", ""))
        seed_material = f"{self.sampling_seed}:{system_id}:{total}".encode("utf-8")
        digest = hashlib.blake2b(seed_material, digest_size=8).digest()
        system_seed = int.from_bytes(digest, byteorder="little", signed=False)
        idx = np.random.default_rng(system_seed).choice(total, size=size, replace=False)
        # Stable source order makes exact comparisons and debug dumps easier.
        idx.sort()
        return idx

    def __call__(self, data_dict):
        """
        将 HDF5 读入的 QM/MM 数据字典转换为模型所需的图字典。

        data_dict 字段：
            qm_positions       [N, 3] float32  QM 区域原子坐标 (Å)
            qm_numbers         [N]    int16    QM 区域原子序数
            qm_fragment_mask   [N]    int      片段/connected-component id [可选，NCI 推理]
            mm_positions       [M, 3] float32  MM 区域原子坐标 (Å)
            mm_charges         [M]    float32  MM 区域原子偏电荷
            qm_mm_potential    [N, 1] float32  QM 原子处 MM 电势 (eV) [可选]
            qm_mm_field        [N, 3] float32  QM 原子处 MM 电场 (eV/Å) [可选]
            probe_xyz          [P, 3] float32  预设探针坐标 (Å)
            probe_target       [P]    float32  探针处的电子密度目标值 (e/Bohr^3)
            probe_grad         [P, 3] float32  探针处电子密度梯度目标值 (e/Bohr^4)
            probe_grad_mask    [P]    bool     是否有真实梯度标签
            probe_lambda2      [P]    float32  Hessian 中间特征值 λ₂ (a.u.)    [可选，NCI color]
            probe_hessian_mask [P]    bool     是否有 Hessian/lambda2 标签
            probe_sl2rho       [P]    float32  sign(lambda2)*rho 派生值；
                                                仅用于可视化/检查，不参与当前 loss
        """
        qm_positions = data_dict["qm_positions"].astype(np.float32)   # [N, 3]
        qm_numbers   = data_dict["qm_numbers"].astype(np.int64)        # [N]

        # 【可选字段】NCI 片段归属。旧数据通常是 0=配体/1=口袋；显式水数据可有
        # 多个 connected-component id，因此不能压成 int8。
        qm_fragment_mask = data_dict.get(
            "qm_fragment_mask", np.zeros(len(qm_numbers), dtype=np.int64)
        ).astype(np.int64)                                               # [N]

        mm_positions = data_dict["mm_positions"].astype(np.float32)   # [M, 3]
        mm_charges   = data_dict["mm_charges"].astype(np.float32)     # [M]
        probe_xyz    = data_dict["probe_xyz"].astype(np.float32)      # [P, 3]
        qm_mm_potential = data_dict.get(
            "qm_mm_potential",
            np.zeros((len(qm_numbers), 1), dtype=np.float32),
        ).astype(np.float32)
        qm_mm_field = data_dict.get(
            "qm_mm_field",
            np.zeros((len(qm_numbers), 3), dtype=np.float32),
        ).astype(np.float32)
        qm_mm_field_valid = bool(data_dict.get("qm_mm_field_valid", False))
        # 训练数据一定包含 probe_target；推理构图时可能没有真实标签。
        # 为了让 collate 和模型前向共用同一套字段，无标签推理时填充全 0。
        if "probe_target" in data_dict:
            probe_target = data_dict["probe_target"].astype(np.float32)
        else:
            probe_target = np.zeros(data_dict["probe_xyz"].shape[0], dtype=np.float32)
        probe_grad    = data_dict.get("probe_grad", np.zeros((len(probe_target), 3), dtype=np.float32))
        probe_grad    = probe_grad.astype(np.float32)                      # [P, 3] e/Bohr^4
        probe_grad_mask = data_dict.get("probe_grad_mask", np.zeros(len(probe_target), dtype=np.bool_))
        probe_grad_mask = probe_grad_mask.astype(np.bool_)

        probe_lambda2 = data_dict.get("probe_lambda2", np.zeros(len(probe_target), dtype=np.float32))
        probe_lambda2 = probe_lambda2.astype(np.float32)                   # [P] a.u.
        probe_hessian_mask = data_dict.get("probe_hessian_mask", np.zeros(len(probe_target), dtype=np.bool_))
        probe_hessian_mask = probe_hessian_mask.astype(np.bool_)

        # sign(lambda2)*rho 是由 rho 与 lambda2 组合得到的派生 NCI 可视化量。
        # 当前训练直接监督 rho、grad 和 sign(lambda2) logit；probe_sl2rho
        # 只随 batch 传递用于验证/检查，不进入 loss。
        probe_sl2rho = data_dict.get("probe_sl2rho", np.zeros(len(probe_target), dtype=np.float32))
        probe_sl2rho = probe_sl2rho.astype(np.float32)
        probe_rdg = data_dict.get("probe_rdg", np.zeros(len(probe_target), dtype=np.float32))
        probe_rdg = probe_rdg.astype(np.float32)
        probe_rdg_mask = data_dict.get("probe_rdg_mask", np.zeros(len(probe_target), dtype=np.bool_))
        probe_rdg_mask = probe_rdg_mask.astype(np.bool_)
        probe_region_id = data_dict.get("probe_region_id", np.zeros(len(probe_target), dtype=np.int64))
        probe_region_id = probe_region_id.astype(np.int64)
        probe_region_membership = data_dict.get("probe_region_membership", np.zeros(len(probe_target), dtype=np.int64))
        probe_region_membership = probe_region_membership.astype(np.int64)
        probe_supervision_weight = np.ones(len(probe_target), dtype=np.float32)

        # 按 num_probes 同步子采样探针。sampling_seed=None 时每次访问随机采样；
        # 设置 sampling_seed 时按体系 ID 固定采样，用于可比较的验证指标。
        # 关键：所有 probe_* 字段必须使用完全相同的 idx，
        # 保证在空间上严格对应同一批探针点。
        if self.num_probes is not None:
            controlled_size = min(self.controlled_probes, int(self.num_probes))
            controlled = self._sample_controlled_probes(data_dict, controlled_size)
            if controlled is None:
                controlled_size = 0
            ordinary_size = max(0, int(self.num_probes) - controlled_size)
            n = min(ordinary_size, len(probe_xyz))
            idx = self._sample_probe_indices(data_dict, len(probe_xyz), n)
            probe_xyz     = probe_xyz[idx]
            probe_target  = probe_target[idx]
            probe_grad    = probe_grad[idx]
            probe_grad_mask = probe_grad_mask[idx]
            probe_lambda2 = probe_lambda2[idx]
            probe_hessian_mask = probe_hessian_mask[idx]
            probe_sl2rho = probe_sl2rho[idx]
            probe_rdg = probe_rdg[idx]
            probe_rdg_mask = probe_rdg_mask[idx]
            probe_region_id = probe_region_id[idx]
            probe_region_membership = probe_region_membership[idx]
            probe_supervision_weight = probe_supervision_weight[idx]

            if controlled is not None:
                # Controlled shells have exact wavefunction density labels but
                # no derivative labels. False masks keep them out of gradient,
                # Hessian and NCI-sign objectives while sharing the same model.
                probe_xyz = np.concatenate((probe_xyz, controlled["probe_xyz"]))
                probe_target = np.concatenate((probe_target, controlled["probe_target"]))
                probe_grad = np.concatenate((
                    probe_grad,
                    np.zeros((controlled_size, 3), dtype=np.float32),
                ))
                probe_grad_mask = np.concatenate((
                    probe_grad_mask,
                    np.zeros(controlled_size, dtype=np.bool_),
                ))
                probe_lambda2 = np.concatenate((
                    probe_lambda2,
                    np.zeros(controlled_size, dtype=np.float32),
                ))
                probe_hessian_mask = np.concatenate((
                    probe_hessian_mask,
                    np.zeros(controlled_size, dtype=np.bool_),
                ))
                probe_sl2rho = np.concatenate((
                    probe_sl2rho,
                    np.zeros(controlled_size, dtype=np.float32),
                ))
                probe_rdg = np.concatenate((
                    probe_rdg,
                    np.zeros(controlled_size, dtype=np.float32),
                ))
                probe_rdg_mask = np.concatenate((
                    probe_rdg_mask,
                    np.zeros(controlled_size, dtype=np.bool_),
                ))
                probe_region_id = np.concatenate((
                    probe_region_id,
                    np.full(controlled_size, -2, dtype=np.int64),
                ))
                probe_region_membership = np.concatenate((
                    probe_region_membership,
                    np.zeros(controlled_size, dtype=np.int64),
                ))
                probe_supervision_weight = np.concatenate((
                    probe_supervision_weight,
                    np.full(
                        controlled_size,
                        self.controlled_loss_weight,
                        dtype=np.float32,
                    ),
                ))

        # 构建 QM-QM 原子间边
        atom_edges = self._qm_to_graph(qm_positions)

        # 构建探针-QM 边
        probe_edges = self._probes_to_graph(qm_positions, probe_xyz)

        # 位移全部为零（无 PBC），cell 设为单位矩阵（模型中 displacement * cell，全零位移结果也为零）
        graph_dict = {
            "nodes":                    torch.tensor(qm_numbers),
            "atom_edges":               torch.tensor(atom_edges),
            "atom_edges_displacement":  torch.zeros(len(atom_edges), 3, dtype=self.default_type),
            "probe_edges":              torch.tensor(probe_edges),
            "probe_edges_displacement": torch.zeros(len(probe_edges), 3, dtype=self.default_type),
            "probe_target":             torch.tensor(probe_target,  dtype=self.default_type),
            "probe_grad":               torch.tensor(probe_grad,    dtype=self.default_type),  # [P, 3] 密度梯度
            "probe_grad_mask":          torch.tensor(probe_grad_mask, dtype=torch.bool),
            "probe_lambda2":            torch.tensor(probe_lambda2, dtype=self.default_type),  # [P]    λ₂（NCI color）
            "probe_hessian_mask":       torch.tensor(probe_hessian_mask, dtype=torch.bool),
            "probe_sl2rho":             torch.tensor(probe_sl2rho, dtype=self.default_type),  # 派生可视化值
            "probe_rdg":                torch.tensor(probe_rdg, dtype=self.default_type),
            "probe_rdg_mask":           torch.tensor(probe_rdg_mask, dtype=torch.bool),
            "probe_region_id":          torch.tensor(probe_region_id, dtype=torch.long),
            "probe_region_membership":  torch.tensor(probe_region_membership, dtype=torch.long),
            "probe_supervision_weight": torch.tensor(probe_supervision_weight, dtype=self.default_type),
            "fragment_mask":             torch.tensor(qm_fragment_mask, dtype=torch.long),  # [N] NCI 片段归属
            "num_nodes":                torch.tensor(len(qm_numbers)),
            "num_atom_edges":           torch.tensor(len(atom_edges)),
            "num_probes":               torch.tensor(len(probe_target)),
            "num_probe_edges":          torch.tensor(len(probe_edges)),
            "probe_xyz":                torch.tensor(probe_xyz, dtype=self.default_type),
            "atom_xyz":                 torch.tensor(qm_positions, dtype=self.default_type),
            "cell":                     torch.eye(3, dtype=self.default_type),
            "mm_positions":             torch.tensor(mm_positions, dtype=self.default_type),
            "mm_charges":               torch.tensor(mm_charges, dtype=self.default_type),
            "qm_mm_potential":          torch.tensor(qm_mm_potential, dtype=self.default_type),
            "qm_mm_field":              torch.tensor(qm_mm_field, dtype=self.default_type),
            "qm_mm_field_valid":        torch.tensor(qm_mm_field_valid, dtype=torch.bool),
            # MMPhysicsFeatureComputer 需要知道每个样本有多少真实 MM 原子（而非 padding）
            "num_mm_atoms":             torch.tensor(len(mm_charges)),
        }
        return graph_dict

    def _qm_to_graph(self, qm_positions):
        """
        用 KDTree 在截断半径内搜索 QM-QM 原子对，构建双向边。
        返回 atom_edges [E, 2]，其中每列为 (src, dst)。
        """
        if len(qm_positions) == 0:
            return np.zeros((0, 2), dtype=np.int64)

        tree = KDTree(qm_positions)
        # query_pairs 返回 i < j 的无向对
        pairs = np.array(list(tree.query_pairs(r=self.cutoff)), dtype=np.int64)

        if len(pairs) == 0:
            return np.zeros((0, 2), dtype=np.int64)

        # 双向边
        atom_edges = np.concatenate([pairs, pairs[:, ::-1]], axis=0)
        return atom_edges

    def _probes_to_graph(self, qm_positions, probe_xyz):
        """
        用 KDTree 为每个探针找到截断半径内的 QM 原子，构建 (atom_idx, probe_idx) 边。
        返回 probe_edges [E, 2]。
        """
        if len(probe_xyz) == 0 or len(qm_positions) == 0:
            return np.zeros((0, 2), dtype=np.int64)

        atom_tree  = KDTree(qm_positions)
        probe_tree = KDTree(probe_xyz)

        # 每个探针点的邻近原子列表
        query = probe_tree.query_ball_tree(atom_tree, r=self.cutoff)

        edges_per_probe = [len(q) for q in query]
        if sum(edges_per_probe) == 0:
            return np.zeros((0, 2), dtype=np.int64)

        dest_idx = np.concatenate(
            [[i] * n for i, n in enumerate(edges_per_probe)]
        ).astype(np.int64)
        src_idx = np.concatenate(query).astype(np.int64)

        probe_edges = np.stack((src_idx, dest_idx), axis=1)
        return probe_edges


def _sort_by_rows(arr):
    assert len(arr.shape) == 2, "Only 2D arrays"
    return np.array(sorted([tuple(x) for x in arr.tolist()]))
