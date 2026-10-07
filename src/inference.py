"""
IGMH/QMField 推理引擎。

具体功能：
  1. 从训练 YAML 和 checkpoint 构建 DeepDFT-PaiNN 模型。
  2. 对用户给定的空间探针点批量预测 rho、grad_rho、lambda2 sign、sl2r 和 dg_inter。
  3. 使用 autograd 对 probe_xyz 求 dlog(rho)/dÅ，再换算为原子单位 grad_rho。
  4. 使用 ProMolecularField 计算多片段 Hirshfeld delta_g_inter。

Python API 用法示例：
    from src.inference import IGMHInferenceEngine

    engine = IGMHInferenceEngine(
        config_path="configs/release/tip3p_r2scan3c/painn_density.yaml",
        checkpoint_path="models/tip3p_painn_color_archive/checkpoint.pt",
        sto_h5_path="data/free_atom_sto.h5",
        device=torch.device("cuda:0"),
    )
    results = engine.predict_grid(
        qm_coords, qm_Z, fragment_mask,
        mm_coords, mm_charges,
        grid_points_angs, batch_size=5000,
    )

主要参数：
  config_path:
      发布 deployment YAML 路径，用于恢复模型结构、图截断半径和 rho log clamp 范围。
  checkpoint_path:
      训练得到的 checkpoint.pt 路径。
  sto_h5_path:
      free_atom_sto.h5 路径，用于 promolecular density 和 delta_g_inter。
  device:
      推理使用的 torch.device，例如 torch.device("cuda:0")。
  cutoff:
      可选图截断半径；不传时从配置文件 graph.cutoff 读取。

返回字段：
  rho       : ndarray [P]，电子密度，单位 e/Bohr^3。
  grad_rho  : ndarray [P,3]，电子密度梯度，单位 e/Bohr^4。
  sign_logit: ndarray [P]，lambda2 符号 raw logit。
  color     : ndarray [P]，由 sign_logit 派生的 soft sign。
  color_class: ndarray [P]，由 sign_logit 派生的 hard sign -1/1。
  sign_conf : ndarray [P]，soft sign 置信度 abs(color)。
  sl2r      : ndarray [P]，由 hard sign*rho 派生的严格 sign(lambda2)*rho。
  sl2r_soft : ndarray [P]，由 soft sign*rho 派生的平滑诊断量。
  dg_inter  : ndarray [P]，多片段 delta_g_inter，原子单位。
"""

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.train_qmmm import build_model, load_config_file, prepare_training_config
from src.checkpoint_composition import (
    compose_painn_checkpoint_state,
    state_dict_sha256,
)
from src.data.graph_construction import GraphConstructor
from src.data.collate import collate_list_of_dicts
from src.utils.promolecular import (
    ProMolecularField,
    compute_multi_component_delta_g,
)
from plsurface_common.surface import (
    ANGS_TO_BOHR,
    BOHR_TO_ANGS,
    contact_surface_points_bohr,
    load_sto_table,
    rdg_from_rho_grad,
)
from qmmm_region import load_qmmm_manifest


def _resolve_existing_path(path):
    """Resolve old absolute project paths against the current checkout."""
    if path is None:
        return None
    p = Path(path).expanduser()
    if p.exists():
        return str(p)
    if not p.is_absolute():
        candidate = Path(_PROJECT_ROOT) / p
        if candidate.exists():
            return str(candidate)
    parts = p.parts
    if "PLSurfaceStage1" in parts:
        idx = parts.index("PLSurfaceStage1")
        candidate = Path(_PROJECT_ROOT).joinpath(*parts[idx + 1:])
        if candidate.exists():
            return str(candidate)
    return str(p)


def _finite_summary(values):
    arr = np.asarray(values, dtype=np.float64).reshape((-1,))
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "min": float(np.min(arr)),
        "p01": float(np.percentile(arr, 1)),
        "p05": float(np.percentile(arr, 5)),
        "median": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


class IGMHInferenceEngine:
    """
    IGMH 端到端推理引擎。

    功能:
      1. 加载训练好的 DeepDFTPainnModel 权重
      2. 对任意空间探针点进行密度/梯度/符号场推理
      3. 利用 ProMolecularField (GPU STO) 计算 Hirshfeld δg_inter
    """

    def __init__(self, config_path, checkpoint_path, sto_h5_path, device,
                 cutoff=None, backend=None, verbose=True,
                 color_head_checkpoint=None):
        """
        Parameters
        ----------
        config_path     : str   训练配置 YAML 路径
        checkpoint_path : str   checkpoint.pt 路径
        color_head_checkpoint : str | None
            可选 PaiNN color-head-only artifact 或完整 color checkpoint。
            指定时，checkpoint_path 必须是与其逐张量配对的 density 权重。
        sto_h5_path     : str   free_atom_sto.h5 路径
        device          : torch.device
        cutoff          : float 截断半径 (Å), None 则从配置中读取
        """
        config_path = _resolve_existing_path(config_path)
        checkpoint_path = _resolve_existing_path(checkpoint_path)
        color_head_checkpoint = _resolve_existing_path(color_head_checkpoint)
        sto_h5_path = _resolve_existing_path(sto_h5_path)

        self.device = device
        self.verbose = bool(verbose)
        # 如果传入的是 CUDA 设备，先绑定当前进程的默认 CUDA 设备。
        # 这样后续显存分配和 torch.cuda.empty_cache() 都作用在用户指定的 GPU 上。
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device)

        # ── 1. 解析配置 ─────────────────────────────────────────────
        # Neural NCI inference never opens the training data root.  Supply a
        # portable placeholder when a release config contains that variable.
        os.environ.setdefault("PLSURFACE_DATA_ROOT", str(Path(_PROJECT_ROOT)))
        self.cfg = prepare_training_config(load_config_file(config_path))
        if backend is not None:
            self.cfg.setdefault("model", {})["backbone"] = backend

        self.cutoff = cutoff or self.cfg['graph']['cutoff']

        # ── 2. 构建并加载模型 ───────────────────────────────────────
        self.model = build_model(self.cfg, cutoff=self.cutoff)
        self._load_checkpoint(checkpoint_path, color_head_checkpoint)
        self.model.to(self.device)
        self.model.eval()
        if self.verbose:
            print(f"[Engine] Model loaded on {self.device}, cutoff={self.cutoff} Å")
        
        # 推理阶段不更新模型参数，因此冻结权重以减少 autograd 保存的中间量。
        # probe_xyz 仍会单独 requires_grad=True，所以空间梯度 dlog(rho)/dÅ 不受影响。
        for param in self.model.parameters():
            param.requires_grad = False

        # ── 3. 图构建器 (不限制探针数量) ───────────────────────────
        self.graph_ctor = GraphConstructor(cutoff=self.cutoff, num_probes=None)

        # ── 4. ProMolecularField（GPU STO 计算）────────────────────
        self.promol = ProMolecularField(sto_h5_path=sto_h5_path)
        self.promol.to(self.device)
        self.promol.eval()
        if self.verbose:
            print(f"[Engine] ProMolecularField loaded from {sto_h5_path}")

    def _load_checkpoint(self, checkpoint_path, color_head_checkpoint=None):
        """加载权重, 处理 DDP module. 前缀"""
        if color_head_checkpoint is not None:
            state_dict, audit = compose_painn_checkpoint_state(
                checkpoint_path,
                color_head_checkpoint,
            )
            self.checkpoint_composition_audit = audit.as_dict()
        else:
            ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            if 'model' in ckpt:
                state_dict = ckpt['model']
            elif 'state_dict' in ckpt:
                state_dict = ckpt['state_dict']
            else:
                state_dict = ckpt
            self.checkpoint_composition_audit = None

        # 去除 DDP 的 module. 前缀
        cleaned = {}
        for k, v in state_dict.items():
            new_k = k.replace('module.', '', 1) if k.startswith('module.') else k
            cleaned[new_k] = v

        current_state = self.model.state_dict()
        if color_head_checkpoint is not None:
            missing_keys = sorted(set(current_state) - set(cleaned))
            unexpected_keys = sorted(set(cleaned) - set(current_state))
            mismatched_shapes = sorted(
                key
                for key in set(current_state) & set(cleaned)
                if current_state[key].shape != cleaned[key].shape
                or current_state[key].dtype != cleaned[key].dtype
            )
            if missing_keys or unexpected_keys or mismatched_shapes:
                raise RuntimeError(
                    "composed checkpoint does not exactly match the configured model: "
                    f"missing={missing_keys}, unexpected={unexpected_keys}, "
                    f"incompatible={mismatched_shapes}"
                )
            self.model.load_state_dict(cleaned, strict=True)
            loaded_hash = state_dict_sha256(self.model.state_dict())
            expected_hash = self.checkpoint_composition_audit[
                "composed_state_dict_sha256"
            ]
            if loaded_hash != expected_hash:
                raise RuntimeError(
                    "strict composed checkpoint load changed the model state hash: "
                    f"expected {expected_hash}, got {loaded_hash}"
                )
            if self.verbose:
                print(f"[Engine] Checkpoint loaded: {checkpoint_path}")
                print(
                    "[Engine] Color head composed: "
                    f"{color_head_checkpoint} (state={loaded_hash})"
                )
            return

        compatible = {}
        skipped = []
        for key, value in cleaned.items():
            if key not in current_state:
                skipped.append(key)
                continue
            if tuple(current_state[key].shape) != tuple(value.shape):
                skipped.append(key)
                continue
            compatible[key] = value

        # QMMM 外场适配器或新分类 color head 在早期 checkpoint 中可能不存在。
        # 这里显式跳过缺失/shape 不匹配的键，只加载主干和 density head 等兼容权重。
        missing, unexpected = self.model.load_state_dict(compatible, strict=False)
        if (missing or unexpected) and self.verbose:
            print(
                "[Engine] Partial checkpoint load: "
                f"missing={len(missing)} unexpected={len(unexpected)}"
            )
            if missing:
                print("[Engine] Missing keys:", missing)
            if unexpected:
                print("[Engine] Unexpected keys:", unexpected)
            if skipped:
                print("[Engine] Skipped incompatible keys:", skipped)
        if self.verbose:
            print(f"[Engine] Checkpoint loaded: {checkpoint_path}")

    # ─────────────────────────────────────────────────────────────────
    # 单批次推理
    # ─────────────────────────────────────────────────────────────────
    def predict_batch(self, qm_coords, qm_Z, fragment_mask,
                      mm_coords, mm_charges, probe_points_angs,
                      qm_mm_potential=None, qm_mm_field=None,
                      qm_mm_field_valid=False):
        """
        对一批探针点执行推理, 返回全部 IGMH 所需物理量。

        Parameters
        ----------
        qm_coords        : ndarray [N, 3] float32 (Angstrom)
        qm_Z             : ndarray [N] int32
        fragment_mask     : ndarray [N] int8 (0=ligand, 1=pocket)
        mm_coords         : ndarray [M, 3] float32 (Angstrom)
        mm_charges        : ndarray [M] float32
        probe_points_angs : ndarray [P, 3] float32 (Angstrom)

        Returns
        -------
        dict:
            rho       : ndarray [P] (e/Bohr^3)
            grad_rho  : ndarray [P, 3] (e/Bohr^4)
            color     : ndarray [P] ([-1, 1])
            sl2r      : ndarray [P] (hard sign * rho)
            dg_inter  : ndarray [P] (a.u.)
        """
        # ── 构建图字典 ──────────────────────────────────────────────
        # 新版 DeepDFT-PaiNN 训练数据已经与 ORCA QMMM 点电荷语义对齐：
        # mm_coords/mm_charges 必须传入 ORCA 实际看到的全部点电荷（真实 MM 电荷
        # + charge shifting 虚电荷）。空 MM 只应作为排查/回退策略，不再是
        # 正常推理路径。
        data_dict = {
            'qm_positions': qm_coords.astype(np.float32),
            'qm_numbers': qm_Z.astype(np.int64),
            'qm_fragment_mask': fragment_mask.astype(np.int8),
            'mm_positions': mm_coords.astype(np.float32),
            'mm_charges': mm_charges.astype(np.float32),
            'probe_xyz': probe_points_angs.astype(np.float32),
        }
        if qm_mm_potential is not None or qm_mm_field is not None:
            if qm_mm_potential is None or qm_mm_field is None:
                raise ValueError("qm_mm_potential and qm_mm_field must be provided together")
            qm_mm_potential = np.asarray(qm_mm_potential, dtype=np.float32)
            if qm_mm_potential.ndim == 1:
                qm_mm_potential = qm_mm_potential[:, None]
            data_dict['qm_mm_potential'] = qm_mm_potential
            data_dict['qm_mm_field'] = np.asarray(qm_mm_field, dtype=np.float32)
            data_dict['qm_mm_field_valid'] = bool(qm_mm_field_valid)
        graph_dict = self.graph_ctor(data_dict)

        # 构建 batch (单样本)
        batch = collate_list_of_dicts([graph_dict], pin_memory=False)
        batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        # 基础图规模诊断：如果推理显存异常，先看原子数和探针边数是否异常。
        if self.verbose:
            print(f"[DEBUG] QM原子数: {batch['num_nodes'][0]}, "
                  f"QM-QM边数: {batch['num_atom_edges'][0]}, "
                  f"探针-QM边数: {batch['num_probe_edges'][0]}")
        # ── 开启探针坐标梯度追踪 ───────────────────────────────────
        probe_xyz = batch['probe_xyz'].detach().requires_grad_(True)
        batch['probe_xyz'] = probe_xyz

        # ── 前向传播 ───────────────────────────────────────────────
        output = self.model(batch)

        if isinstance(output, dict):
            pred_log_rho = output['log_rho']   # [1, P]
            public_rho = output.get('public_rho')  # [1, P] or None
            sign_logit = output.get('sign_logit')  # [1, P] or None
            pred_color = output.get('color')   # [1, P] or None
            pred_color_class = output.get('color_class')  # [1, P] or None
        else:
            pred_log_rho = output
            public_rho = None
            sign_logit = None
            pred_color = None
            pred_color_class = None

        # ── 物理量还原 ─────────────────────────────────────────────
        if isinstance(public_rho, torch.Tensor):
            rho = public_rho
            # public_rho 已包含物理核心、C2 transition 和外部旧数值边界。
            # 直接对公开密度求导，保持推理与验证指标一致。
            grad_rho = torch.autograd.grad(
                outputs=public_rho.sum(),
                inputs=probe_xyz,
                create_graph=False,
            )[0] * self.promol.BOHR_TO_ANG
        else:
            grad_log_rho = torch.autograd.grad(
                outputs=pred_log_rho.sum(),
                inputs=probe_xyz,
                create_graph=False,
            )[0]  # [1, P, 3]
            loss_cfg = self.cfg.get("loss", {})
            rho_log_min = float(loss_cfg.get("rho_log_min", -30.0))
            rho_log_max = float(loss_cfg.get("rho_log_max", 6.0))
            rho = torch.exp(
                torch.clamp(pred_log_rho, min=rho_log_min, max=rho_log_max)
            )  # [1, P]
            # grad_log_rho 是 d log(rho_au) / dÅ；这里换算成 d rho_au / dBohr。
            grad_rho = rho.unsqueeze(-1) * grad_log_rho * self.promol.BOHR_TO_ANG

        # ── sign(λ₂)·ρ：主输出严格采用 hard sign*rho，对齐 Multiwfn 定义；
        # soft sign 仅作为平滑诊断和置信度输出。
        P = int(batch['num_probes'][0].item())
        if sign_logit is not None:
            pred_color = 2.0 * torch.sigmoid(sign_logit) - 1.0
            pred_color_class = torch.where(
                sign_logit >= 0,
                sign_logit.new_tensor(1.0),
                sign_logit.new_tensor(-1.0),
            )
            sl2r = pred_color_class[0, :P] * rho[0, :P]
            sl2r_soft = pred_color[0, :P] * rho[0, :P]
        elif pred_color_class is not None:
            sl2r = pred_color_class[0, :P] * rho[0, :P]
            sl2r_soft = sl2r
        elif pred_color is not None:
            pred_color_class = torch.where(
                pred_color >= 0,
                pred_color.new_tensor(1.0),
                pred_color.new_tensor(-1.0),
            )
            sl2r = pred_color_class[0, :P] * rho[0, :P]
            sl2r_soft = pred_color[0, :P] * rho[0, :P]
        else:
            sl2r = rho[0, :P]
            sl2r_soft = sl2r

        # ── δg_inter (Hirshfeld 分片) ──────────────────────────────
        dg_inter = self._compute_dg_inter(
            rho=rho,
            grad_rho=grad_rho,
            batch=batch,
            P=P,
        )

        # ── 转 numpy ───────────────────────────────────────────────
        rho_np = rho[0, :P].detach().cpu().numpy()
        grad_rho_np = grad_rho[0, :P].detach().cpu().numpy()
        color_np = pred_color[0, :P].detach().cpu().numpy() if pred_color is not None else np.zeros(P)
        color_class_np = (
            pred_color_class[0, :P].detach().cpu().numpy()
            if pred_color_class is not None
            else np.sign(color_np)
        )
        sign_logit_np = (
            sign_logit[0, :P].detach().cpu().numpy()
            if sign_logit is not None
            else np.zeros(P)
        )
        sl2r_np = sl2r.detach().cpu().numpy()
        sl2r_soft_np = sl2r_soft.detach().cpu().numpy()
        dg_np = dg_inter[:P]
        rdg_np = rdg_from_rho_grad(rho_np, grad_rho_np).astype(np.float32)

        return {
            'rho': rho_np,
            'grad_rho': grad_rho_np,
            'sign_logit': sign_logit_np,
            'color': color_np,
            'color_class': color_class_np,
            'sign_conf': np.abs(color_np).astype(np.float32),
            'sl2r': sl2r_np,
            'sl2r_soft': sl2r_soft_np,
            'dg_inter': dg_np,
            'rdg': rdg_np,
        }

    def _compute_dg_inter(self, rho, grad_rho, batch, P):
        """
        利用 ProMolecularField 计算 Hirshfeld δg_inter。

        Returns: ndarray [P] (a.u.)
        """
        with torch.no_grad():
            dg = compute_multi_component_delta_g(
                self.promol,
                rho_real=rho,
                grad_real=grad_rho,
                batch=batch,
                eps=1e-12,
            )
        return dg[0, :P].detach().cpu().numpy()

    # ─────────────────────────────────────────────────────────────────
    # 大规模网格推理 (分批循环)
    # ─────────────────────────────────────────────────────────────────
    def predict_grid(self, qm_coords, qm_Z, fragment_mask,
                     mm_coords, mm_charges,
                     grid_points_angs, batch_size=5000,
                     qm_mm_potential=None, qm_mm_field=None,
                     qm_mm_field_valid=False):
        """
        对大规模网格点分批推理。

        Parameters
        ----------
        grid_points_angs : ndarray [N_total, 3] (Angstrom)
        batch_size       : int 每批探针点数

        Returns
        -------
        dict: 同 predict_batch, 但结果拼接为完整网格
        """
        N = len(grid_points_angs)
        n_batches = (N + batch_size - 1) // batch_size

        all_rho = []
        all_grad = []
        all_color = []
        all_color_class = []
        all_sign_logit = []
        all_sign_conf = []
        all_sl2r = []
        all_sl2r_soft = []
        all_dg = []
        all_rdg = []

        if self.verbose:
            print(f"[Engine] Predicting {N} points in {n_batches} batches (bs={batch_size})")

        for i in range(n_batches):
            start = i * batch_size
            end = min(start + batch_size, N)
            probe_batch = grid_points_angs[start:end]

            result = self.predict_batch(
                qm_coords, qm_Z, fragment_mask,
                mm_coords, mm_charges,
                probe_batch,
                qm_mm_potential=qm_mm_potential,
                qm_mm_field=qm_mm_field,
                qm_mm_field_valid=qm_mm_field_valid,
            )

            all_rho.append(result['rho'])
            all_grad.append(result['grad_rho'])
            all_sign_logit.append(result['sign_logit'])
            all_color.append(result['color'])
            all_color_class.append(result['color_class'])
            all_sign_conf.append(result['sign_conf'])
            all_sl2r.append(result['sl2r'])
            all_sl2r_soft.append(result['sl2r_soft'])
            all_dg.append(result['dg_inter'])
            all_rdg.append(result['rdg'])

            if self.verbose and ((i + 1) % 20 == 0 or (i + 1) == n_batches):
                print(f"  batch {i+1}/{n_batches} done")


        return {
            'rho': np.concatenate(all_rho),
            'grad_rho': np.concatenate(all_grad),
            'sign_logit': np.concatenate(all_sign_logit),
            'color': np.concatenate(all_color),
            'color_class': np.concatenate(all_color_class),
            'sign_conf': np.concatenate(all_sign_conf),
            'sl2r': np.concatenate(all_sl2r),
            'sl2r_soft': np.concatenate(all_sl2r_soft),
            'dg_inter': np.concatenate(all_dg),
            'rdg': np.concatenate(all_rdg),
        }


def load_manifest_model_inputs(manifest_path, include_link_atoms=True):
    """Read qmmm_region.json model inputs for neural NCI inference."""
    manifest_path = _resolve_existing_path(manifest_path)
    manifest = load_qmmm_manifest(manifest_path)
    model_inputs = manifest.get("model_inputs", {})
    required = ["qm_model_coords", "qm_model_z", "mm_point_coords", "mm_point_charges"]
    missing = [key for key in required if key not in model_inputs]
    if missing:
        raise KeyError(f"{manifest_path}: missing model_inputs fields: {missing}")

    qm_coords = np.asarray(model_inputs["qm_model_coords"], dtype=np.float32).reshape((-1, 3))
    qm_z = np.asarray(model_inputs["qm_model_z"], dtype=np.int64).reshape((-1,))
    fragment_mask = np.asarray(
        model_inputs.get("fragment_mask", np.zeros(len(qm_z), dtype=np.int8)),
        dtype=np.int8,
    ).reshape((-1,))
    link_atom_mask = np.asarray(
        model_inputs.get("link_atom_mask", np.zeros(len(qm_z), dtype=np.int8)),
        dtype=np.int8,
    ).reshape((-1,))
    mm_coords = np.asarray(model_inputs["mm_point_coords"], dtype=np.float32).reshape((-1, 3))
    mm_charges = np.asarray(model_inputs["mm_point_charges"], dtype=np.float32).reshape((-1,))

    if len(qm_coords) != len(qm_z) or len(qm_z) != len(fragment_mask):
        raise ValueError(f"{manifest_path}: inconsistent QM model input lengths")
    if len(mm_coords) != len(mm_charges):
        raise ValueError(f"{manifest_path}: inconsistent MM point charge lengths")

    if not include_link_atoms:
        keep = link_atom_mask == 0
        qm_coords = qm_coords[keep]
        qm_z = qm_z[keep]
        fragment_mask = fragment_mask[keep]
        link_atom_mask = link_atom_mask[keep]

    return {
        "manifest": manifest,
        "manifest_path": manifest_path,
        "system_id": str(manifest.get("system_id", Path(manifest_path).parent.name)),
        "qm_coords": qm_coords,
        "qm_z": qm_z,
        "fragment_mask": fragment_mask,
        "link_atom_mask": link_atom_mask,
        "mm_coords": mm_coords,
        "mm_charges": mm_charges,
    }


def load_qmfield_model_inputs(h5_path, system=None, include_link_atoms=True):
    """Read the embedded final qmmm manifest from one frozen QMField group."""
    h5_path = Path(_resolve_existing_path(h5_path)).expanduser().resolve()
    with h5py.File(h5_path, "r") as handle:
        available = sorted(
            key for key in handle
            if isinstance(handle[key], h5py.Group)
            and bool(handle[key].attrs.get("complete", False))
        )
        if not available:
            raise ValueError(f"{h5_path}: no complete QMField groups")
        if system is None:
            if len(available) != 1:
                raise ValueError(
                    f"{h5_path} contains {len(available)} systems; pass --system"
                )
            system = available[0]
        lowered = {key.lower(): key for key in available}
        resolved = lowered.get(str(system).lower())
        if resolved is None:
            pdb_matches = [key for key in available if key.split("_", 1)[0].lower() == str(system).lower()]
            if len(pdb_matches) != 1:
                raise KeyError(f"system {system!r} is not uniquely present in {h5_path}")
            resolved = pdb_matches[0]
        group = handle[resolved]
        if "metadata/manifest_json" not in group:
            raise KeyError(f"{h5_path}:{resolved} has no embedded metadata/manifest_json")
        raw_manifest = group["metadata/manifest_json"][()]
        if isinstance(raw_manifest, bytes):
            raw_manifest = raw_manifest.decode("utf-8")
        manifest = json.loads(str(raw_manifest))
        model_inputs = manifest.get("model_inputs", {})
        required = ("qm_model_coords", "qm_model_z", "mm_point_coords", "mm_point_charges")
        missing = [key for key in required if key not in model_inputs]
        if missing:
            raise KeyError(f"{h5_path}:{resolved} embedded manifest misses {missing}")
        qm_coords = np.asarray(model_inputs["qm_model_coords"], dtype=np.float32).reshape((-1, 3))
        qm_z = np.asarray(model_inputs["qm_model_z"], dtype=np.int64).reshape((-1,))
        fragment_mask = np.asarray(
            model_inputs.get("fragment_mask", group["qm/component_id"][:]), dtype=np.int8
        ).reshape((-1,))
        link_atom_mask = np.asarray(
            model_inputs.get("link_atom_mask", group["qm/link_atom_mask"][:]), dtype=np.int8
        ).reshape((-1,))
        mm_coords = np.asarray(model_inputs["mm_point_coords"], dtype=np.float32).reshape((-1, 3))
        mm_charges = np.asarray(model_inputs["mm_point_charges"], dtype=np.float32).reshape((-1,))
        stored_coords = group["qm/positions_angs"][:].astype(np.float32)
        stored_z = group["qm/atomic_numbers"][:].astype(np.int64)
        if not np.array_equal(qm_z, stored_z) or not np.allclose(qm_coords, stored_coords, rtol=0.0, atol=1.0e-5):
            raise ValueError(f"{h5_path}:{resolved} embedded manifest and QM datasets disagree")

    if not include_link_atoms:
        keep = link_atom_mask == 0
        qm_coords, qm_z = qm_coords[keep], qm_z[keep]
        fragment_mask, link_atom_mask = fragment_mask[keep], link_atom_mask[keep]
    return {
        "manifest": manifest,
        "manifest_path": f"{h5_path}::{resolved}/metadata/manifest_json",
        "system_id": resolved,
        "qm_coords": qm_coords,
        "qm_z": qm_z,
        "fragment_mask": fragment_mask,
        "link_atom_mask": link_atom_mask,
        "mm_coords": mm_coords,
        "mm_charges": mm_charges,
    }


def generate_manifest_contact_surface(inputs, sto_h5_path, *,
                                      grid_spacing_bohr=0.35,
                                      grid_aug3d_bohr=2.0,
                                      igm_vdwscl=1.5,
                                      rho_pro_max_au=0.15,
                                      promol_batch_size=200000,
                                      max_grid_points=200000000,
                                      include_link_atoms_in_surface=False):
    """Generate ligand-pocket low-density contact points from manifest inputs."""
    qm_coords = np.asarray(inputs["qm_coords"], dtype=np.float32)
    qm_z = np.asarray(inputs["qm_z"], dtype=np.int64)
    fragment_mask = np.asarray(inputs["fragment_mask"], dtype=np.int8)
    link_atom_mask = np.asarray(inputs.get("link_atom_mask", np.zeros(len(qm_z), dtype=np.int8)))

    if include_link_atoms_in_surface:
        atom_for_surface = np.ones(len(qm_z), dtype=bool)
    else:
        atom_for_surface = link_atom_mask == 0

    ligand_indices = np.where((fragment_mask == 0) & atom_for_surface)[0]
    pocket_indices = np.where((fragment_mask != 0) & atom_for_surface)[0]
    if len(ligand_indices) == 0 or len(pocket_indices) == 0:
        raise ValueError(
            "Cannot generate contact surface: fragment_mask must contain ligand=0 "
            "and pocket/link!=0 atoms"
        )

    sto_table = load_sto_table(_resolve_existing_path(sto_h5_path))
    points_bohr, stats = contact_surface_points_bohr(
        qm_coords * ANGS_TO_BOHR,
        qm_z,
        ligand_indices,
        pocket_indices,
        sto_table,
        grid_spacing_bohr=float(grid_spacing_bohr),
        grid_aug3d_bohr=float(grid_aug3d_bohr),
        igm_vdwscl=float(igm_vdwscl),
        rho_pro_max_au=float(rho_pro_max_au),
        promol_batch_size=int(promol_batch_size),
        max_grid_points=int(max_grid_points),
    )
    return points_bohr * BOHR_TO_ANGS, stats


def _write_vmd_script(path, sl2r_cube, dg_cube, system_id,
                      dg_isovalue=0.005, dg_isovalue_au=0.005,
                      color_min=-0.05, color_max=0.05):
    script = f"""# Neural IGMH/NCI visualization for {system_id}
# Run from this directory in VMD: vmd -e {Path(path).name}
# The IGMH threshold is dg_inter >= {float(dg_isovalue_au):.6f} a.u.
# The cube stores Stage1-scaled dg_inter values, hence the isovalue below.

color Display Background white
axes location Off
display projection Orthographic
display depthcue off
display rendermode GLSL
light 3 on
color scale method BGR

mol new "{Path(sl2r_cube).name}" type cube first 0 last -1 step 1 filebonds 1 autobonds 1 waitfor all
mol addfile "{Path(dg_cube).name}" type cube first 0 last -1 step 1 filebonds 1 autobonds 1 waitfor all
mol delrep 0 top

mol representation CPK 0.600000 0.250000 18.000000 16.000000
mol color Element
mol material Opaque
mol addrep top

mol representation Isosurface {float(dg_isovalue):.6f} 1 0 0 1 1
mol color Volume 0
mol material Transparent
mol addrep top
mol scaleminmax top 1 {float(color_min):.6f} {float(color_max):.6f}

rotate x by -25
rotate y by 35
scale by 1.15
"""
    Path(path).write_text(script, encoding="utf-8")


def export_prediction_artifacts(inputs, surface_points_angs, results, out_dir, *,
                                cube_spacing_bohr=0.35,
                                cube_margin_voxels=1,
                                cube_max_voxels=200000000,
                                dg_isovalue=0.005,
                                color_min=-0.05,
                                color_max=0.05):
    """Write NPZ, JSON, cube and VMD artifacts for a neural NCI prediction."""
    from check_quantum_attr.visualize_stage1 import scatter_to_regular_grid, write_cube_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    system_id = str(inputs["system_id"])
    prefix = out_dir / system_id

    npz_path = prefix.with_name(f"{prefix.name}_neural_nci.npz")
    np.savez_compressed(
        npz_path,
        qm_coords=inputs["qm_coords"].astype(np.float32),
        qm_z=inputs["qm_z"].astype(np.int32),
        fragment_mask=inputs["fragment_mask"].astype(np.int8),
        link_atom_mask=inputs["link_atom_mask"].astype(np.int8),
        mm_coords=inputs["mm_coords"].astype(np.float32),
        mm_charges=inputs["mm_charges"].astype(np.float32),
        surface_point_xyz=surface_points_angs.astype(np.float32),
        rho=results["rho"].astype(np.float32),
        grad_rho=results["grad_rho"].astype(np.float32),
        rdg=results["rdg"].astype(np.float32),
        sign_logit=results["sign_logit"].astype(np.float32),
        color=results["color"].astype(np.float32),
        color_class=results["color_class"].astype(np.float32),
        sign_conf=results["sign_conf"].astype(np.float32),
        sl2r=results["sl2r"].astype(np.float32),
        sl2r_soft=results["sl2r_soft"].astype(np.float32),
        dg_inter=results["dg_inter"].astype(np.float32),
    )

    coords_bohr = surface_points_angs.astype(np.float32) * ANGS_TO_BOHR
    # Keep cube scaling aligned with the existing Stage1 cube exporter.
    sl2r_vals = results["sl2r"].astype(np.float32) * (BOHR_TO_ANGS ** 3)
    dg_vals = results["dg_inter"].astype(np.float32) * (BOHR_TO_ANGS ** 4)
    rdg_vals = results["rdg"].astype(np.float32)

    sl2r_grid, grid_info = scatter_to_regular_grid(
        coords_bohr,
        sl2r_vals,
        float(cube_spacing_bohr),
        int(cube_margin_voxels),
        int(cube_max_voxels),
    )
    dg_grid, _ = scatter_to_regular_grid(
        coords_bohr,
        dg_vals,
        float(cube_spacing_bohr),
        int(cube_margin_voxels),
        int(cube_max_voxels),
    )
    rdg_grid, _ = scatter_to_regular_grid(
        coords_bohr,
        rdg_vals,
        float(cube_spacing_bohr),
        int(cube_margin_voxels),
        int(cube_max_voxels),
    )

    atom_coords_bohr = inputs["qm_coords"].astype(np.float32) * ANGS_TO_BOHR
    atom_z = inputs["qm_z"].astype(np.int32)
    sl2r_cube = prefix.with_name(f"{prefix.name}_sl2r.cube")
    dg_cube = prefix.with_name(f"{prefix.name}_dg_inter.cube")
    rdg_cube = prefix.with_name(f"{prefix.name}_rdg.cube")
    write_cube_file(
        sl2r_cube,
        f"Neural hard sign(lambda2)*rho for {system_id}",
        "Coordinates: Bohr; values scaled like Stage1 cube export",
        atom_coords_bohr,
        atom_z,
        grid_info,
        sl2r_grid,
    )
    write_cube_file(
        dg_cube,
        f"Neural IGMH dg_inter for {system_id}",
        "Coordinates: Bohr; values scaled like Stage1 cube export",
        atom_coords_bohr,
        atom_z,
        grid_info,
        dg_grid,
    )
    write_cube_file(
        rdg_cube,
        f"Neural RDG for {system_id}",
        "Coordinates: Bohr; RDG is dimensionless",
        atom_coords_bohr,
        atom_z,
        grid_info,
        rdg_grid,
    )

    vmd_path = prefix.with_name(f"{prefix.name}_visualize_neural_igmh.vmd")
    _write_vmd_script(
        vmd_path,
        sl2r_cube,
        dg_cube,
        system_id,
        dg_isovalue=float(dg_isovalue) * (BOHR_TO_ANGS ** 4),
        dg_isovalue_au=dg_isovalue,
        color_min=color_min,
        color_max=color_max,
    )

    nci_mask = (
        np.isfinite(results["rho"])
        & np.isfinite(results["rdg"])
        & np.isfinite(results["dg_inter"])
        & (results["dg_inter"] >= float(dg_isovalue))
    )
    nci_sl2r = results["sl2r"][nci_mask]
    attractive = int(np.count_nonzero(nci_sl2r < -0.01))
    weak = int(np.count_nonzero((nci_sl2r >= -0.01) & (nci_sl2r <= 0.01)))
    repulsive = int(np.count_nonzero(nci_sl2r > 0.01))
    summary = {
        "system_id": system_id,
        "manifest_path": str(inputs["manifest_path"]),
        "num_qm_atoms": int(len(inputs["qm_z"])),
        "num_mm_points": int(len(inputs["mm_charges"])),
        "num_surface_points": int(len(surface_points_angs)),
        "num_nci_candidate_points": int(np.count_nonzero(nci_mask)),
        "nci_candidate_rule": {
            "dg_inter_min_au": float(dg_isovalue),
            "sl2r_attractive_max_au": -0.01,
            "sl2r_repulsive_min_au": 0.01,
        },
        "nci_candidate_counts": {
            "attractive_blue": attractive,
            "weak_green": weak,
            "repulsive_red": repulsive,
        },
        "cube_grid": {
            "nx": int(grid_info["nx"]),
            "ny": int(grid_info["ny"]),
            "nz": int(grid_info["nz"]),
            "occupied": int(grid_info["occupied"]),
            "spacing_bohr": float(cube_spacing_bohr),
        },
        "summaries": {
            "rho_au": _finite_summary(results["rho"]),
            "rdg": _finite_summary(results["rdg"]),
            "color": _finite_summary(results["color"]),
            "sign_conf": _finite_summary(results["sign_conf"]),
            "sign_lambda2_rho_au": _finite_summary(results["sl2r"]),
            "soft_sign_lambda2_rho_au": _finite_summary(results["sl2r_soft"]),
            "dg_inter_au": _finite_summary(results["dg_inter"]),
        },
        "artifacts": {
            "npz": str(npz_path),
            "sl2r_cube": str(sl2r_cube),
            "dg_inter_cube": str(dg_cube),
            "rdg_cube": str(rdg_cube),
            "vmd": str(vmd_path),
        },
    }
    summary_path = prefix.with_name(f"{prefix.name}_neural_nci_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run the trained PaiNN QM/MM model on a qmmm_region contact surface and export NCI cubes."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", help="qmmm_region.json path")
    source.add_argument("--data-h5", help="frozen single-file QMField HDF5")
    parser.add_argument("--system", help="QMField group name or unique four-character PDB ID")
    parser.add_argument(
        "--config",
        required=True,
        help="Release deployment YAML from configs/release/catalog.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Matching checkpoint selected by configs/release/catalog.yaml",
    )
    parser.add_argument(
        "--color-head-checkpoint",
        default=None,
        help=(
            "Optional PaiNN head-only artifact or complete color checkpoint to "
            "compose strictly on top of --checkpoint"
        ),
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Override model.backbone from the config: painn or charge3net",
    )
    parser.add_argument(
        "--sto_h5",
        default="data/free_atom_sto.h5",
        help="Free-atom STO table used for promolecular density and IGMH delta-g",
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out_dir", default="reports/neural_nci_visualization")
    parser.add_argument("--batch_size", type=int, default=6000)
    parser.add_argument("--grid_spacing_bohr", type=float, default=0.35)
    parser.add_argument("--grid_aug3d_bohr", type=float, default=2.0)
    parser.add_argument("--igm_vdwscl", type=float, default=1.5)
    parser.add_argument("--rho_pro_max_au", type=float, default=0.15)
    parser.add_argument("--promol_batch_size", type=int, default=200000)
    parser.add_argument("--max_grid_points", type=int, default=200000000)
    parser.add_argument("--max_surface_points", type=int, default=0,
                        help="Optional deterministic cap for quick previews; 0 keeps all points")
    parser.add_argument("--include_link_atoms_in_surface", action="store_true")
    parser.add_argument("--cube_spacing_bohr", type=float, default=0.35)
    parser.add_argument("--cube_margin_voxels", type=int, default=1)
    parser.add_argument("--cube_max_voxels", type=int, default=200000000)
    parser.add_argument("--dg_isovalue", type=float, default=0.005)
    parser.add_argument("--color_min", type=float, default=-0.05)
    parser.add_argument("--color_max", type=float, default=0.05)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive")
    if args.grid_spacing_bohr <= 0 or args.cube_spacing_bohr <= 0:
        raise ValueError("grid and cube spacing must be positive")

    if args.data_h5:
        inputs = load_qmfield_model_inputs(
            args.data_h5,
            system=args.system,
            include_link_atoms=True,
        )
    else:
        if args.system:
            raise ValueError("--system is only valid with --data-h5")
        inputs = load_manifest_model_inputs(args.manifest, include_link_atoms=True)
    surface_points, surface_stats = generate_manifest_contact_surface(
        inputs,
        args.sto_h5,
        grid_spacing_bohr=args.grid_spacing_bohr,
        grid_aug3d_bohr=args.grid_aug3d_bohr,
        igm_vdwscl=args.igm_vdwscl,
        rho_pro_max_au=args.rho_pro_max_au,
        promol_batch_size=args.promol_batch_size,
        max_grid_points=args.max_grid_points,
        include_link_atoms_in_surface=args.include_link_atoms_in_surface,
    )
    if args.max_surface_points and len(surface_points) > int(args.max_surface_points):
        idx = np.linspace(0, len(surface_points) - 1, int(args.max_surface_points), dtype=np.int64)
        surface_points = surface_points[idx]

    if len(surface_points) == 0:
        raise RuntimeError("No contact surface points survived prescreening")

    device = torch.device(args.device)
    engine = IGMHInferenceEngine(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        color_head_checkpoint=args.color_head_checkpoint,
        sto_h5_path=args.sto_h5,
        device=device,
        backend=args.backend,
        verbose=not args.quiet,
    )
    results = engine.predict_grid(
        qm_coords=inputs["qm_coords"],
        qm_Z=inputs["qm_z"],
        fragment_mask=inputs["fragment_mask"],
        mm_coords=inputs["mm_coords"],
        mm_charges=inputs["mm_charges"],
        grid_points_angs=surface_points.astype(np.float32),
        batch_size=int(args.batch_size),
    )
    summary = export_prediction_artifacts(
        inputs,
        surface_points,
        results,
        args.out_dir,
        cube_spacing_bohr=args.cube_spacing_bohr,
        cube_margin_voxels=args.cube_margin_voxels,
        cube_max_voxels=args.cube_max_voxels,
        dg_isovalue=args.dg_isovalue,
        color_min=args.color_min,
        color_max=args.color_max,
    )
    summary["surface_prescreen"] = surface_stats
    summary_path = Path(summary["artifacts"]["npz"]).with_name(
        f"{summary['system_id']}_neural_nci_summary.json"
    )
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    if not args.quiet:
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
