"""
Probe-based DeepDFT PaiNN QM/MM electronic-structure model
=====================================================

在原始 DeepDFT PaiNN 基线模型基础上，实现探针式多任务读出头架构：

  Branch A —— 对数电子密度场 log(ρ)
      较深的 3 层 MLP 读出头，输出标量 y_pred = log_e(ρ)。
      该分支承载空间 Autograd：
          ∇ρ = exp(y_pred) · ∇_r y_pred
      从而无需显式计算 Hessian 即可获得物理一阶梯度。

  Branch B —— lambda2 符号 logit
      梯度增强 MLP 读出 sign(lambda2) raw logit。
      输入包含 detached probe scalar/vector/log_rho 以及由密度分支求得的
      detached 一阶空间梯度描述符；sign loss 只更新 color head。

Y 型分叉点：
  共享的 PaiNN 原子编码器 + 探针消息传递层产生探针聚合特征 Z_probe 后，
  数据分流进入两条独立的 MLP 解码路径。两条分支共享完全相同的 Z_probe，
  但 MLP 深度和宽度针对各自物理任务的拟合难度独立设计。

输出格式（与原版区别）：
  原版: forward(input_dict) → Tensor [B, P_max]        (仅 log(ρ))
  新版: forward(input_dict) → Dict[str, Tensor]
        {
            "log_rho": [B, P_max],   # Branch A
            "sign_logit": [B, P_max],
            "color": [B, P_max] | None,       # eval 时派生 soft sign
            "color_class": [B, P_max] | None, # eval 时派生 hard sign -1/1
        }

其余设计与原版一致：
  - 底层复用 src.data.layer 组件（PaiNNInteraction、PaiNNUpdate 等）
  - ORCA QMMM 点电荷场只在输入端做 asinh_rescaled 压缩；
    随后仍走基准 potential_proj/vector_init_proj 注入路径
  - atom_model() / probe_model() 分步接口保留（供 Trainer 缓存复用）
"""

from typing import List, Dict, Optional, Tuple

import ase
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from src.data.layer import (
    sinc_expansion,
    pad_and_stack,
    unpad_and_cat,
    PaiNNInteraction,
    PaiNNInteractionOneWay,
    PaiNNUpdate,
    calc_distance,
    calc_distance_to_probe,
    cum_offset,
)
from src.models.color_head import GradientEnhancedColorHead
from src.models.qmmm_field import (
    QMMMFieldFeatures,
    physical_field_embedding_forward,
)
from src.models.physics_trust_router import ElementPhysicsTrustRouter


def _debug_tensor_stats(name: str, value: torch.Tensor) -> Dict[str, float]:
    """Return compact finite/range/RMS stats for debug logging."""
    with torch.no_grad():
        x = value.detach()
        total = x.numel()
        if total == 0:
            return {
                f"{name}.finite": 1.0,
                f"{name}.min": 0.0,
                f"{name}.max": 0.0,
                f"{name}.mean": 0.0,
                f"{name}.rms": 0.0,
            }

        finite = torch.isfinite(x)
        finite_frac = finite.float().mean().item()
        if not bool(finite.any().item()):
            nan = float("nan")
            return {
                f"{name}.finite": finite_frac,
                f"{name}.min": nan,
                f"{name}.max": nan,
                f"{name}.mean": nan,
                f"{name}.rms": nan,
            }

        vals = x[finite].float()
        return {
            f"{name}.finite": finite_frac,
            f"{name}.min": vals.min().item(),
            f"{name}.max": vals.max().item(),
            f"{name}.mean": vals.mean().item(),
            f"{name}.rms": torch.sqrt(torch.mean(vals * vals)).item(),
        }


# ==============================================================================
# §1  DeepDFT PaiNN 原子编码器（含 MM 静电场注入，与 PaiNNAtomEncoder 嵌入方式一致）
# ==============================================================================

class DeepDFTAtomEncoder(nn.Module):
    """
    DeepDFT 风格的 PaiNN 原子编码器，恢复基准模型的 V/E 注入路径。

    A1 只在进入编码器前把 V/E 做 asinh_rescaled 压缩；编码器内部仍然保持
    QM_encoder-main 基准结构：

      初始标量特征主路径：
          s_atom = atom_embedding(Z_i)
          s_pot  = potential_proj(V_safe_i)
          s_i    = scalar_init_mlp([s_atom ‖ s_pot])

      可选 gauge residual：
          s_i ← s_i + gauge_residual_proj(asinh(mean_QM(V)))

      初始矢量特征：
          v_i = vector_init_proj(E_safe_i[:, :, None])

    Args:
        num_interactions        (int):   消息传递层数 L
        hidden_size             (int):   隐藏层通道数基数 F
        cutoff                  (float): QM-QM 截断半径（Å）
        distance_embedding_size (int):   sinc RBF 展开维度
    """

    def __init__(
        self,
        num_interactions: int,
        hidden_size: int,
        cutoff: float,
        distance_embedding_size: int,
        use_potential_gauge_residual: bool = False,
    ):
        super().__init__()
        self.num_interactions = num_interactions
        self.hidden_size = hidden_size
        self.cutoff = cutoff
        self.distance_embedding_size = distance_embedding_size
        self.use_potential_gauge_residual = bool(use_potential_gauge_residual)
        # Trainer 会按 batch 规模动态改写该开关。
        # 开启后每一层 interaction + update 不保存完整中间激活，
        # 反向传播时重新执行该层前向，以额外计算换取更低显存峰值。
        self.use_checkpoint = False
        F_dim = hidden_size

        # ── 原子类别嵌入（覆盖全部 ASE 元素，与 DeepDFT 原版一致）──────────
        self.atom_embeddings = nn.Embedding(
            len(ase.data.atomic_numbers), F_dim
        )

        # ── 与 QM_encoder-main 基准一致：V 直接进入原始 potential_proj ─────
        self.potential_proj = nn.Linear(1, F_dim, bias=True)
        self.scalar_init_mlp = nn.Sequential(
            nn.Linear(2 * F_dim, F_dim),
            nn.SiLU(),
            nn.Linear(F_dim, F_dim),
        )
        if self.use_potential_gauge_residual:
            self.gauge_residual_proj = nn.Sequential(
                nn.Linear(1, F_dim),
                nn.SiLU(),
                nn.Linear(F_dim, F_dim),
            )
            # 零初始化最后一层：新分支初始为严格零输出，避免破坏已知稳定主路。
            nn.init.zeros_(self.gauge_residual_proj[-1].weight)
            nn.init.zeros_(self.gauge_residual_proj[-1].bias)
        else:
            self.gauge_residual_proj = None

        # ── 与 QM_encoder-main 基准一致：E 直接进入原始 vector_init_proj ───
        self.vector_init_proj = nn.Linear(1, F_dim, bias=False)

        # ── PaiNN 消息传递层（双向 QM-QM，复用 layer.py）───────────────────
        self.interactions = nn.ModuleList([
            PaiNNInteraction(F_dim, distance_embedding_size, cutoff)
            for _ in range(num_interactions)
        ])

        # ── PaiNN 更新层（标量-矢量交叉更新，复用 layer.py）────────────────
        self.scalar_vector_update = nn.ModuleList([
            PaiNNUpdate(F_dim)
            for _ in range(num_interactions)
        ])

    def forward(
        self,
        input_dict: Dict[str, torch.Tensor],
        V_flat: torch.Tensor,   # [N_total, 1]  压缩后的 QM 原子 MM 电势
        E_flat: torch.Tensor,   # [N_total, 3]  压缩后的 QM 原子 MM 电场
        V_gauge_flat: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Returns:
            nodes_list_scalar: List[Tensor]  长度 L，每项 [N_total, F]
            nodes_list_vector: List[Tensor]  长度 L，每项 [N_total, 3, F]
        """
        # ── 展平原子间边（加入批次偏移）──────────────────────────────────────
        edges_displacement = unpad_and_cat(
            input_dict["atom_edges_displacement"],
            input_dict["num_atom_edges"],
        )
        edge_offset = cum_offset(input_dict["num_nodes"])[:, None, None]
        edges = unpad_and_cat(
            input_dict["atom_edges"] + edge_offset,
            input_dict["num_atom_edges"],
        )

        # ── 展平原子坐标与原子序数 ──────────────────────────────────────────
        atom_xyz = unpad_and_cat(input_dict["atom_xyz"], input_dict["num_nodes"])
        nodes_idx = unpad_and_cat(input_dict["nodes"], input_dict["num_nodes"])

        nodes_scalar, nodes_vector = physical_field_embedding_forward(
            nodes_idx=nodes_idx,
            V_safe=V_flat,
            E_safe=E_flat,
            V_gauge=V_gauge_flat,
            atom_embeddings=self.atom_embeddings,
            potential_proj=self.potential_proj,
            scalar_init_mlp=self.scalar_init_mlp,
            gauge_residual_proj=self.gauge_residual_proj,
            vector_init_proj=self.vector_init_proj,
        )

        # ── 边距离 + sinc RBF 展开 ────────────────────────────────────────
        edges_distance, edges_diff = calc_distance(
            atom_xyz,
            input_dict["cell"],
            edges,
            edges_displacement,
            input_dict["num_atom_edges"],
            return_diff=True,
        )
        edge_state = sinc_expansion(
            edges_distance, [(self.distance_embedding_size, self.cutoff)]
        )

        # ── L 层 PaiNN 消息传递 + 更新 ────────────────────────────────────
        nodes_list_scalar: List[torch.Tensor] = []
        nodes_list_vector: List[torch.Tensor] = []

        for interact, update in zip(self.interactions, self.scalar_vector_update):
            def _atom_block(
                s_in: torch.Tensor,
                v_in: torch.Tensor,
                interact_layer=interact,
                update_layer=update,
            ):
                s_out, v_out = interact_layer(
                    s_in, v_in,
                    edge_state, edges_diff, edges_distance, edges,
                )
                return update_layer(s_out, v_out)

            if self.use_checkpoint and self.training:
                # use_reentrant=False 是 PyTorch 2.x 推荐路径，兼容 autograd.grad。
                # 这里只把随层变化的节点状态作为 checkpoint 输入；边特征和边索引
                # 在闭包中复用，不需要保存梯度。
                nodes_scalar, nodes_vector = checkpoint(
                    _atom_block,
                    nodes_scalar,
                    nodes_vector,
                    use_reentrant=False,
                )
            else:
                nodes_scalar, nodes_vector = _atom_block(nodes_scalar, nodes_vector)
            nodes_list_scalar.append(nodes_scalar)
            nodes_list_vector.append(nodes_vector)

        return nodes_list_scalar, nodes_list_vector


# ==============================================================================
# §2  Y-Branch 探针读出模型（核心改造：双头 MLP 读出）
# ==============================================================================


class ElementRadialResidualGate(nn.Module):
    """Stabilize element-specific near-core log density with a C2 gate.

    References are Chebyshev fits to train-only wavefunction shells.  The
    learned PaiNN residual is retained but smoothly bounded in the inner core.
    Outside each element's outer radius the output is exactly the original
    PaiNN value.  Buffers are persistent so a fitted checkpoint is
    self-contained; consequently, bootstrapping an enabled gate from a legacy
    checkpoint must explicitly allow only these new buffer keys to be missing.
    """

    def __init__(self, config: dict):
        super().__init__()
        gate = dict(config)
        self.mode = str(gate.get("mode", "residual")).strip().lower()
        if self.mode not in {"residual", "radial_blend", "outlier_fallback"}:
            raise ValueError(
                "element radial gate mode must be residual, radial_blend, or outlier_fallback"
            )
        self.fit_r_norm_min = float(gate.get("fit_r_norm_min", 0.04))
        self.fit_r_norm_max = float(gate.get("fit_r_norm_max", 0.20))
        if not self.fit_r_norm_min < self.fit_r_norm_max:
            raise ValueError("element radial gate requires fit_r_norm_min < fit_r_norm_max")

        raw_elements = gate.get("elements")
        if not isinstance(raw_elements, dict) or not raw_elements:
            raise ValueError("element radial gate requires a non-empty elements mapping")
        parsed = []
        for raw_z, raw_spec in raw_elements.items():
            z = int(raw_z)
            spec = dict(raw_spec)
            coefficients = tuple(float(value) for value in spec.get("coefficients", ()))
            if not coefficients:
                raise ValueError(f"element radial gate Z={z} has no coefficients")
            vdw = float(spec["vdw_radius_angs"])
            inner = float(spec["inner_radius_norm"])
            outer = float(spec["outer_radius_norm"])
            cap = float(spec.get("residual_cap", 0.0))
            fit_min = float(spec.get("fit_r_norm_min", self.fit_r_norm_min))
            fit_max = float(spec.get("fit_r_norm_max", self.fit_r_norm_max))
            element_mode = str(spec.get("mode", self.mode)).strip().lower()
            mode_codes = {"radial_blend": 0, "residual": 1, "outlier_fallback": 2}
            if element_mode not in mode_codes:
                raise ValueError(f"element radial gate Z={z} has invalid mode {element_mode!r}")
            trigger_inner = float(spec.get("outlier_log_residual_inner", 0.0))
            trigger_outer = float(spec.get("outlier_log_residual_outer", 0.0))
            if vdw <= 0.0:
                raise ValueError(f"element radial gate Z={z} requires positive vdW radius")
            if not fit_min <= inner < outer <= fit_max:
                raise ValueError(
                    f"element radial gate Z={z} requires fit_min <= inner < outer <= fit_max"
                )
            if element_mode == "residual" and cap <= 0.0:
                raise ValueError(f"element radial gate Z={z} requires residual_cap > 0")
            if element_mode == "outlier_fallback" and not 0.0 <= trigger_inner < trigger_outer:
                raise ValueError(
                    f"element radial gate Z={z} requires 0 <= outlier inner < outer"
                )
            parsed.append((
                z, vdw, inner, outer, cap, fit_min, fit_max,
                mode_codes[element_mode], trigger_inner, trigger_outer, coefficients,
            ))
        parsed.sort(key=lambda item: item[0])

        max_coefficients = max(len(item[-1]) for item in parsed)
        coefficient_rows = []
        coefficient_counts = []
        for *_, coefficients in parsed:
            coefficient_counts.append(len(coefficients))
            coefficient_rows.append(
                list(coefficients) + [0.0] * (max_coefficients - len(coefficients))
            )
        self.register_buffer(
            "atomic_numbers",
            torch.tensor([item[0] for item in parsed], dtype=torch.long),
        )
        self.register_buffer(
            "vdw_radii_angs",
            torch.tensor([item[1] for item in parsed], dtype=torch.float32),
        )
        self.register_buffer(
            "inner_radii_norm",
            torch.tensor([item[2] for item in parsed], dtype=torch.float32),
        )
        self.register_buffer(
            "outer_radii_norm",
            torch.tensor([item[3] for item in parsed], dtype=torch.float32),
        )
        self.register_buffer(
            "residual_caps",
            torch.tensor([item[4] for item in parsed], dtype=torch.float32),
        )
        self.register_buffer(
            "fit_radii_norm_min",
            torch.tensor([item[5] for item in parsed], dtype=torch.float32),
        )
        self.register_buffer(
            "fit_radii_norm_max",
            torch.tensor([item[6] for item in parsed], dtype=torch.float32),
        )
        self.register_buffer(
            "mode_codes",
            torch.tensor([item[7] for item in parsed], dtype=torch.long),
        )
        self.register_buffer(
            "outlier_log_residual_inner",
            torch.tensor([item[8] for item in parsed], dtype=torch.float32),
        )
        self.register_buffer(
            "outlier_log_residual_outer",
            torch.tensor([item[9] for item in parsed], dtype=torch.float32),
        )
        self.register_buffer(
            "coefficient_counts",
            torch.tensor(coefficient_counts, dtype=torch.long),
        )
        self.register_buffer(
            "chebyshev_coefficients",
            torch.tensor(coefficient_rows, dtype=torch.float32),
        )

    @staticmethod
    def smootherstep(value: torch.Tensor) -> torch.Tensor:
        """Quintic 6t^5-15t^4+10t^3 on a pre-clamped unit interval."""
        return value * value * value * (value * (value * 6.0 - 15.0) + 10.0)

    def _nearest_supported_element(
        self,
        probe_xyz: torch.Tensor,
        atom_xyz: torch.Tensor,
        atom_numbers: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        nearest_norm = probe_xyz.new_full((len(probe_xyz),), float("inf"))
        nearest_element = torch.full(
            (len(probe_xyz),),
            -1,
            dtype=torch.long,
            device=probe_xyz.device,
        )
        # Direct subtraction is more accurate than the matrix-product cdist
        # path when absolute coordinates are large but separations are <0.2 Å.
        for element_index in range(len(self.atomic_numbers)):
            z = self.atomic_numbers[element_index]
            centers = atom_xyz[atom_numbers == z]
            if centers.numel() == 0:
                continue
            difference = probe_xyz[:, None, :] - centers[None, :, :]
            distance = torch.linalg.vector_norm(difference, dim=-1).amin(dim=1)
            normalized = distance / self.vdw_radii_angs[element_index].to(
                device=probe_xyz.device,
                dtype=probe_xyz.dtype,
            )
            update = normalized < nearest_norm
            nearest_norm = torch.where(update, normalized, nearest_norm)
            nearest_element = torch.where(
                update,
                torch.full_like(nearest_element, element_index),
                nearest_element,
            )
        return nearest_norm, nearest_element

    def _reference(
        self,
        r_norm: torch.Tensor,
        element_index: torch.Tensor,
    ) -> torch.Tensor:
        safe_index = element_index.clamp_min(0)
        fit_min = self.fit_radii_norm_min[safe_index].to(dtype=r_norm.dtype)
        fit_max = self.fit_radii_norm_max[safe_index].to(dtype=r_norm.dtype)
        fit_radius = torch.maximum(torch.minimum(r_norm, fit_max), fit_min)
        scaled = (2.0 * fit_radius - (fit_min + fit_max)) / (fit_max - fit_min)
        coefficients = self.chebyshev_coefficients[safe_index].to(dtype=r_norm.dtype)
        reference = coefficients[:, 0]
        if coefficients.shape[1] > 1:
            t_previous = torch.ones_like(scaled)
            t_current = scaled
            reference = reference + coefficients[:, 1] * t_current
            for order in range(2, coefficients.shape[1]):
                t_next = 2.0 * scaled * t_current - t_previous
                reference = reference + coefficients[:, order] * t_next
                t_previous, t_current = t_current, t_next
        return reference

    def forward(
        self,
        raw_log_rho: torch.Tensor,
        atom_xyz: torch.Tensor,
        atom_numbers: torch.Tensor,
        probe_xyz: torch.Tensor,
        atom_counts: List[int],
        probe_counts: List[int],
    ) -> torch.Tensor:
        atom_xyz_chunks = torch.split(atom_xyz, atom_counts, dim=0)
        atom_number_chunks = torch.split(atom_numbers, atom_counts, dim=0)
        probe_xyz_chunks = torch.split(probe_xyz, probe_counts, dim=0)
        raw_chunks = torch.split(raw_log_rho, probe_counts, dim=0)
        corrected_chunks = []
        for raw, probes, atoms, numbers in zip(
            raw_chunks,
            probe_xyz_chunks,
            atom_xyz_chunks,
            atom_number_chunks,
        ):
            if raw.numel() == 0:
                corrected_chunks.append(raw)
                continue
            r_norm, element_index = self._nearest_supported_element(probes, atoms, numbers)
            supported = element_index >= 0
            safe_index = element_index.clamp_min(0)
            inner = self.inner_radii_norm[safe_index].to(dtype=raw.dtype)
            outer = self.outer_radii_norm[safe_index].to(dtype=raw.dtype)
            transition = ((r_norm - inner) / (outer - inner)).clamp(0.0, 1.0)
            weight = 1.0 - self.smootherstep(transition)
            weight = torch.where(supported & (r_norm < outer), weight, torch.zeros_like(weight))
            reference = self._reference(r_norm, element_index)

            mode_code = self.mode_codes[safe_index]
            delta = raw - reference
            cap = self.residual_caps[safe_index].to(dtype=raw.dtype)
            safe_cap = torch.where(mode_code == 1, cap, torch.ones_like(cap))
            residual_delta = torch.nan_to_num(
                delta,
                nan=0.0,
                posinf=torch.finfo(raw.dtype).max,
                neginf=torch.finfo(raw.dtype).min,
            )
            residual_candidate = reference + safe_cap * torch.tanh(
                residual_delta / safe_cap
            )
            candidate = torch.where(mode_code == 1, residual_candidate, reference)

            # H and similar normally stable elements should remain exactly on
            # the PaiNN path.  Only a validation-outside radial discrepancy
            # activates a smooth fallback to the radial reference.
            trigger_inner = self.outlier_log_residual_inner[safe_index].to(dtype=raw.dtype)
            trigger_outer = self.outlier_log_residual_outer[safe_index].to(dtype=raw.dtype)
            discrepancy = torch.nan_to_num(
                delta.abs(),
                nan=torch.finfo(raw.dtype).max,
                posinf=torch.finfo(raw.dtype).max,
                neginf=torch.finfo(raw.dtype).max,
            )
            outlier_t = ((discrepancy - trigger_inner) / (
                trigger_outer - trigger_inner
            ).clamp_min(torch.finfo(raw.dtype).eps)).clamp(0.0, 1.0)
            outlier_weight = self.smootherstep(outlier_t)
            weight = torch.where(mode_code == 2, weight * outlier_weight, weight)

            blended = (1.0 - weight) * raw + weight * candidate
            # Avoid inf*0 and large-number cancellation at exact boundaries.
            corrected = torch.where(
                weight >= 1.0,
                candidate,
                torch.where(weight <= 0.0, raw, blended),
            )
            corrected = torch.where(
                (~torch.isfinite(raw)) & (weight > 0.0),
                candidate,
                corrected,
            )
            corrected_chunks.append(corrected)
        return torch.cat(corrected_chunks, dim=0)


class DeepDFTProbeReadout(nn.Module):
    """
    Y 型双头 PaiNN 探针读出模型。

    共享部分（L 层 PaiNNInteractionOneWay + PaiNNUpdate）：
      从零初始化的探针状态出发，经 L 层单向消息传递（原子 → 探针），
      聚合出探针特征 Z_probe = probe_state_scalar ∈ R^{P_total × F}。

    Y 型分叉——两条独立 MLP 解码路径：

      Branch A（对数电子密度场）：
          3 层 MLP：Linear(F,F) → SiLU → Linear(F,F) → SiLU → Linear(F,1)
          输出 y_pred = log_e(ρ)，最终 Linear bias 初始化为 output_bias_init。
          设计原因：需拟合跨越多个数量级的指数衰减曲线，拟合难度大，
          因此采用较深较宽的网络。该分支承载空间 Autograd。

      Branch B（NCI 颜色分类）：
          梯度增强 MLP：LayerNorm(3F+3) → Linear(3F+3,H) → SiLU
          → Linear(H,F) → SiLU → Linear(F,1)
          输出 sign(lambda2) raw logit。
          设计原因：sign(lambda2) 与局部密度形状相关，使用 ∇logρ、
          RDG_pred 和矢量-梯度投影能直接暴露 NCI 颜色判别所需几何信息。

    Args:
        num_interactions        (int):   读出层数 L
        hidden_size             (int):   隐藏层通道数基数 F
        cutoff                  (float): 探针-原子截断半径（Å）
        distance_embedding_size (int):   sinc RBF 展开维度
        output_bias_init        (float): Branch A 最终 Linear 层 bias 初始化值
    """

    def __init__(
        self,
        num_interactions: int,
        hidden_size: int,
        cutoff: float,
        distance_embedding_size: int,
        output_bias_init: float = -6.10,
        color_hidden_size: Optional[int] = None,
        color_dropout: float = 0.0,
        update_residual_bound: Optional[float] = None,
        update_residual_bound_mode: str = "none",
        iodine_near_core_correction: Optional[dict] = None,
        element_radial_residual_gate: Optional[dict] = None,
        element_physics_trust_router: Optional[dict] = None,
    ):
        super().__init__()
        self.num_interactions = num_interactions
        self.hidden_size = hidden_size
        self.cutoff = cutoff
        self.distance_embedding_size = distance_embedding_size
        # probe readout 通常比 atom encoder 更吃显存：
        # probe 数和 probe-QM 边数远大于 QM 原子数，并且训练还可能对
        # log_rho 对 probe_xyz 求导。因此 checkpoint 必须覆盖读出层。
        self.use_checkpoint = False
        self.collect_debug_stats = False
        self.last_debug_stats: Dict[str, float] = {}
        self.color_uses_grad = True
        correction = dict(iodine_near_core_correction or {})
        self.iodine_near_core_correction_enabled = bool(correction.get("enabled", False))
        self.iodine_near_core_atomic_number = int(correction.get("atomic_number", 53))
        self.iodine_near_core_vdw_radius = float(correction.get("vdw_radius_angs", 1.98))
        self.iodine_near_core_r_min = float(correction.get("r_norm_min", 0.04))
        self.iodine_near_core_r_max = float(correction.get("r_norm_max", 0.10))
        self.iodine_near_core_r_tolerance = float(
            correction.get("r_norm_boundary_tolerance", 1.0e-4)
        )
        self.iodine_near_core_coefficients = tuple(
            float(value) for value in correction.get("chebyshev_logrho_coefficients", ())
        )
        if self.iodine_near_core_correction_enabled:
            if self.iodine_near_core_vdw_radius <= 0.0:
                raise ValueError("iodine near-core correction requires vdw_radius_angs > 0")
            if not self.iodine_near_core_r_min < self.iodine_near_core_r_max:
                raise ValueError("iodine near-core correction requires r_norm_min < r_norm_max")
            if self.iodine_near_core_r_tolerance < 0.0:
                raise ValueError("iodine near-core correction requires non-negative boundary tolerance")
            if not self.iodine_near_core_coefficients:
                raise ValueError("iodine near-core correction requires Chebyshev coefficients")
        radial_gate = dict(element_radial_residual_gate or {})
        radial_gate_enabled = bool(radial_gate.pop("enabled", False))
        physics_router = dict(element_physics_trust_router or {})
        physics_router_enabled = bool(physics_router.pop("enabled", False))
        enabled_corrections = sum(
            (
                self.iodine_near_core_correction_enabled,
                radial_gate_enabled,
                physics_router_enabled,
            )
        )
        if enabled_corrections > 1:
            raise ValueError(
                "legacy iodine correction, element radial gate, and physics trust "
                "router are mutually exclusive"
            )
        # Do not instantiate this module when disabled.  That keeps the exact
        # state-dict schema expected by historical PaiNN checkpoints.
        self.element_radial_residual_gate = (
            ElementRadialResidualGate(radial_gate) if radial_gate_enabled else None
        )
        self.element_physics_trust_router = (
            ElementPhysicsTrustRouter(physics_router)
            if physics_router_enabled
            else None
        )

        F_dim = hidden_size

        # ── 共享：单向 PaiNN 消息层（原子 → 探针）─────────────────────────
        self.message_layers = nn.ModuleList([
            PaiNNInteractionOneWay(F_dim, distance_embedding_size, cutoff)
            for _ in range(num_interactions)
        ])

        # ── 共享：探针自更新层 ────────────────────────────────────────────
        self.scalar_vector_update = nn.ModuleList([
            PaiNNUpdate(
                F_dim,
                residual_bound=update_residual_bound,
                residual_bound_mode=update_residual_bound_mode,
            )
            for _ in range(num_interactions)
        ])

        # ────────────────────────────────────────────────────────────────────
        # Branch A：对数电子密度场 log(ρ)
        # 3 层 MLP（较深较宽），承载空间 Autograd
        # ────────────────────────────────────────────────────────────────────
        self.head_density = nn.Sequential(
            nn.Linear(F_dim, 2 * F_dim),
            nn.SiLU(),
            nn.Linear(2 * F_dim, F_dim),
            nn.SiLU(),
            nn.Linear(F_dim, 1),
        )
        # 初始化最终层 bias 为对数密度经验中值，加速收敛
        nn.init.constant_(self.head_density[-1].bias, output_bias_init)

        # ────────────────────────────────────────────────────────────────────
        # Branch B：lambda2 符号 logit。
        # 输入固定为 detached probe scalar、detached vector norm、detached
        # log_rho，以及由 log_rho 对 probe_xyz 求得的几何梯度描述符。
        # 分类损失只更新 head_color，不回传到主干或密度头。
        # ────────────────────────────────────────────────────────────────────
        self.head_color = GradientEnhancedColorHead(
            scalar_dim=F_dim,
            vector_dim=F_dim,
            hidden_size=color_hidden_size,
            bottleneck_size=F_dim,
            dropout=color_dropout,
        )

    @staticmethod
    def _zero_param_dependency(
        ref: torch.Tensor,
        modules: List[Optional[nn.Module]],
    ) -> torch.Tensor:
        zero = ref.new_zeros(())
        for module in modules:
            if module is None:
                continue
            for param in module.parameters():
                if param.requires_grad:
                    zero = zero + param.reshape(-1)[0].to(dtype=ref.dtype) * ref.new_tensor(0.0)
        return zero

    def _apply_iodine_near_core_correction(
        self,
        log_rho: torch.Tensor,
        input_dict: Dict[str, torch.Tensor],
        atom_xyz: torch.Tensor,
        probe_xyz: torch.Tensor,
    ) -> torch.Tensor:
        """Replace the unstable I-ECP inner-core prediction by a radial fit.

        The correction is disabled by default.  When enabled, it only acts on
        probes with ``r_norm_min <= distance(I)/R_vdw(I) < r_norm_max``.  The
        coefficients describe log-density in the Chebyshev basis on that
        normalized interval and are fitted from the training partition only.
        """
        if not self.iodine_near_core_correction_enabled:
            return log_rho

        atom_numbers = unpad_and_cat(input_dict["nodes"], input_dict["num_nodes"])
        atom_counts = [int(value) for value in input_dict["num_nodes"].tolist()]
        probe_counts = [int(value) for value in input_dict["num_probes"].tolist()]
        atom_xyz_chunks = torch.split(atom_xyz, atom_counts, dim=0)
        atom_number_chunks = torch.split(atom_numbers, atom_counts, dim=0)
        probe_xyz_chunks = torch.split(probe_xyz, probe_counts, dim=0)
        log_chunks = torch.split(log_rho, probe_counts, dim=0)
        corrected_chunks = []
        lower = self.iodine_near_core_r_min
        upper = self.iodine_near_core_r_max

        for log_chunk, probe_chunk, atom_chunk, number_chunk in zip(
            log_chunks,
            probe_xyz_chunks,
            atom_xyz_chunks,
            atom_number_chunks,
        ):
            iodine_xyz = atom_chunk[number_chunk == self.iodine_near_core_atomic_number]
            if log_chunk.numel() == 0 or iodine_xyz.numel() == 0:
                corrected_chunks.append(log_chunk)
                continue
            # Do not use torch.cdist here.  Its matrix-multiplication path can
            # lose several 1e-3 in normalized radius when absolute molecular
            # coordinates are large but the probe-I separation is only about
            # 0.08 Angstrom.  Direct subtraction is both cheap (normally one I)
            # and accurate in this near-core regime.
            difference = probe_chunk[:, None, :] - iodine_xyz[None, :, :]
            distance = torch.linalg.vector_norm(difference, dim=-1).amin(dim=1)
            r_norm = distance / self.iodine_near_core_vdw_radius
            # Controlled shells are stored as float32 Cartesian coordinates.
            # Reconstructing a nominal r_norm=0.04 point can therefore produce
            # 0.039999..., which must not bypass a guard defined at that exact
            # physical boundary. Clamp only for evaluating the fitted basis;
            # the expanded mask remains limited by the configured tolerance.
            fit_r_norm = r_norm.clamp(min=lower, max=upper)
            scaled = (2.0 * fit_r_norm - (lower + upper)) / (upper - lower)
            coefficients = self.iodine_near_core_coefficients
            radial_log_rho = scaled.new_full(scaled.shape, coefficients[0])
            if len(coefficients) > 1:
                t_prev = torch.ones_like(scaled)
                t_curr = scaled
                radial_log_rho = radial_log_rho + coefficients[1] * t_curr
                for coefficient in coefficients[2:]:
                    t_next = 2.0 * scaled * t_curr - t_prev
                    radial_log_rho = radial_log_rho + coefficient * t_next
                    t_prev, t_curr = t_curr, t_next
            tolerance = self.iodine_near_core_r_tolerance
            mask = (
                (r_norm >= lower - tolerance)
                & (r_norm < upper + tolerance)
            )
            corrected_chunks.append(torch.where(mask, radial_log_rho, log_chunk))
        return torch.cat(corrected_chunks, dim=0)

    def forward(
        self,
        input_dict: Dict[str, torch.Tensor],
        atom_representation_scalar: List[torch.Tensor],
        atom_representation_vector: List[torch.Tensor],
        compute_color: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_dict:                    图字典
            atom_representation_scalar:    L 层原子标量特征列表，每项 [N_total, F]
            atom_representation_vector:    L 层原子矢量特征列表，每项 [N_total, 3, F]

        Returns:
            字典：
                "log_rho": [B, P_max]  Branch A 预测的对数电子密度
                "sign_logit": [B, P_max]  Branch B lambda2 符号 raw logit
                "color": [B, P_max] | None  eval 时派生的 soft sign
                "color_class": [B, P_max] | None  eval 时派生的 hard sign -1/1
        """
        device = atom_representation_scalar[0].device

        # ── 展平坐标 ──────────────────────────────────────────────────────────
        atom_xyz  = unpad_and_cat(input_dict["atom_xyz"],  input_dict["num_nodes"])
        probe_xyz = unpad_and_cat(input_dict["probe_xyz"], input_dict["num_probes"])

        # ── 展平探针边（加入双偏移：原子侧 + 探针侧）─────────────────────────
        atom_offset  = cum_offset(input_dict["num_nodes"])[:, None, None]
        probe_offset = cum_offset(input_dict["num_probes"])[:, None, None]
        combined_offset = torch.cat([atom_offset, probe_offset], dim=2)  # [B,1,2]

        probe_edges = unpad_and_cat(
            input_dict["probe_edges"] + combined_offset,
            input_dict["num_probe_edges"],
        )
        probe_edges_displacement = unpad_and_cat(
            input_dict["probe_edges_displacement"],
            input_dict["num_probe_edges"],
        )

        # ── 探针-原子距离 + sinc RBF ─────────────────────────────────────────
        probe_edges_distance, probe_edges_diff = calc_distance_to_probe(
            atom_xyz,
            probe_xyz,
            input_dict["cell"],
            probe_edges,
            probe_edges_displacement,
            input_dict["num_probe_edges"],
            return_diff=True,
        )
        edge_state = sinc_expansion(
            probe_edges_distance, [(self.distance_embedding_size, self.cutoff)]
        )

        # ── 初始化探针状态（零初始化）。probe 只是查询点，物理环境已经通过
        # QM atom 的 V/E 表示进入原子编码器，这里不再注入 probe 局部 V/E。
        P_total = int(input_dict["num_probes"].sum().item())
        probe_state_scalar = torch.zeros(
            (P_total, self.hidden_size), device=device,
            dtype=atom_representation_scalar[0].dtype,
        )
        probe_state_vector = torch.zeros(
            (P_total, 3, self.hidden_size), device=device,
            dtype=atom_representation_scalar[0].dtype,
        )

        # ── L 层单向消息传递（原子 → 探针）+ 探针自更新 ──────────────────────
        # 每层使用对应层的原子特征（逐层匹配）
        for msg, upd, atom_s, atom_v in zip(
            self.message_layers,
            self.scalar_vector_update,
            atom_representation_scalar,
            atom_representation_vector,
        ):
            def _probe_block(
                p_s: torch.Tensor,
                p_v: torch.Tensor,
                a_s: torch.Tensor,
                a_v: torch.Tensor,
                msg_layer=msg,
                update_layer=upd,
            ):
                p_s, p_v = msg_layer(
                    a_s, a_v,
                    p_s, p_v,
                    edge_state,
                    probe_edges_diff,
                    probe_edges_distance,
                    probe_edges,
                )
                return update_layer(p_s, p_v)

            if self.use_checkpoint and self.training:
                # atom_s/atom_v 必须显式作为 checkpoint 输入，不能只闭包捕获。
                # 否则重计算图中 probe 读出到 atom encoder 的梯度路径不完整，
                # 大体系训练时容易出现梯度缺失或显存收益不稳定。
                probe_state_scalar, probe_state_vector = checkpoint(
                    _probe_block,
                    probe_state_scalar,
                    probe_state_vector,
                    atom_s,
                    atom_v,
                    use_reentrant=False,
                )
            else:
                probe_state_scalar, probe_state_vector = _probe_block(
                    probe_state_scalar, probe_state_vector, atom_s, atom_v
                )

        # ══════════════════════════════════════════════════════════════════════
        # Y 型分叉：Z_probe = probe_state_scalar [P_total, F]
        # 此处数据分流为两条独立的 MLP 解码路径
        # ══════════════════════════════════════════════════════════════════════

        # ── Branch A：对数电子密度场 ──────────────────────────────────────────
        # 3 层 MLP → [P_total, 1] → squeeze → [P_total]
        # 该分支的输出将承载 autograd.grad 计算物理密度梯度 ∇ρ
        if self.collect_debug_stats:
            self.last_debug_stats = {}
            self.last_debug_stats.update(
                _debug_tensor_stats("probe_s", probe_state_scalar)
            )
            probe_v_norm = torch.linalg.norm(probe_state_vector, dim=1)
            self.last_debug_stats.update(
                _debug_tensor_stats("probe_v_norm", probe_v_norm)
            )

        raw_log_rho_nn = self.head_density(probe_state_scalar).squeeze(-1)
        log_rho = raw_log_rho_nn
        public_rho = None
        if self.element_radial_residual_gate is not None:
            atom_numbers = unpad_and_cat(input_dict["nodes"], input_dict["num_nodes"])
            log_rho = self.element_radial_residual_gate(
                raw_log_rho_nn,
                atom_xyz,
                atom_numbers,
                probe_xyz,
                [int(value) for value in input_dict["num_nodes"].tolist()],
                [int(value) for value in input_dict["num_probes"].tolist()],
            )
        elif self.element_physics_trust_router is not None:
            atom_numbers = unpad_and_cat(input_dict["nodes"], input_dict["num_nodes"])
            log_rho, public_rho = self.element_physics_trust_router.forward_with_public_density(
                raw_log_rho_nn,
                atom_xyz,
                atom_numbers,
                probe_xyz,
                [int(value) for value in input_dict["num_nodes"].tolist()],
                [int(value) for value in input_dict["num_probes"].tolist()],
            )
        else:
            log_rho = self._apply_iodine_near_core_correction(
                log_rho,
                input_dict,
                atom_xyz,
                probe_xyz,
            )

        # ── Branch B：lambda2 符号 logit ────────────────────────────────────
        # 注意：此处 .detach() Z_probe 的梯度流向 Branch B，
        # 使得 Branch B 的分类路径不会干扰 Branch A 的空间 Autograd。
        # 但 Z_probe 本身的梯度仍可通过 Branch A 回传到共享编码器。
        color = None
        sign_logit = None
        color_class = None
        if compute_color:
            sign_logit = self.head_color(
                probe_state_scalar,
                probe_state_vector,
                log_rho,
                probe_xyz,
            )
            log_rho = log_rho + sign_logit.sum().to(dtype=log_rho.dtype) * log_rho.new_tensor(0.0)
            if not self.training:
                color = 2.0 * torch.sigmoid(sign_logit) - 1.0
                color_class = torch.where(
                    sign_logit >= 0,
                    sign_logit.new_tensor(1.0),
                    sign_logit.new_tensor(-1.0),
                )
        else:
            log_rho = log_rho + self._zero_param_dependency(log_rho, [self.head_color])

        # ── Re-stack 为批次格式 ───────────────────────────────────────────────
        num_probes_list = input_dict["num_probes"].tolist()

        log_rho_batched = pad_and_stack(
            torch.split(log_rho, num_probes_list, dim=0)
        )  # [B, P_max]
        raw_log_rho_batched = pad_and_stack(
            torch.split(raw_log_rho_nn, num_probes_list, dim=0)
        )
        public_rho_batched = None
        if public_rho is not None:
            public_rho_batched = pad_and_stack(
                torch.split(public_rho, num_probes_list, dim=0)
            )

        color_batched = None
        if color is not None:
            color_batched = pad_and_stack(
                torch.split(color, num_probes_list, dim=0)
            )  # [B, P_max]

        output = {
            "log_rho": log_rho_batched,   # [B, P_max] Branch A: 对数电子密度
            "raw_log_rho_nn": raw_log_rho_batched,
            "public_rho": public_rho_batched,
            "color":   color_batched,      # [B, P_max] eval 派生连续颜色
        }
        if sign_logit is not None:
            output["sign_logit"] = pad_and_stack(
                torch.split(sign_logit, num_probes_list, dim=0)
            )
            if color_class is not None:
                output["color_class"] = pad_and_stack(
                    torch.split(color_class, num_probes_list, dim=0)
                )
        return output


# ==============================================================================
# §3  顶层容器：Probe-based DeepDFT PaiNN QM/MM 模型
# ==============================================================================

class DeepDFTPainnModel(nn.Module):
    """
    Probe-based DeepDFT PaiNN 密度预测模型（含 MM 静电场注入）。

    架构：
      MMPhysicsField → (V_flat, E_flat)
      DeepDFTAtomEncoder(V_flat, E_flat) → (scalar_list, vector_list)
      DeepDFTProbeReadout (Y-Branch):
          Branch A → log(ρ)              [B, P_max]
          Branch B → C_pred ∈ [-1, 1]    [B, P_max]

    输出格式：
      forward(input_dict) → Dict[str, Tensor]
      {
          "log_rho": [B, P_max],   # 对数电子密度
          "color":   [B, P_max],   # 平滑 sign(λ₂) 近似
      }

    Args:
        num_interactions        (int):      PaiNN 消息传递层数 L（默认 3）
        hidden_size             (int):      隐藏层通道数基数 F（默认 128）
        cutoff                  (float):    截断半径（Å，默认 3.0）
        distance_embedding_size (int|None): sinc RBF 展开维度，None → F//2
        output_bias_init        (float):    Branch A 最终层 bias 初始化值
        mm_eps                  (float):    MMPhysicsField 数值稳定小量
    """

    def __init__(
        self,
        num_interactions: int = 3,
        hidden_size: int = 128,
        cutoff: float = 3.0,
        distance_embedding_size: Optional[int] = None,
        output_bias_init: float = -6.10,
        mm_eps: float = 1e-8,
        mm_field_chunk_size: int = 1024,
        field_transform_mode: str = "asinh_rescaled",
        field_input_mode: str = "full",
        field_center_mode: str = "none",
        field_v_scale: float = 10.0,
        field_e_scale: float = 1.0,
        field_feature_clip: float = 6.0,
        use_potential_gauge_residual: bool = False,
        use_mm_field_embedding: bool = True,
        color_hidden_size: Optional[int] = None,
        color_dropout: float = 0.0,
        probe_update_residual_bound: Optional[float] = None,
        probe_update_residual_bound_mode: str = "none",
        iodine_near_core_correction: Optional[dict] = None,
        element_radial_residual_gate: Optional[dict] = None,
        element_physics_trust_router: Optional[dict] = None,
    ):
        super().__init__()
        self.num_interactions = num_interactions
        self.hidden_size = hidden_size
        self.cutoff = cutoff
        self.use_potential_gauge_residual = bool(use_potential_gauge_residual)
        self.use_mm_field_embedding = bool(use_mm_field_embedding)
        self.field_input_mode = str(field_input_mode).lower()
        self.collect_debug_stats = False
        self.last_debug_stats: Dict[str, float] = {}

        _dist_emb = (
            distance_embedding_size
            if distance_embedding_size is not None
            else hidden_size // 2
        )
        self.distance_embedding_size = _dist_emb

        self.qmmm_field = QMMMFieldFeatures(
            mm_eps=mm_eps,
            mm_field_chunk_size=mm_field_chunk_size,
            field_transform_mode=field_transform_mode,
            field_input_mode=self.field_input_mode,
            field_center_mode=field_center_mode,
            field_v_scale=field_v_scale,
            field_e_scale=field_e_scale,
            field_feature_clip=field_feature_clip,
            use_potential_gauge_residual=self.use_potential_gauge_residual,
            use_mm_field_embedding=self.use_mm_field_embedding,
        )

        # §1：原子编码器（含 MM 电势/电场嵌入注入，与基线完全相同）
        self.atom_encoder = DeepDFTAtomEncoder(
            num_interactions=num_interactions,
            hidden_size=hidden_size,
            cutoff=cutoff,
            distance_embedding_size=_dist_emb,
            use_potential_gauge_residual=self.use_potential_gauge_residual,
        )

        # §2：Y-Branch 探针读出（双头 MLP）
        self.probe_readout = DeepDFTProbeReadout(
            num_interactions=num_interactions,
            hidden_size=hidden_size,
            cutoff=cutoff,
            distance_embedding_size=_dist_emb,
            output_bias_init=output_bias_init,
            color_hidden_size=color_hidden_size,
            color_dropout=color_dropout,
            update_residual_bound=probe_update_residual_bound,
            update_residual_bound_mode=probe_update_residual_bound_mode,
            iodine_near_core_correction=iodine_near_core_correction,
            element_radial_residual_gate=element_radial_residual_gate,
            element_physics_trust_router=element_physics_trust_router,
        )

    @property
    def needs_probe_grad_for_color(self) -> bool:
        return bool(getattr(self.probe_readout, "color_uses_grad", False))

    # ──────────────────────────────────────────────────────────────────────────
    # 分步接口（供 Trainer._test_step 缓存原子特征复用）
    # ──────────────────────────────────────────────────────────────────────────

    def atom_model(
        self,
        input_dict: Dict[str, torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        仅执行原子编码，返回 (scalar_list, vector_list)。
        接口与 PaiNNSingleEncoder.atom_model() 对齐。
        """
        V_qm, E_qm, V_gauge_qm = self.qmmm_field(input_dict)
        atom_s, atom_v = self.atom_encoder(input_dict, V_qm, E_qm, V_gauge_qm)
        if self.collect_debug_stats:
            self._record_debug_stats(V_qm, E_qm, V_gauge_qm, atom_s, atom_v)
        return atom_s, atom_v

    def probe_model(
        self,
        input_dict: Dict[str, torch.Tensor],
        atom_repr_scalar: List[torch.Tensor],
        atom_repr_vector: List[torch.Tensor],
        compute_color: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        仅执行探针读出，复用已缓存的原子特征。
        返回 {"log_rho": [B, P_max], "color": [B, P_max]}。
        """
        self.probe_readout.collect_debug_stats = self.collect_debug_stats
        output = self.probe_readout(
            input_dict,
            atom_repr_scalar,
            atom_repr_vector,
            compute_color=compute_color,
        )
        if self.collect_debug_stats:
            self.last_debug_stats.update(self.probe_readout.last_debug_stats)
        return output

    def _record_debug_stats(
        self,
        V_qm: torch.Tensor,
        E_qm: torch.Tensor,
        V_gauge_qm: Optional[torch.Tensor],
        atom_repr_scalar: List[torch.Tensor],
        atom_repr_vector: List[torch.Tensor],
    ) -> None:
        stats: Dict[str, float] = {}
        stats.update(_debug_tensor_stats("V_safe", V_qm))
        stats.update(_debug_tensor_stats("E_safe_norm", torch.linalg.norm(E_qm, dim=-1)))
        if V_gauge_qm is not None:
            stats.update(_debug_tensor_stats("V_gauge", V_gauge_qm))
        if atom_repr_scalar:
            stats.update(_debug_tensor_stats("atom_s_last", atom_repr_scalar[-1]))
        if atom_repr_vector:
            atom_v_norm = torch.linalg.norm(atom_repr_vector[-1], dim=1)
            stats.update(_debug_tensor_stats("atom_v_last_norm", atom_v_norm))
        self.last_debug_stats = stats

    # ──────────────────────────────────────────────────────────────────────────
    # 完整前向传播
    # ──────────────────────────────────────────────────────────────────────────

    def forward(
        self,
        input_dict: Dict[str, torch.Tensor],
        compute_color: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        完整前向传播：QM/MM 输入 → Y-Branch 探针预测。

        Returns:
            Dict:
                "log_rho": [B, P_max]  Branch A 对数电子密度预测
                "color":   [B, P_max]  Branch B 平滑符号场预测 ∈ [-1, 1]
        """
        atom_repr_scalar, atom_repr_vector = self.atom_model(input_dict)
        return self.probe_model(
            input_dict,
            atom_repr_scalar,
            atom_repr_vector,
            compute_color=compute_color,
        )
