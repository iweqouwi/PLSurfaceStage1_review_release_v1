"""Shared QM/MM electrostatic field features and embeddings."""

from __future__ import annotations

from typing import Optional, Tuple

import ase.data
import torch
from e3nn import o3
from torch import nn


_KE: float = 14.3996


def unpad_and_cat(stacked_seq: torch.Tensor, seq_len: torch.Tensor) -> torch.Tensor:
    """Flatten a padded ``[B, Nmax, ...]`` tensor using per-system lengths."""
    unstacked = stacked_seq.unbind(0)
    unpadded = [
        torch.narrow(t, 0, 0, int(l.item())) for t, l in zip(unstacked, seq_len.unbind(0))
    ]
    return torch.cat(unpadded, dim=0)


class MMPhysicsField(nn.Module):
    """Compute point-charge electrostatic potential and field at target positions."""

    def __init__(self, eps: float = 1e-8, chunk_size: int = 1024):
        super().__init__()
        self.eps = float(eps)
        self.chunk_size = int(chunk_size)

    def _single_system_field(
        self,
        target_positions: torch.Tensor,
        point_positions: torch.Tensor,
        point_charges: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = target_positions.device
        dtype = target_positions.dtype
        n_target = int(target_positions.shape[0])

        if n_target == 0:
            return (
                torch.zeros(0, 1, device=device, dtype=dtype),
                torch.zeros(0, 3, device=device, dtype=dtype),
            )
        if int(point_charges.shape[0]) == 0:
            return (
                torch.zeros(n_target, 1, device=device, dtype=dtype),
                torch.zeros(n_target, 3, device=device, dtype=dtype),
            )

        v_chunks, e_chunks = [], []
        for target_chunk in torch.split(target_positions, self.chunk_size, dim=0):
            diff = target_chunk[:, None, :] - point_positions[None, :, :]
            dist2 = torch.sum(diff * diff, dim=-1).clamp_min(self.eps * self.eps)
            inv_r = torch.rsqrt(dist2)
            v_i = (_KE * point_charges[None, :] * inv_r).sum(dim=1, keepdim=True)
            inv_r3 = inv_r * inv_r * inv_r
            e_i = (
                _KE * point_charges[None, :, None] * diff * inv_r3[:, :, None]
            ).sum(dim=1)
            v_chunks.append(v_i)
            e_chunks.append(e_i)

        return torch.cat(v_chunks, dim=0), torch.cat(e_chunks, dim=0)

    def forward(
        self,
        qm_positions: torch.Tensor,
        mm_positions: torch.Tensor,
        mm_charges: torch.Tensor,
        num_nodes: torch.Tensor,
        num_mm_atoms: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = qm_positions.device
        dtype = qm_positions.dtype
        qm_split = torch.split(qm_positions, num_nodes.detach().cpu().tolist(), dim=0)

        V_list, E_list = [], []
        for b in range(int(mm_positions.shape[0])):
            r_i = qm_split[b]
            M_b = int(num_mm_atoms[b].item())
            if M_b == 0:
                N_b = int(r_i.shape[0])
                V_list.append(torch.zeros(N_b, 1, device=device, dtype=dtype))
                E_list.append(torch.zeros(N_b, 3, device=device, dtype=dtype))
                continue

            V_i, E_i = self._single_system_field(
                r_i,
                mm_positions[b, :M_b],
                mm_charges[b, :M_b],
            )
            V_list.append(V_i)
            E_list.append(E_i)

        return torch.cat(V_list, dim=0), torch.cat(E_list, dim=0)


class FieldFeatureTransform(nn.Module):
    """Transform raw MM point-charge potential/field into stable model inputs."""

    def __init__(
        self,
        mode: str = "asinh_rescaled",
        field_input_mode: str = "full",
        center_mode: str = "none",
        v_scale: float = 10.0,
        e_scale: float = 1.0,
        feature_clip: float = 6.0,
        eps: float = 1e-12,
    ):
        super().__init__()
        self.mode = str(mode).lower()
        self.field_input_mode = str(field_input_mode).lower()
        self.center_mode = str(center_mode).lower()
        self.v_scale = float(v_scale)
        self.e_scale = float(e_scale)
        self.feature_clip = float(feature_clip)
        self.eps = float(eps)
        if self.mode not in {"raw", "asinh_rescaled", "linear_clipped"}:
            raise ValueError(f"unknown field transform mode: {mode}")
        if self.field_input_mode not in {"full", "potential_only", "qm_only"}:
            raise ValueError(
                "field_input_mode must be one of "
                "{'full', 'potential_only', 'qm_only'}"
            )
        if self.center_mode not in {"none", "qm_mean"}:
            raise ValueError(f"unknown field center mode: {center_mode}")
        if self.mode == "linear_clipped" and self.feature_clip <= 0:
            raise ValueError("linear_clipped requires field_feature_clip > 0")

    def _apply_input_mode(
        self,
        V_safe: torch.Tensor,
        E_safe: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply the ablation mask at the single shared transform boundary.

        Keeping this operation here, rather than in individual encoders, makes
        the four protocol variants differ only by their physical inputs.  The
        embedding modules and their state-dict layout remain identical.
        """
        if self.field_input_mode == "full":
            return V_safe, E_safe
        if self.field_input_mode == "potential_only":
            return V_safe, torch.zeros_like(E_safe)
        return torch.zeros_like(V_safe), torch.zeros_like(E_safe)

    def transform_gauge(self, V_in: torch.Tensor) -> torch.Tensor:
        """Transform and mask the potential gauge residual consistently."""
        gauge = self.transform_potential(V_in)
        if self.field_input_mode == "qm_only":
            return torch.zeros_like(gauge)
        return gauge

    def transform_potential(self, V_in: torch.Tensor) -> torch.Tensor:
        if self.mode == "raw":
            return V_in
        if self.mode == "linear_clipped":
            clip = self.feature_clip * self.v_scale
            return torch.clamp(V_in, -clip, clip)

        # Keep the established full/asinh arithmetic path byte-for-byte
        # equivalent apart from the surrounding ablation dispatch.
        phi_V = torch.asinh(V_in / self.v_scale)
        if self.feature_clip > 0:
            phi_V = torch.clamp(phi_V, -self.feature_clip, self.feature_clip)
        return self.v_scale * phi_V

    def forward(
        self,
        V_flat: torch.Tensor,
        E_flat: torch.Tensor,
        V_ref_flat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "raw":
            return self._apply_input_mode(V_flat, E_flat)

        if self.center_mode == "qm_mean":
            if V_ref_flat is None:
                raise ValueError("center_mode='qm_mean' requires V_ref_flat")
            V_in = V_flat - V_ref_flat
        else:
            V_in = V_flat

        V_safe = self.transform_potential(V_in)

        E_norm = torch.linalg.norm(E_flat, dim=-1, keepdim=True)
        if self.mode == "linear_clipped":
            cap = self.feature_clip * self.e_scale
            E_norm_safe = torch.minimum(E_norm, torch.full_like(E_norm, cap))
        else:
            # Preserve the current full/asinh expression exactly.
            phi_E = torch.asinh(E_norm / self.e_scale)
            if self.feature_clip > 0:
                phi_E = torch.clamp(phi_E, -self.feature_clip, self.feature_clip)
            E_norm_safe = self.e_scale * phi_E
        E_safe = E_flat * (E_norm_safe / E_norm.clamp_min(self.eps))
        return self._apply_input_mode(V_safe, E_safe)


class QMMMFieldFeatures(nn.Module):
    """Read or compute QM-atom MM electrostatic potential and field.

    The protocol matches the mature PaiNN path:
    ``field_center_mode='qm_mean'`` centers the main scalar potential by the
    per-system QM mean, and ``use_potential_gauge_residual=True`` returns that
    mean as a separate compressed residual feature.
    """

    def __init__(
        self,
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
    ):
        super().__init__()
        self.use_potential_gauge_residual = bool(use_potential_gauge_residual)
        self.use_mm_field_embedding = bool(use_mm_field_embedding)
        self.field_input_mode = str(field_input_mode).lower()
        self.mm_physics = MMPhysicsField(eps=mm_eps, chunk_size=mm_field_chunk_size)
        self.field_transform = FieldFeatureTransform(
            mode=field_transform_mode,
            field_input_mode=self.field_input_mode,
            center_mode=field_center_mode,
            v_scale=field_v_scale,
            e_scale=field_e_scale,
            feature_clip=field_feature_clip,
            eps=max(mm_eps, 1e-12),
        )

    @staticmethod
    def _qm_potential_reference(
        V_qm_flat: torch.Tensor,
        num_nodes: torch.Tensor,
    ) -> torch.Tensor:
        refs = []
        for V_b in torch.split(V_qm_flat, num_nodes.detach().cpu().tolist(), dim=0):
            refs.append(V_b.mean(dim=0, keepdim=True))
        return torch.cat(refs, dim=0)

    @staticmethod
    def _repeat_reference(
        V_ref_per_system: torch.Tensor,
        target_counts: torch.Tensor,
    ) -> torch.Tensor:
        return torch.repeat_interleave(V_ref_per_system, target_counts, dim=0)

    def _compute_mm_physics(self, input_dict: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.mm_physics(
            qm_positions=unpad_and_cat(input_dict["atom_xyz"], input_dict["num_nodes"]),
            mm_positions=input_dict["mm_positions"],
            mm_charges=input_dict["mm_charges"],
            num_nodes=input_dict["num_nodes"],
            num_mm_atoms=input_dict["num_mm_atoms"],
        )

    def forward(
        self,
        input_dict: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        n_qm_total = int(input_dict["num_nodes"].sum().item())
        atom_xyz = input_dict["atom_xyz"]
        if (
            not self.use_mm_field_embedding
            or self.field_input_mode == "qm_only"
        ):
            zeros_v = atom_xyz.new_zeros((n_qm_total, 1))
            zeros_e = atom_xyz.new_zeros((n_qm_total, 3))
            zeros_g = atom_xyz.new_zeros((n_qm_total, 1))
            return zeros_v, zeros_e, zeros_g if self.use_potential_gauge_residual else None

        has_precomputed = (
            "qm_mm_potential" in input_dict
            and "qm_mm_field" in input_dict
            and (
                "qm_mm_field_valid" not in input_dict
                or bool(input_dict["qm_mm_field_valid"].all().item())
            )
        )
        if has_precomputed:
            V_qm = unpad_and_cat(input_dict["qm_mm_potential"], input_dict["num_nodes"])
            E_qm = unpad_and_cat(input_dict["qm_mm_field"], input_dict["num_nodes"])
        else:
            V_qm, E_qm = self._compute_mm_physics(input_dict)

        needs_qm_mean = (
            self.field_transform.center_mode == "qm_mean"
            or self.use_potential_gauge_residual
        )
        V_ref_system = None
        V_ref_qm = None
        if needs_qm_mean:
            V_ref_system = self._qm_potential_reference(V_qm, input_dict["num_nodes"])
            if self.field_transform.center_mode == "qm_mean":
                V_ref_qm = self._repeat_reference(V_ref_system, input_dict["num_nodes"])

        V_qm_safe, E_qm_safe = self.field_transform(V_qm, E_qm, V_ref_qm)
        V_gauge_qm = None
        if self.use_potential_gauge_residual and V_ref_system is not None:
            V_gauge_raw = self._repeat_reference(V_ref_system, input_dict["num_nodes"])
            V_gauge_qm = self.field_transform.transform_gauge(V_gauge_raw)
        return V_qm_safe, E_qm_safe, V_gauge_qm


class PhysicalFieldEmbedding(nn.Module):
    """PaiNN-style physical initial embedding for scalar and vector channels.

    This module implements the shared protocol:
    ``s_atom = atom_embedding(Z)``, ``s_pot = potential_proj(V_safe)``,
    ``s = scalar_init_mlp([s_atom || s_pot])``, optional gauge residual, and
    ``v = vector_init_proj(E_safe[:, :, None])``.
    """

    def __init__(
        self,
        hidden_size: int,
        num_species: Optional[int] = None,
        use_potential_gauge_residual: bool = False,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_species = int(num_species or len(ase.data.atomic_numbers))
        self.use_potential_gauge_residual = bool(use_potential_gauge_residual)

        self.atom_embeddings = nn.Embedding(self.num_species, self.hidden_size)
        self.potential_proj = nn.Linear(1, self.hidden_size, bias=True)
        self.scalar_init_mlp = nn.Sequential(
            nn.Linear(2 * self.hidden_size, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        if self.use_potential_gauge_residual:
            self.gauge_residual_proj = nn.Sequential(
                nn.Linear(1, self.hidden_size),
                nn.SiLU(),
                nn.Linear(self.hidden_size, self.hidden_size),
            )
            nn.init.zeros_(self.gauge_residual_proj[-1].weight)
            nn.init.zeros_(self.gauge_residual_proj[-1].bias)
        else:
            self.gauge_residual_proj = None

        self.vector_init_proj = nn.Linear(1, self.hidden_size, bias=False)

    def forward(
        self,
        nodes_idx: torch.Tensor,
        V_safe: torch.Tensor,
        E_safe: torch.Tensor,
        V_gauge: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        nodes_idx = nodes_idx.long()
        s_atom = self.atom_embeddings(nodes_idx)
        dtype = s_atom.dtype
        s_pot = self.potential_proj(V_safe.to(dtype=dtype))
        scalar = self.scalar_init_mlp(torch.cat([s_atom, s_pot], dim=-1))
        if self.gauge_residual_proj is not None:
            if V_gauge is None:
                V_gauge = V_safe.new_zeros(V_safe.shape)
            scalar = scalar + self.gauge_residual_proj(V_gauge.to(dtype=dtype))

        vector = self.vector_init_proj(E_safe.to(dtype=dtype)[:, :, None])
        return scalar, vector


def physical_field_embedding_forward(
    nodes_idx: torch.Tensor,
    V_safe: torch.Tensor,
    E_safe: torch.Tensor,
    V_gauge: Optional[torch.Tensor],
    atom_embeddings: nn.Embedding,
    potential_proj: nn.Linear,
    scalar_init_mlp: nn.Module,
    gauge_residual_proj: Optional[nn.Module],
    vector_init_proj: nn.Linear,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply the shared physical embedding using externally owned modules.

    This keeps existing checkpoint key names stable for legacy encoders while
    centralizing the mathematical embedding protocol in this module.
    """
    nodes_idx = nodes_idx.long()
    s_atom = atom_embeddings(nodes_idx)
    dtype = s_atom.dtype
    s_pot = potential_proj(V_safe.to(dtype=dtype))
    scalar = scalar_init_mlp(torch.cat([s_atom, s_pot], dim=-1))
    if gauge_residual_proj is not None:
        if V_gauge is None:
            V_gauge = V_safe.new_zeros(V_safe.shape)
        scalar = scalar + gauge_residual_proj(V_gauge.to(dtype=dtype))
    vector = vector_init_proj(E_safe.to(dtype=dtype)[:, :, None])
    return scalar, vector


class PainnIsomorphicFieldEncoder(nn.Module):
    """Expose ``PhysicalFieldEmbedding`` as ``F x 0e + F x 1o`` e3nn features."""

    def __init__(
        self,
        hidden_size: int,
        num_species: Optional[int] = None,
        use_potential_gauge_residual: bool = False,
    ):
        super().__init__()
        self.embedding = PhysicalFieldEmbedding(
            hidden_size=int(hidden_size),
            num_species=num_species,
            use_potential_gauge_residual=use_potential_gauge_residual,
        )
        self.irreps = o3.Irreps(f"{int(hidden_size)}x0e + {int(hidden_size)}x1o")

    def forward(
        self,
        nodes_idx: torch.Tensor,
        V_safe: torch.Tensor,
        E_safe: torch.Tensor,
        V_gauge: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        scalar, vector = self.embedding(nodes_idx, V_safe, E_safe, V_gauge)
        vector_flat = vector.permute(0, 2, 1).reshape(vector.shape[0], -1)
        return torch.cat([scalar, vector_flat], dim=-1)
