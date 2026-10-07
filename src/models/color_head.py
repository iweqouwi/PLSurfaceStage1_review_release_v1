"""Shared gradient-enhanced color head for Stage 1 density models."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


BOHR_TO_ANG = 0.529177249


class GradientEnhancedColorHead(nn.Sequential):
    """Predict the sign of lambda2 from detached probe features and density geometry.

    The input recipe is fixed for both PaiNN and Charge3Net probe decoders:

    ``scalar, ||vector||, log_rho, vector dot grad_unit,
    asinh(|grad log_rho|), asinh(RDG_pred)``.

    All feature tensors are detached before the MLP, so the classification loss
    updates only this head. The spatial density gradient is still computed from
    ``log_rho`` with respect to ``probe_xyz`` because it is a physical descriptor
    needed by NCI/RDG inference anyway.
    """

    uses_probe_grad = True

    def __init__(
        self,
        scalar_dim: int,
        vector_dim: int,
        hidden_size: Optional[int] = None,
        bottleneck_size: Optional[int] = None,
        dropout: float = 0.0,
    ):
        scalar_dim = int(scalar_dim)
        vector_dim = int(vector_dim)
        if scalar_dim <= 0:
            raise ValueError("GradientEnhancedColorHead requires scalar_dim > 0")
        if vector_dim <= 0:
            raise ValueError("GradientEnhancedColorHead requires vector_dim > 0")

        input_dim = scalar_dim + 2 * vector_dim + 3
        hidden = int(hidden_size or max(input_dim, scalar_dim))
        bottleneck = int(bottleneck_size or scalar_dim)
        layers: list[nn.Module] = [
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.SiLU(),
        ]
        if float(dropout or 0.0) > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        layers.extend(
            [
                nn.Linear(hidden, bottleneck),
                nn.SiLU(),
                nn.Linear(bottleneck, 1),
            ]
        )
        super().__init__(*layers)
        self.scalar_dim = scalar_dim
        self.vector_dim = vector_dim
        self.input_dim = input_dim

    @staticmethod
    def _as_column(log_rho: torch.Tensor) -> torch.Tensor:
        if log_rho.dim() == 1:
            return log_rho.unsqueeze(-1)
        if log_rho.dim() == 2 and log_rho.shape[-1] == 1:
            return log_rho
        raise ValueError("log_rho must have shape [P] or [P, 1]")

    def features(
        self,
        scalar_features: torch.Tensor,
        vector_features: torch.Tensor,
        log_rho: torch.Tensor,
        probe_xyz: torch.Tensor,
    ) -> torch.Tensor:
        if scalar_features.dim() != 2 or scalar_features.shape[-1] != self.scalar_dim:
            raise ValueError(
                "scalar_features must have shape "
                f"[P, {self.scalar_dim}], got {tuple(scalar_features.shape)}"
            )
        if vector_features.dim() != 3:
            raise ValueError("vector_features must have shape [P, 3, C]")
        if vector_features.shape[1] != 3 and vector_features.shape[2] == 3:
            vector_features = vector_features.transpose(1, 2)
        if vector_features.shape[1] != 3 or vector_features.shape[2] != self.vector_dim:
            raise ValueError(
                "vector_features must have shape "
                f"[P, 3, {self.vector_dim}], got {tuple(vector_features.shape)}"
            )
        if not probe_xyz.requires_grad:
            raise RuntimeError(
                "GradientEnhancedColorHead requires probe_xyz.requires_grad=True "
                "when compute_color=True."
            )

        grad_log_rho = torch.autograd.grad(
            outputs=log_rho.sum(),
            inputs=probe_xyz,
            create_graph=False,
            retain_graph=True,
            allow_unused=True,
        )[0]
        if grad_log_rho is None:
            grad_log_rho = torch.zeros_like(probe_xyz)
        grad_log_rho = torch.nan_to_num(
            grad_log_rho.detach(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        grad_norm = torch.linalg.norm(grad_log_rho, dim=-1, keepdim=True)
        grad_unit = grad_log_rho / grad_norm.clamp_min(1.0e-12)

        scalar_detached = scalar_features.detach()
        vector_detached = vector_features.detach()
        vector_norm = torch.linalg.norm(vector_detached, dim=1)
        vector_grad_projection = torch.sum(
            vector_detached * grad_unit.unsqueeze(-1),
            dim=1,
        )

        log_rho_col = self._as_column(log_rho).detach()
        rho = torch.exp(log_rho_col.clamp(min=-20.0, max=7.0))
        rdg_const = float(2.0 * (3.0 * torch.pi ** 2) ** (1.0 / 3.0))
        rdg = (
            BOHR_TO_ANG
            * grad_norm
            / (rdg_const * rho.pow(1.0 / 3.0).clamp_min(1.0e-12))
        )

        return torch.cat(
            [
                scalar_detached,
                vector_norm,
                log_rho_col,
                vector_grad_projection,
                torch.asinh(grad_norm.clamp(max=1.0e6)),
                torch.asinh(rdg.clamp(min=0.0, max=1.0e6)),
            ],
            dim=-1,
        )

    def forward(
        self,
        scalar_features: torch.Tensor,
        vector_features: torch.Tensor,
        log_rho: torch.Tensor,
        probe_xyz: torch.Tensor,
    ) -> torch.Tensor:
        return super().forward(
            self.features(
                scalar_features=scalar_features,
                vector_features=vector_features,
                log_rho=log_rho,
                probe_xyz=probe_xyz,
            )
        ).squeeze(-1)
