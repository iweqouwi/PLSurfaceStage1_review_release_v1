"""Training losses for QM/MM probe-based electronic-structure prediction.

The training objective is intentionally limited to directly supervised model
outputs:

  * log electron density
  * density-gradient consistency through probe-coordinate autograd
  * soft sign(lambda2) supervision for RDG-vs-sign(lambda2)*rho analysis

Visualization-only quantities such as delta_g_inter are derived at inference
time from predicted density and density gradients.
"""

from __future__ import annotations

from typing import Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class QMFieldMultiTaskLoss(nn.Module):
    """Multi-task loss for density, density gradients and NCI sign prediction."""

    BOHR_TO_ANG = 0.529177249

    def __init__(
        self,
        eps: float = 1e-8,
        huber_delta: float = 1.0,
        alpha_dir: float = 0.1,
        rho_log_min: float = -30.0,
        rho_log_max: float = 6.0,
        log_rho_bound_mode: str = "soft",
        log_rho_bound_tau: float = 1.0,
        log_rho_diff_clip: Optional[float] = 100.0,
        log_rho_diff_clip_mode: str = "hard",
        grad_huber_delta: float = 2.0,
        grad_diff_clip: Optional[float] = 100.0,
        grad_diff_clip_mode: str = "hard",
        lambda2_tanh_tau: float = 0.02,
        sign_nci_focus_weight: float = 1.0,
        sign_background_weight: float = 0.25,
        sign_rdg_focus_max: float = 0.70,
        sign_rho_focus_max: float = 0.12,
        phase1_end: int = 10,
        phase2_end: int = 40,
        w_rho: float = 1.0,
        w_sign: float = None,
        w_color: float = None,
        w_grad: float = 1.0,
        density_exclusion_radii_angs: Optional[Dict[int, float]] = None,
        density_only: bool = False,
    ):
        super().__init__()
        self.eps = float(eps)
        self.huber_delta = float(huber_delta)
        self.alpha_dir = float(alpha_dir)
        self.rho_log_min = float(rho_log_min)
        self.rho_log_max = float(rho_log_max)
        self.log_rho_bound_mode = str(log_rho_bound_mode).lower()
        self.log_rho_bound_tau = float(log_rho_bound_tau)
        self.log_rho_diff_clip = (
            None if log_rho_diff_clip is None else float(log_rho_diff_clip)
        )
        self.log_rho_diff_clip_mode = str(log_rho_diff_clip_mode).lower()
        self.grad_huber_delta = float(grad_huber_delta)
        self.grad_diff_clip = None if grad_diff_clip is None else float(grad_diff_clip)
        self.grad_diff_clip_mode = str(grad_diff_clip_mode).lower()
        self.lambda2_tanh_tau = max(float(lambda2_tanh_tau), float(eps))
        self.sign_nci_focus_weight = float(sign_nci_focus_weight)
        self.sign_background_weight = float(sign_background_weight)
        self.sign_rdg_focus_max = max(float(sign_rdg_focus_max), float(eps))
        self.sign_rho_focus_max = max(float(sign_rho_focus_max), float(eps))
        self.density_only = bool(density_only)
        if self.density_only:
            requested_sign_weights = [
                value for value in (w_sign, w_color) if value is not None
            ]
            if not requested_sign_weights or any(
                float(value) != 0.0 for value in requested_sign_weights
            ):
                raise ValueError(
                    "density_only requires an explicit zero sign/color weight"
                )
            if w_grad is None or float(w_grad) != 0.0:
                raise ValueError(
                    "density_only requires an explicit w_grad=0"
                )
            # These legacy attributes remain for checkpoint compatibility, but
            # are inert in the explicit no-curriculum route.
            self.phase1_end = 0
            self.phase2_end = 0
        else:
            self.phase1_end = int(phase1_end)
            self.phase2_end = int(phase2_end)
            if self.phase1_end < 0:
                raise ValueError("phase1_end must be non-negative epoch index")
            if self.phase2_end < self.phase1_end:
                raise ValueError("phase2_end must be greater than or equal to phase1_end")
        self.w_rho = float(1.0 if w_rho is None else w_rho)
        if w_sign is None:
            w_sign = w_color
        self.w_sign = float(0.0 if w_sign is None else w_sign)
        # Compatibility alias for Trainer scheduling code and older logs.
        self.w_color = self.w_sign
        self.w_grad = float(1.0 if w_grad is None else w_grad)
        raw_exclusions = dict(density_exclusion_radii_angs or {})
        self.density_exclusion_radii_angs = {}
        for atomic_number, radius in raw_exclusions.items():
            z = int(atomic_number)
            radius_angs = float(radius)
            if z <= 0 or radius_angs <= 0.0:
                raise ValueError(
                    "density_exclusion_radii_angs requires positive atomic "
                    "numbers and radii"
                )
            self.density_exclusion_radii_angs[z] = radius_angs

    def density_valid_mask(
        self,
        target_rho: torch.Tensor,
        input_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Return label-valid probes after configured near-core exclusions.

        Exclusions use absolute Angstrom radii around any matching QM atom.
        They affect supervision and validation scoring only; the model still
        predicts every probe.  This keeps an all-electron iodine deployment
        correction from being fitted back to its 25-electron ECP label.
        """
        valid = torch.isfinite(target_rho) & (target_rho > 1e-12)
        if not self.density_exclusion_radii_angs or input_dict is None:
            return valid
        required = ("nodes", "atom_xyz", "probe_xyz", "num_nodes")
        if any(key not in input_dict for key in required):
            missing = [key for key in required if key not in input_dict]
            raise ValueError(
                "density near-core exclusions require input fields: "
                + ", ".join(missing)
            )

        nodes = input_dict["nodes"]
        atom_xyz = input_dict["atom_xyz"]
        probe_xyz = input_dict["probe_xyz"]
        num_nodes = input_dict["num_nodes"]
        squeeze_batch = target_rho.ndim == 1
        if squeeze_batch:
            nodes = nodes.unsqueeze(0) if nodes.ndim == 1 else nodes
            atom_xyz = atom_xyz.unsqueeze(0) if atom_xyz.ndim == 2 else atom_xyz
            probe_xyz = probe_xyz.unsqueeze(0) if probe_xyz.ndim == 2 else probe_xyz
            num_nodes = num_nodes.reshape(1)
            valid = valid.unsqueeze(0)
        if nodes.ndim != 2 or atom_xyz.ndim != 3 or probe_xyz.ndim != 3:
            raise ValueError(
                "density near-core exclusions expect batched nodes/atom_xyz/probe_xyz"
            )
        if valid.shape != probe_xyz.shape[:2]:
            raise ValueError(
                "density near-core exclusion target/probe shapes do not match: "
                f"{tuple(valid.shape)} vs {tuple(probe_xyz.shape[:2])}"
            )

        # The mask is label metadata.  Keeping its distance calculation out of
        # autograd avoids creating the probe-coordinate derivative graph that
        # density-only fine-tuning explicitly disables.
        with torch.no_grad():
            atom_slots = torch.arange(nodes.shape[1], device=nodes.device)
            real_atoms = atom_slots.unsqueeze(0) < num_nodes.reshape(-1, 1)
            excluded = torch.zeros_like(valid)
            for atomic_number, radius_angs in self.density_exclusion_radii_angs.items():
                selected_atoms = real_atoms & (nodes == atomic_number)
                if not bool(selected_atoms.any()):
                    continue
                delta = probe_xyz.unsqueeze(-2) - atom_xyz.unsqueeze(-3)
                within = (delta.square().sum(dim=-1) < radius_angs**2) & selected_atoms.unsqueeze(1)
                excluded |= within.any(dim=-1)
            valid &= ~excluded
        return valid.squeeze(0) if squeeze_batch else valid

    def bound_log_rho(self, pred_log_rho: torch.Tensor) -> torch.Tensor:
        """Return the bounded log-density expression used by physical metrics."""
        mode = self.log_rho_bound_mode
        if mode in ("none", "identity", "off"):
            return pred_log_rho
        if mode in ("hard", "clamp"):
            return torch.clamp(pred_log_rho, min=self.rho_log_min, max=self.rho_log_max)
        if mode not in ("soft", "tanh"):
            raise ValueError(f"unknown log_rho_bound_mode='{self.log_rho_bound_mode}'")

        lo = float(self.rho_log_min)
        hi = float(self.rho_log_max)
        if hi <= lo:
            raise ValueError(f"rho_log_max ({hi}) must be greater than rho_log_min ({lo})")
        tau = max(float(self.log_rho_bound_tau), float(self.eps))
        # Do not evaluate the algebraically compact expression
        #
        #   lo + tau*softplus((x-lo)/tau)
        #      - tau*softplus((x-hi)/tau)
        #
        # directly.  For a pathological raw log-density such as x=1e8, its
        # last two terms are both about 1e8 in FP32.  Their subtraction loses
        # the intended ``hi-lo`` difference and can return 8, 16, ... instead
        # of ``hi``.  Exponentiation then turns a single probe into a global
        # NMAPE outlier (for example exp(16) = 8,886,111).
        #
        # Compose a stable smooth upper bound and smooth lower bound instead.
        # Both forms avoid subtracting two large, nearly equal tensors:
        #
        #   soft_min(x, hi) = hi - tau*softplus((hi-x)/tau)
        #   soft_max(y, lo) = lo + tau*softplus((y-lo)/tau)
        #
        # In the physically relevant interior this is the identity up to the
        # requested soft transition, while arbitrarily large finite inputs
        # remain bounded in the input dtype.
        upper_bounded = hi - tau * F.softplus((hi - pred_log_rho) / tau)
        return lo + tau * F.softplus((upper_bounded - lo) / tau)

    @staticmethod
    def _finite_diff_clamp(
        value: torch.Tensor,
        min_value: float,
        max_value: float,
        mode: str,
    ) -> torch.Tensor:
        value = torch.where(torch.isfinite(value), value, torch.zeros_like(value))
        clamped = value.clamp(min=min_value, max=max_value)
        mode = str(mode).lower()
        if mode in ("straight_through", "straight-through", "st"):
            return clamped.detach() + (value - value.detach())
        if mode in ("hard", "clamp", "zero_outside"):
            return clamped
        raise ValueError(f"unknown diff clip mode='{mode}'")

    @staticmethod
    def _huber_from_diff(diff: torch.Tensor, delta: float) -> torch.Tensor:
        abs_diff = diff.abs()
        quadratic = abs_diff.clamp(max=delta)
        linear = abs_diff - quadratic
        return 0.5 * quadratic.pow(2) + delta * linear

    @staticmethod
    def _phase_weight(step: int, start: int, end: int) -> float:
        if step < start:
            return 0.0
        if step >= end:
            return 1.0
        return (step - start) / max(end - start, 1)

    def forward(
        self,
        pred_log_rho: torch.Tensor,
        pred_color: Optional[torch.Tensor],
        target_rho: torch.Tensor,
        target_lambda2: Optional[torch.Tensor] = None,
        pred_grad: Optional[torch.Tensor] = None,
        target_grad: Optional[torch.Tensor] = None,
        input_dict: Optional[Dict[str, torch.Tensor]] = None,
        model_output: Optional[Dict[str, torch.Tensor]] = None,
        epoch: int = 0,
        as_dict: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        del pred_color
        pred_log_rho_raw = pred_log_rho
        target_rho = target_rho.view_as(pred_log_rho_raw)
        pred_log_rho_bounded = self.bound_log_rho(pred_log_rho_raw)

        label_valid_mask = torch.isfinite(target_rho) & (target_rho > 1e-12)
        valid_mask = self.density_valid_mask(target_rho, input_dict)
        density_excluded = (label_valid_mask & (~valid_mask)).float().sum()
        region_id = input_dict.get("probe_region_id") if input_dict is not None else None
        density_weights = self._density_weights(target_rho, valid_mask, region_id)
        if input_dict is not None and "probe_supervision_weight" in input_dict:
            supervision_weight = input_dict["probe_supervision_weight"].view_as(target_rho)
            supervision_weight = torch.nan_to_num(
                supervision_weight,
                nan=1.0,
                posinf=1.0,
                neginf=1.0,
            ).clamp_min(0.0)
            density_weights = density_weights * supervision_weight

        loss_rho = self._loss_density(
            pred_log_rho_raw,
            target_rho,
            valid_mask,
            density_weights,
        )

        if self.density_only:
            if pred_grad is not None:
                raise RuntimeError(
                    "density_only loss must not receive probe-coordinate derivatives"
                )
            total = self.w_rho * loss_rho
            if as_dict:
                return {
                    "loss": total,
                    "loss_rho": loss_rho.detach(),
                    "w_rho": pred_log_rho_raw.new_tensor(self.w_rho),
                    "n_density": valid_mask.float().sum().detach(),
                    "n_density_excluded": density_excluded.detach(),
                }
            return total

        phase_epoch = int(epoch)
        w_grad_phase = self._phase_weight(phase_epoch, self.phase1_end, self.phase2_end)
        w_color_phase = self._phase_weight(phase_epoch, self.phase1_end, self.phase2_end)

        grad_mask = valid_mask
        if input_dict is not None and "probe_grad_mask" in input_dict:
            grad_mask = grad_mask & input_dict["probe_grad_mask"].bool()
        if target_grad is not None:
            grad_mask = grad_mask & torch.isfinite(target_grad).all(dim=-1)
        n_grad = grad_mask.float().sum().clamp(min=1.0)

        hessian_mask = valid_mask
        if input_dict is not None and "probe_hessian_mask" in input_dict:
            hessian_mask = hessian_mask & input_dict["probe_hessian_mask"].bool()
        if target_lambda2 is not None:
            target_lambda2 = target_lambda2.view_as(pred_log_rho_bounded)
            hessian_mask = hessian_mask & torch.isfinite(target_lambda2)
        n_hessian = hessian_mask.float().sum().clamp(min=1.0)

        loss_sign = pred_log_rho_raw.new_tensor(0.0)
        if (
            self.w_sign > 0
            and w_color_phase > 0
            and target_lambda2 is not None
            and hessian_mask.any()
        ):
            sign_logit = (
                model_output.get("sign_logit")
                if isinstance(model_output, dict)
                else None
            )
            if sign_logit is None:
                raise ValueError("sign loss requires model_output['sign_logit']")
            loss_sign = self._loss_sign_soft_label(
                sign_logit,
                target_lambda2,
                target_rho,
                hessian_mask,
                input_dict,
            )

        loss_grad = pred_log_rho_raw.new_tensor(0.0)
        if (
            self.w_grad > 0
            and w_grad_phase > 0
            and pred_grad is not None
            and target_grad is not None
            and grad_mask.any()
        ):
            loss_grad = self._loss_gradient(
                pred_grad,
                target_grad,
                target_rho,
                grad_mask,
                n_grad,
            )

        actual_w_rho = self.w_rho
        actual_w_sign = self.w_sign * w_color_phase if loss_sign.requires_grad else 0.0
        actual_w_grad = self.w_grad * w_grad_phase if loss_grad.requires_grad else 0.0
        total = (
            actual_w_rho * loss_rho
            + actual_w_sign * loss_sign
            + actual_w_grad * loss_grad
        )

        if as_dict:
            return {
                "loss": total,
                "loss_rho": loss_rho.detach(),
                "loss_sign": loss_sign.detach(),
                "loss_grad": loss_grad.detach(),
                "w_rho": pred_log_rho_raw.new_tensor(actual_w_rho),
                "w_sign": pred_log_rho_raw.new_tensor(actual_w_sign),
                "w_grad": pred_log_rho_raw.new_tensor(actual_w_grad),
                "n_grad": n_grad.detach(),
                "n_hessian": n_hessian.detach(),
                "n_density": valid_mask.float().sum().detach(),
                "n_density_excluded": density_excluded.detach(),
            }
        return total

    def _loss_density(
        self,
        pred_log_rho: torch.Tensor,
        target_rho: torch.Tensor,
        valid_mask: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        log_target = torch.log(target_rho.abs().clamp(min=self.eps))
        diff = pred_log_rho - log_target
        if self.log_rho_diff_clip is not None and self.log_rho_diff_clip > 0:
            clip = float(self.log_rho_diff_clip)
            diff = torch.nan_to_num(diff, nan=0.0, posinf=clip, neginf=-clip)
            diff = self._finite_diff_clamp(
                diff,
                -clip,
                clip,
                self.log_rho_diff_clip_mode,
            )
        else:
            finfo = torch.finfo(diff.dtype)
            fill = finfo.max / 16.0
            diff = torch.nan_to_num(diff, nan=0.0, posinf=fill, neginf=-fill)

        delta = max(float(self.huber_delta), float(self.eps))
        huber_elem = self._huber_from_diff(diff, delta)
        weighted = huber_elem * valid_mask.float() * weights
        denom = (valid_mask.float() * weights).sum().clamp(min=1.0)
        return weighted.sum() / denom

    def _density_weights(
        self,
        target_rho: torch.Tensor,
        valid_mask: torch.Tensor,
        region_id: Optional[torch.Tensor],
    ) -> torch.Tensor:
        with torch.no_grad():
            weights = torch.ones_like(target_rho)
            if valid_mask.any():
                log10_rho = torch.log10(target_rho.clamp(min=self.eps))
                boundaries = torch.tensor(
                    [-4.0, -3.0, -2.0, -1.3, -1.0, -0.5, 0.0],
                    device=target_rho.device,
                    dtype=target_rho.dtype,
                )
                bins = torch.bucketize(log10_rho, boundaries)
                bin_weights = torch.ones_like(target_rho)
                for bin_id in torch.unique(bins[valid_mask]):
                    mask = valid_mask & (bins == bin_id)
                    count = mask.float().sum()
                    if count > 0:
                        bin_weights = torch.where(mask, count.rsqrt(), bin_weights)
                weights = weights * bin_weights

                if region_id is not None:
                    region = region_id.to(device=target_rho.device)
                    region_weights = torch.ones_like(target_rho)
                    for rid in torch.unique(region[valid_mask]):
                        mask = valid_mask & (region == rid)
                        count = mask.float().sum()
                        if count > 0:
                            region_weights = torch.where(mask, count.rsqrt(), region_weights)
                    weights = weights * region_weights

                mean_w = weights[valid_mask].mean().clamp(min=self.eps)
                weights = weights / mean_w
            return weights.detach()

    def _loss_sign_soft_label(
        self,
        sign_logit: torch.Tensor,
        target_lambda2: torch.Tensor,
        target_rho: torch.Tensor,
        valid_mask: torch.Tensor,
        input_dict: Optional[Dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        if sign_logit.dim() == target_lambda2.dim() + 1 and sign_logit.shape[-1] == 1:
            sign_logit = sign_logit.squeeze(-1)
        if sign_logit.shape != target_lambda2.shape:
            raise ValueError("sign_logit must have shape [B, P]")
        finite_logits = torch.isfinite(sign_logit)
        valid = (
            valid_mask
            & finite_logits
            & torch.isfinite(target_lambda2)
            & torch.isfinite(target_rho)
        )
        if not bool(valid.any().item()):
            return sign_logit.new_tensor(0.0)

        soft_sign = torch.tanh(target_lambda2 / self.lambda2_tanh_tau)
        target_prob = (soft_sign + 1.0) * 0.5
        loss_elem = F.binary_cross_entropy_with_logits(
            sign_logit.float(),
            target_prob.float(),
            reduction="none",
        )
        weights = self._sign_dynamic_weights(target_rho, valid, input_dict)
        weighted = loss_elem * valid.float() * weights
        denom = (valid.float() * weights).sum().clamp(min=1.0)
        return (weighted.sum() / denom).to(dtype=sign_logit.dtype)

    def _sign_dynamic_weights(
        self,
        target_rho: torch.Tensor,
        valid_mask: torch.Tensor,
        input_dict: Optional[Dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        with torch.no_grad():
            bg = float(self.sign_background_weight)
            fg = float(self.sign_nci_focus_weight)
            focus = torch.zeros_like(target_rho, dtype=target_rho.dtype)

            if input_dict is not None:
                region_id = input_dict.get("probe_region_id")
                if isinstance(region_id, torch.Tensor):
                    region = region_id.to(device=target_rho.device)
                    # region_id=2 is contact_nci in the QMField sampler.
                    focus = torch.maximum(focus, (region == 2).to(dtype=target_rho.dtype))

                rdg = input_dict.get("probe_rdg")
                rdg_mask = input_dict.get("probe_rdg_mask")
                if isinstance(rdg, torch.Tensor):
                    rdg = rdg.to(device=target_rho.device, dtype=target_rho.dtype)
                    finite_rdg = torch.isfinite(rdg)
                    if isinstance(rdg_mask, torch.Tensor):
                        finite_rdg = finite_rdg & rdg_mask.to(device=target_rho.device).bool()
                    rdg_score = ((self.sign_rdg_focus_max - rdg) / self.sign_rdg_focus_max).clamp(0.0, 1.0)
                    rho_score = (
                        (self.sign_rho_focus_max - target_rho.abs())
                        / self.sign_rho_focus_max
                    ).clamp(0.0, 1.0)
                    nci_score = torch.where(
                        finite_rdg,
                        rdg_score * rho_score,
                        torch.zeros_like(focus),
                    )
                    focus = torch.maximum(focus, nci_score)

            weights = bg + (fg - bg) * focus.clamp(0.0, 1.0)
            return torch.where(valid_mask, weights, torch.zeros_like(weights)).detach()

    def _loss_gradient(
        self,
        pred_grad: torch.Tensor,
        target_grad: torch.Tensor,
        target_rho: torch.Tensor,
        valid_mask: torch.Tensor,
        n_valid: torch.Tensor,
    ) -> torch.Tensor:
        rho_expanded = target_rho.abs().clamp(min=self.eps).unsqueeze(-1)
        target_rel_grad = target_grad / rho_expanded / self.BOHR_TO_ANG
        finite_vec = torch.isfinite(pred_grad).all(dim=-1) & torch.isfinite(target_rel_grad).all(dim=-1)
        valid_mask = valid_mask & finite_vec
        n_valid = valid_mask.float().sum().clamp(min=1.0)

        diff = pred_grad - target_rel_grad
        if self.grad_diff_clip is not None and self.grad_diff_clip > 0:
            clip = float(self.grad_diff_clip)
            diff = torch.nan_to_num(diff, nan=0.0, posinf=clip, neginf=-clip)
            diff = self._finite_diff_clamp(diff, -clip, clip, self.grad_diff_clip_mode)
        else:
            finfo = torch.finfo(diff.dtype)
            fill = finfo.max / 16.0
            diff = torch.nan_to_num(diff, nan=0.0, posinf=fill, neginf=-fill)

        delta = max(float(self.grad_huber_delta), float(self.eps))
        huber_elem = self._huber_from_diff(diff, delta)
        loss_mag = (huber_elem.sum(dim=-1) * valid_mask.float()).sum() / n_valid

        loss_dir = torch.zeros_like(loss_mag)
        if self.alpha_dir > 0:
            pred_grad_dir = pred_grad
            target_rel_grad_dir = target_rel_grad
            if self.grad_diff_clip is not None and self.grad_diff_clip > 0:
                clip = float(self.grad_diff_clip)
                pred_grad_dir = torch.nan_to_num(
                    pred_grad_dir,
                    nan=0.0,
                    posinf=clip,
                    neginf=-clip,
                )
                target_rel_grad_dir = torch.nan_to_num(
                    target_rel_grad_dir,
                    nan=0.0,
                    posinf=clip,
                    neginf=-clip,
                )
                pred_grad_dir = self._finite_diff_clamp(
                    pred_grad_dir,
                    -clip,
                    clip,
                    self.grad_diff_clip_mode,
                )
                target_rel_grad_dir = self._finite_diff_clamp(
                    target_rel_grad_dir,
                    -clip,
                    clip,
                    self.grad_diff_clip_mode,
                )
            cos_sim = F.cosine_similarity(
                pred_grad_dir,
                target_rel_grad_dir,
                dim=-1,
                eps=1e-8,
            )
            cos_sim = torch.nan_to_num(cos_sim, nan=0.0, posinf=1.0, neginf=-1.0)
            cos_sim = cos_sim.clamp(min=-1.0, max=1.0)
            rho_max = target_rho.abs().amax(dim=-1, keepdim=True) + self.eps
            weights = target_rho.abs() / rho_max
            loss_dir = (weights * (1.0 - cos_sim) * valid_mask.float()).sum() / n_valid

        return loss_mag + self.alpha_dir * loss_dir

    def __repr__(self) -> str:
        if self.density_only:
            return (
                f"{self.__class__.__name__}("
                f"density_only=True, eps={self.eps}, huber_delta={self.huber_delta}, "
                f"rho_log_min={self.rho_log_min}, rho_log_max={self.rho_log_max}, "
                f"log_rho_bound_mode='{self.log_rho_bound_mode}', "
                f"density_exclusion_radii_angs={self.density_exclusion_radii_angs})"
            )
        return (
            f"{self.__class__.__name__}(\n"
            f"  eps={self.eps}, huber_delta={self.huber_delta}, alpha_dir={self.alpha_dir},\n"
            f"  rho_log_min={self.rho_log_min}, rho_log_max={self.rho_log_max}, "
            f"log_rho_bound_mode='{self.log_rho_bound_mode}', "
            f"log_rho_bound_tau={self.log_rho_bound_tau},\n"
            f"  log_rho_diff_clip={self.log_rho_diff_clip}, "
            f"log_rho_diff_clip_mode='{self.log_rho_diff_clip_mode}', "
            f"grad_huber_delta={self.grad_huber_delta}, "
            f"grad_diff_clip={self.grad_diff_clip}, "
            f"grad_diff_clip_mode='{self.grad_diff_clip_mode}',\n"
            f"  lambda2_tanh_tau={self.lambda2_tanh_tau}, "
            f"sign_nci_focus_weight={self.sign_nci_focus_weight}, "
            f"sign_background_weight={self.sign_background_weight},\n"
            f"  sign_rdg_focus_max={self.sign_rdg_focus_max}, "
            f"sign_rho_focus_max={self.sign_rho_focus_max},\n"
            f"  phase1_end_epoch={self.phase1_end}, phase2_end_epoch={self.phase2_end}, "
            f"w_rho={self.w_rho}, w_sign={self.w_sign}, w_grad={self.w_grad},\n"
            f"  density_exclusion_radii_angs={self.density_exclusion_radii_angs},\n"
            f")"
        )
