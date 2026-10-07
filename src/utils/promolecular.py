"""Promolecular STO fields and derived multi-fragment IGMH descriptors."""

from __future__ import annotations

from pathlib import Path

import h5py
import torch
from torch import nn


class ProMolecularField(nn.Module):
    """Evaluate free-atom STO density and density gradients on probe points.

    Coordinates are provided in Angstrom. Returned densities and gradients use
    atomic units: e/Bohr^3 and e/Bohr^4.
    """

    BOHR_TO_ANG = 0.529177249

    def __init__(
        self,
        sto_h5_path: str | Path,
        max_elements: int = 103,
        max_nsto: int = 10,
        eps: float = 1e-30,
    ):
        super().__init__()
        self.eps = float(eps)
        self.max_nsto = int(max_nsto)

        coeffs_all = torch.zeros(max_elements + 1, max_nsto, dtype=torch.float32)
        exps_all = torch.zeros(max_elements + 1, max_nsto, dtype=torch.float32)
        cutoff_sq_all = torch.zeros(max_elements + 1, dtype=torch.float32)

        with h5py.File(str(sto_h5_path), "r") as hf:
            for key in hf.keys():
                if not key.startswith("element_"):
                    continue
                atomic_number = int(key.split("_")[1])
                if atomic_number > max_elements:
                    continue
                grp = hf[key]
                nsto = int(grp.attrs["nSTO"])
                cutoff_bohr = float(grp.attrs["cutoff_bohr"])
                coeffs_all[atomic_number, :nsto] = torch.as_tensor(
                    grp["coefficients"][()],
                    dtype=torch.float32,
                )
                exps_all[atomic_number, :nsto] = torch.as_tensor(
                    grp["exponents"][()],
                    dtype=torch.float32,
                )
                cutoff_sq_all[atomic_number] = cutoff_bohr**2

        self.register_buffer("coeffs", coeffs_all)
        self.register_buffer("exps", exps_all)
        self.register_buffer("cutoff_sq", cutoff_sq_all)

    @torch.no_grad()
    def forward(
        self,
        probe_xyz: torch.Tensor,
        atom_xyz: torch.Tensor,
        atom_z: torch.Tensor,
        fragment_mask: torch.Tensor,
        num_nodes: torch.Tensor,
        num_probes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del fragment_mask
        batch_size, p_max = probe_xyz.shape[:2]
        n_max = atom_xyz.shape[1]
        device = probe_xyz.device
        dtype = probe_xyz.dtype

        rho_pro = torch.zeros(batch_size, p_max, device=device, dtype=dtype)
        grad_pro = torch.zeros(batch_size, p_max, 3, device=device, dtype=dtype)
        rho_atom = torch.zeros(batch_size, p_max, n_max, device=device, dtype=dtype)
        grad_atom = torch.zeros(batch_size, p_max, n_max, 3, device=device, dtype=dtype)

        for b in range(batch_size):
            n_atoms = int(num_nodes[b].item())
            n_probe = int(num_probes[b].item())
            if n_atoms == 0 or n_probe == 0:
                continue

            atoms_b = atom_xyz[b, :n_atoms] / self.BOHR_TO_ANG
            probes_b = probe_xyz[b, :n_probe] / self.BOHR_TO_ANG
            z_b = atom_z[b, :n_atoms].long()

            dr = probes_b[:, None, :] - atoms_b[None, :, :]
            r2 = (dr * dr).sum(dim=-1)
            r = torch.sqrt(r2.clamp(min=self.eps))

            coeff = self.coeffs[z_b]
            exponent = self.exps[z_b]
            cutoff_sq = self.cutoff_sq[z_b]
            radial_mask = (r2 < cutoff_sq[None, :]).float()

            exp_terms = torch.exp(-exponent[None, :, :] * r[:, :, None])
            rho_a = (coeff[None, :, :] * exp_terms).sum(dim=-1) * radial_mask

            safe_r = torch.where(r > 1e-20, r, torch.ones_like(r))
            r_nonzero = r > 1e-20
            grad_radial = (
                coeff[None, :, :] * exponent[None, :, :] * exp_terms
            ).sum(dim=-1)
            grad_radial = torch.where(
                r_nonzero,
                grad_radial / safe_r,
                torch.zeros_like(grad_radial),
            )
            grad_radial = grad_radial * radial_mask
            grad_a = -grad_radial[:, :, None] * dr

            rho_pro[b, :n_probe] = rho_a.sum(dim=1)
            grad_pro[b, :n_probe] = grad_a.sum(dim=1)
            rho_atom[b, :n_probe, :n_atoms] = rho_a
            grad_atom[b, :n_probe, :n_atoms, :] = grad_a

        return rho_pro, grad_pro, rho_atom, grad_atom


def multi_component_delta_g_from_promol(
    rho_real: torch.Tensor,
    grad_real: torch.Tensor,
    rho_pro: torch.Tensor,
    grad_pro: torch.Tensor,
    rho_atom: torch.Tensor,
    grad_atom: torch.Tensor,
    component_id: torch.Tensor,
    num_nodes: torch.Tensor,
    num_probes: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Derive multi-component delta_g_inter from real and promolecular fields."""
    pieces = []
    batch_size, p_max = rho_real.shape
    for b in range(batch_size):
        n_probe = int(num_probes[b].item())
        n_atoms = int(num_nodes[b].item())
        dg_full = torch.zeros(p_max, dtype=rho_real.dtype, device=rho_real.device)
        if n_probe == 0 or n_atoms == 0:
            pieces.append(dg_full)
            continue

        comps = torch.unique(component_id[b, :n_atoms])
        comps = comps[comps >= 0]
        if comps.numel() < 2:
            pieces.append(dg_full)
            continue

        rho_b = rho_real[b, :n_probe]
        grad_b = grad_real[b, :n_probe]
        rho_pro_b = rho_pro[b, :n_probe]
        grad_pro_b = grad_pro[b, :n_probe]
        safe_rho_pro = rho_pro_b.clamp(min=float(eps))
        rho_ratio = rho_b / safe_rho_pro

        grad_inter = torch.zeros(n_probe, 3, dtype=rho_real.dtype, device=rho_real.device)
        igm_norm_inter = torch.zeros(n_probe, dtype=rho_real.dtype, device=rho_real.device)

        for comp in comps:
            atom_mask = component_id[b, :n_atoms] == comp
            rho_frag = rho_atom[b, :n_probe, :n_atoms][:, atom_mask].sum(dim=1)
            grad_frag_free = grad_atom[b, :n_probe, :n_atoms, :][:, atom_mask, :].sum(dim=1)
            h_frag = rho_frag / safe_rho_pro
            grad_frag = (
                h_frag.unsqueeze(-1) * grad_b
                - rho_ratio.unsqueeze(-1) * grad_frag_free
                + (rho_ratio * h_frag).unsqueeze(-1) * grad_pro_b
            )
            grad_inter = grad_inter + grad_frag
            igm_norm_inter = igm_norm_inter + torch.norm(grad_frag, dim=-1)

        dg = (igm_norm_inter - torch.norm(grad_inter, dim=-1)).clamp(min=0.0)
        dg = dg * (rho_pro_b > float(eps)).float()
        dg_full[:n_probe] = dg
        pieces.append(dg_full)

    return torch.stack(pieces, dim=0)


def compute_multi_component_delta_g(
    promol: ProMolecularField,
    rho_real: torch.Tensor,
    grad_real: torch.Tensor,
    batch: dict[str, torch.Tensor],
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute delta_g_inter for a collated model batch."""
    rho_pro, grad_pro, rho_atom, grad_atom = promol(
        batch["probe_xyz"],
        batch["atom_xyz"],
        batch["nodes"],
        batch["fragment_mask"],
        batch["num_nodes"],
        batch["num_probes"],
    )
    return multi_component_delta_g_from_promol(
        rho_real=rho_real,
        grad_real=grad_real,
        rho_pro=rho_pro,
        grad_pro=grad_pro,
        rho_atom=rho_atom,
        grad_atom=grad_atom,
        component_id=batch["fragment_mask"],
        num_nodes=batch["num_nodes"],
        num_probes=batch["num_probes"],
        eps=eps,
    )
