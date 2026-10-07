"""QM/MM point-charge electrostatic features used by inference scripts.

The returned quantities match ``patch_qmfield_hdf5_mm_field.py``:

* ``qm_mm_potential``: potential at QM atoms, eV
* ``qm_mm_field``: electric field at QM atoms, eV/Angstrom
"""

from __future__ import annotations

from typing import Any

import numpy as np


KE_EV_ANG = 14.3996


def _empty_result(n_qm: int) -> dict[str, np.ndarray]:
    return {
        "qm_mm_potential": np.zeros((int(n_qm), 1), dtype=np.float32),
        "qm_mm_field": np.zeros((int(n_qm), 3), dtype=np.float32),
    }


def build_mm_field_feature_dict(
    qm_positions: np.ndarray,
    mm_positions: np.ndarray,
    mm_charges: np.ndarray,
    *,
    point_batch: int = 4096,
    mm_batch: int = 8192,
    eps: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Compute MM point-charge potential/field on CPU with chunking."""

    qm = np.asarray(qm_positions, dtype=np.float32).reshape((-1, 3))
    mm = np.asarray(mm_positions, dtype=np.float32).reshape((-1, 3))
    q = np.asarray(mm_charges, dtype=np.float32).reshape((-1,))
    n_qm = int(qm.shape[0])
    if n_qm == 0 or int(mm.shape[0]) == 0:
        return _empty_result(n_qm)

    potential = np.zeros((n_qm, 1), dtype=np.float32)
    field = np.zeros((n_qm, 3), dtype=np.float32)
    p_step = max(1, int(point_batch))
    m_step = max(1, int(mm_batch))
    eps2 = float(eps) * float(eps)

    for p0 in range(0, n_qm, p_step):
        p1 = min(p0 + p_step, n_qm)
        v_chunk = np.zeros((p1 - p0, 1), dtype=np.float64)
        e_chunk = np.zeros((p1 - p0, 3), dtype=np.float64)
        qm_chunk = qm[p0:p1].astype(np.float64, copy=False)
        for m0 in range(0, len(mm), m_step):
            m1 = min(m0 + m_step, len(mm))
            diff = qm_chunk[:, None, :] - mm[m0:m1].astype(np.float64, copy=False)[None, :, :]
            dist2 = np.sum(diff * diff, axis=-1)
            np.maximum(dist2, eps2, out=dist2)
            inv_r = 1.0 / np.sqrt(dist2)
            q_chunk = q[m0:m1].astype(np.float64, copy=False)
            v_chunk += (KE_EV_ANG * q_chunk[None, :] * inv_r).sum(axis=1, keepdims=True)
            inv_r3 = inv_r * inv_r * inv_r
            e_chunk += (KE_EV_ANG * q_chunk[None, :, None] * diff * inv_r3[:, :, None]).sum(axis=1)
        potential[p0:p1] = v_chunk.astype(np.float32, copy=False)
        field[p0:p1] = e_chunk.astype(np.float32, copy=False)

    return {"qm_mm_potential": potential, "qm_mm_field": field}


def build_mm_field_feature_dict_torch(
    qm_positions: np.ndarray,
    mm_positions: np.ndarray,
    mm_charges: np.ndarray,
    *,
    device: str | Any = "cuda:0",
    point_batch: int = 4096,
    mm_batch: int = 8192,
    eps: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Compute MM point-charge potential/field with PyTorch on one GPU."""

    import torch

    qm_np = np.asarray(qm_positions, dtype=np.float32).reshape((-1, 3))
    mm_np = np.asarray(mm_positions, dtype=np.float32).reshape((-1, 3))
    q_np = np.asarray(mm_charges, dtype=np.float32).reshape((-1,))
    n_qm = int(qm_np.shape[0])
    if n_qm == 0 or int(mm_np.shape[0]) == 0:
        return _empty_result(n_qm)

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    qm = torch.as_tensor(qm_np, dtype=torch.float32, device=dev)
    mm = torch.as_tensor(mm_np, dtype=torch.float32, device=dev)
    q = torch.as_tensor(q_np, dtype=torch.float32, device=dev)
    p_step = max(1, int(point_batch))
    m_step = max(1, int(mm_batch))
    eps2 = float(eps) * float(eps)
    v_chunks = []
    e_chunks = []

    with torch.no_grad():
        for qm_chunk in torch.split(qm, p_step, dim=0):
            v_chunk = torch.zeros((qm_chunk.shape[0], 1), dtype=torch.float32, device=dev)
            e_chunk = torch.zeros((qm_chunk.shape[0], 3), dtype=torch.float32, device=dev)
            for mm_chunk, q_chunk in zip(torch.split(mm, m_step, dim=0), torch.split(q, m_step, dim=0)):
                diff = qm_chunk[:, None, :] - mm_chunk[None, :, :]
                dist2 = torch.sum(diff * diff, dim=-1).clamp_min(eps2)
                inv_r = torch.rsqrt(dist2)
                v_chunk += (KE_EV_ANG * q_chunk[None, :] * inv_r).sum(dim=1, keepdim=True)
                inv_r3 = inv_r * inv_r * inv_r
                e_chunk += (KE_EV_ANG * q_chunk[None, :, None] * diff * inv_r3[:, :, None]).sum(dim=1)
            v_chunks.append(v_chunk.detach().cpu())
            e_chunks.append(e_chunk.detach().cpu())

    return {
        "qm_mm_potential": torch.cat(v_chunks, dim=0).numpy().astype(np.float32, copy=False),
        "qm_mm_field": torch.cat(e_chunks, dim=0).numpy().astype(np.float32, copy=False),
    }
