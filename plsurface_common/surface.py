"""Contact-surface utilities aligned with QM_EHIGN IGMH prescreening.

These functions are used by offline preprocessing. The training Dataset should
read the final edge_point_feat tensors and should not call grid/surface search.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


BOHR_TO_ANGS = 0.529177210903
ANGS_TO_BOHR = 1.0 / BOHR_TO_ANGS

VDW_RADII_ANGS = {
    1: 1.20, 2: 1.40, 3: 1.82, 4: 1.53, 5: 1.92,
    6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 10: 1.54,
    11: 2.27, 12: 1.73, 13: 1.84, 14: 2.10, 15: 1.80,
    16: 1.80, 17: 1.75, 18: 1.88, 19: 2.75, 20: 2.31,
    26: 2.04, 29: 1.40, 30: 1.39, 33: 1.85, 34: 1.90,
    35: 1.85, 36: 2.02, 53: 1.98,
}
DEFAULT_VDW_ANGS = 2.0


def get_vdw_radius_angs(z: int) -> float:
    return float(VDW_RADII_ANGS.get(int(z), DEFAULT_VDW_ANGS))


def setup_grid(atom_coords_bohr: np.ndarray, grid_spacing: float = 0.20,
               aug3d: float = 2.0) -> Dict:
    """Build the same axis-aligned structured grid style used by IGMH."""
    coord_min = atom_coords_bohr.min(axis=0)
    coord_max = atom_coords_bohr.max(axis=0)
    origin = coord_min - aug3d
    box_max = coord_max + aug3d
    box_size = box_max - origin
    nx = int(np.ceil(box_size[0] / grid_spacing)) + 1
    ny = int(np.ceil(box_size[1] / grid_spacing)) + 1
    nz = int(np.ceil(box_size[2] / grid_spacing)) + 1
    return {
        "origin": origin.astype(np.float64),
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "grid_spacing": float(grid_spacing),
        "n_total": int(nx * ny * nz),
    }


def generate_grid_points(grid_info: Dict) -> np.ndarray:
    """Materialize a full grid. Avoid this for large systems in parallel runs."""
    origin = grid_info["origin"]
    nx, ny, nz = grid_info["nx"], grid_info["ny"], grid_info["nz"]
    dx = grid_info["grid_spacing"]
    ix = np.arange(nx)
    iy = np.arange(ny)
    iz = np.arange(nz)
    gx, gy, gz = np.meshgrid(ix, iy, iz, indexing="ij")
    return np.column_stack([
        (origin[0] + gx * dx).ravel(),
        (origin[1] + gy * dx).ravel(),
        (origin[2] + gz * dx).ravel(),
    ]).astype(np.float32)


def grid_points_from_mask(grid_info: Dict, flat_mask: np.ndarray) -> np.ndarray:
    """Materialize only selected structured-grid points from a flat C-order mask."""
    idx = np.flatnonzero(flat_mask)
    if len(idx) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    origin = np.asarray(grid_info["origin"], dtype=np.float64)
    ny, nz = int(grid_info["ny"]), int(grid_info["nz"])
    dx = float(grid_info["grid_spacing"])
    ix = idx // (ny * nz)
    rem = idx - ix * ny * nz
    iy = rem // nz
    iz = rem - iy * nz
    return np.column_stack([
        origin[0] + ix * dx,
        origin[1] + iy * dx,
        origin[2] + iz * dx,
    ]).astype(np.float32)


def _near_fragment_mask(points_bohr: np.ndarray, atom_coords_bohr: np.ndarray,
                        atom_z: np.ndarray, indices: np.ndarray,
                        igm_vdwscl: float) -> np.ndarray:
    mask = np.zeros(points_bohr.shape[0], dtype=bool)
    if len(indices) == 0:
        return mask
    for idx in indices:
        radius_bohr = igm_vdwscl * get_vdw_radius_angs(int(atom_z[idx])) * ANGS_TO_BOHR
        diff = points_bohr - atom_coords_bohr[idx]
        mask |= np.sum(diff * diff, axis=1) < radius_bohr * radius_bohr
    return mask


def prescreen_grid(points_bohr: np.ndarray, atom_coords_bohr: np.ndarray,
                   atom_z: np.ndarray, ligand_indices: np.ndarray,
                   pocket_indices: np.ndarray,
                   igm_vdwscl: float = 1.5) -> np.ndarray:
    """Return points inside both ligand and pocket vdW-union regions."""
    near_lig = _near_fragment_mask(
        points_bohr, atom_coords_bohr, atom_z, ligand_indices, igm_vdwscl)
    near_poc = _near_fragment_mask(
        points_bohr, atom_coords_bohr, atom_z, pocket_indices, igm_vdwscl)
    return near_lig & near_poc


def prescreen_grid_structured(grid_info: Dict, atom_coords_bohr: np.ndarray,
                              atom_z: np.ndarray, ligand_indices: np.ndarray,
                              pocket_indices: np.ndarray,
                              igm_vdwscl: float = 1.5) -> np.ndarray:
    """Efficient structured-grid version matching QM_EHIGN prescreen logic.

    It marks only local blocks around each atom instead of measuring every grid
    point against every atom, which is necessary for full MISATO preprocessing.
    """
    nx, ny, nz = int(grid_info["nx"]), int(grid_info["ny"]), int(grid_info["nz"])
    origin = np.asarray(grid_info["origin"], dtype=np.float64)
    dx = float(grid_info["grid_spacing"])
    near_masks = []
    for frag_indices in (ligand_indices, pocket_indices):
        near = np.zeros((nx, ny, nz), dtype=bool)
        for a_idx in frag_indices:
            cutoff = igm_vdwscl * get_vdw_radius_angs(int(atom_z[a_idx])) * ANGS_TO_BOHR
            cutoff_sq = cutoff * cutoff
            atom_pos = atom_coords_bohr[a_idx]
            ix_lo = max(0, int(np.floor((atom_pos[0] - cutoff - origin[0]) / dx)))
            ix_hi = min(nx - 1, int(np.ceil((atom_pos[0] + cutoff - origin[0]) / dx)))
            iy_lo = max(0, int(np.floor((atom_pos[1] - cutoff - origin[1]) / dx)))
            iy_hi = min(ny - 1, int(np.ceil((atom_pos[1] + cutoff - origin[1]) / dx)))
            iz_lo = max(0, int(np.floor((atom_pos[2] - cutoff - origin[2]) / dx)))
            iz_hi = min(nz - 1, int(np.ceil((atom_pos[2] + cutoff - origin[2]) / dx)))
            if ix_lo > ix_hi or iy_lo > iy_hi or iz_lo > iz_hi:
                continue
            ix = np.arange(ix_lo, ix_hi + 1)
            iy = np.arange(iy_lo, iy_hi + 1)
            iz = np.arange(iz_lo, iz_hi + 1)
            gx, gy, gz = np.meshgrid(ix, iy, iz, indexing="ij")
            drx = origin[0] + gx * dx - atom_pos[0]
            dry = origin[1] + gy * dx - atom_pos[1]
            drz = origin[2] + gz * dx - atom_pos[2]
            within = drx * drx + dry * dry + drz * drz < cutoff_sq
            near[ix_lo:ix_hi + 1, iy_lo:iy_hi + 1, iz_lo:iz_hi + 1] |= within
        near_masks.append(near)
    return (near_masks[0] & near_masks[1]).ravel()


def load_sto_table(sto_path: str) -> Dict[int, Dict[str, np.ndarray]]:
    import h5py

    sto_table: Dict[int, Dict[str, np.ndarray]] = {}
    with h5py.File(sto_path, "r", libver="latest") as f:
        for z_str in f.keys():
            clean = z_str.replace("element_", "") if z_str.startswith("element_") else z_str
            try:
                z = int(clean)
            except ValueError:
                continue
            grp = f[z_str]
            sto_table[z] = {
                "coefficients": grp["coefficients"][:],
                "exponents": grp["exponents"][:],
                "cutoff_bohr": grp.attrs["cutoff_bohr"],
            }
    return sto_table


def _eval_free_atom_density(atom_pos_bohr: np.ndarray, atom_z: int,
                            grid_points_bohr: np.ndarray,
                            sto_table: Dict[int, Dict[str, np.ndarray]]) -> np.ndarray:
    out = np.zeros(grid_points_bohr.shape[0], dtype=np.float64)
    if atom_z not in sto_table:
        return out
    sto = sto_table[atom_z]
    coeffs = sto["coefficients"]
    exps = sto["exponents"]
    cutoff_sq = float(sto["cutoff_bohr"]) ** 2
    dr = grid_points_bohr.astype(np.float64) - atom_pos_bohr.astype(np.float64)[None, :]
    r2 = np.sum(dr * dr, axis=1)
    mask = r2 < cutoff_sq
    if not np.any(mask):
        return out
    r = np.sqrt(r2[mask])
    out[mask] = np.sum(coeffs[:, None] * np.exp(-exps[:, None] * r[None, :]), axis=0)
    return out


def compute_pro_density(atom_coords_bohr: np.ndarray, atom_z: np.ndarray,
                        grid_points_bohr: np.ndarray,
                        sto_table: Dict[int, Dict[str, np.ndarray]]) -> np.ndarray:
    """CPU fallback for promolecular density. Prefer GPU promol in full runs."""
    rho = np.zeros(grid_points_bohr.shape[0], dtype=np.float64)
    for pos, z in zip(atom_coords_bohr, atom_z):
        rho += _eval_free_atom_density(pos, int(z), grid_points_bohr, sto_table)
    return rho


def compute_pro_density_batched(atom_coords_bohr: np.ndarray,
                                atom_z: np.ndarray,
                                points_bohr: np.ndarray,
                                sto_table: Dict[int, Dict[str, np.ndarray]],
                                batch_size: int = 200_000) -> np.ndarray:
    """Batched promolecular density for large structured contact grids."""
    if len(points_bohr) == 0:
        return np.zeros((0,), dtype=np.float32)
    chunks = []
    step = max(1, int(batch_size))
    for start in range(0, len(points_bohr), step):
        chunk = points_bohr[start:start + step]
        rho = compute_pro_density(atom_coords_bohr, atom_z, chunk, sto_table)
        chunks.append(rho.astype(np.float32, copy=False))
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


def contact_surface_points_bohr(atom_coords_bohr: np.ndarray,
                                atom_z: np.ndarray,
                                ligand_indices: np.ndarray,
                                pocket_indices: np.ndarray,
                                sto_table: Dict[int, Dict[str, np.ndarray]],
                                *,
                                grid_spacing_bohr: float = 0.20,
                                grid_aug3d_bohr: float = 2.0,
                                igm_vdwscl: float = 1.5,
                                rho_pro_max_au: float = 0.15,
                                promol_batch_size: int = 200_000,
                                max_grid_points: int = 120_000_000) -> Tuple[np.ndarray, Dict[str, int]]:
    """Return grid points in the ligand-pocket vdW-overlap low-density region.

    The contact surface is defined as points inside both the ligand and pocket
    vdW-union regions after scaling radii by ``igm_vdwscl``, followed by the
    promolecular-density Great Filter ``rho_pro <= rho_pro_max_au``.
    """
    atom_coords_bohr = np.asarray(atom_coords_bohr, dtype=np.float32).reshape((-1, 3))
    atom_z = np.asarray(atom_z, dtype=np.int64).reshape((-1,))
    ligand_indices = np.asarray(ligand_indices, dtype=np.int64).reshape((-1,))
    pocket_indices = np.asarray(pocket_indices, dtype=np.int64).reshape((-1,))
    if len(atom_coords_bohr) == 0 or len(ligand_indices) == 0 or len(pocket_indices) == 0:
        return np.zeros((0, 3), dtype=np.float32), {
            "grid_points": 0,
            "vdw_overlap_points": 0,
            "surface_points": 0,
        }

    grid_info = setup_grid(
        atom_coords_bohr,
        grid_spacing=float(grid_spacing_bohr),
        aug3d=float(grid_aug3d_bohr),
    )
    n_total = int(grid_info["n_total"])
    if n_total > int(max_grid_points):
        raise ValueError(f"Grid too large: {n_total} > {int(max_grid_points)}")

    active_mask = prescreen_grid_structured(
        grid_info,
        atom_coords_bohr,
        atom_z,
        ligand_indices,
        pocket_indices,
        igm_vdwscl=float(igm_vdwscl),
    )
    active_points_bohr = grid_points_from_mask(grid_info, active_mask)
    if len(active_points_bohr) == 0:
        return active_points_bohr, {
            "grid_points": n_total,
            "vdw_overlap_points": 0,
            "surface_points": 0,
        }

    rho_pro = compute_pro_density_batched(
        atom_coords_bohr,
        atom_z,
        active_points_bohr,
        sto_table,
        batch_size=int(promol_batch_size),
    )
    safe_mask = rho_pro <= float(rho_pro_max_au)
    surface_points_bohr = active_points_bohr[safe_mask]
    return surface_points_bohr.astype(np.float32, copy=False), {
        "grid_points": n_total,
        "vdw_overlap_points": int(len(active_points_bohr)),
        "surface_points": int(len(surface_points_bohr)),
    }


def rdg_from_rho_grad(rho: np.ndarray, grad: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    c = 1.0 / (2.0 * (3.0 * np.pi ** 2) ** (1.0 / 3.0))
    grad_norm = np.linalg.norm(grad, axis=1)
    return c * grad_norm / np.maximum(rho, eps) ** (4.0 / 3.0)


def build_inter_edges(lig_pos: np.ndarray, poc_pos: np.ndarray,
                      cutoff: float = 5.0) -> np.ndarray:
    """Return [2, E] heavy-atom ligand-pocket inter edge indices."""
    edges: List[Tuple[int, int]] = []
    for i, lp in enumerate(lig_pos):
        d = np.linalg.norm(poc_pos - lp[None, :], axis=1)
        for j in np.where(d <= cutoff)[0]:
            edges.append((i, int(j)))
    if not edges:
        return np.zeros((2, 0), dtype=np.int32)
    return np.asarray(edges, dtype=np.int32).T


def inter_edge_geom_features(lig_pos: np.ndarray, poc_pos: np.ndarray,
                             inter_edges: np.ndarray) -> np.ndarray:
    """EHIGN-style 11D geometry features for ligand->pocket inter edges."""
    e = inter_edges.shape[1]
    feats = np.zeros((e, 11), dtype=np.float32)
    if e == 0:
        return feats
    lig_idx = inter_edges[0]
    poc_idx = inter_edges[1]
    for edge_id, (i_raw, j_raw) in enumerate(inter_edges.T):
        i = int(i_raw)
        j = int(j_raw)
        pos_i = lig_pos[i]
        pos_j = poc_pos[j]
        ks = lig_idx[poc_idx == j]
        angles, areas, dists = [], [], []
        for k_raw in ks:
            k = int(k_raw)
            if k == i:
                continue
            v1 = pos_j - pos_i
            v2 = lig_pos[k] - pos_i
            n1 = np.linalg.norm(v1)
            n2 = np.linalg.norm(v2)
            cos = float(np.dot(v1, v2) / (n1 * n2 + 1e-8))
            angles.append(np.arccos(np.clip(cos, -1.0, 1.0)))
            areas.append(0.5 * np.linalg.norm(np.cross(v1, v2)))
            dists.append(np.linalg.norm(pos_i - lig_pos[k]))
        a = np.asarray(angles if angles else [0.0], dtype=np.float32)
        ar = np.asarray(areas if areas else [0.0], dtype=np.float32)
        di = np.asarray(dists if dists else [0.0], dtype=np.float32)
        d1 = np.linalg.norm(pos_i - pos_j, ord=1)
        d2 = np.linalg.norm(pos_i - pos_j, ord=2)
        feats[edge_id] = np.asarray([
            a.max() * 0.1, a.sum() * 0.01, a.mean() * 0.1,
            ar.max() * 0.1, ar.sum() * 0.01, ar.mean() * 0.1,
            di.max() * 0.1, di.sum() * 0.01, di.mean() * 0.1,
            d1 * 0.1, d2 * 0.1,
        ], dtype=np.float32)
    return feats


def assign_points_to_edges(point_xyz: np.ndarray,
                           lig_pos: np.ndarray,
                           lig_z: np.ndarray,
                           poc_pos: np.ndarray,
                           poc_z: np.ndarray,
                           inter_edges: np.ndarray,
                           igm_vdwscl: float = 1.5,
                           max_points_per_edge: int = 64,
                           midpoint_weight: float = 0.25,
                           sampling_strategy: str = "topk",
                           candidate_voxel_angs: float = 0.0,
                           min_points_per_edge: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign global surface points to inter edges and compute geometry features.

    A point can be reused by multiple inter edges if it lies in both atoms' vdW
    overlap. The legacy strategy selects the top K points per edge by a
    midpoint/balance score. ``voxel_stratified`` first keeps one best-scoring
    point per edge-local voxel, so dense Stage1 grids do not fill all K slots
    with nearly coincident points near the atom-pair midpoint.

    Returns
    -------
    edge_point_idx : [E, K] int64, -1 for padding
    edge_point_mask: [E, K] bool
    edge_point_geom: [E, K, 7] d_l,d_p,d_l/R_l,d_p/R_p,rel_xyz
    """
    e = inter_edges.shape[1]
    k = int(max_points_per_edge)
    idx_out = np.full((e, k), -1, dtype=np.int64)
    mask_out = np.zeros((e, k), dtype=bool)
    geom_out = np.zeros((e, k, 7), dtype=np.float32)
    if e == 0 or len(point_xyz) == 0:
        return idx_out, mask_out, geom_out

    lig_r = np.asarray([get_vdw_radius_angs(int(z)) for z in lig_z], dtype=np.float32)
    poc_r = np.asarray([get_vdw_radius_angs(int(z)) for z in poc_z], dtype=np.float32)

    for edge_id, (li, pj) in enumerate(inter_edges.T):
        li = int(li)
        pj = int(pj)
        d_l = np.linalg.norm(point_xyz - lig_pos[li][None, :], axis=1)
        d_p = np.linalg.norm(point_xyz - poc_pos[pj][None, :], axis=1)
        cover = (d_l <= igm_vdwscl * lig_r[li]) & (d_p <= igm_vdwscl * poc_r[pj])
        cand = np.where(cover)[0]
        if len(cand) == 0:
            continue
        mid = 0.5 * (lig_pos[li] + poc_pos[pj])
        rel = point_xyz[cand] - mid[None, :]
        score = (
            np.abs(d_l[cand] / lig_r[li] - d_p[cand] / poc_r[pj])
            + midpoint_weight * np.linalg.norm(rel, axis=1)
        )
        if sampling_strategy == "topk" or candidate_voxel_angs <= 0:
            order = np.argsort(score)[:k]
            sel = cand[order]
        elif sampling_strategy == "voxel_stratified":
            voxel = float(candidate_voxel_angs)
            rel_min = rel.min(axis=0)
            voxel_key = np.floor((rel - rel_min[None, :]) / voxel).astype(np.int32)
            # Sort by voxel id and then by the midpoint/balance score. Taking
            # the first row from each voxel gives a deterministic representative
            # while preserving the original top-score semantics inside a voxel.
            order_all = np.lexsort((score, voxel_key[:, 2], voxel_key[:, 1], voxel_key[:, 0]))
            sorted_key = voxel_key[order_all]
            keep = np.ones(len(order_all), dtype=bool)
            if len(order_all) > 1:
                keep[1:] = np.any(sorted_key[1:] != sorted_key[:-1], axis=1)
            stratified_local = order_all[keep]
            stratified_score = score[stratified_local]
            sel = cand[stratified_local[np.argsort(stratified_score)[:k]]]

            min_points = min(k, max(0, int(min_points_per_edge)), len(cand))
            if len(sel) < min_points:
                selected = set(int(x) for x in sel)
                fill = []
                for local_idx in np.argsort(score):
                    raw_idx = int(cand[local_idx])
                    if raw_idx not in selected:
                        fill.append(raw_idx)
                        selected.add(raw_idx)
                    if len(sel) + len(fill) >= min_points:
                        break
                if fill:
                    sel = np.concatenate([sel, np.asarray(fill, dtype=np.int64)], axis=0)
        else:
            raise ValueError(f"Unknown edge point sampling_strategy={sampling_strategy}")
        n = len(sel)
        idx_out[edge_id, :n] = sel
        mask_out[edge_id, :n] = True
        geom_out[edge_id, :n, 0] = d_l[sel]
        geom_out[edge_id, :n, 1] = d_p[sel]
        geom_out[edge_id, :n, 2] = d_l[sel] / max(lig_r[li], 1e-6)
        geom_out[edge_id, :n, 3] = d_p[sel] / max(poc_r[pj], 1e-6)
        geom_out[edge_id, :n, 4:7] = point_xyz[sel] - mid[None, :]
    return idx_out, mask_out, geom_out


def make_edge_point_features(surface: Dict[str, np.ndarray],
                             edge_point_idx: np.ndarray,
                             edge_point_geom: np.ndarray) -> np.ndarray:
    """Build [E, K, 15] edge-local point feature tensor for HDF5 storage."""
    e, k = edge_point_idx.shape
    out = np.zeros((e, k, 15), dtype=np.float32)
    valid = edge_point_idx >= 0
    if not np.any(valid):
        return out
    flat_idx = np.maximum(edge_point_idx, 0)
    rho = surface["rho"][flat_idx]
    grad = surface["grad_rho"][flat_idx]
    grad_norm = np.linalg.norm(grad, axis=-1)
    grad_hat = grad / np.maximum(grad_norm[..., None], 1e-8)
    rdg = rdg_from_rho_grad(surface["rho"], surface["grad_rho"])[flat_idx]
    out[..., 0] = np.log1p(np.clip(rho, 0.0, None))
    out[..., 1] = np.log1p(np.clip(grad_norm, 0.0, None))
    out[..., 2:5] = grad_hat
    out[..., 5] = surface["sl2r"][flat_idx]
    out[..., 6] = np.clip(rdg, 0.0, 100.0)
    out[..., 7] = np.log1p(np.clip(surface["dg_inter"][flat_idx], 0.0, 35.0))
    out[..., 8:15] = edge_point_geom
    out[~valid] = 0.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
