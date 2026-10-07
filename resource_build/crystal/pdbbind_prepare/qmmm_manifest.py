"""Build Stage 1 input-side QMMM manifests from prepared AMBER systems."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .amber_topology import load_amber_system
from .ligand_identity import indices_from_payload, read_ligand_index_sidecar
from .qm_region_selection import choose_qm_mm
from .qmmm_region import build_region_from_arrays, write_qmmm_manifest


def topology_paths(topology_dir: str | Path, pdb_id: str) -> tuple[str, str]:
    for cid in (pdb_id.lower(), pdb_id.upper(), pdb_id):
        root = Path(topology_dir) / cid
        top = root / "production.top.gz"
        rst = root / "production.rst"
        if top.exists() and rst.exists():
            return str(top), str(rst)
    raise FileNotFoundError(f"No production.top.gz/production.rst for {pdb_id}")


def build_qmmm_manifest_for_prepared_complex(
    pdb_id: str,
    topology_dir: str | Path,
    *,
    pocket_cutoff: float = 5.0,
    pocket_selection: str = "ca_c_cut",
    charge_alteration_scheme: str = "cs",
    charge_shift_scale: float = 0.06,
) -> dict[str, Any]:
    topology_dir = Path(topology_dir)
    top_path, rst_path = topology_paths(topology_dir, pdb_id)
    system = load_amber_system(top_path, rst_path)

    ligand_indices_payload = read_ligand_index_sidecar(topology_dir, pdb_id)
    explicit_ligand_indices = None
    if ligand_indices_payload is not None:
        explicit_ligand_indices = np.asarray(indices_from_payload(ligand_indices_payload), dtype=np.int64)

    parts = choose_qm_mm(
        system,
        float(pocket_cutoff),
        str(pocket_selection),
        ligand_global_indices=explicit_ligand_indices,
    )

    manifest = build_region_from_arrays(
        system_id=pdb_id,
        coords=system.coords,
        atomic_numbers=system.atomic_numbers,
        charges=system.charges,
        bonds=np.asarray(system.bonds, dtype=np.int64).tolist() if system.bonds is not None else [],
        qm_indices=np.asarray(parts["qm_all"], dtype=np.int64).tolist(),
        ligand_real_indices=np.asarray(parts["lig_all"], dtype=np.int64).tolist(),
        charge_alteration_scheme=charge_alteration_scheme,
        charge_shift_scale=float(charge_shift_scale),
        source_files={
            "topology_dir": str(Path(top_path).resolve().parent),
            "production_top": str(top_path),
            "production_rst": str(rst_path),
            "ligand_index_sidecar": str(Path(top_path).resolve().parent / "ligand_atom_indices.json"),
        },
    )
    manifest["stage1_selection"] = {
        "pocket_cutoff": float(pocket_cutoff),
        "pocket_selection": str(pocket_selection),
        "ligand_selection_source": str(parts["ligand_selection_source"]),
        "pocket_selection_source": str(parts["pocket_selection_source"]),
        "pocket_residue_ids": np.asarray(parts["pocket_residue_ids"], dtype=np.int32),
        "lig_all_global_idx": np.asarray(parts["lig_all"], dtype=np.int32),
        "poc_all_global_idx": np.asarray(parts["poc_all"], dtype=np.int32),
        "lig_heavy_global_idx": np.asarray(parts["lig_heavy"], dtype=np.int32),
        "poc_heavy_global_idx": np.asarray(parts["poc_heavy"], dtype=np.int32),
    }
    return manifest


def write_qmmm_manifest_for_prepared_complex(
    pdb_id: str,
    topology_dir: str | Path,
    *,
    manifest_name: str = "qmmm_region.json",
    pocket_cutoff: float = 5.0,
    pocket_selection: str = "ca_c_cut",
    charge_alteration_scheme: str = "cs",
    charge_shift_scale: float = 0.06,
) -> tuple[dict[str, Any], Path]:
    manifest = build_qmmm_manifest_for_prepared_complex(
        pdb_id,
        topology_dir,
        pocket_cutoff=pocket_cutoff,
        pocket_selection=pocket_selection,
        charge_alteration_scheme=charge_alteration_scheme,
        charge_shift_scale=charge_shift_scale,
    )
    out_path = Path(topology_dir) / pdb_id.lower() / manifest_name
    write_qmmm_manifest(manifest, out_path)
    return manifest, out_path


def qmmm_options_from_config(qmmm_cfg: dict[str, Any] | None) -> dict[str, Any]:
    cfg = qmmm_cfg or {}
    return {
        "manifest_name": str(cfg.get("manifest_name", "qmmm_region.json")),
        "pocket_cutoff": float(cfg.get("pocket_cutoff", 5.0)),
        "pocket_selection": str(cfg.get("pocket_selection", "ca_c_cut")),
        "charge_alteration_scheme": str(cfg.get("charge_alteration_scheme", "cs")),
        "charge_shift_scale": float(cfg.get("charge_shift_scale", 0.06)),
    }
