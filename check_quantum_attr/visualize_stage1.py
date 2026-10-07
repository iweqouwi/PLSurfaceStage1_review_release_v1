#!/usr/bin/env python
"""Export sparse Stage1 NCI fields to Gaussian cube files.

The neural IGMH release entrypoint imports :func:`scatter_to_regular_grid` and
:func:`write_cube_file` from this module.  The standalone Stage1-HDF5 reader is
also retained for users with an existing Stage1 surface collection.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, Tuple

import h5py
import numpy as np


BOHR_TO_ANGS = 0.529177210903
ANGS_TO_BOHR = 1.0 / BOHR_TO_ANGS
DEFAULT_GRID_SPACING_BOHR = 0.20


def _group_is_complete(group: h5py.Group) -> bool:
    required = {
        "qm_coords", "qm_z", "lig_pos", "poc_pos", "lig_z", "poc_z",
        "surface_point_xyz", "sl2r", "dg_inter",
    }
    if not isinstance(group, h5py.Group) or any(key not in group for key in required):
        return False
    if "write_complete" in group.attrs and not bool(group.attrs["write_complete"]):
        return False
    n = int(group["surface_point_xyz"].shape[0])
    return n > 0 and all(group[key].shape[0] == n for key in ("sl2r", "dg_inter"))


def iter_stage1_h5_files(h5_path: Path) -> list[Path]:
    """Return readable files for a shard directory, one HDF5, or a logical path."""
    h5_path = Path(h5_path)
    if h5_path.is_dir():
        return sorted(h5_path.glob("*.h5"))
    if h5_path.is_file():
        return [h5_path]
    suffix = h5_path.suffix if h5_path.suffix.lower() in {".h5", ".hdf5"} else ""
    stem = h5_path.name[:-len(suffix)] if suffix else h5_path.name
    shard_dir = h5_path.with_name(f"{stem}_shards") if suffix else h5_path
    return sorted(shard_dir.glob(f"{stem}_*.h5")) if shard_dir.is_dir() else []


def scan_stage1_groups(h5_path: Path) -> Dict[str, str]:
    found: Dict[str, str] = {}
    files = iter_stage1_h5_files(h5_path)
    if not files:
        raise FileNotFoundError(f"No Stage1 HDF5 files found for {h5_path}")
    for path in files:
        with h5py.File(path, "r") as handle:
            for key in handle:
                if not key.startswith("__") and _group_is_complete(handle[key]):
                    found[key] = str(path)
    return found


def resolve_pdb_id(id_to_h5: Dict[str, str], pdb_id: str | None, choose_random: bool) -> str:
    keys = list(id_to_h5)
    if not keys:
        raise ValueError("Stage1 HDF5 files contain no complete surface groups")
    if choose_random or not pdb_id:
        return random.choice(keys)
    lowered = {key.lower(): key for key in keys}
    try:
        return lowered[pdb_id.lower()]
    except KeyError as exc:
        raise KeyError(f"PDB ID {pdb_id!r} not found; examples: {', '.join(keys[:10])}") from exc


def load_complex(h5_path: Path, pdb_id: str | None, choose_random: bool) -> Tuple[str, Dict[str, np.ndarray]]:
    mapping = scan_stage1_groups(h5_path)
    resolved = resolve_pdb_id(mapping, pdb_id, choose_random)
    with h5py.File(mapping[resolved], "r") as handle:
        group = handle[resolved]
        data = {
            key: group[key][:].astype(dtype)
            for key, dtype in (
                ("qm_coords", np.float32), ("qm_z", np.int32),
                ("lig_pos", np.float32), ("poc_pos", np.float32),
                ("lig_z", np.int32), ("poc_z", np.int32),
                ("surface_point_xyz", np.float32), ("sl2r", np.float32),
                ("dg_inter", np.float32),
            )
        }
    return resolved, data


def load_surface_samples(data: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords_bohr = data["surface_point_xyz"] * ANGS_TO_BOHR
    sl2r_bohr = data["sl2r"] * (BOHR_TO_ANGS ** 3)
    dg_inter_bohr = data["dg_inter"] * (BOHR_TO_ANGS ** 4)
    return tuple(np.asarray(value, dtype=np.float32) for value in (coords_bohr, sl2r_bohr, dg_inter_bohr))


def scatter_to_regular_grid(
    coords_bohr: np.ndarray,
    values: np.ndarray,
    spacing_bohr: float,
    margin_voxels: int,
    max_voxels: int,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Average sparse samples falling in the same regular cube voxel."""
    coords = np.asarray(coords_bohr, dtype=np.float64).reshape((-1, 3))
    values = np.asarray(values, dtype=np.float64).reshape((-1,))
    if len(coords) == 0 or len(coords) != len(values):
        raise ValueError("coords and values must contain the same non-zero sample count")
    if spacing_bohr <= 0 or margin_voxels < 0:
        raise ValueError("spacing must be positive and margin_voxels non-negative")

    origin = coords.min(axis=0) - int(margin_voxels) * float(spacing_bohr)
    indices = np.rint((coords - origin) / float(spacing_bohr)).astype(np.int64)
    shape = tuple((indices.max(axis=0) + int(margin_voxels) + 1).astype(int))
    voxel_count = int(np.prod(shape))
    if voxel_count > int(max_voxels):
        raise MemoryError(
            f"Cube grid would contain {voxel_count:,} voxels; increase spacing or max_voxels"
        )
    grid_sum = np.zeros(shape, dtype=np.float64)
    grid_count = np.zeros(shape, dtype=np.int32)
    np.add.at(grid_sum, tuple(indices.T), values)
    np.add.at(grid_count, tuple(indices.T), 1)
    occupied = grid_count > 0
    grid = np.zeros(shape, dtype=np.float32)
    grid[occupied] = (grid_sum[occupied] / grid_count[occupied]).astype(np.float32)
    spacing = float(spacing_bohr)
    return grid, {
        "nx": shape[0], "ny": shape[1], "nz": shape[2],
        "origin": origin,
        "gridv1": np.array([spacing, 0.0, 0.0]),
        "gridv2": np.array([0.0, spacing, 0.0]),
        "gridv3": np.array([0.0, 0.0, spacing]),
        "occupied": int(occupied.sum()),
    }


def write_cube_file(
    filepath: Path,
    comment1: str,
    comment2: str,
    atom_coords_bohr: np.ndarray,
    atom_z: Iterable[int],
    grid_info: Dict[str, np.ndarray],
    data_3d: np.ndarray,
) -> None:
    """Write one Gaussian cube using C-order x/y/z traversal (z fastest)."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = (int(grid_info[key]) for key in ("nx", "ny", "nz"))
    values = np.asarray(data_3d, dtype=np.float32)
    if values.shape != (nx, ny, nz):
        raise ValueError(f"cube data shape {values.shape} != {(nx, ny, nz)}")
    coords = np.asarray(atom_coords_bohr, dtype=np.float64).reshape((-1, 3))
    numbers = np.asarray(list(atom_z), dtype=np.int64).reshape((-1,))
    if len(coords) != len(numbers):
        raise ValueError("atom coordinate and atomic-number counts differ")
    with filepath.open("w", encoding="utf-8") as handle:
        handle.write(f" {comment1}\n {comment2}\n")
        origin = np.asarray(grid_info["origin"])
        handle.write(f"{len(coords):5d}{origin[0]:12.6f}{origin[1]:12.6f}{origin[2]:12.6f}\n")
        for count, key in ((nx, "gridv1"), (ny, "gridv2"), (nz, "gridv3")):
            vector = np.asarray(grid_info[key])
            handle.write(f"{count:5d}{vector[0]:12.6f}{vector[1]:12.6f}{vector[2]:12.6f}\n")
        for number, xyz in zip(numbers, coords):
            handle.write(f"{int(number):5d}{0.0:12.6f}{xyz[0]:12.6f}{xyz[1]:12.6f}{xyz[2]:12.6f}\n")
        flat = values.ravel(order="C")
        for start in range(0, len(flat), 6):
            handle.write("".join(f"{value:13.5E}" for value in flat[start:start + 6]) + "\n")


def export_cubes(h5_path: Path, pdb_id: str | None, choose_random: bool, outdir: Path,
                 spacing_bohr: float, margin_voxels: int, max_voxels: int) -> Tuple[str, Path, Path]:
    resolved, data = load_complex(h5_path, pdb_id, choose_random)
    coords, sl2r, dg = load_surface_samples(data)
    sl2r_grid, info = scatter_to_regular_grid(coords, sl2r, spacing_bohr, margin_voxels, max_voxels)
    dg_grid, _ = scatter_to_regular_grid(coords, dg, spacing_bohr, margin_voxels, max_voxels)
    atom_coords = data["qm_coords"] * ANGS_TO_BOHR
    outdir = Path(outdir)
    sl2r_path, dg_path = outdir / f"{resolved}_sl2r.cube", outdir / f"{resolved}_dg_inter.cube"
    write_cube_file(sl2r_path, f"sign(lambda2)*rho for {resolved}", "Coordinates: Bohr; values: e/Bohr^3", atom_coords, data["qm_z"], info, sl2r_grid)
    write_cube_file(dg_path, f"IGMH dg_inter for {resolved}", "Coordinates: Bohr; values: e/Bohr^4", atom_coords, data["qm_z"], info, dg_grid)
    return resolved, sl2r_path, dg_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--pdb-id")
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--spacing-bohr", type=float, default=DEFAULT_GRID_SPACING_BOHR)
    parser.add_argument("--margin-voxels", type=int, default=1)
    parser.add_argument("--max-voxels", type=int, default=200_000_000)
    args = parser.parse_args()
    try:
        resolved, sl2r, dg = export_cubes(args.h5, args.pdb_id, args.random or not args.pdb_id,
                                           args.outdir, args.spacing_bohr, args.margin_voxels, args.max_voxels)
        print(f"PDB ID: {resolved}\nWrote: {sl2r}\nWrote: {dg}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
