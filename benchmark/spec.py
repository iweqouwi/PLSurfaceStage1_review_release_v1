"""Leakage-audited ``benchmark.yaml`` specification parsing and HDF5 indexing.

These helpers belong to the 816-audit density benchmark
(``evaluate_density.py``).  They keep the frozen CSV audit, the test-HDF5
indexing and the traditional baseline scoring in one place.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml


@dataclass(frozen=True)
class SystemRef:
    system_id: str
    h5_path: Path


@dataclass(frozen=True)
class ModelSpec:
    name: str
    config: Path
    checkpoint: Path
    proatom_override: Path | None


def load_spec(path: Path) -> tuple[dict[str, Any], Path]:
    root = path.expanduser().resolve().parent
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("benchmark specification must be a YAML object")
    required = ("name", "data_dir", "audit_csv", "results_dir", "cache_dir", "truth_paths", "models")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"benchmark specification missing: {missing}")
    return payload, root


def resolve(root: Path, value: str | Path) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if "$" in expanded:
        raise ValueError(f"unresolved environment variable in benchmark path: {value!r}")
    path = Path(expanded)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def audit_ids(path: Path, expected: int | None = 816) -> list[str]:
    with path.open(encoding="utf-8", newline="") as handle:
        values = [str(row["pdb_id"]).strip().lower() for row in csv.DictReader(handle) if str(row["pdb_id"]).strip()]
    if len(values) != len(set(values)):
        raise ValueError("audit CSV has duplicate PDB IDs")
    if expected is not None and len(values) != expected:
        raise ValueError(f"expected {expected} audited PDB IDs, found {len(values)}")
    return sorted(values)


def select_audit_ids(
    ids: list[str], excluded: set[str], limit_systems: int
) -> list[str]:
    """Apply exclusions and smoke limits before any HDF5 shard is indexed."""

    if limit_systems < 0:
        raise ValueError("--limit-systems must be non-negative")
    retained = [item for item in ids if item not in excluded]
    return retained[:limit_systems] if limit_systems else retained


def index_systems(data_dir: Path, wanted: set[str], prefix_match: bool = False) -> dict[str, SystemRef]:
    indexed: dict[str, SystemRef] = {}
    h5_paths = [data_dir] if data_dir.is_file() else sorted(data_dir.glob("*.h5"))
    for h5_path in h5_paths:
        with h5py.File(h5_path, "r") as handle:
            for system_id in handle:
                keys = {system_id.lower()}
                if prefix_match:
                    keys.add(system_id.lower().split("_", 1)[0])
                match = next((key for key in keys if key in wanted), None)
                if match is None:
                    continue
                if match in indexed:
                    raise ValueError(f"duplicate audited PDB ID across HDF5 shards: {match}")
                indexed[match] = SystemRef(system_id=system_id, h5_path=h5_path)
    missing = sorted(wanted - set(indexed))
    if missing:
        raise ValueError(f"audited IDs absent from test HDF5: {missing}")
    return indexed


def paths_exist(group: h5py.Group, paths: list[str]) -> bool:
    return all(path in group for path in paths)


def all_point_arrays(group: h5py.Group, suffix: str) -> np.ndarray:
    return np.concatenate((group[suffix][:], group[f"nci_dense/{suffix}"][:]), axis=0)


def load_system(ref: SystemRef) -> dict[str, np.ndarray]:
    with h5py.File(ref.h5_path, "r") as handle:
        group = handle[ref.system_id]
        required = (
            "qm/positions_angs",
            "qm/atomic_numbers",
            "qm/component_id",
            "mm/positions_angs",
            "mm/charges_e",
            "points/xyz_angs",
            "nci_dense/points/xyz_angs",
        )
        if not paths_exist(group, list(required)):
            raise ValueError(f"{ref.system_id}: missing graph fields")
        return {
            "qm_positions": group["qm/positions_angs"][:].astype(np.float32),
            "qm_numbers": group["qm/atomic_numbers"][:].astype(np.int64),
            "component_id": group["qm/component_id"][:].astype(np.int64),
            "mm_positions": group["mm/positions_angs"][:].astype(np.float32),
            "mm_charges": group["mm/charges_e"][:].astype(np.float32),
            "points": all_point_arrays(group, "points/xyz_angs").astype(np.float32),
        }


def score_arrays(
    ref: SystemRef,
    truth_paths: list[str],
    baseline_paths: dict[str, list[str]],
    iodine_radius: float,
    gfn2_threshold: float,
    test_probes: int,
    mask_mode: str = "gfn2_iodine",
    exclusion_radii: dict[int, float] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, int]] | None:
    with h5py.File(ref.h5_path, "r") as handle:
        group = handle[ref.system_id]
        required = [
            *truth_paths,
            "points/xyz_angs",
            "nci_dense/points/xyz_angs",
            "qm/positions_angs",
            "qm/atomic_numbers",
        ]
        if mask_mode == "gfn2_iodine":
            required.extend(["gfn2_xtb/base/core_distance_ratio", "gfn2_xtb/nci_dense/core_distance_ratio"])
        for paths in baseline_paths.values():
            required.extend(paths)
        if not paths_exist(group, required):
            return None
        points = all_point_arrays(group, "points/xyz_angs").astype(np.float32)
        truth = np.concatenate([group[path][:] for path in truth_paths]).astype(np.float32)
        qm_positions = group["qm/positions_angs"][:].astype(np.float32)
        qm_numbers = group["qm/atomic_numbers"][:].astype(np.int64)
        if mask_mode == "density_valid":
            valid = np.isfinite(truth) & (truth > 1.0e-12)
            radius_excluded = 0
            if exclusion_radii:
                for atomic_number, radius_angs in exclusion_radii.items():
                    atoms = qm_positions[qm_numbers == int(atomic_number)]
                    if not len(atoms):
                        continue
                    excluded = np.zeros(len(points), dtype=bool)
                    for atom in atoms:
                        excluded |= np.einsum("ij,ij->i", points - atom, points - atom) < radius_angs**2
                    radius_excluded += int(np.count_nonzero(excluded & valid))
                    valid &= ~excluded
            gfn2_excluded = 0
        else:
            ratio = np.concatenate(
                (group["gfn2_xtb/base/core_distance_ratio"][:], group["gfn2_xtb/nci_dense/core_distance_ratio"][:])
            ).astype(np.float32)
            iodine_mask = np.ones(len(points), dtype=bool)
            iodine = qm_positions[qm_numbers == 53]
            if len(iodine):
                distance2 = np.sum((points[:, None, :] - iodine[None, :, :]) ** 2, axis=2, dtype=np.float64)
                iodine_mask = np.all(distance2 >= iodine_radius * iodine_radius, axis=1)
            valid = iodine_mask & (ratio >= gfn2_threshold) & np.isfinite(truth)
            radius_excluded = int(np.count_nonzero(~iodine_mask))
            gfn2_excluded = int(np.count_nonzero(iodine_mask & (ratio < gfn2_threshold)))
        selected = np.flatnonzero(valid)
        if test_probes and len(selected) > test_probes:
            selected = selected[np.linspace(0, len(selected) - 1, test_probes, dtype=np.int64)]
        if not len(selected):
            return None
        arrays = {"truth": truth[selected], "indices": selected.astype(np.int64)}
        for name, paths in baseline_paths.items():
            values = np.concatenate([group[path][:] for path in paths]).astype(np.float32)
            arrays[name] = values[selected]
        return arrays, {
            "raw_points": int(len(points)),
            "selected_points": int(len(selected)),
            "iodine_excluded_points": int(radius_excluded),
            "gfn2_excluded_points": int(gfn2_excluded),
        }


def model_specs(spec: dict[str, Any], root: Path) -> list[ModelSpec]:
    result: list[ModelSpec] = []
    for entry in spec["models"]:
        if not isinstance(entry, dict) or not all(key in entry for key in ("name", "config", "checkpoint")):
            raise ValueError("every model requires name, config, and checkpoint")
        override = entry.get("proatom_override")
        result.append(
            ModelSpec(
                str(entry["name"]),
                resolve(root, entry["config"]),
                resolve(root, entry["checkpoint"]),
                resolve(root, override) if override else None,
            )
        )
    if len({item.name for item in result}) != len(result):
        raise ValueError("model names must be unique")
    return result


def select_model_specs(models: list[ModelSpec], only_models: str) -> list[ModelSpec]:
    """Select declared models while rejecting misspelled model names."""

    requested = {item.strip() for item in only_models.split(",") if item.strip()}
    if not requested:
        return models
    known = {item.name for item in models}
    unknown = sorted(requested - known)
    if unknown:
        raise ValueError(f"--only-models contains unknown names: {unknown}")
    return [item for item in models if item.name in requested]
