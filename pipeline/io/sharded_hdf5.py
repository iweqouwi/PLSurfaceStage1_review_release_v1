"""Shard-aware HDF5 writing utilities for MISATO preprocessing.

The writer stores top-level complex groups across fixed-size HDF5 shard files
and publishes each group with a small transaction-like temp/backup protocol.
"""

from __future__ import annotations

import glob
import os
import sys
import time
from typing import Dict, List, Set

import h5py
import numpy as np


TMP_WRITE_ROOT = "__tmp_writes__"
BACKUP_WRITE_ROOT = "__backup_writes__"
DEFAULT_HDF5_SHARD_SIZE = 1000

SCHEMA_REQUIRED_DATASETS = {
    "stage1": {
        "affinity",
        "qm_coords",
        "qm_z",
        "fragment_mask",
        "mm_coords",
        "mm_charges",
        "lig_pos",
        "poc_pos",
        "lig_z",
        "poc_z",
        "lig_charge",
        "poc_charge",
        "surface_point_xyz",
        "rho",
        "grad_rho",
        "sl2r",
        "dg_inter",
        "num_surface_points",
    },
    "stage2": {
        "affinity",
        "lig_x",
        "poc_x",
        "lig_pos",
        "poc_pos",
        "lig_z",
        "poc_z",
        "lig_ei",
        "poc_ei",
        "lig_ea",
        "poc_ea",
        "inter_edges",
        "inter_lp",
        "inter_pl",
        "edge_geom",
        "inter_lp_ea",
        "inter_pl_ea",
        "edge_point_feat",
        "edge_point_mask",
        "node_feature_dim",
        "intra_edge_dim",
        "inter_edge_dim",
        "num_surface_points",
    },
}

_DEFER_SIGTERM_DEPTH = 0
_DEFERRED_SIGTERM: int | None = None


def defer_sigterm(signum: int) -> bool:
    """Remember SIGTERM if a write transaction is active."""
    global _DEFERRED_SIGTERM
    if _DEFER_SIGTERM_DEPTH > 0:
        _DEFERRED_SIGTERM = signum
        return True
    return False


class DeferSigterm:
    """Delay SIGTERM until the current HDF5 transaction has been flushed."""

    def __enter__(self):
        global _DEFER_SIGTERM_DEPTH
        _DEFER_SIGTERM_DEPTH += 1
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _DEFER_SIGTERM_DEPTH, _DEFERRED_SIGTERM
        _DEFER_SIGTERM_DEPTH -= 1
        if _DEFER_SIGTERM_DEPTH == 0 and _DEFERRED_SIGTERM is not None and exc_type is None:
            signum = _DEFERRED_SIGTERM
            _DEFERRED_SIGTERM = None
            raise KeyboardInterrupt(f"Received deferred signal {signum}")
        return False


def _truthy_attr(value) -> bool:
    if isinstance(value, np.ndarray):
        return bool(value.item())
    return bool(value)


def group_is_complete(g: h5py.Group, schema_stage: str | None = None) -> bool:
    if not isinstance(g, h5py.Group):
        return False
    if "write_complete" in g.attrs and not _truthy_attr(g.attrs["write_complete"]):
        return False
    group_stage = str(g.attrs.get("schema_stage", "")).lower()
    expected_stage = (schema_stage or group_stage or "").lower()
    required = SCHEMA_REQUIRED_DATASETS.get(expected_stage)
    if required is not None:
        if any(key not in g for key in required):
            return False
    elif "write_complete" not in g.attrs:
        return False

    try:
        if expected_stage == "stage1":
            n = int(g["surface_point_xyz"].shape[0])
            return (
                n > 0
                and g["rho"].shape[0] == n
                and g["sl2r"].shape[0] == n
                and g["dg_inter"].shape[0] == n
                and g["grad_rho"].shape[0] == n
            )
        if expected_stage == "stage2":
            e = int(g["inter_edges"].shape[1])
            return (
                e > 0
                and g["edge_geom"].shape[0] == e
                and g["inter_lp"].shape[1] == e
                and g["inter_pl"].shape[1] == e
                and g["inter_lp_ea"].shape[0] == e
                and g["inter_pl_ea"].shape[0] == e
                and g["edge_point_feat"].shape[0] == e
                and g["edge_point_mask"].shape[0] == e
                and g["lig_ei"].shape[0] == 2
                and g["poc_ei"].shape[0] == 2
                and g["lig_ea"].shape[0] == g["lig_ei"].shape[1]
                and g["poc_ea"].shape[0] == g["poc_ei"].shape[1]
                and int(g["node_feature_dim"][()]) == g["lig_x"].shape[1] == g["poc_x"].shape[1]
                and int(g["intra_edge_dim"][()]) == g["lig_ea"].shape[1] == g["poc_ea"].shape[1] == 17
                and int(g["inter_edge_dim"][()]) == g["inter_lp_ea"].shape[1] == g["inter_pl_ea"].shape[1] == 11
            )
    except Exception:
        return False
    return True


def _quarantine_corrupt_h5(output_h5: str, exc: Exception) -> None:
    ts = time.strftime("%Y%m%d_%H%M%S")
    corrupt_path = f"{output_h5}.corrupt.{ts}.pid{os.getpid()}"
    os.replace(output_h5, corrupt_path)
    print(
        f"[HDF5] moved unreadable file to {corrupt_path}: {exc}",
        file=sys.stderr,
        flush=True,
    )


def hdf5_shard_dir(logical_h5: str) -> str:
    root, ext = os.path.splitext(logical_h5)
    if ext.lower() in {".h5", ".hdf5"}:
        return f"{root}_shards"
    return logical_h5


def hdf5_shard_prefix(logical_h5: str) -> str:
    base = os.path.basename(logical_h5.rstrip(os.sep))
    root, ext = os.path.splitext(base)
    return root if ext.lower() in {".h5", ".hdf5"} else base


def hdf5_shard_path(logical_h5: str, shard_idx: int) -> str:
    return os.path.join(
        hdf5_shard_dir(logical_h5),
        f"{hdf5_shard_prefix(logical_h5)}_{int(shard_idx):06d}.h5",
    )


def hdf5_shard_paths(logical_h5: str, include_legacy: bool = True) -> List[str]:
    paths: List[str] = []
    shard_dir = hdf5_shard_dir(logical_h5)
    prefix = hdf5_shard_prefix(logical_h5)
    paths.extend(sorted(glob.glob(os.path.join(shard_dir, f"{prefix}_*.h5"))))
    if include_legacy and os.path.isfile(logical_h5):
        paths.append(logical_h5)

    seen = set()
    out = []
    for path in paths:
        abspath = os.path.abspath(path)
        if abspath not in seen:
            seen.add(abspath)
            out.append(path)
    return out


def _shard_index_from_path(path: str, logical_h5: str) -> int:
    prefix = hdf5_shard_prefix(logical_h5)
    name = os.path.basename(path)
    stem, _ = os.path.splitext(name)
    token = stem.replace(f"{prefix}_", "", 1)
    try:
        return int(token)
    except ValueError:
        return 0


def scan_hdf5_groups(logical_h5: str, schema_stage: str | None = None,
                     quarantine_corrupt: bool = False) -> Dict[str, str]:
    """Return complete group id -> HDF5 file path across shards and legacy file."""
    found: Dict[str, str] = {}
    for path in hdf5_shard_paths(logical_h5, include_legacy=True):
        if not os.path.exists(path):
            continue
        try:
            with h5py.File(path, "r") as f:
                for key in f.keys():
                    if key.startswith("__"):
                        continue
                    if group_is_complete(f[key], schema_stage):
                        found[key] = path
        except OSError as exc:
            if quarantine_corrupt:
                _quarantine_corrupt_h5(path, exc)
                continue
            raise
    return found


def processed_ids(output_h5: str, schema_stage: str | None = None,
                  quarantine_corrupt: bool = False) -> Set[str]:
    return set(scan_hdf5_groups(output_h5, schema_stage, quarantine_corrupt).keys())


def flush_h5(h5: h5py.File) -> None:
    h5.flush()
    try:
        handle = h5.id.get_vfd_handle()
        if isinstance(handle, int):
            os.fsync(handle)
    except Exception:
        pass


def _write_payload_to_group(g: h5py.Group, data: Dict, schema_stage: str) -> None:
    pdb_id = data["pdb_id"]
    g.attrs["pdb_id"] = pdb_id
    g.attrs["schema_stage"] = schema_stage
    g.attrs["write_complete"] = np.uint8(0)
    for key, value in data.items():
        if key == "pdb_id" or key.startswith("_"):
            continue
        if np.isscalar(value):
            g.create_dataset(key, data=value)
        else:
            arr = np.asarray(value)
            comp = "lzf" if arr.size > 0 and arr.ndim > 0 else None
            g.create_dataset(key, data=arr, compression=comp)
    g.attrs["write_complete"] = np.uint8(1)
    g.attrs["dataset_count"] = np.int32(
        len([k for k in data if k != "pdb_id" and not k.startswith("_")])
    )


def _delete_h5_path(h5: h5py.File, path: str) -> None:
    if path in h5:
        del h5[path]


def _recover_root_group(h5: h5py.File, root_name: str) -> h5py.Group:
    return h5.require_group(root_name)


def recover_interrupted_writes(h5: h5py.File, schema_stage: str | None = None) -> None:
    """Repair logical temp/backup groups left by an interrupted previous run."""
    tmp_root = _recover_root_group(h5, TMP_WRITE_ROOT)
    backup_root = _recover_root_group(h5, BACKUP_WRITE_ROOT)

    for name in list(tmp_root.keys()):
        tmp_path = f"{TMP_WRITE_ROOT}/{name}"
        g = h5[tmp_path]
        final_name = str(g.attrs.get("final_name", g.attrs.get("pdb_id", "")))
        stage = str(g.attrs.get("schema_stage", schema_stage or ""))
        final_ok = final_name in h5 and group_is_complete(h5[final_name], stage)
        tmp_ok = bool(final_name) and group_is_complete(g, stage)
        if tmp_ok and not final_ok:
            if final_name in h5:
                del h5[final_name]
            h5.move(tmp_path, final_name)
            h5[final_name].attrs["recovered_from_tmp"] = np.uint8(1)
        else:
            del h5[tmp_path]

    for name in list(backup_root.keys()):
        backup_path = f"{BACKUP_WRITE_ROOT}/{name}"
        g = h5[backup_path]
        final_name = str(g.attrs.get("final_name", g.attrs.get("pdb_id", "")))
        stage = str(g.attrs.get("schema_stage", schema_stage or ""))
        final_ok = final_name in h5 and group_is_complete(h5[final_name], stage)
        backup_ok = bool(final_name) and group_is_complete(g, stage)
        if final_ok:
            del h5[backup_path]
        elif backup_ok:
            if final_name in h5:
                del h5[final_name]
            h5.move(backup_path, final_name)
            h5[final_name].attrs["recovered_from_backup"] = np.uint8(1)
        else:
            del h5[backup_path]

    flush_h5(h5)


def open_output_h5(output_h5: str, schema_stage: str) -> h5py.File:
    os.makedirs(os.path.dirname(output_h5), exist_ok=True)
    try:
        h5 = h5py.File(output_h5, "a")
    except OSError as exc:
        _quarantine_corrupt_h5(output_h5, exc)
        h5 = h5py.File(output_h5, "a")
    recover_interrupted_writes(h5, schema_stage=schema_stage)
    return h5


def recover_h5_file(output_h5: str, schema_stage: str, quarantine_corrupt: bool = False) -> None:
    if not os.path.exists(output_h5):
        return
    try:
        with h5py.File(output_h5, "a") as h5:
            recover_interrupted_writes(h5, schema_stage=schema_stage)
    except OSError as exc:
        if quarantine_corrupt:
            _quarantine_corrupt_h5(output_h5, exc)
            return
        raise


def recover_hdf5_outputs(logical_h5: str, schema_stage: str,
                         quarantine_corrupt: bool = False) -> None:
    for path in hdf5_shard_paths(logical_h5, include_legacy=True):
        recover_h5_file(path, schema_stage, quarantine_corrupt=quarantine_corrupt)


def write_group(h5: h5py.File, data: Dict, schema_stage: str) -> None:
    """Transaction-like group replacement with temp and backup groups."""
    pdb_id = data["pdb_id"]
    tmp_root = _recover_root_group(h5, TMP_WRITE_ROOT)
    _recover_root_group(h5, BACKUP_WRITE_ROOT)
    token = f"{schema_stage}.{pdb_id}.{os.getpid()}.{time.time_ns()}"
    tmp_name = token.replace("/", "_")
    backup_name = tmp_name
    tmp_path = f"{TMP_WRITE_ROOT}/{tmp_name}"
    backup_path = f"{BACKUP_WRITE_ROOT}/{backup_name}"

    with DeferSigterm():
        _delete_h5_path(h5, tmp_path)
        _delete_h5_path(h5, backup_path)

        g = tmp_root.create_group(tmp_name)
        g.attrs["final_name"] = pdb_id
        _write_payload_to_group(g, data, schema_stage)
        if not group_is_complete(g, schema_stage):
            raise RuntimeError(f"Refusing to publish incomplete {schema_stage} group for {pdb_id}")
        flush_h5(h5)

        if pdb_id in h5:
            h5.move(pdb_id, backup_path)
            h5[backup_path].attrs["final_name"] = pdb_id
            flush_h5(h5)

        h5.move(tmp_path, pdb_id)
        h5[pdb_id].attrs["final_name"] = pdb_id
        flush_h5(h5)

        _delete_h5_path(h5, backup_path)
        flush_h5(h5)


class ShardedHDF5Writer:
    """Write complete complex groups into fixed-size HDF5 shard files."""

    def __init__(self, logical_h5: str, schema_stage: str,
                 shard_size: int = DEFAULT_HDF5_SHARD_SIZE):
        self.logical_h5 = logical_h5
        self.schema_stage = schema_stage
        self.shard_size = max(1, int(shard_size))
        self.shard_dir = hdf5_shard_dir(logical_h5)
        self._h5: h5py.File | None = None
        self._current_idx = 1
        self._current_count = 0
        self._total_count = 0
        self._id_to_path: Dict[str, str] = {}

    def __enter__(self):
        os.makedirs(self.shard_dir, exist_ok=True)
        recover_hdf5_outputs(self.logical_h5, self.schema_stage, quarantine_corrupt=True)
        self._id_to_path = scan_hdf5_groups(
            self.logical_h5, self.schema_stage, quarantine_corrupt=True
        )
        self._current_idx, self._current_count, self._total_count = self._find_resume_position()
        self._open_current()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    @property
    def current_path(self) -> str:
        return hdf5_shard_path(self.logical_h5, self._current_idx)

    @property
    def total_count(self) -> int:
        return self._total_count

    def _find_resume_position(self) -> tuple[int, int, int]:
        shard_paths = [
            path for path in hdf5_shard_paths(self.logical_h5, include_legacy=False)
            if os.path.isfile(path)
        ]
        if not shard_paths:
            return 1, 0, 0

        last_idx = 1
        total = 0
        counts: Dict[int, int] = {}
        for path in shard_paths:
            idx = max(1, _shard_index_from_path(path, self.logical_h5))
            count = 0
            try:
                with h5py.File(path, "r") as f:
                    count = sum(
                        1
                        for key in f.keys()
                        if not key.startswith("__") and group_is_complete(f[key], self.schema_stage)
                    )
            except OSError as exc:
                _quarantine_corrupt_h5(path, exc)
                continue
            counts[idx] = count
            total += count
            last_idx = max(last_idx, idx)

        last_count = counts.get(last_idx, 0)
        if last_count >= self.shard_size:
            return last_idx + 1, 0, total
        return last_idx, last_count, total

    def _open_current(self) -> None:
        if self._h5 is not None:
            return
        self._h5 = open_output_h5(self.current_path, self.schema_stage)

    def _rollover_if_needed(self) -> None:
        if self._current_count < self.shard_size:
            return
        self.close()
        self._current_idx += 1
        self._current_count = 0
        self._open_current()

    def write(self, data: Dict) -> str:
        pdb_id = data["pdb_id"]
        existing_path = self._id_to_path.get(pdb_id)
        if existing_path is not None:
            if self._h5 is not None and os.path.abspath(existing_path) == os.path.abspath(self.current_path):
                write_group(self._h5, data, schema_stage=self.schema_stage)
            else:
                with open_output_h5(existing_path, self.schema_stage) as h5:
                    write_group(h5, data, schema_stage=self.schema_stage)
            self._id_to_path[pdb_id] = existing_path
            return existing_path

        self._rollover_if_needed()
        self._open_current()
        assert self._h5 is not None
        write_group(self._h5, data, schema_stage=self.schema_stage)
        self._current_count += 1
        self._total_count += 1
        self._id_to_path[pdb_id] = self.current_path
        return self.current_path

    def close(self) -> None:
        if self._h5 is None:
            return
        try:
            flush_h5(self._h5)
        finally:
            self._h5.close()
            self._h5 = None
