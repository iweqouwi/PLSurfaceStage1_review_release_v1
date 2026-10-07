"""Patch QMField HDF5 shards with precomputed QM atom MM electrostatic V/E.

This script repairs existing ``QMField_hdf5`` nested-schema shards in place by
computing, for every complete system group, the MM point-charge electrostatic
potential and electric field at each QM atom:

    V_i = sum_j ke * q_j / |r_i - r_j|
    E_i = sum_j ke * q_j * (r_i - r_j) / |r_i - r_j|^3

The output is written under each system group as:

    qm/qm_mm_potential   [N_qm, 1]  eV
    qm/qm_mm_field       [N_qm, 3]  eV/Angstrom

The pipeline uses the same producer/consumer shape as the QMField generation
scripts: CPU workers read HDF5 groups, GPU workers compute V/E, and a single
writer process updates HDF5 files.  HDF5 reads/writes are guarded by a process
lock because this script updates the source shards in place.

Example:
    python -u deepdft_dataset/patch_qmfield_hdf5_mm_field.py \
      --base_h5_dir /home/hk/project/QMField_hdf5 \
      --gpu_ids 1,3 \
      --num_cpu_workers 8

Small smoke test:
    python -u deepdft_dataset/patch_qmfield_hdf5_mm_field.py \
      --base_h5_dir /home/hk/project/QMField_hdf5 \
      --limit 1 --sequential --gpu 0 --overwrite
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np


FIELD_SCHEMA_VERSION = "qmfield-mm-field-1.0"
POTENTIAL_DATASET = "qm/qm_mm_potential"
FIELD_DATASET = "qm/qm_mm_field"
_KE_EV_ANG = 14.3996


def _parse_gpu_ids(value: str | int | list[int] | tuple[int, ...] | None) -> list[int]:
    if value is None:
        return []
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, str):
        return [int(x.strip()) for x in value.replace(";", ",").split(",") if x.strip()]
    return [int(x) for x in value]


@contextmanager
def hdf5_access_lock(lock: Any | None):
    """Serialize HDF5 access when a multiprocessing lock is provided."""

    if lock is None:
        yield
        return
    with lock:
        yield


def _h5_has_dataset(group: h5py.Group, path: str) -> bool:
    try:
        return isinstance(group[path], h5py.Dataset)
    except KeyError:
        return False


def _field_datasets_have_expected_shape(group: h5py.Group) -> bool:
    if not _h5_has_dataset(group, "qm/positions_angs"):
        return False
    n_qm = int(group["qm/positions_angs"].shape[0])
    return (
        _h5_has_dataset(group, POTENTIAL_DATASET)
        and _h5_has_dataset(group, FIELD_DATASET)
        and tuple(group[POTENTIAL_DATASET].shape) == (n_qm, 1)
        and tuple(group[FIELD_DATASET].shape) == (n_qm, 3)
    )


def qm_mm_field_is_complete(group: h5py.Group) -> bool:
    return bool(group.attrs.get("qm_mm_field_complete", False)) and _field_datasets_have_expected_shape(group)


def cleanup_qm_mm_field(group: h5py.Group) -> None:
    """Remove partial field datasets and mark the field patch as incomplete."""

    for path in (POTENTIAL_DATASET, FIELD_DATASET):
        if _h5_has_dataset(group, path):
            del group[path]
    group.attrs["qm_mm_field_complete"] = False


def iter_pending_groups(
    h5_dir: Path,
    prefix: str,
    *,
    overwrite: bool = False,
    cleanup_incomplete: bool = True,
    limit: int = 0,
) -> tuple[list[tuple[Path, str]], dict[str, int]]:
    """Scan complete QMField groups that need V/E patching."""

    entries: list[tuple[Path, str]] = []
    stats = {
        "files": 0,
        "base_complete": 0,
        "already_done": 0,
        "scheduled": 0,
        "incomplete_seen": 0,
        "incomplete_cleaned": 0,
    }
    limit = max(0, int(limit or 0))
    stop_scan = False
    for path in sorted(h5_dir.glob(f"{prefix}*.h5")):
        if stop_scan:
            break
        stats["files"] += 1
        mode = "a" if cleanup_incomplete else "r"
        with h5py.File(path, mode, libver="latest") as h5:
            dirty = False
            for name in sorted(h5.keys()):
                obj = h5[name]
                if not isinstance(obj, h5py.Group) or not bool(obj.attrs.get("complete", False)):
                    continue
                stats["base_complete"] += 1
                is_done = qm_mm_field_is_complete(obj)
                if is_done and not overwrite:
                    stats["already_done"] += 1
                    continue
                if not is_done and (
                    bool(obj.attrs.get("qm_mm_field_complete", False))
                    or _h5_has_dataset(obj, POTENTIAL_DATASET)
                    or _h5_has_dataset(obj, FIELD_DATASET)
                ):
                    stats["incomplete_seen"] += 1
                    if cleanup_incomplete:
                        print(f"[resume] removing incomplete field {path.name}:{name}", flush=True)
                        cleanup_qm_mm_field(obj)
                        stats["incomplete_cleaned"] += 1
                        dirty = True
                entries.append((path, str(name)))
                if limit > 0 and len(entries) >= limit:
                    stop_scan = True
                    break
            if dirty:
                h5.flush()
    stats["scheduled"] = len(entries)
    return entries, stats


def read_system_task(h5_path: Path, system: str, h5_lock: Any | None = None) -> dict[str, Any]:
    """CPU producer: read the minimal arrays needed for the V/E calculation."""

    with hdf5_access_lock(h5_lock), h5py.File(h5_path, "r", libver="latest") as h5:
        if system not in h5 or not isinstance(h5[system], h5py.Group):
            raise KeyError(f"{h5_path}:{system} is not a system group")
        g = h5[system]
        if not bool(g.attrs.get("complete", False)):
            raise ValueError(f"{h5_path}:{system} is not complete")

        qm_positions = g["qm/positions_angs"][:].astype(np.float32)
        mm_positions = g["mm/positions_angs"][:].astype(np.float32)
        mm_charges = g["mm/charges_e"][:].astype(np.float32)

    return {
        "source_h5": str(h5_path),
        "system": str(system),
        "qm_positions": qm_positions,
        "mm_positions": mm_positions,
        "mm_charges": mm_charges,
        "cpu_seconds": 0.0,
    }


def _compute_mm_field_torch(
    qm_positions: np.ndarray,
    mm_positions: np.ndarray,
    mm_charges: np.ndarray,
    *,
    gpu_id: int,
    target_chunk_size: int,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute point-charge V/E on one GPU with target-point chunking."""

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this patch script")
    torch.cuda.set_device(int(gpu_id))
    device = torch.device(f"cuda:{int(gpu_id)}")

    qm = torch.as_tensor(qm_positions, dtype=torch.float32, device=device)
    mm = torch.as_tensor(mm_positions, dtype=torch.float32, device=device)
    q = torch.as_tensor(mm_charges, dtype=torch.float32, device=device)
    n_qm = int(qm.shape[0])

    if n_qm == 0:
        return np.zeros((0, 1), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    if int(mm.shape[0]) == 0:
        return np.zeros((n_qm, 1), dtype=np.float32), np.zeros((n_qm, 3), dtype=np.float32)

    v_chunks = []
    e_chunks = []
    chunk_size = max(1, int(target_chunk_size))
    eps2 = float(eps) * float(eps)

    with torch.no_grad():
        for qm_chunk in torch.split(qm, chunk_size, dim=0):
            diff = qm_chunk[:, None, :] - mm[None, :, :]
            dist2 = torch.sum(diff * diff, dim=-1).clamp_min(eps2)
            inv_r = torch.rsqrt(dist2)

            v_i = (_KE_EV_ANG * q[None, :] * inv_r).sum(dim=1, keepdim=True)
            inv_r3 = inv_r * inv_r * inv_r
            e_i = (_KE_EV_ANG * q[None, :, None] * diff * inv_r3[:, :, None]).sum(dim=1)
            v_chunks.append(v_i.detach().cpu())
            e_chunks.append(e_i.detach().cpu())

    potential = torch.cat(v_chunks, dim=0).numpy().astype(np.float32, copy=False)
    field = torch.cat(e_chunks, dim=0).numpy().astype(np.float32, copy=False)
    return potential, field


def build_gpu_payload(task: dict[str, Any], args: argparse.Namespace, gpu_id: int) -> dict[str, Any]:
    """GPU consumer: compute V/E and return a write-ready payload."""

    t0 = time.perf_counter()
    potential, field = _compute_mm_field_torch(
        task["qm_positions"],
        task["mm_positions"],
        task["mm_charges"],
        gpu_id=int(gpu_id),
        target_chunk_size=int(args.target_chunk_size),
        eps=float(args.eps),
    )
    if not np.isfinite(potential).all() or not np.isfinite(field).all():
        raise FloatingPointError(f"{task['system']}: computed V/E contains NaN/Inf")

    gpu_seconds = float(time.perf_counter() - t0)
    field_norm = np.linalg.norm(field.astype(np.float64), axis=1)
    payload = {
        "source_h5": task["source_h5"],
        "system": task["system"],
        "qm_mm_potential": potential,
        "qm_mm_field": field,
        "num_qm_atoms": int(potential.shape[0]),
        "num_mm_atoms": int(task["mm_charges"].shape[0]),
        "cpu_seconds": float(task.get("cpu_seconds", 0.0)),
        "gpu_seconds": gpu_seconds,
        "target_chunk_size": int(args.target_chunk_size),
        "eps": float(args.eps),
        "potential_min_eV": float(np.min(potential)) if len(potential) else 0.0,
        "potential_max_eV": float(np.max(potential)) if len(potential) else 0.0,
        "field_norm_max_eV_per_angs": float(np.max(field_norm)) if len(field_norm) else 0.0,
    }
    print(
        f"[gpu-{gpu_id}] {task['system']}: qm={payload['num_qm_atoms']} "
        f"mm={payload['num_mm_atoms']} chunk={payload['target_chunk_size']} "
        f"time={gpu_seconds:.2f}s |V|=[{payload['potential_min_eV']:.3g},"
        f"{payload['potential_max_eV']:.3g}] |E|max={payload['field_norm_max_eV_per_angs']:.3g}",
        flush=True,
    )
    return payload


def write_dataset(group: h5py.Group, name: str, data: Any, compression: str | None = "lzf") -> h5py.Dataset:
    if name in group:
        del group[name]
    arr = np.asarray(data)
    comp = None if arr.shape == () else compression
    return group.create_dataset(name, data=arr, compression=comp)


def write_qm_mm_field(h5: h5py.File, payload: dict[str, Any], args: argparse.Namespace) -> None:
    """Atomically write V/E datasets to one complete system group."""

    system = payload["system"]
    if system not in h5 or not isinstance(h5[system], h5py.Group):
        raise KeyError(f"{system} not found in {h5.filename}")
    g = h5[system]
    if not bool(g.attrs.get("complete", False)):
        raise ValueError(f"{system} is not a complete QMField group")

    n_qm = int(g["qm/positions_angs"].shape[0])
    potential = np.asarray(payload["qm_mm_potential"], dtype=np.float32)
    field = np.asarray(payload["qm_mm_field"], dtype=np.float32)
    if potential.shape != (n_qm, 1):
        raise ValueError(f"{system}: potential shape {potential.shape} != {(n_qm, 1)}")
    if field.shape != (n_qm, 3):
        raise ValueError(f"{system}: field shape {field.shape} != {(n_qm, 3)}")

    g.attrs["qm_mm_field_complete"] = False
    g.attrs["qm_mm_field_schema_version"] = FIELD_SCHEMA_VERSION
    g.attrs["qm_mm_field_backend"] = "torch_gpu"
    g.attrs["qm_mm_field_coordinate_unit"] = "angstrom"
    g.attrs["qm_mm_potential_unit"] = "eV"
    g.attrs["qm_mm_field_unit"] = "eV/angstrom"
    g.attrs["qm_mm_field_formula"] = "V=sum ke*q/r; E=sum ke*q*(r_i-r_j)/r^3"

    qmg = g["qm"]
    d_v = write_dataset(qmg, "qm_mm_potential", potential)
    d_e = write_dataset(qmg, "qm_mm_field", field)
    d_v.attrs["unit"] = "eV"
    d_v.attrs["source"] = "MM point charges"
    d_e.attrs["unit"] = "eV/angstrom"
    d_e.attrs["source"] = "MM point charges"

    mg = g.require_group("metadata")
    write_dataset(mg, "qm_mm_field_gpu_seconds", np.asarray(payload["gpu_seconds"], dtype=np.float32), compression=None)
    write_dataset(mg, "qm_mm_field_cpu_seconds", np.asarray(payload.get("cpu_seconds", 0.0), dtype=np.float32), compression=None)
    write_dataset(mg, "qm_mm_field_target_chunk_size", np.asarray(payload["target_chunk_size"], dtype=np.int32), compression=None)
    write_dataset(mg, "qm_mm_field_eps", np.asarray(payload["eps"], dtype=np.float32), compression=None)
    write_dataset(mg, "qm_mm_field_num_mm_atoms", np.asarray(payload["num_mm_atoms"], dtype=np.int32), compression=None)
    write_dataset(mg, "qm_mm_potential_min_eV", np.asarray(payload["potential_min_eV"], dtype=np.float32), compression=None)
    write_dataset(mg, "qm_mm_potential_max_eV", np.asarray(payload["potential_max_eV"], dtype=np.float32), compression=None)
    write_dataset(
        mg,
        "qm_mm_field_norm_max_eV_per_angs",
        np.asarray(payload["field_norm_max_eV_per_angs"], dtype=np.float32),
        compression=None,
    )

    g.attrs["qm_mm_field_complete"] = True


def cleanup_failed_field_write(h5: h5py.File, system: str) -> None:
    if system not in h5 or not isinstance(h5[system], h5py.Group):
        return
    cleanup_qm_mm_field(h5[system])
    h5.flush()


def _put_with_monitor(
    q: mp.Queue,
    item: Any,
    stop_event: Any,
    label: str,
    timeout: float = 5.0,
    alive_processes: list[mp.Process] | None = None,
) -> None:
    """Queue.put with stop-event checks so upstream workers do not hang forever."""

    while True:
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError(f"{label}: downstream worker failed")
        if alive_processes is not None and alive_processes and not any(p.is_alive() for p in alive_processes):
            raise RuntimeError(f"{label}: all downstream workers exited")
        try:
            q.put(item, timeout=timeout)
            return
        except queue.Full:
            print(f"[queue-wait] {label}: queue full", flush=True)


def writer_loop(
    write_q: mp.Queue,
    args: argparse.Namespace,
    stop_event: Any | None = None,
    h5_lock: Any | None = None,
) -> None:
    """Single HDF5 writer process for in-place shard updates."""

    written_total = 0
    try:
        while True:
            item = write_q.get()
            if item is None:
                print("[writer] received stop signal", flush=True)
                break
            if not item.get("ok", True):
                print(f"[writer] upstream failed system={item.get('system')} error={item.get('error')}", flush=True)
                continue
            payload = item["payload"]
            system = payload["system"]
            source_h5 = Path(payload["source_h5"])
            try:
                with hdf5_access_lock(h5_lock), h5py.File(source_h5, "a", libver="latest") as h5:
                    write_qm_mm_field(h5, payload, args)
                    h5.flush()
                written_total += 1
                print(
                    f"[writer] written_total={written_total} shard={source_h5.name} "
                    f"system={system} wrote={POTENTIAL_DATASET},{FIELD_DATASET}",
                    flush=True,
                )
            except Exception as exc:
                try:
                    with hdf5_access_lock(h5_lock), h5py.File(source_h5, "a", libver="latest") as h5:
                        cleanup_failed_field_write(h5, system)
                except Exception:
                    print(f"[writer-cleanup-fail] {system}", file=sys.stderr, flush=True)
                    traceback.print_exc()
                print(f"[writer-fail] {system}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc()
    except BaseException:
        if stop_event is not None:
            stop_event.set()
        print("[writer-fatal]", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise


def cpu_worker_loop(
    worker_id: int,
    job_q: mp.Queue,
    ready_q: mp.Queue,
    write_q: mp.Queue,
    args: argparse.Namespace,
    stop_event: Any,
    h5_lock: Any | None = None,
) -> None:
    """CPU producer: read QM/MM arrays from source HDF5 groups."""

    try:
        while True:
            item = job_q.get()
            if item is None:
                break
            h5_path, system = item
            t0 = time.perf_counter()
            try:
                task = read_system_task(Path(h5_path), str(system), h5_lock=h5_lock)
                task["cpu_seconds"] = float(time.perf_counter() - t0)
                print(
                    f"[cpu-{worker_id}] {system}: qm={len(task['qm_positions'])} "
                    f"mm={len(task['mm_charges'])} read={task['cpu_seconds']:.2f}s",
                    flush=True,
                )
                _put_with_monitor(ready_q, task, stop_event, f"cpu-{worker_id} ready_q")
            except Exception as exc:
                print(f"[cpu-fail] {system}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc()
                _put_with_monitor(
                    write_q,
                    {"ok": False, "system": system, "error": f"{type(exc).__name__}: {exc}"},
                    stop_event,
                    f"cpu-{worker_id} write_q failure",
                )
    except BaseException:
        if stop_event is not None:
            stop_event.set()
        print(f"[cpu-{worker_id}-fatal]", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise


def gpu_worker_loop(
    worker_id: int,
    gpu_id: int,
    ready_q: mp.Queue,
    write_q: mp.Queue,
    args: argparse.Namespace,
    stop_event: Any,
) -> None:
    """GPU consumer: compute V/E for each ready task."""

    try:
        while True:
            task = ready_q.get()
            if task is None:
                print(f"[gpu-{gpu_id}] stop", flush=True)
                break
            system = task.get("system", "<unknown>")
            try:
                payload = build_gpu_payload(task, args, int(gpu_id))
                _put_with_monitor(write_q, {"ok": True, "payload": payload}, stop_event, f"gpu-{gpu_id} write_q")
            except Exception as exc:
                print(f"[gpu-fail] {system}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc()
                _put_with_monitor(
                    write_q,
                    {"ok": False, "system": system, "error": f"{type(exc).__name__}: {exc}"},
                    stop_event,
                    f"gpu-{gpu_id} write_q failure",
                )
    except BaseException:
        if stop_event is not None:
            stop_event.set()
        print(f"[gpu-{gpu_id}-fatal]", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise


def run_sequential(entries: list[tuple[Path, str]], args: argparse.Namespace) -> None:
    """Small-scale debug path: CPU read, GPU compute, and HDF5 write in one process."""

    gpu_id = int(args.gpu_ids[0])
    for i, (h5_path, system) in enumerate(entries, 1):
        try:
            t0 = time.perf_counter()
            task = read_system_task(h5_path, system)
            task["cpu_seconds"] = float(time.perf_counter() - t0)
            payload = build_gpu_payload(task, args, gpu_id)
            with h5py.File(h5_path, "a", libver="latest") as h5:
                write_qm_mm_field(h5, payload, args)
                h5.flush()
            print(f"[seq] {i}/{len(entries)} {system}: wrote {h5_path.name}", flush=True)
        except Exception as exc:
            try:
                with h5py.File(h5_path, "a", libver="latest") as h5:
                    cleanup_failed_field_write(h5, system)
            except Exception:
                print(f"[cleanup-fail] {system}", file=sys.stderr, flush=True)
                traceback.print_exc()
            print(f"[fail] {system}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()


def run_parallel(entries: list[tuple[Path, str]], args: argparse.Namespace) -> None:
    """Producer/consumer pipeline with CPU readers, GPU workers, and one writer."""

    ctx = mp.get_context("spawn")
    job_q = ctx.Queue(maxsize=max(1, int(args.task_queue_size)))
    ready_q = ctx.Queue(maxsize=max(1, int(args.ready_queue_size)))
    write_q = ctx.Queue(maxsize=max(1, int(args.write_queue_size)))
    stop_event = ctx.Event()
    h5_lock = ctx.Lock()

    writer = ctx.Process(target=writer_loop, args=(write_q, args, stop_event, h5_lock), name="qmfield-mm-field-writer")
    writer.start()

    cpu_workers = []
    for i in range(max(1, int(args.num_cpu_workers))):
        p = ctx.Process(
            target=cpu_worker_loop,
            args=(i, job_q, ready_q, write_q, args, stop_event, h5_lock),
            name=f"qmfield-mm-field-cpu-{i}",
        )
        p.start()
        cpu_workers.append(p)

    gpu_workers = []
    for i, gpu_id in enumerate(args.gpu_ids):
        p = ctx.Process(
            target=gpu_worker_loop,
            args=(i, int(gpu_id), ready_q, write_q, args, stop_event),
            name=f"qmfield-mm-field-gpu-{gpu_id}",
        )
        p.start()
        gpu_workers.append(p)

    for h5_path, system in entries:
        _put_with_monitor(job_q, (str(h5_path), str(system)), stop_event, "main job_q", alive_processes=cpu_workers)
    for _ in cpu_workers:
        _put_with_monitor(job_q, None, stop_event, "main job_q stop", alive_processes=cpu_workers)

    for p in cpu_workers:
        p.join()
    for _ in gpu_workers:
        _put_with_monitor(ready_q, None, stop_event, "main ready_q stop", alive_processes=gpu_workers)
    for p in gpu_workers:
        p.join()
    _put_with_monitor(write_q, None, stop_event, "main write_q stop", alive_processes=[writer])
    writer.join()

    failed = [p for p in cpu_workers + gpu_workers + [writer] if p.exitcode not in (0, None)]
    if failed:
        raise RuntimeError(
            "Some QMField MM-field patch workers failed: "
            + ", ".join(f"{p.name}={p.exitcode}" for p in failed)
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Patch QMField HDF5 groups with precomputed QM-atom MM V/E.")
    parser.add_argument("--base_h5_dir", type=Path, default=Path("/home/hk/project/QMField_hdf5"))
    parser.add_argument("--base_prefix", default="qmfield_")
    parser.add_argument("--overwrite", action="store_true", help="Recompute systems that already have complete V/E datasets.")
    parser.add_argument("--cleanup_incomplete_on_resume", dest="cleanup_incomplete_on_resume", action="store_true", default=True)
    parser.add_argument("--no_cleanup_incomplete_on_resume", dest="cleanup_incomplete_on_resume", action="store_false")
    parser.add_argument("--gpu", default="0", help="Single-GPU compatibility flag; also accepts comma-separated IDs.")
    parser.add_argument("--gpu_ids", default=None, help="Comma-separated GPU IDs, e.g. 0,1,2. Overrides --gpu.")
    parser.add_argument("--num_cpu_workers", type=int, default=4)
    parser.add_argument("--target_chunk_size", type=int, default=1024)
    parser.add_argument("--eps", type=float, default=1.0e-8)
    parser.add_argument("--task_queue_size", type=int, default=64)
    parser.add_argument("--ready_queue_size", type=int, default=8)
    parser.add_argument("--write_queue_size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sequential", action="store_true", help="Run a single-process debug path.")
    parser.add_argument("--dry_run", action="store_true", help="Only scan and report pending systems; do not compute or write.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    args.gpu_ids = _parse_gpu_ids(args.gpu_ids if args.gpu_ids is not None else args.gpu)
    if not args.gpu_ids:
        raise ValueError("No GPU specified; use --gpu 0 or --gpu_ids 0,1")

    entries, stats = iter_pending_groups(
        args.base_h5_dir,
        str(args.base_prefix),
        overwrite=bool(args.overwrite),
        cleanup_incomplete=bool(args.cleanup_incomplete_on_resume) and not bool(args.dry_run),
        limit=int(args.limit or 0),
    )
    print(
        f"[main] base_h5_dir={args.base_h5_dir} prefix={args.base_prefix} "
        f"gpu_ids={args.gpu_ids} cpu_workers={args.num_cpu_workers} "
        f"chunk={args.target_chunk_size} overwrite={args.overwrite} "
        f"limit={args.limit if args.limit else 'FULL'} stats={stats}",
        flush=True,
    )
    if args.dry_run:
        for h5_path, system in entries[:20]:
            print(f"[dry-run] {h5_path.name}:{system}", flush=True)
        if len(entries) > 20:
            print(f"[dry-run] ... {len(entries) - 20} more", flush=True)
        return 0
    if not entries:
        print("[main] no pending systems", flush=True)
        return 0

    if args.sequential:
        run_sequential(entries, args)
    else:
        run_parallel(entries, args)
    print("[main] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
