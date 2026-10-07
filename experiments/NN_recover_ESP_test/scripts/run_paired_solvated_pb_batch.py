#!/usr/bin/env python3
"""Run the matched AO-density-PB / NN-density-PB benchmark over a manifest.

Every spawned worker is deliberately restricted to one physical GPU before it
imports PyTorch, CuPy or GPU4PySCF.  The worker holds one strict NN deployment
in memory and processes dynamically assigned systems, while AO and NN fields
for each system share an identical PB lattice constructed inside the paired
runner.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _resolve_data_path(value: str) -> Path:
    """Resolve a manifest path against the published release data root."""

    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        root = os.environ.get("PLSURFACE_ESP_DATA_ROOT")
        if not root:
            raise RuntimeError(
                f"relative manifest path {str(value)!r} requires "
                "$PLSURFACE_ESP_DATA_ROOT"
            )
        path = Path(root).expanduser() / path
    return path.resolve()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _tasks(manifest_path: Path, maximum: int | None) -> list[dict[str, str]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = payload.get("systems", payload) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError("manifest must be a list or have systems[]")
    tasks: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        raw_system_dir = str(row.get("source_dir") or row.get("system_dir") or "").strip()
        raw_surface_dir = str(row.get("existing_surface_dir") or "").strip()
        system_dir = str(_resolve_data_path(raw_system_dir)) if raw_system_dir else ""
        surface_dir = str(_resolve_data_path(raw_surface_dir)) if raw_surface_dir else ""
        system_id = str(row.get("system_id") or Path(system_dir).name).strip()
        if not system_dir or not surface_dir or not system_id:
            raise ValueError(f"manifest row lacks source_dir, existing_surface_dir or system_id: {row}")
        if system_id in seen:
            raise ValueError(f"duplicate system_id in paired manifest: {system_id}")
        if not Path(system_dir).is_dir() or not Path(surface_dir).is_dir():
            raise FileNotFoundError(f"missing source/surface directory for {system_id}")
        seen.add(system_id)
        tasks.append({"system_id": system_id, "system_dir": str(Path(system_dir).resolve()), "surface_dir": str(Path(surface_dir).resolve())})
    return tasks if maximum is None else tasks[: max(0, int(maximum))]


def _parse_devices(value: str) -> list[str]:
    devices = [part.strip().split(":", 1)[-1] for part in str(value).split(",") if part.strip()]
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("--devices must be a nonempty comma-separated list without duplicates")
    return devices


def _worker_environment(device: str, cpus: list[int], threads: int) -> list[int]:
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(threads)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cpus))
        return sorted(os.sched_getaffinity(0))
    return cpus


def _worker(rank: int, device: str, cpus: list[int], threads: int, work: Any, result: Any, options: dict[str, Any]) -> None:
    try:
        affinity = _worker_environment(device, cpus, threads)
        import torch
        from src.surface_esp.contracts import NumericalSpecification, load_surface_esp_profile
        from src.surface_esp.density_source import StrictDensityModel
        from src.surface_esp.paired_solvated_pb import PairedSolvatedPBRequest, run_paired_solvated_pb_surface_esp
        from src.surface_esp.pb import PBSpecification

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError(f"isolated worker needs exactly one CUDA device, sees {torch.cuda.device_count()}")
        torch.cuda.set_device(0)
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        profile = load_surface_esp_profile(options["profile"])
        numerics = NumericalSpecification(
            **{
                **asdict(profile.numerics),
                "device": "cuda:0",
                "grid_device": "cuda:0" if profile.numerics.grid_backend == "gpu4pyscf" else None,
                "coulomb_device": "cuda:0" if profile.numerics.coulomb_backend == "torch_cuda" else None,
                "cpu_workers": threads,
            }
        )
        model = StrictDensityModel(
            profile.deployment.model_config_path,
            profile.deployment.checkpoint_path,
            device=torch.device("cuda:0"),
            probe_batch_size=numerics.probe_batch_size,
        )
        pb = PBSpecification(**options["pb"])
        result.put({"event": "ready", "rank": rank, "device": device, "affinity": affinity, "gpu": torch.cuda.get_device_name(0)})
    except Exception as exc:
        result.put({"event": "startup_failed", "rank": rank, "device": device, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        return
    while True:
        task = work.get()
        if task is None:
            return
        started = time.perf_counter()
        out = Path(options["run_dir"]) / "systems" / task["system_id"]
        record: dict[str, Any] = {**task, "output_dir": str(out), "rank": rank, "device": device, "started_utc": _now()}
        try:
            if options["resume"] and (out / "metadata.json").is_file():
                record.update({"ok": True, "resumed": True})
            else:
                request = PairedSolvatedPBRequest(
                    system_dir=Path(task["system_dir"]),
                    existing_surface_dir=Path(task["surface_dir"]),
                    output_dir=out,
                    deployment=profile.deployment,
                    state=profile.state,
                    surface=profile.surface,
                    numerics=numerics,
                    pb=pb,
                    ao_density_backend=options["ao_density_backend"],
                    density_chunk_size=options["density_chunk_size"],
                    reaction_becke_grid_level=options["reaction_becke_grid_level"],
                    fmm_target_chunk_size=options["fmm_target_chunk_size"],
                    fmm_target_workers=options["fmm_target_workers"],
                    fmm_source_compression_angs=options["fmm_source_compression_angs"],
                )
                completed = run_paired_solvated_pb_surface_esp(request, density_model=model)
                record.update({"ok": True, "resumed": False, "metrics": completed.metrics})
        except Exception as exc:
            record.update({"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        finally:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        record["elapsed_seconds"] = float(time.perf_counter() - started)
        record["finished_utc"] = _now()
        result.put({"event": "result", "record": record})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--profile", default="configs/surface_esp/protein_only_holo_anchored_r2scan3c.yaml")
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--cpu-workers", type=int, default=24)
    parser.add_argument("--max-systems", type=int, default=None, help="Use 4 for the numerical gate; omit for all 30 frozen rows.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ao-density-backend", choices=["gpu4pyscf", "cpu"], default="gpu4pyscf")
    parser.add_argument("--density-chunk-size", type=int, default=4096)
    parser.add_argument(
        "--reaction-becke-grid-level",
        type=int,
        default=None,
        help="Atom-centred reaction-source grid level; defaults to the frozen deployment default.",
    )
    parser.add_argument("--pb-grid-spacing-angs", type=float, default=1.0)
    parser.add_argument("--pb-grid-padding-angs", type=float, default=12.0)
    parser.add_argument("--eps-in", type=float, default=2.0)
    parser.add_argument("--eps-out", type=float, default=78.5)
    parser.add_argument("--smooth-width-angs", type=float, default=0.75)
    parser.add_argument("--ionic-strength-m", type=float, default=0.0)
    parser.add_argument("--source-smoothing-angs", type=float, default=0.0)
    parser.add_argument("--cg-rtol", type=float, default=1.0e-6)
    parser.add_argument("--cg-maxiter", type=int, default=600)
    parser.add_argument("--fmm-eps", type=float, default=1.0e-6)
    parser.add_argument(
        "--fmm-target-chunk-size",
        type=int,
        default=65536,
        help="Maximum FMM targets per call; bounds level-1 PB-interface memory.",
    )
    parser.add_argument(
        "--fmm-target-workers",
        type=int,
        default=1,
        help=(
            "Spawned CPU-only processes used for independent FMM target blocks per GPU worker; "
            "1 preserves the serial backend and higher values require a host-RAM benchmark."
        ),
    )
    parser.add_argument(
        "--fmm-source-compression-angs",
        type=float,
        default=0.25,
        help="CIC spacing for level-1 electron FMM sources; 0 disables compression for a diagnostic only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    devices = _parse_devices(args.devices)
    if args.cpu_workers <= 0 or args.cpu_workers % len(devices):
        raise ValueError("--cpu-workers must be positive and divisible by number of devices")
    if args.density_chunk_size <= 0:
        raise ValueError("--density-chunk-size must be positive")
    if args.fmm_target_chunk_size <= 0:
        raise ValueError("--fmm-target-chunk-size must be positive")
    if args.fmm_target_workers <= 0:
        raise ValueError("--fmm-target-workers must be positive")
    if args.fmm_source_compression_angs < 0.0:
        raise ValueError("--fmm-source-compression-angs must be nonnegative")
    tasks = _tasks(Path(args.manifest).expanduser().resolve(), args.max_systems)
    if not tasks:
        raise ValueError("no tasks selected")
    threads = args.cpu_workers // len(devices)
    available = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or args.cpu_workers))
    if len(available) < args.cpu_workers:
        raise RuntimeError(f"only {len(available)} CPUs available for requested {args.cpu_workers}")
    affinity = [available[i * threads : (i + 1) * threads] for i in range(len(devices))]
    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    # Resolve this before writing run.json so every artifact states the actual
    # quadrature used.  A level-0 Becke rule was adequate for a neutral smoke
    # case but failed the NN vacuum-source audit on a charged tail system.
    if args.reaction_becke_grid_level is None:
        from src.surface_esp.contracts import load_surface_esp_profile

        reaction_becke_grid_level = int(
            load_surface_esp_profile(Path(args.profile).expanduser().resolve()).deployment.default_grid_level
        )
    else:
        reaction_becke_grid_level = int(args.reaction_becke_grid_level)
    if reaction_becke_grid_level < 0:
        raise ValueError("--reaction-becke-grid-level must be nonnegative")
    options = {
        "profile": str(Path(args.profile).expanduser().resolve()),
        "run_dir": str(run_dir),
        "resume": bool(args.resume),
        "ao_density_backend": args.ao_density_backend,
        "density_chunk_size": args.density_chunk_size,
        "reaction_becke_grid_level": reaction_becke_grid_level,
        "fmm_target_chunk_size": int(args.fmm_target_chunk_size),
        "fmm_target_workers": int(args.fmm_target_workers),
        "fmm_source_compression_angs": float(args.fmm_source_compression_angs),
        "pb": {
            "grid_spacing_angs": args.pb_grid_spacing_angs,
            "grid_padding_angs": args.pb_grid_padding_angs,
            "eps_in": args.eps_in,
            "eps_out": args.eps_out,
            "smooth_width_angs": args.smooth_width_angs,
            "ionic_strength_m": args.ionic_strength_m,
            "source_smoothing_angs": args.source_smoothing_angs,
            "fmm_eps": args.fmm_eps,
            "cg_rtol": args.cg_rtol,
            "cg_maxiter": args.cg_maxiter,
        },
    }
    _write_json(run_dir / "run.json", {"created_utc": _now(), "tasks": tasks, "devices": devices, "threads_per_worker": threads, "affinity": affinity, "options": options})
    context = mp.get_context("spawn")
    work, results = context.Queue(), context.Queue()
    processes = [
        context.Process(target=_worker, args=(rank, device, affinity[rank], threads, work, results, options), name=f"paired-pb-gpu-{device}")
        for rank, device in enumerate(devices)
    ]
    for process in processes:
        process.start()
    ready: dict[int, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    try:
        while len(ready) + len(failures) < len(processes):
            event = results.get(timeout=900)
            if event["event"] == "ready":
                ready[event["rank"]] = event
                print(f"[ready] rank={event['rank']} gpu={event['device']} {event['gpu']}", flush=True)
            else:
                failures.append(event)
                print(f"[startup_failed] rank={event['rank']} {event['error']}", flush=True)
        if failures:
            raise RuntimeError("one or more workers did not start")
        for task in tasks:
            work.put(task)
        for _ in processes:
            work.put(None)
        while len(records) < len(tasks):
            event = results.get(timeout=7200)
            if event.get("event") != "result":
                continue
            records.append(event["record"])
            record = event["record"]
            print(f"[result] {len(records)}/{len(tasks)} {record['system_id']} ok={record['ok']} {record['elapsed_seconds']:.1f}s", flush=True)
            _write_json(run_dir / "batch_summary.json", {"updated_utc": _now(), "ready": ready, "startup_failures": failures, "records": records, "task_count": len(tasks), "ok_count": sum(bool(row.get("ok")) for row in records)})
    except queue.Empty as exc:
        raise RuntimeError("timed out waiting for paired PB worker event") from exc
    finally:
        for _ in processes:
            try:
                work.put_nowait(None)
            except Exception:
                pass
        for process in processes:
            process.join(timeout=20)
            if process.is_alive():
                process.terminate()
    _write_json(run_dir / "batch_summary.json", {"updated_utc": _now(), "ready": ready, "startup_failures": failures, "records": records, "task_count": len(tasks), "ok_count": sum(bool(row.get("ok")) for row in records)})


if __name__ == "__main__":
    main()
