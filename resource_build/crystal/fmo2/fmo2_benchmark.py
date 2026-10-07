#!/usr/bin/env python3
"""Benchmark real FMO2 ORCA jobs across atom counts and MPI process counts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import psutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pdbbind_prepare.fmo2.core import build_final_jobs  # noqa: E402
from pdbbind_prepare.fmo2.models import FragmentSpec, JobSpec  # noqa: E402
from pdbbind_prepare.fmo2.orca import materialize_job  # noqa: E402
from pdbbind_prepare.fmo2.state import read_json, write_json_atomic  # noqa: E402


ORCA_DEFAULT = os.environ.get("ORCA_PATH", "orca")
MPI_ROOT_DEFAULT = os.environ.get(
    "FMO2_MPI_ROOT",
    str(Path(shutil.which("mpirun") or "/usr/bin/mpirun").resolve().parent.parent),
)
ATOM_BINS = (
    (1, 20),
    (21, 30),
    (31, 40),
    (41, 50),
    (51, 60),
    (61, 80),
    (81, 100),
    (101, 120),
    (121, 150),
    (151, 180),
    (181, 220),
    (221, 300),
)
SCF_CYCLES_RE = re.compile(r"SCF CONVERGED AFTER\s+(\d+)\s+CYCLES", re.I)
ENERGY_RE = re.compile(r"(?m)^\s*FINAL SINGLE POINT ENERGY\s+([-+0-9.EeDd]+)\s*$")
SCF_ITERATION_RE = re.compile(r"(?m)^\s*(\d+)\s+[-+]\d+\.\d+\s+[-+0-9.Ee]+\s+")


def _percentile(values: Iterable[float], percentile: float) -> float | None:
    ordered = sorted(float(x) for x in values)
    if not ordered:
        return None
    rank = (len(ordered) - 1) * percentile / 100.0
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    fraction = rank - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def _bin_name(low: int, high: int) -> str:
    return f"{low:04d}_{high:04d}"


def _safe_id(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


def _executable_path(raw: str) -> Path:
    """Resolve either an explicit path or a command available on ``PATH``."""

    discovered = shutil.which(raw)
    return Path(discovered or raw).resolve()


def _candidate_jobs(campaign_root: Path) -> list[JobSpec]:
    jobs: list[JobSpec] = []
    for system_dir in sorted((campaign_root / "systems").iterdir()):
        if not system_dir.is_dir():
            continue
        manifest = read_json(system_dir / "system_manifest.json")
        fragments = [FragmentSpec.from_dict(raw) for raw in manifest["fragments"]]
        initial = system_dir / "scc/cycle_000/input_charges.npz"
        jobs.extend(build_final_jobs(campaign_root, system_dir, fragments, initial))
    return jobs


def _select_cases(candidates: list[JobSpec], low: int, high: int, count: int) -> list[JobSpec]:
    pool = [job for job in candidates if low <= job.atom_count <= high]
    if not pool:
        return []
    pool.sort(key=lambda job: (job.atom_count, job.system_id, job.job_id))
    target_count = min(count, len(pool))
    observed_low, observed_high = pool[0].atom_count, pool[-1].atom_count
    targets = [
        observed_low + (observed_high - observed_low) * i / max(1, target_count - 1)
        for i in range(target_count)
    ]
    selected: list[JobSpec] = []
    used_systems: set[str] = set()
    for target in targets:
        ranked = sorted(
            pool,
            key=lambda job: (
                job.system_id in used_systems,
                job in selected,
                abs(job.atom_count - target),
                job.system_id,
                job.job_id,
            ),
        )
        chosen = next(job for job in ranked if job not in selected)
        selected.append(chosen)
        used_systems.add(chosen.system_id)
    return selected


def build_plan(campaign_root: Path, output_root: Path, cases_per_bin: int) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    candidates = _candidate_jobs(campaign_root)
    cases: list[dict[str, Any]] = []
    for low, high in ATOM_BINS:
        selected = _select_cases(candidates, low, high, cases_per_bin)
        for ordinal, job in enumerate(selected, 1):
            case_id = _safe_id(
                f"b{low:04d}_{high:04d}_{ordinal:02d}_{job.system_id}_{job.job_kind}_{job.job_id}"
            )
            base_dir = output_root / "cases" / case_id / "base"
            inp, pc = materialize_job(job, base_dir)
            cases.append(
                {
                    "case_id": case_id,
                    "atom_bin": _bin_name(low, high),
                    "atom_bin_min": low,
                    "atom_bin_max": high,
                    "atom_count": job.atom_count,
                    "system_id": job.system_id,
                    "job_id": job.job_id,
                    "job_kind": job.job_kind,
                    "fragment_ids": list(job.fragment_ids),
                    "charge": job.charge,
                    "multiplicity": job.multiplicity,
                    "base_input": str(inp.relative_to(output_root)),
                    "base_point_charges": str(pc.relative_to(output_root)),
                }
            )
    plan = {
        "schema_version": 2,
        "campaign_root": str(campaign_root.resolve()),
        "output_root": ".",
        "cases_per_bin_requested": cases_per_bin,
        "candidate_job_count": len(candidates),
        "cases": cases,
    }
    write_json_atomic(output_root / "benchmark_plan.json", plan)
    return plan


def _mpi_values_for_atoms(atom_count: int) -> list[int]:
    if atom_count <= 20:
        return [1, 2, 4]
    if atom_count <= 60:
        return [1, 2, 4, 8]
    if atom_count <= 150:
        return [1, 2, 4, 8, 16]
    return [1, 2, 4, 8, 16, 32]


def _rewrite_input(
    base: Path,
    target: Path,
    mpi: int,
    maxcore_mb: int,
    scf_maxiter: int = 0,
) -> None:
    text = base.read_text(encoding="utf-8")
    text, pal_count = re.subn(
        r"(?im)^%pal\s+nprocs\s+\d+\s+end\s*$",
        f"%pal nprocs {mpi} end",
        text,
        count=1,
    )
    text, core_count = re.subn(
        r"(?im)^%maxcore\s+\d+\s*$",
        f"%maxcore {maxcore_mb}",
        text,
        count=1,
    )
    if pal_count != 1 or core_count != 1:
        raise ValueError(f"Cannot rewrite %pal/%maxcore in {base}")
    if scf_maxiter > 0:
        text, iteration_count = re.subn(
            r"(?im)^\s*MaxIter\s+\d+\s*$",
            f"  MaxIter {scf_maxiter}",
            text,
            count=1,
        )
        if iteration_count != 1:
            raise ValueError(f"Cannot rewrite SCF MaxIter in {base}")
    target.write_text(text, encoding="utf-8")


def _kill_process_tree(process: subprocess.Popen[Any]) -> None:
    try:
        root = psutil.Process(process.pid)
        children = root.children(recursive=True)
    except psutil.Error:
        children = []
    for child in reversed(children):
        try:
            child.kill()
        except psutil.Error:
            pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()


def _tree_rss_sample(pid: int) -> tuple[int, int, int]:
    try:
        processes = [psutil.Process(pid), *psutil.Process(pid).children(recursive=True)]
    except psutil.Error:
        return 0, 0, 0
    rss_by_pid: dict[int, int] = {}
    for process in processes:
        try:
            rss_by_pid[process.pid] = int(process.memory_info().rss)
        except psutil.Error:
            continue
    return sum(rss_by_pid.values()), max(rss_by_pid.values(), default=0), len(rss_by_pid)


def _parse_output(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    cycles = [int(x) for x in SCF_CYCLES_RE.findall(text)]
    observed_iterations = [int(x) for x in SCF_ITERATION_RE.findall(text)]
    iteration_times: list[float] = []
    for raw in text.splitlines():
        fields = raw.split()
        if len(fields) < 7 or not fields[0].isdigit() or not fields[1].startswith("-"):
            continue
        try:
            float(fields[1])
            iteration_times.append(float(fields[-1]))
        except ValueError:
            continue
    energies = ENERGY_RE.findall(text)
    energy = None
    if energies:
        energy = float(energies[-1].replace("D", "E").replace("d", "e"))
    return {
        "normal_termination": "****ORCA TERMINATED NORMALLY****" in text,
        "scf_converged": bool(cycles),
        "scf_cycles": cycles[-1] if cycles else None,
        "scf_iterations_observed": max(observed_iterations, default=0),
        "median_scf_iteration_seconds": _percentile(iteration_times, 50),
        "p95_scf_iteration_seconds": _percentile(iteration_times, 95),
        "energy": energy,
    }


def run_one(
    *,
    case: dict[str, Any],
    output_root: Path,
    orca: Path,
    mpi_root: Path,
    mpi: int,
    trial: int,
    maxcore_mb: int,
    poll_seconds: float,
    timeout_seconds: float,
    scf_maxiter: int = 0,
) -> dict[str, Any]:
    iteration_tag = f"__maxiter{scf_maxiter:03d}" if scf_maxiter > 0 else ""
    maxcore_tag = f"__maxcore{maxcore_mb:05d}" if maxcore_mb != 4000 else ""
    run_id = f"{case['case_id']}__mpi{mpi:02d}{iteration_tag}{maxcore_tag}__trial{trial:02d}"
    run_dir = output_root / "runs" / run_id
    result_path = run_dir / "result.json"
    if result_path.exists():
        previous = read_json(result_path)
        fixed_probe_complete = (
            scf_maxiter > 0
            and int(previous.get("scf_maxiter_override") or 0) == scf_maxiter
            and int(previous.get("returncode", -1)) == 0
            and not bool(previous.get("timed_out"))
            and not bool(previous.get("interrupted"))
            and int(previous.get("scf_iterations_observed", 0)) >= scf_maxiter
        )
        if previous.get("normal_termination") or fixed_probe_complete:
            return previous
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    shutil.copy2(case["base_point_charges"], run_dir / "embedding.pc")
    _rewrite_input(
        Path(case["base_input"]),
        run_dir / "job.inp",
        mpi,
        maxcore_mb,
        scf_maxiter,
    )
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{orca.parent}:{mpi_root / 'bin'}:{env.get('PATH', '')}",
            "LD_LIBRARY_PATH": f"{orca.parent}:{mpi_root / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    # Permit an outer taskset/cpuset benchmark launcher to request binding=none.
    # ORCA invokes mpirun internally; forcing OpenMPI core binding here would let
    # those ranks escape the launcher's disjoint CPU affinity and invalidate
    # concurrent timing measurements.
    env.setdefault("OMPI_MCA_hwloc_base_binding_policy", "core")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "0")
    output_path = run_dir / "job.out"
    rss_samples: list[int] = []
    max_process_samples: list[int] = []
    process_count_samples: list[int] = []
    started = time.monotonic()
    timed_out = False
    interrupted = False
    with output_path.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [str(orca), "job.inp"],
            cwd=run_dir,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            while process.poll() is None:
                total_rss, max_process_rss, process_count = _tree_rss_sample(process.pid)
                rss_samples.append(total_rss)
                max_process_samples.append(max_process_rss)
                process_count_samples.append(process_count)
                if time.monotonic() - started > timeout_seconds:
                    timed_out = True
                    _kill_process_tree(process)
                    break
                time.sleep(poll_seconds)
        except KeyboardInterrupt:
            interrupted = True
            _kill_process_tree(process)
        returncode = process.wait()
    elapsed = time.monotonic() - started
    parsed = _parse_output(output_path)
    gib = float(1024**3)
    result = {
        "schema_version": 1,
        "run_id": run_id,
        "case_id": case["case_id"],
        "atom_bin": case["atom_bin"],
        "atom_count": int(case["atom_count"]),
        "system_id": case["system_id"],
        "job_id": case["job_id"],
        "job_kind": case["job_kind"],
        "mpi_processes": mpi,
        "trial": trial,
        "maxcore_mb": maxcore_mb,
        "scf_maxiter_override": scf_maxiter or None,
        "returncode": returncode,
        "timed_out": timed_out,
        "interrupted": interrupted,
        "elapsed_seconds": elapsed,
        "rss_poll_seconds": poll_seconds,
        "rss_sample_count": len(rss_samples),
        "peak_tree_rss_gib": max(rss_samples, default=0) / gib,
        "p95_tree_rss_gib": (_percentile(rss_samples, 95.0) or 0.0) / gib,
        "peak_process_rss_gib": max(max_process_samples, default=0) / gib,
        "peak_process_count": max(process_count_samples, default=0),
        "output": str(output_path),
        **parsed,
    }
    write_json_atomic(result_path, result)
    retained = {"embedding.pc", "job.inp", "job.out", "result.json"}
    for artifact in run_dir.iterdir():
        if artifact.name not in retained:
            if artifact.is_dir():
                shutil.rmtree(artifact, ignore_errors=True)
            else:
                artifact.unlink(missing_ok=True)
    return result


def _selected_cases(
    plan: dict[str, Any],
    bins: set[str],
    case_ids: set[str],
    representative_only: bool,
) -> list[dict[str, Any]]:
    selected = [
        case
        for case in plan["cases"]
        if (not bins or case["atom_bin"] in bins) and (not case_ids or case["case_id"] in case_ids)
    ]
    if not representative_only:
        return selected
    representatives: dict[str, dict[str, Any]] = {}
    for case in selected:
        representatives.setdefault(case["atom_bin"], case)
    return list(representatives.values())


def run_plan(args: argparse.Namespace) -> list[dict[str, Any]]:
    plan_path = Path(args.plan).resolve()
    plan = read_json(plan_path)
    output_root = Path(args.output_root).resolve() if args.output_root else plan_path.parent
    bins = {x.strip() for x in args.bins.split(",") if x.strip()}
    case_ids = {x.strip() for x in args.case_ids.split(",") if x.strip()}
    cases = _selected_cases(plan, bins, case_ids, args.representative_only)
    explicit_mpi = [int(x) for x in args.mpi_values.split(",") if x.strip()] if args.mpi_values else []
    results: list[dict[str, Any]] = []
    for raw_case in cases:
        case = dict(raw_case)
        for key in ("base_input", "base_point_charges"):
            value = Path(case[key])
            case[key] = str(value if value.is_absolute() else (plan_path.parent / value).resolve())
        mpi_values = explicit_mpi or _mpi_values_for_atoms(int(case["atom_count"]))
        for mpi in mpi_values:
            if not 1 <= mpi <= args.max_mpi or mpi > 64:
                continue
            for trial in range(1, args.trials + 1):
                result = run_one(
                    case=case,
                    output_root=output_root,
                    orca=_executable_path(args.orca),
                    mpi_root=Path(args.mpi_root).resolve(),
                    mpi=mpi,
                    trial=trial,
                    maxcore_mb=args.maxcore_mb,
                    poll_seconds=args.poll_seconds,
                    timeout_seconds=args.timeout_seconds,
                    scf_maxiter=args.scf_maxiter,
                )
                results.append(result)
                print(json.dumps(result, sort_keys=True), flush=True)
                if result.get("interrupted"):
                    return results
    return results


def summarize(output_root: Path) -> dict[str, Any]:
    rows = [read_json(path) for path in sorted((output_root / "runs").glob("*/result.json"))]
    for row in rows:
        if row.get("median_scf_iteration_seconds") is None and row.get("output"):
            parsed = _parse_output(Path(row["output"]))
            for key in (
                "scf_iterations_observed",
                "median_scf_iteration_seconds",
                "p95_scf_iteration_seconds",
            ):
                row[key] = parsed[key]
    successful = [row for row in rows if row.get("normal_termination") and row.get("scf_converged")]
    fixed_probes = [
        row
        for row in rows
        if int(row.get("scf_maxiter_override") or 0) > 0
        and not (bool(row.get("normal_termination")) and bool(row.get("scf_converged")))
        and int(row.get("returncode", -1)) == 0
        and not bool(row.get("timed_out"))
        and not bool(row.get("interrupted"))
        and int(row.get("scf_iterations_observed", 0))
        >= int(row.get("scf_maxiter_override") or 0)
    ]
    measured = [
        row
        for row in rows
        if int(row.get("rss_sample_count", 0)) > 0
        and (row.get("normal_termination") or int(row.get("scf_iterations_observed", 0)) > 0)
    ]
    groups: dict[tuple[str, int, int, int], list[dict[str, Any]]] = {}
    for row in measured:
        groups.setdefault(
            (
                str(row["atom_bin"]),
                int(row["mpi_processes"]),
                int(row["maxcore_mb"]),
                int(row.get("scf_maxiter_override") or 0),
            ),
            [],
        ).append(row)
    summaries: list[dict[str, Any]] = []
    for (atom_bin, mpi, maxcore_mb, scf_maxiter_override), items in sorted(groups.items()):
        elapsed = [float(row["elapsed_seconds"]) for row in items]
        peak = [float(row["peak_tree_rss_gib"]) for row in items]
        p95_time_rss = [float(row["p95_tree_rss_gib"]) for row in items]
        cycles = [int(row["scf_cycles"]) for row in items if row.get("scf_cycles") is not None]
        observed = [int(row.get("scf_iterations_observed", 0)) for row in items]
        seconds_per_iteration = [
            float(row["elapsed_seconds"]) / int(row["scf_iterations_observed"])
            for row in items
            if int(row.get("scf_iterations_observed", 0)) > 0
        ]
        iteration_seconds = [
            float(row["median_scf_iteration_seconds"])
            for row in items
            if row.get("median_scf_iteration_seconds") is not None
        ]
        summaries.append(
            {
                "atom_bin": atom_bin,
                "mpi_processes": mpi,
                "maxcore_mb": maxcore_mb,
                "scf_maxiter_override": scf_maxiter_override or None,
                "sample_count": len(items),
                "normal_termination_count": sum(bool(row.get("normal_termination")) for row in items),
                "fixed_iteration_probe_count": sum(bool(row.get("scf_maxiter_override")) for row in items),
                "median_elapsed_seconds": _percentile(elapsed, 50),
                "p95_elapsed_seconds": _percentile(elapsed, 95),
                "median_seconds_per_observed_iteration": _percentile(seconds_per_iteration, 50),
                "median_orca_scf_iteration_seconds": _percentile(iteration_seconds, 50),
                "p95_orca_scf_iteration_seconds": _percentile(iteration_seconds, 95),
                "median_peak_tree_rss_gib": _percentile(peak, 50),
                "p95_peak_tree_rss_gib": _percentile(peak, 95),
                "max_peak_tree_rss_gib": max(peak),
                "median_within_run_p95_rss_gib": _percentile(p95_time_rss, 50),
                "p95_scf_cycles": _percentile(cycles, 95),
                "p95_observed_scf_iterations": _percentile(observed, 95),
            }
        )
    summary = {
        "schema_version": 1,
        "run_count": len(rows),
        "successful_run_count": len(successful),
        "fixed_iteration_probe_count": len(fixed_probes),
        "completed_run_count": len(successful) + len(fixed_probes),
        "failed_run_count": len(rows) - len(successful) - len(fixed_probes),
        "measured_run_count": len(measured),
        "groups": summaries,
    }
    write_json_atomic(output_root / "benchmark_summary.json", summary)
    fieldnames = list(summaries[0]) if summaries else []
    with (output_root / "benchmark_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(summaries)
    return summary


def clean_completed_artifacts(output_root: Path) -> dict[str, int]:
    """Remove ORCA scratch artifacts only from runs with persisted metadata."""

    retained = {"embedding.pc", "job.inp", "job.out", "result.json"}
    cleaned_files = 0
    cleaned_directories = 0
    skipped_incomplete_runs = 0
    for run_dir in sorted((output_root / "runs").glob("*")):
        if not run_dir.is_dir():
            continue
        if not (run_dir / "result.json").is_file():
            skipped_incomplete_runs += 1
            continue
        for artifact in run_dir.iterdir():
            if artifact.name in retained:
                continue
            if artifact.is_dir():
                shutil.rmtree(artifact, ignore_errors=True)
                cleaned_directories += 1
            else:
                artifact.unlink(missing_ok=True)
                cleaned_files += 1
    return {
        "cleaned_files": cleaned_files,
        "cleaned_directories": cleaned_directories,
        "skipped_incomplete_runs": skipped_incomplete_runs,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-plan")
    build.add_argument("--campaign-root", required=True)
    build.add_argument("--output-root", required=True)
    build.add_argument("--cases-per-bin", type=int, default=5)
    run = commands.add_parser("run")
    run.add_argument("--plan", required=True)
    run.add_argument("--output-root", default="")
    run.add_argument("--orca", default=ORCA_DEFAULT)
    run.add_argument("--mpi-root", default=MPI_ROOT_DEFAULT)
    run.add_argument("--mpi-values", default="")
    run.add_argument("--max-mpi", type=int, default=32)
    run.add_argument("--bins", default="")
    run.add_argument("--case-ids", default="")
    run.add_argument("--representative-only", action="store_true")
    run.add_argument("--trials", type=int, default=1)
    run.add_argument("--maxcore-mb", type=int, default=4000)
    run.add_argument("--poll-seconds", type=float, default=0.25)
    run.add_argument("--timeout-seconds", type=float, default=7200.0)
    run.add_argument("--scf-maxiter", type=int, default=0)
    report = commands.add_parser("summarize")
    report.add_argument("--output-root", required=True)
    cleanup = commands.add_parser("clean-artifacts")
    cleanup.add_argument("--output-root", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "build-plan":
        result = build_plan(
            Path(args.campaign_root).resolve(),
            Path(args.output_root).resolve(),
            args.cases_per_bin,
        )
    elif args.command == "run":
        result = {"runs": run_plan(args)}
    elif args.command == "summarize":
        result = summarize(Path(args.output_root).resolve())
    elif args.command == "clean-artifacts":
        result = clean_completed_artifacts(Path(args.output_root).resolve())
    else:
        raise AssertionError(args.command)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
