"""Batch execution for prepared PDBbind AMBER complexes."""

from __future__ import annotations

import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from .prepare_complex import minimize_prepared_complex, prepare_pdbbind_complex
from .report import (
    PREP_STATE_COMPLETE,
    PREP_STATE_NEEDS_FULL_PREPARE,
    PREP_STATE_READY_FOR_MINIMIZATION,
    prepared_state,
    write_json,
)


# Keep release defaults local to the caller rather than inheriting the
# development campaign directory.  Production runs should still pass an
# explicit output root for traceability.
DEFAULT_PREPARED_ROOT = "prepared_complexes"


def selected_manifest_records(records: Sequence[dict]) -> list[dict]:
    return [dict(r) for r in records if bool(r.get("selected"))]


def _prepare_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    prepare_cfg = cfg.get("prepare") or {}
    return {
        "ph": float(prepare_cfg.get("ph", 7.4)),
        "add_missing_residues": bool(prepare_cfg.get("add_missing_residues", False)),
        "ligand_charge": prepare_cfg.get("ligand_charge"),
        "ligand_charge_method": str(prepare_cfg.get("ligand_charge_method", "bcc")),
        "ligand_formats": list(prepare_cfg.get("ligand_formats", ["sdf", "mol2"])),
        "minimize": bool(prepare_cfg.get("minimize", True)),
        "minimization_backend": str(prepare_cfg.get("minimization_backend", "openmm")),
        "openmm_platform": str(prepare_cfg.get("openmm_platform", "CUDA")),
        "cuda_device_index": prepare_cfg.get("cuda_device_index"),
        "openmm_cpu_threads": int(prepare_cfg.get("openmm_cpu_threads", 1)),
        "min_maxcyc": int(prepare_cfg.get("min_maxcyc", 200)),
        "min_ncyc": int(prepare_cfg.get("min_ncyc", 100)),
        "min_restraint_wt": float(prepare_cfg.get("min_restraint_wt", 10.0)),
        "min_cutoff": float(prepare_cfg.get("min_cutoff", 12.0)),
        "cleanup_success": bool(prepare_cfg.get("cleanup_success", True)),
    }


def _minimize_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    kwargs = _prepare_kwargs(cfg)
    return {
        "minimization_backend": kwargs["minimization_backend"],
        "openmm_platform": kwargs["openmm_platform"],
        "cuda_device_index": kwargs["cuda_device_index"],
        "openmm_cpu_threads": kwargs["openmm_cpu_threads"],
        "min_maxcyc": kwargs["min_maxcyc"],
        "min_ncyc": kwargs["min_ncyc"],
        "min_restraint_wt": kwargs["min_restraint_wt"],
        "min_cutoff": kwargs["min_cutoff"],
    }


def prepare_one_from_record(
    record: dict[str, Any],
    output_root: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Prepare or resume one selected manifest record."""

    pdb_id = str(record["pdb_id"]).lower()
    output_root = Path(output_root)
    out_dir = output_root / pdb_id
    minimize_enabled = bool((config.get("prepare") or {}).get("minimize", True))
    state = prepared_state(out_dir, require_minimized=minimize_enabled)
    result: dict[str, Any] = {
        "pdb_id": pdb_id,
        "complex_dir": record.get("complex_dir"),
        "status": "running",
        "action": state,
    }
    try:
        if state == PREP_STATE_COMPLETE:
            result.update({"status": "skipped", "reason": "already_prepared"})
            return result

        if state == PREP_STATE_READY_FOR_MINIMIZATION:
            report = minimize_prepared_complex(
                pdb_id,
                output_root,
                **_minimize_kwargs(config),
            )
            result.update(
                {
                    "status": report.get("status", "fail"),
                    "action": PREP_STATE_READY_FOR_MINIMIZATION,
                    "prep_report": str(out_dir / "prep_report.json"),
                }
            )
            if report.get("error"):
                result["error"] = report.get("error")
            return result

        if state != PREP_STATE_NEEDS_FULL_PREPARE:
            raise ValueError(f"Unsupported preparation state for {pdb_id}: {state}")

        complex_dir = Path(str(record["complex_dir"])).resolve()
        pdbbind_root = complex_dir.parent
        report = prepare_pdbbind_complex(
            pdb_id,
            pdbbind_root,
            output_root,
            **_prepare_kwargs(config),
        )
        result.update(
            {
                "status": report.get("status", "fail"),
                "action": PREP_STATE_NEEDS_FULL_PREPARE,
                "prep_report": str(out_dir / "prep_report.json"),
            }
        )
        if report.get("error"):
            result["error"] = report.get("error")
        return result
    except Exception as exc:
        result.update(
            {
                "status": "fail",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        return result


def _prepare_worker(args: tuple[dict[str, Any], str, dict[str, Any]]) -> dict[str, Any]:
    record, output_root, config = args
    return prepare_one_from_record(record, output_root, config)


def run_batch_prepare(
    records: Sequence[dict[str, Any]],
    output_root: str | Path,
    config: dict[str, Any],
    *,
    workers: int | None = None,
    summary_dir: str | Path | None = None,
    summary_name: str = "batch_summary.json",
) -> dict[str, Any]:
    """Prepare all selected records and write batch summary/failure files."""

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_root = Path(summary_dir) if summary_dir is not None else output_root
    summary_root.mkdir(parents=True, exist_ok=True)
    selected = selected_manifest_records(records)
    if workers is None:
        workers = int((config.get("prepare") or {}).get("workers", 1))
    workers = max(1, int(workers))

    results: list[dict[str, Any]] = []
    if workers == 1:
        for record in selected:
            results.append(prepare_one_from_record(record, output_root, config))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_prepare_worker, (record, str(output_root), config))
                for record in selected
            ]
            for future in as_completed(futures):
                results.append(future.result())

    results.sort(key=lambda item: str(item.get("pdb_id", "")))
    failures = [r for r in results if r.get("status") not in {"pass", "skipped"}]
    summary = {
        "output_root": str(output_root),
        "summary_root": str(summary_root),
        "selected_count": len(selected),
        "result_count": len(results),
        "pass_count": sum(1 for r in results if r.get("status") == "pass"),
        "skipped_count": sum(1 for r in results if r.get("status") == "skipped"),
        "fail_count": len(failures),
        "results": results,
    }
    summary_path = summary_root / summary_name
    failures_path = summary_root / summary_name.replace(".json", ".failures.jsonl")
    write_json(summary, summary_path)
    with failures_path.open("w", encoding="utf-8") as f:
        for failure in failures:
            f.write(json.dumps(failure, sort_keys=True) + "\n")
    summary["summary_path"] = str(summary_path)
    summary["failures_path"] = str(failures_path)
    return summary
