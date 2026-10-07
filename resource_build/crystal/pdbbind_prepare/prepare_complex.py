"""End-to-end PDBbind to Stage 1 AMBER input preparation."""

from __future__ import annotations

import shutil
import traceback
import gzip
from pathlib import Path
from typing import Any

from pdbbind_prepare.amber_build import build_amber_complex
from pdbbind_prepare.ligand_identity import indices_from_payload
from pdbbind_prepare.ligand_prepare import prepare_ligand
from pdbbind_prepare.minimization import run_minimization
from pdbbind_prepare.pdbbind_locator import locate_pdbbind_inputs
from pdbbind_prepare.protein_prepare import prepare_protein
from pdbbind_prepare.qc import amber_input_qc
from pdbbind_prepare.report import file_sha256, read_json, write_json
from pdbbind_prepare.tools import require_tools


def cleanup_successful_workdir(out_dir: Path, *, keep_uncompressed_top: bool = False) -> None:
    """Remove bulky transient files after a successful preparation.

    Keep compact logs and final AMBER inputs for manual debugging/reuse.
    Failed complexes keep their full work directory because those files are
    needed to diagnose parameterization or tleap failures.
    """

    logs_dir = out_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    for pattern in ("*.log", "*.out"):
        for path in (out_dir / "work").glob(f"**/{pattern}"):
            target = logs_dir / f"{path.parent.name}_{path.name}"
            try:
                shutil.copy2(path, target)
            except OSError:
                pass
    for path in (out_dir / "work").glob("**/ligand.frcmod"):
        try:
            shutil.copy2(path, logs_dir / f"{path.parent.name}_{path.name}")
        except OSError:
            pass
    work = out_dir / "work"
    if work.exists():
        shutil.rmtree(work)
    if not keep_uncompressed_top:
        top = out_dir / "production.top"
        if top.exists():
            top.unlink()


def ensure_uncompressed_topology(out_dir: Path) -> Path:
    """Return ``production.top``, inflating ``production.top.gz`` if needed."""

    top = out_dir / "production.top"
    if top.exists():
        return top
    top_gz = out_dir / "production.top.gz"
    if not top_gz.exists():
        raise FileNotFoundError(f"Missing production.top and production.top.gz in {out_dir}")
    with gzip.open(top_gz, "rb") as src, open(top, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return top


def prepare_pdbbind_complex(
    pdb_id: str,
    pdbbind_root: str | Path,
    output_root: str | Path,
    *,
    ph: float = 7.4,
    add_missing_residues: bool = False,
    ligand_charge: int | None = None,
    ligand_charge_method: str = "bcc",
    pdbbind_subdirs: list[str] | None = None,
    ligand_formats: list[str] | None = None,
    minimize: bool = True,
    minimization_backend: str = "sander",
    openmm_platform: str = "CUDA",
    cuda_device_index: int | str | None = None,
    openmm_cpu_threads: int = 1,
    min_maxcyc: int = 200,
    min_ncyc: int = 100,
    min_restraint_wt: float = 10.0,
    min_cutoff: float = 12.0,
    cleanup_success: bool = True,
) -> dict[str, Any]:
    """Prepare one PDBbind complex into MISATO-compatible AMBER files."""

    require_tools(["antechamber", "parmchk2", "tleap", "pdb4amber"])
    if minimize and minimization_backend == "sander":
        require_tools(["sander"])

    out_dir = Path(output_root) / pdb_id.lower()
    work_dir = out_dir / "work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "pdb_id": pdb_id,
        "status": "running",
        "protocol": {
            "protein_force_field": "ff14SB",
            "ligand_force_field": "GAFF2",
            "ligand_charge_method": ligand_charge_method,
            "ph": float(ph),
            "add_missing_residues": bool(add_missing_residues),
            "minimize": bool(minimize),
            "minimization_backend": minimization_backend,
            "openmm_platform": openmm_platform,
            "cuda_device_index": None if cuda_device_index is None else str(cuda_device_index),
            "min_maxcyc": int(min_maxcyc),
            "min_ncyc": int(min_ncyc),
            "min_restraint_wt": float(min_restraint_wt),
            "min_cutoff": float(min_cutoff),
            "production_md": "disabled",
        },
    }
    report_path = out_dir / "prep_report.json"

    try:
        inputs = locate_pdbbind_inputs(
            pdbbind_root,
            pdb_id,
            preferred_subdirs=pdbbind_subdirs,
            ligand_formats=ligand_formats,
        )
        report["inputs"] = {
            "complex_dir": str(inputs.complex_dir),
            "protein_pdb": str(inputs.protein_pdb),
            "protein_sha256": file_sha256(inputs.protein_pdb),
            "ligand_file": str(inputs.ligand_file),
            "ligand_format": inputs.ligand_format,
            "ligand_sha256": file_sha256(inputs.ligand_file),
        }

        protein = prepare_protein(
            inputs.protein_pdb,
            work_dir / "protein",
            ph=ph,
            add_missing_residues=add_missing_residues,
        )
        report["protein"] = protein

        ligand_attempts = []
        ligand_candidates = [inputs.ligand_file]
        mol2_matches = sorted(inputs.complex_dir.glob("*_ligand.mol2"))
        for candidate in mol2_matches:
            if candidate not in ligand_candidates:
                ligand_candidates.append(candidate)
        last_ligand_exc: Exception | None = None
        ligand = None
        for idx, ligand_candidate in enumerate(ligand_candidates):
            try:
                ligand = prepare_ligand(
                    ligand_candidate,
                    work_dir / f"ligand_attempt_{idx}",
                    net_charge=ligand_charge,
                    charge_method=ligand_charge_method,
                )
                ligand_attempts.append(
                    {"input": str(ligand_candidate), "status": "pass", "attempt": idx}
                )
                break
            except Exception as exc:
                last_ligand_exc = exc
                ligand_attempts.append(
                    {
                        "input": str(ligand_candidate),
                        "status": "fail",
                        "attempt": idx,
                        "error": str(exc),
                    }
                )
        if ligand is None:
            assert last_ligand_exc is not None
            raise last_ligand_exc
        report["ligand_attempts"] = ligand_attempts
        report["ligand"] = ligand

        amber = build_amber_complex(
            protein["amber_pdb"],
            ligand["gaff2_mol2"],
            ligand["frcmod"],
            out_dir,
            pdb_id=pdb_id,
            ligand_atom_count=int(ligand["mol2_atom_count"]),
        )
        report["amber_build"] = amber
        report["ligand_indices"] = amber.get("ligand_indices")

        if minimize:
            minimized_rst = work_dir / "minimization" / "production.min.rst"
            minimization = run_minimization(
                amber["topology"],
                amber["restart"],
                work_dir / "minimization",
                backend=minimization_backend,  # type: ignore[arg-type]
                max_iterations=min_maxcyc,
                ncyc=min_ncyc,
                restraint_wt=min_restraint_wt,
                cutoff=min_cutoff,
                platform=openmm_platform,
                cuda_device_index=cuda_device_index,
                cpu_threads=openmm_cpu_threads,
                output_rst=minimized_rst,
            )
            shutil.copy2(minimized_rst, out_dir / "production.rst")
            report["minimization"] = minimization
        else:
            report["minimization"] = {"enabled": False}

        ligand_indices = indices_from_payload(amber["ligand_indices"])
        qc = amber_input_qc(
            out_dir / "production.top",
            out_dir / "production.rst",
            ligand_indices=ligand_indices,
        )
        report["qc"] = qc
        report["outputs"] = {
            "topology": str(out_dir / "production.top"),
            "topology_gz": str(out_dir / "production.top.gz"),
            "restart": str(out_dir / "production.rst"),
        }
        report["status"] = "pass" if qc["status"] in {"pass", "warn"} else "fail"
        if cleanup_success and report["status"] == "pass":
            cleanup_successful_workdir(out_dir)
    except Exception as exc:
        report["status"] = "fail"
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()

    write_json(report, report_path)
    return report


def minimize_prepared_complex(
    pdb_id: str,
    output_root: str | Path,
    *,
    minimization_backend: str = "openmm",
    openmm_platform: str = "CUDA",
    cuda_device_index: int | str | None = None,
    openmm_cpu_threads: int = 1,
    min_maxcyc: int = 200,
    min_ncyc: int = 100,
    min_restraint_wt: float = 10.0,
    min_cutoff: float = 12.0,
) -> dict[str, Any]:
    """Minimize an already-built ``production.top``/``production.rst`` complex."""

    if minimization_backend == "sander":
        require_tools(["sander"])

    out_dir = Path(output_root) / pdb_id.lower()
    work_dir = out_dir / "work"
    report_path = out_dir / "prep_report.json"
    report: dict[str, Any]
    if report_path.exists():
        import json

        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
    else:
        report = {"pdb_id": pdb_id, "status": "running"}

    try:
        top = ensure_uncompressed_topology(out_dir)
        rst = out_dir / "production.rst"
        if not rst.exists():
            raise FileNotFoundError(f"Missing production.rst for {pdb_id}: {out_dir}")
        minimized_rst = work_dir / "minimization" / "production.min.rst"
        minimization = run_minimization(
            top,
            rst,
            work_dir / "minimization",
            backend=minimization_backend,  # type: ignore[arg-type]
            max_iterations=min_maxcyc,
            ncyc=min_ncyc,
            restraint_wt=min_restraint_wt,
            cutoff=min_cutoff,
            platform=openmm_platform,
            cuda_device_index=cuda_device_index,
            cpu_threads=openmm_cpu_threads,
            output_rst=minimized_rst,
        )
        shutil.copy2(minimized_rst, rst)
        report["minimization"] = minimization
        report.setdefault("protocol", {})
        report["protocol"].update(
            {
                "minimize": True,
                "minimization_backend": minimization_backend,
                "openmm_platform": openmm_platform,
                "openmm_cpu_threads": int(openmm_cpu_threads),
                "cuda_device_index": None if cuda_device_index is None else str(cuda_device_index),
                "min_maxcyc": int(min_maxcyc),
                "min_ncyc": int(min_ncyc),
                "min_restraint_wt": float(min_restraint_wt),
                "min_cutoff": float(min_cutoff),
            }
        )
        ligand_indices = None
        if report.get("ligand_indices"):
            ligand_indices = indices_from_payload(report["ligand_indices"])
        elif (out_dir / "ligand_atom_indices.json").exists():
            ligand_indices = indices_from_payload(read_json(out_dir / "ligand_atom_indices.json"))
        qc = amber_input_qc(top, rst, ligand_indices=ligand_indices)
        report["qc"] = qc
        report["outputs"] = {
            "topology": str(top),
            "topology_gz": str(out_dir / "production.top.gz"),
            "restart": str(rst),
        }
        report["status"] = "pass" if qc["status"] in {"pass", "warn"} else "fail"
        if report["status"] == "pass":
            cleanup_successful_workdir(out_dir)
    except Exception as exc:
        report["status"] = "fail"
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()

    write_json(report, report_path)
    return report
