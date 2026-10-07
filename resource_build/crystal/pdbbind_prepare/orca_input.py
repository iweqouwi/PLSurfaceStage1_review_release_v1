"""Generate ORCA QMMM input files from prepared AMBER complexes."""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import traceback
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .amber_topology import AmberSystem, load_amber_system
from .ligand_identity import indices_from_payload, read_ligand_index_sidecar
from .qm_charge import compute_qm_region_charge
from .qm_region_selection import choose_qm_mm
from .qmmm_region import build_region_from_arrays, write_qmmm_manifest
from .qmmm_region.core import z_to_element
from .report import write_json
from .resource_buckets import bucket_for_qm_count, buckets_from_config
from .tools import run_command, write_command_log


# A relative default makes the standalone release safe to invoke from a fresh
# checkout; documented workflows pass this value explicitly.
DEFAULT_ORCA_INPUT_ROOT = "orca_inputs"


def _selected_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(r) for r in records if bool(r.get("selected"))]


def prepared_topology_paths(prepared_root: str | Path, pdb_id: str) -> tuple[Path, Path, Path]:
    for cid in (pdb_id.lower(), pdb_id.upper(), pdb_id):
        root = Path(prepared_root) / cid
        top_gz = root / "production.top.gz"
        top = root / "production.top"
        rst = root / "production.rst"
        if rst.exists() and (top_gz.exists() or top.exists()):
            return (top_gz if top_gz.exists() else top), rst, root
    raise FileNotFoundError(f"No production.top(.gz)/production.rst for {pdb_id} under {prepared_root}")


def ensure_plain_topology_for_orca(top_path: str | Path, out_dir: str | Path, pdb_id: str) -> Path:
    """Copy or inflate topology to an ORCA work dir as ``{pdb_id}.prmtop``."""

    src = Path(top_path)
    out = Path(out_dir) / f"{pdb_id.lower()}.prmtop"
    out.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".gz":
        with gzip.open(src, "rb") as f_in, out.open("wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    else:
        shutil.copy2(src, out)
    return out


def write_xyz(system: AmberSystem, path: str | Path, *, comment: str = "") -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write(f"{system.num_atoms}\n")
        f.write((comment or "Generated from prepared AMBER system") + "\n")
        for z, xyz in zip(system.atomic_numbers, system.coords):
            elem = z_to_element(int(z))
            f.write(f"{elem:<4s} {float(xyz[0]):12.6f} {float(xyz[1]):12.6f} {float(xyz[2]):12.6f}\n")
    return out


def _memory_mb_from_config(orca_cfg: dict[str, Any]) -> int:
    if "maxcore_mb" in orca_cfg:
        return int(orca_cfg["maxcore_mb"])
    mem = str(orca_cfg.get("mem", "4096"))
    digits = "".join(ch for ch in mem if ch.isdigit())
    value = int(digits) if digits else 4096
    return value * 1024 if "GB" in mem.upper() else value


def orca_config_for_qm_count(
    orca_config: dict[str, Any],
    qm_atom_count: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ORCA config with resource bucket overrides applied."""

    buckets = buckets_from_config(orca_config)
    bucket = bucket_for_qm_count(qm_atom_count, buckets)
    selected = copy.deepcopy(orca_config)
    selected["nprocs"] = bucket.nprocs
    selected["maxcore_mb"] = bucket.maxcore_mb
    selected["resource_bucket"] = bucket.to_dict()
    return selected, bucket.to_dict()


def write_orca_input_file(
    *,
    qm_indices: Sequence[int],
    charge: int,
    multiplicity: int,
    xyz_path: str | Path,
    orcaff_path: str | Path,
    inp_path: str | Path,
    orca_config: dict[str, Any],
) -> Path:
    """Write an ORCA QMMM input file using 0-based global QM atom indices."""

    out = Path(inp_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    method = str(orca_config.get("method", "r2scan-3c"))
    keywords = [str(x) for x in orca_config.get("keywords", ["QMMM", "MiniPrint", "NoTRAH"])]
    nprocs = int(orca_config.get("nprocs", orca_config.get("nthreads", 16)))
    maxcore = _memory_mb_from_config(orca_config)
    blocks = orca_config.get("blocks") or {}
    qm_atoms_str = " ".join(str(int(i)) for i in sorted(int(i) for i in qm_indices))

    with out.open("w", encoding="utf-8") as f:
        f.write("! " + " ".join([method] + keywords) + "\n\n")
        f.write(f"%pal nprocs {nprocs} end\n")
        f.write(f"%maxcore {maxcore}\n\n")
        f.write("%qmmm\n")
        f.write(f"  QMAtoms {{ {qm_atoms_str} }} end\n")
        f.write(f'  ORCAFFFilename "{Path(orcaff_path).name}"\n')
        f.write("end\n\n")

        for block_name, content in blocks.items():
            block_name = str(block_name)
            if isinstance(content, dict):
                f.write(f"%{block_name}\n")
                for key, value in content.items():
                    f.write(f"  {key} {value}\n")
                f.write("end\n")
            else:
                f.write(f"%{block_name} {content}\n")

        f.write(f"\n* xyzfile {int(charge)} {int(multiplicity)} {Path(xyz_path).name}\n")
    return out


def run_orca_mm(prmtop_path: str | Path, target_orcaff_path: str | Path) -> dict[str, Any]:
    """Convert AMBER topology to ORCAFF parameters and normalize output name."""

    prmtop = Path(prmtop_path).resolve()
    target = Path(target_orcaff_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("orca_mm") is None:
        raise RuntimeError("Missing required tool in the active environment: orca_mm")
    if target.exists():
        target.unlink()

    result = run_command(
        ["orca_mm", "-convff", "-AMBER", str(prmtop)],
        cwd=target.parent,
        check=True,
    )
    write_command_log(result, target.with_suffix(target.suffix + ".log"))

    candidates = [
        target.parent / f"{prmtop.name}.ORCAFF.prms",
        target.parent / f"{prmtop.stem}.ORCAFF.prms",
        target,
    ]
    generated = next((p for p in candidates if p.exists()), None)
    if generated is None:
        prms = sorted(p.name for p in target.parent.glob("*.prms"))
        raise FileNotFoundError(
            f"orca_mm finished but no ORCAFF file was found for {prmtop.name}; "
            f"existing .prms files: {prms}"
        )
    if generated.resolve() != target:
        if target.exists():
            target.unlink()
        generated.replace(target)
    return {
        "orcaff": str(target),
        "orca_mm_returncode": result.returncode,
        "orca_mm_log": str(target.with_suffix(target.suffix + ".log")),
    }


def _explicit_ligand_indices(prepared_root: Path, pdb_id: str) -> list[int]:
    payload = read_ligand_index_sidecar(prepared_root, pdb_id)
    if payload is None:
        raise FileNotFoundError(f"Missing ligand_atom_indices.json for {pdb_id} under {prepared_root}")
    return indices_from_payload(payload)


def _reported_file_exists(report: dict[str, Any], key: str, output_dir: Path) -> bool:
    value = report.get(key)
    if isinstance(value, str) and value:
        path = Path(value)
        if path.exists():
            return True
        if (output_dir / path.name).exists():
            return True
    return False


def existing_orca_input_is_complete(output_dir: str | Path) -> bool:
    """Return whether an ORCA input directory is complete enough to reuse."""

    root = Path(output_dir)
    report_path = root / "orca_input_report.json"
    if not report_path.exists():
        return False
    try:
        with report_path.open("r", encoding="utf-8") as f:
            report = json.load(f)
    except Exception:
        return False
    if not isinstance(report, dict) or report.get("status") != "pass":
        return False
    required = ("qmmm_manifest", "xyz", "inp", "plain_prmtop")
    if any(not _reported_file_exists(report, key, root) for key in required):
        return False
    orca_mm = report.get("orca_mm") or {}
    if orca_mm.get("enabled") is not False and not _reported_file_exists(report, "orcaff", root):
        return False
    return True


def build_qmmm_manifest_from_selection(
    *,
    pdb_id: str,
    system: AmberSystem,
    parts: dict[str, np.ndarray],
    top_path: Path,
    rst_path: Path,
    prepared_dir: Path,
    qmmm_config: dict[str, Any],
) -> dict[str, Any]:
    manifest = build_region_from_arrays(
        system_id=pdb_id,
        coords=system.coords,
        atomic_numbers=system.atomic_numbers,
        charges=system.charges,
        bonds=np.asarray(system.bonds, dtype=np.int64).tolist() if system.bonds is not None else [],
        qm_indices=np.asarray(parts["qm_all"], dtype=np.int64).tolist(),
        ligand_real_indices=np.asarray(parts["lig_all"], dtype=np.int64).tolist(),
        charge_alteration_scheme=str(qmmm_config.get("charge_alteration_scheme", "cs")),
        charge_shift_scale=float(qmmm_config.get("charge_shift_scale", 0.06)),
        source_files={
            "topology_dir": str(prepared_dir),
            "production_top": str(top_path),
            "production_rst": str(rst_path),
            "ligand_index_sidecar": str(prepared_dir / "ligand_atom_indices.json"),
        },
    )
    manifest["stage1_selection"] = {
        "pocket_cutoff": float(qmmm_config.get("pocket_cutoff", 5.0)),
        "pocket_selection": str(qmmm_config.get("pocket_selection", "ca_c_cut")),
        "ligand_selection_source": str(parts["ligand_selection_source"]),
        "pocket_selection_source": str(parts["pocket_selection_source"]),
        "pocket_residue_ids": np.asarray(parts["pocket_residue_ids"], dtype=np.int32),
        "lig_all_global_idx": np.asarray(parts["lig_all"], dtype=np.int32),
        "poc_all_global_idx": np.asarray(parts["poc_all"], dtype=np.int32),
        "lig_heavy_global_idx": np.asarray(parts["lig_heavy"], dtype=np.int32),
        "poc_heavy_global_idx": np.asarray(parts["poc_heavy"], dtype=np.int32),
    }
    return manifest


def write_orca_inputs_for_prepared_complex(
    pdb_id: str,
    prepared_root: str | Path,
    orca_output_root: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Generate ORCA QMMM files for one prepared complex."""

    pdb_id = pdb_id.lower()
    prepared_root = Path(prepared_root)
    out_dir = Path(orca_output_root) / pdb_id
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"pdb_id": pdb_id, "status": "running", "output_dir": str(out_dir)}
    try:
        if existing_orca_input_is_complete(out_dir):
            return {
                "pdb_id": pdb_id,
                "status": "skipped",
                "reason": "already_orca_input",
                "output_dir": str(out_dir),
                "orca_input_report": str(out_dir / "orca_input_report.json"),
            }
        qmmm_cfg = config.get("qmmm") or {}
        orca_cfg = config.get("orca") or {}
        top_path, rst_path, prepared_dir = prepared_topology_paths(prepared_root, pdb_id)
        system = load_amber_system(str(top_path), str(rst_path))
        ligand_indices = _explicit_ligand_indices(prepared_root, pdb_id)
        parts = choose_qm_mm(
            system,
            float(qmmm_cfg.get("pocket_cutoff", 5.0)),
            str(qmmm_cfg.get("pocket_selection", "ca_c_cut")),
            ligand_global_indices=np.asarray(ligand_indices, dtype=np.int64),
        )
        qm_indices = np.asarray(parts["qm_all"], dtype=np.int64).tolist()
        manifest = build_qmmm_manifest_from_selection(
            pdb_id=pdb_id,
            system=system,
            parts=parts,
            top_path=top_path,
            rst_path=rst_path,
            prepared_dir=prepared_dir,
            qmmm_config=qmmm_cfg,
        )
        manifest_name = str(qmmm_cfg.get("manifest_name", "qmmm_region.json"))
        manifest_path = out_dir / manifest_name
        write_qmmm_manifest(manifest, manifest_path)
        link_count = len((manifest.get("qmmm_definition") or {}).get("link_atoms") or [])
        multiplicity = int(orca_cfg.get("multiplicity", 1))
        charge_report = compute_qm_region_charge(
            system,
            qm_indices,
            np.asarray(parts["lig_all"], dtype=np.int64).tolist(),
            multiplicity=multiplicity,
            link_atom_count=link_count,
        )

        qm_count = len(qm_indices)
        selected_orca_cfg, resource_bucket = orca_config_for_qm_count(orca_cfg, qm_count)
        base_name = f"{pdb_id}_{qm_count}"
        xyz_path = write_xyz(system, out_dir / f"{pdb_id}_QMMM.xyz", comment=f"Prepared AMBER QMMM system: {pdb_id}")
        prmtop_path = ensure_plain_topology_for_orca(top_path, out_dir, pdb_id)
        orcaff_path = out_dir / f"{base_name}.ORCAFF.prms"
        orca_mm_report = {"enabled": bool(selected_orca_cfg.get("run_orca_mm", True))}
        if bool(selected_orca_cfg.get("run_orca_mm", True)):
            orca_mm_report.update(run_orca_mm(prmtop_path, orcaff_path))

        inp_path = write_orca_input_file(
            qm_indices=qm_indices,
            charge=charge_report.qm_total_charge,
            multiplicity=multiplicity,
            xyz_path=xyz_path,
            orcaff_path=orcaff_path,
            inp_path=out_dir / f"{base_name}.inp",
            orca_config=selected_orca_cfg,
        )

        report.update(
            {
                "status": "pass",
                "prepared_dir": str(prepared_dir),
                "topology": str(top_path),
                "restart": str(rst_path),
                "plain_prmtop": str(prmtop_path),
                "qmmm_manifest": str(manifest_path),
                "xyz": str(xyz_path),
                "inp": str(inp_path),
                "orcaff": str(orcaff_path),
                "orca_mm": orca_mm_report,
                "qm_atom_count": int(qm_count),
                "resource_bucket": resource_bucket,
                "link_atom_count": int(link_count),
                "selection": {
                    "pocket_cutoff": float(qmmm_cfg.get("pocket_cutoff", 5.0)),
                    "pocket_selection": str(qmmm_cfg.get("pocket_selection", "ca_c_cut")),
                    "ligand_selection_source": str(parts["ligand_selection_source"]),
                    "pocket_selection_source": str(parts["pocket_selection_source"]),
                },
                "charge": charge_report.to_dict(),
            }
        )
    except Exception as exc:
        report.update({"status": "fail", "error": str(exc), "traceback": traceback.format_exc()})

    write_json(report, out_dir / "orca_input_report.json")
    return report


def _orca_worker(args: tuple[str, str, str, dict[str, Any]]) -> dict[str, Any]:
    pdb_id, prepared_root, orca_output_root, config = args
    return write_orca_inputs_for_prepared_complex(pdb_id, prepared_root, orca_output_root, config)


def pdb_ids_from_records_or_prepared(
    *,
    records: Sequence[dict[str, Any]] | None,
    prepared_root: str | Path,
    pdb_ids: Sequence[str] | None = None,
) -> list[str]:
    if pdb_ids:
        return sorted({str(x).lower() for x in pdb_ids})
    if records is not None:
        return sorted({str(r["pdb_id"]).lower() for r in _selected_records(records)})
    root = Path(prepared_root)
    return sorted(p.name.lower() for p in root.iterdir() if p.is_dir() and (p / "production.rst").exists())


def run_batch_write_orca(
    *,
    prepared_root: str | Path,
    orca_output_root: str | Path,
    config: dict[str, Any],
    records: Sequence[dict[str, Any]] | None = None,
    pdb_ids: Sequence[str] | None = None,
    workers: int = 1,
    summary_dir: str | Path | None = None,
    summary_name: str = "batch_orca_summary.json",
) -> dict[str, Any]:
    ids = pdb_ids_from_records_or_prepared(records=records, prepared_root=prepared_root, pdb_ids=pdb_ids)
    out_root = Path(orca_output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    workers = max(1, int(workers))

    results: list[dict[str, Any]] = []
    if workers == 1:
        for pdb_id in ids:
            results.append(write_orca_inputs_for_prepared_complex(pdb_id, prepared_root, out_root, config))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_orca_worker, (pdb_id, str(prepared_root), str(out_root), config))
                for pdb_id in ids
            ]
            for future in as_completed(futures):
                results.append(future.result())
    results.sort(key=lambda item: str(item.get("pdb_id", "")))
    failures = [r for r in results if r.get("status") not in {"pass", "skipped"}]
    summary_root = Path(summary_dir) if summary_dir is not None else out_root
    summary_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "prepared_root": str(prepared_root),
        "orca_output_root": str(out_root),
        "summary_root": str(summary_root),
        "pdb_id_count": len(ids),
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
