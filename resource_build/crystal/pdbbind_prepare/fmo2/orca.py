"""ORCA adapter for point-charge-ESP SCC-FMO2 jobs."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..qmmm_region.core import norm_element, z_to_element
from .models import FragmentSpec, JobSpec
from .state import canonical_hash, read_json, write_json_atomic, write_npz_atomic


FLOAT_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"


@dataclass(frozen=True)
class OrcaInputInfo:
    charge: int
    multiplicity: int
    qm_indices: tuple[int, ...]
    orcaff_filename: str | None
    xyz_filename: str | None


@dataclass(frozen=True)
class OrcaFFTopology:
    elements: tuple[str, ...]
    charges: np.ndarray
    bonds: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class OrcaOutput:
    normal_termination: bool
    energy: float | None
    elements: tuple[str, ...]
    mulliken_charges: np.ndarray | None


def _parse_index_tokens(raw: str) -> list[int]:
    values: list[int] = []
    for token in re.findall(r"-?\d+\s*[:-]\s*-?\d+|-?\d+", raw):
        compact = re.sub(r"\s+", "", token)
        separator = ":" if ":" in compact else ("-" if "-" in compact[1:] else None)
        if separator is None:
            values.append(int(compact))
            continue
        left, right = compact.split(separator, 1)
        start, end = int(left), int(right)
        step = 1 if end >= start else -1
        values.extend(range(start, end + step, step))
    return values


def parse_orca_input(path: str | Path) -> OrcaInputInfo:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    qm_match = re.search(r"\bQMAtoms\s*\{(?P<body>.*?)\}\s*end\b", text, re.I | re.S)
    qm_indices = tuple(_parse_index_tokens(qm_match.group("body"))) if qm_match else ()
    ff_match = re.search(r"\bORCAFFFilename\s+(?:\"([^\"]+)\"|'([^']+)'|(\S+))", text, re.I)
    orcaff = next((x for x in ff_match.groups() if x), None) if ff_match else None
    charge: int | None = None
    multiplicity: int | None = None
    xyz_filename: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line.startswith("*"):
            continue
        parts = shlex.split(line)
        if len(parts) >= 4 and parts[0] == "*" and parts[1].lower() in {"xyz", "xyzfile"}:
            charge = int(float(parts[2]))
            multiplicity = int(float(parts[3]))
            if parts[1].lower() == "xyzfile" and len(parts) >= 5:
                xyz_filename = parts[4]
            break
    if charge is None or multiplicity is None:
        raise ValueError(f"{path}: missing ORCA xyz/xyzfile charge and multiplicity")
    return OrcaInputInfo(charge, multiplicity, qm_indices, orcaff, xyz_filename)


def parse_xyz(path: str | Path) -> tuple[tuple[str, ...], np.ndarray]:
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        raise ValueError(f"{path}: empty XYZ")
    try:
        expected = int(lines[0].split()[0])
        body = lines[2:]
    except (ValueError, IndexError):
        expected = None
        body = lines
    elements: list[str] = []
    coords: list[list[float]] = []
    for raw in body:
        fields = raw.split()
        if len(fields) < 4:
            continue
        try:
            xyz = [float(fields[1]), float(fields[2]), float(fields[3])]
        except ValueError:
            continue
        elements.append(norm_element(fields[0]))
        coords.append(xyz)
        if expected is not None and len(elements) == expected:
            break
    if expected is not None and len(elements) != expected:
        raise ValueError(f"{path}: expected {expected} XYZ atoms, parsed {len(elements)}")
    return tuple(elements), np.asarray(coords, dtype=np.float64).reshape((-1, 3))


def parse_orcaff(path: str | Path) -> OrcaFFTopology:
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    atom_count: int | None = None
    atoms: dict[int, tuple[str, float]] = {}
    bonds: list[tuple[int, int]] = []
    index = 0
    while index < len(lines):
        section = lines[index].strip().lower()
        if section == "$atoms":
            index += 1
            if index >= len(lines):
                break
            fields = lines[index].split()
            atom_count = int(fields[0])
            index += 1
            while index < len(lines) and not lines[index].lstrip().startswith("$"):
                fields = lines[index].split()
                if len(fields) >= 3:
                    atom_i = int(fields[0]) - 1
                    atoms[atom_i] = (norm_element(fields[1]), float(fields[2]))
                index += 1
            continue
        if section == "$bonds":
            index += 2  # the first line in the section is the bond count/header
            while index < len(lines) and not lines[index].lstrip().startswith("$"):
                fields = lines[index].split()
                if len(fields) >= 2:
                    a, b = int(fields[0]) - 1, int(fields[1]) - 1
                    if a >= 0 and b >= 0:
                        bonds.append((a, b))
                index += 1
            continue
        index += 1
    if atom_count is None or len(atoms) != atom_count:
        raise ValueError(f"{path}: ORCAFF atom table incomplete ({len(atoms)} != {atom_count})")
    if not bonds:
        raise ValueError(f"{path}: ORCAFF bond table is empty")
    ordered = [atoms[i] for i in range(atom_count)]
    return OrcaFFTopology(
        elements=tuple(x[0] for x in ordered),
        charges=np.asarray([x[1] for x in ordered], dtype=np.float64),
        bonds=tuple(bonds),
    )


def write_point_charges(path: str | Path, coords: np.ndarray, charges: np.ndarray) -> None:
    coords = np.asarray(coords, dtype=np.float64).reshape((-1, 3))
    charges = np.asarray(charges, dtype=np.float64).reshape(-1)
    if len(coords) != len(charges):
        raise ValueError("Point-charge coordinates and charges have different lengths")
    lines = [str(len(charges))]
    lines.extend(
        f"{q: .12f} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}"
        for q, xyz in zip(charges, coords)
    )
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_orca_input(
    path: str | Path,
    *,
    method_line: str,
    atomic_numbers: np.ndarray,
    coords: np.ndarray,
    charge: int,
    multiplicity: int,
    point_charge_filename: str,
    nprocs: int,
    maxcore_mb: int,
    max_scf_iterations: int,
    retry_scf_keyword: str | None = None,
    moinp_filename: str | None = None,
) -> None:
    atomic_numbers = np.asarray(atomic_numbers, dtype=np.int64).reshape(-1)
    coords = np.asarray(coords, dtype=np.float64).reshape((-1, 3))
    if len(atomic_numbers) != len(coords):
        raise ValueError("ORCA atomic-number and coordinate lengths differ")
    first = method_line.strip()
    if not first.startswith("!"):
        first = "! " + first
    if retry_scf_keyword and retry_scf_keyword.lower() not in first.lower().split():
        first += f" {retry_scf_keyword}"
    if moinp_filename and "moread" not in first.lower().split():
        first += " MOREAD"
    lines = [
        first,
        "",
        f"%pal nprocs {int(nprocs)} end",
        f"%maxcore {int(maxcore_mb)}",
        f'%pointcharges "{point_charge_filename}"',
    ]
    if moinp_filename:
        lines.extend([f'%moinp "{moinp_filename}"'])
    lines.extend([
        "", "%scf",
        f"  MaxIter {int(max_scf_iterations)}",
        "end",
        "",
        "%output",
        "  Print[P_Mulliken] 1",
        "  Print[P_AtCharges_M] 1",
        "end",
        "",
        f"* xyz {int(charge)} {int(multiplicity)}",
    ])
    for z, xyz in zip(atomic_numbers, coords):
        lines.append(f"{z_to_element(int(z)):<2s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}")
    lines.append("*")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_orca_output(path: str | Path) -> OrcaOutput:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    normal = "****ORCA TERMINATED NORMALLY****" in text
    energy_matches = re.findall(rf"(?m)^\s*FINAL SINGLE POINT ENERGY\s+({FLOAT_RE})\s*$", text)
    energy = float(energy_matches[-1].replace("D", "E").replace("d", "e")) if energy_matches else None
    header_matches = list(re.finditer(r"(?im)^\s*MULLIKEN ATOMIC CHARGES(?:\s+AND\s+SPIN\s+POPULATIONS)?\s*$", text))
    parsed_elements: list[str] = []
    parsed_charges: list[float] = []
    parsed_indices: list[int] = []
    if header_matches:
        tail = text[header_matches[-1].end() :]
        row_re = re.compile(rf"^\s*(\d+)\s+([A-Za-z]{{1,3}})\s*:\s*({FLOAT_RE})(?:\s+{FLOAT_RE})?\s*$")
        started = False
        for raw in tail.splitlines():
            match = row_re.match(raw)
            if match:
                started = True
                parsed_indices.append(int(match.group(1)))
                parsed_elements.append(norm_element(match.group(2)))
                parsed_charges.append(float(match.group(3).replace("D", "E").replace("d", "e")))
                continue
            if started and (not raw.strip() or "Sum of atomic charges" in raw):
                break
    if parsed_indices and parsed_indices != list(range(len(parsed_indices))):
        raise ValueError(f"{path}: Mulliken atom indices are not contiguous and zero-based")
    charges = np.asarray(parsed_charges, dtype=np.float64) if parsed_charges else None
    return OrcaOutput(normal, energy, tuple(parsed_elements), charges)


def _load_fragments(system_manifest: dict[str, Any]) -> dict[str, FragmentSpec]:
    return {x.fragment_id: x for x in (FragmentSpec.from_dict(raw) for raw in system_manifest["fragments"])}


def materialize_job(job: JobSpec, work_dir: Path) -> tuple[Path, Path]:
    system_dir = Path(job.system_dir)
    manifest = read_json(system_dir / "system_manifest.json")
    fragments = _load_fragments(manifest)
    data = np.load(system_dir / "system_data.npz")
    charge_state = np.load(system_dir / job.charge_state)["charges"].astype(np.float64)
    if len(charge_state) != len(data["qm_model_z"]) or not bool(np.all(np.isfinite(charge_state))):
        raise ValueError(f"{job.system_id}/{job.job_id}: invalid charge-state array")
    active_idx = sorted({i for fragment_id in job.fragment_ids for i in fragments[fragment_id].model_local_idx})
    active = np.asarray(active_idx, dtype=np.int64)
    inactive_mask = np.ones(len(data["qm_model_z"]), dtype=bool)
    inactive_mask[active] = False
    pc_coords = np.concatenate((data["mm_point_coords"], data["qm_model_coords"][inactive_mask]), axis=0)
    pc_charges = np.concatenate((data["mm_point_charges"], charge_state[inactive_mask]), axis=0)
    work_dir.mkdir(parents=True, exist_ok=True)
    pc_path = work_dir / "embedding.pc"
    inp_path = work_dir / "job.inp"
    write_point_charges(pc_path, pc_coords, pc_charges)
    config = manifest["config"]
    restart_source: Path | None = None
    if job.attempt > 1:
        candidate = Path(job.result_dir) / f"failed_attempt_{job.attempt - 1}.gbw"
        if candidate.exists():
            restart_source = candidate
            shutil.copy2(candidate, work_dir / "restart_guess.gbw")
    write_orca_input(
        inp_path,
        method_line=str(config["method_line"]),
        atomic_numbers=data["qm_model_z"][active],
        coords=data["qm_model_coords"][active],
        charge=job.charge,
        multiplicity=job.multiplicity,
        point_charge_filename=pc_path.name,
        nprocs=job.nprocs,
        maxcore_mb=job.maxcore_mb,
        max_scf_iterations=int(config["max_scf_iterations"]),
        retry_scf_keyword=(str(config.get("retry_scf_keyword", "VerySlowConv")) if job.attempt > 1 else None),
        moinp_filename="restart_guess.gbw" if restart_source is not None else None,
    )
    return inp_path, pc_path


def run_job(
    job: JobSpec,
    *,
    orca: str,
    scratch_root: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    result_dir = Path(job.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    previous = result_dir / "result.json"
    if previous.exists():
        old = read_json(previous)
        if old.get("status") == "pass" and int(old.get("attempt", 0)) >= job.attempt:
            return old
    work_key = canonical_hash(
        {"system": job.system_id, "job": job.job_id, "attempt": job.attempt, "pid": os.getpid()}
    )[:16]
    work_dir = scratch_root / f"fmo2_{work_key}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    started = time.time()
    try:
        inp_path, pc_path = materialize_job(job, work_dir)
        if dry_run:
            preview = result_dir / "materialized"
            if preview.exists():
                shutil.rmtree(preview)
            shutil.copytree(work_dir, preview)
            result = {
                "schema_version": 1,
                "system_id": job.system_id,
                "job_id": job.job_id,
                "job_kind": job.job_kind,
                "attempt": job.attempt,
                "status": "dry_run",
                "input": str(preview / inp_path.name),
                "point_charges": str(preview / pc_path.name),
            }
            return result
        env = os.environ.copy()
        env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        out_path = work_dir / "job.out"
        with out_path.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(
                [orca, inp_path.name],
                cwd=work_dir,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=env,
                check=False,
            )
        parsed = parse_orca_output(out_path)
        gbw_source = work_dir / "job.gbw"
        scientifically_complete = parsed.energy is not None
        if job.job_kind == "scc_monomer":
            scientifically_complete = (
                scientifically_complete
                and parsed.mulliken_charges is not None
                and len(parsed.mulliken_charges) == job.atom_count
                and len(parsed.elements) == job.atom_count
            )
        elif job.retain_wavefunction:
            scientifically_complete = scientifically_complete and gbw_source.exists()
        status = (
            "pass"
            if completed.returncode == 0 and parsed.normal_termination and scientifically_complete
            else "failed"
        )
        config = read_json(Path(job.system_dir) / "system_manifest.json")["config"]
        keep_output = job.job_kind != "scc_monomer" or bool(config.get("retain_scc_outputs", False)) or status != "pass"
        persisted_output: str | None = None
        if keep_output:
            target_output = result_dir / "job.out"
            shutil.copy2(out_path, target_output)
            persisted_output = str(target_output)
        else:
            (result_dir / "job.out").unlink(missing_ok=True)
        charge_path: Path | None = None
        if status == "pass" and job.job_kind == "scc_monomer":
            charge_path = write_npz_atomic(
                result_dir / "mulliken_charges.npz",
                charges=parsed.mulliken_charges,
                elements=np.asarray(parsed.elements, dtype="U3"),
            )
        if status == "pass" and job.retain_wavefunction and gbw_source.exists():
            shutil.copy2(gbw_source, result_dir / "job.gbw")
        elif status != "pass" and gbw_source.exists():
            shutil.copy2(gbw_source, result_dir / f"failed_attempt_{job.attempt}.gbw")
        if status == "pass":
            for stale in result_dir.glob("failed_attempt_*.gbw"):
                stale.unlink()
        result = {
            "schema_version": 1,
            "system_id": job.system_id,
            "job_id": job.job_id,
            "job_kind": job.job_kind,
            "attempt": job.attempt,
            "status": status,
            "returncode": completed.returncode,
            "normal_termination": parsed.normal_termination,
            "energy": parsed.energy,
            "mulliken_charge_count": 0 if parsed.mulliken_charges is None else len(parsed.mulliken_charges),
            "elapsed_seconds": time.time() - started,
            "output": persisted_output,
            "mulliken_charges": None if charge_path is None else str(charge_path),
            "gbw": str(result_dir / "job.gbw") if (result_dir / "job.gbw").exists() else None,
        }
        write_json_atomic(previous, result)
        return result
    except Exception as exc:
        result = {
            "schema_version": 1,
            "system_id": job.system_id,
            "job_id": job.job_id,
            "job_kind": job.job_kind,
            "attempt": job.attempt,
            "status": "error",
            "error": repr(exc),
            "elapsed_seconds": time.time() - started,
        }
        write_json_atomic(previous, result)
        return result
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
