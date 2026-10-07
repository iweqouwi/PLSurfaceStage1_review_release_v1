"""Scientific core for fragment construction and SCC state transitions."""

from __future__ import annotations

import itertools
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..amber_topology import AmberSystem, PROTEIN_RESIDUES, WATER_RESIDUES
from ..qm_charge import CAP_RESIDUES, protein_formal_charge_from_indices
from ..qmmm_region import validate_orca_charge_shift
from ..qmmm_region.core import ELEMENT_TO_Z, norm_element, z_to_element
from ..resource_buckets import bucket_for_qm_count, buckets_from_config
from .models import AdvanceResult, Fmo2Config, FragmentSpec, JobSpec, SystemSource
from .orca import OrcaFFTopology, parse_orca_input, parse_orcaff, parse_xyz
from .state import canonical_hash, read_json, write_json_atomic, write_npz_atomic


SCHEMA_VERSION = 1


@dataclass(frozen=True)
class PrmtopTopology:
    atom_names: tuple[str, ...]
    residue_labels: tuple[str, ...]
    residue_index_by_atom: tuple[int, ...]


class DSU:
    def __init__(self, keys: Iterable[tuple[str, int]]) -> None:
        self.parent = {key: key for key in keys}

    def find(self, key: tuple[str, int]) -> tuple[str, int]:
        parent = self.parent[key]
        if parent != key:
            parent = self.find(parent)
            self.parent[key] = parent
        return parent

    def union(self, left: tuple[str, int], right: tuple[str, int]) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[b] = a


def _read_prmtop_flags(path: Path) -> dict[str, list[str]]:
    flags: dict[str, list[str]] = {}
    current: str | None = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith("%FLAG"):
            current = raw.split()[1]
            flags[current] = []
        elif raw.startswith("%FORMAT"):
            continue
        elif current is not None:
            flags[current].append(raw)
    return flags


def _parse_a4(lines: list[str]) -> list[str]:
    return [value for line in lines for start in range(0, len(line), 4) if (value := line[start : start + 4].strip())]


def parse_prmtop(path: str | Path) -> PrmtopTopology:
    flags = _read_prmtop_flags(Path(path))
    required = ("ATOM_NAME", "RESIDUE_LABEL", "RESIDUE_POINTER")
    missing = [x for x in required if x not in flags]
    if missing:
        raise ValueError(f"{path}: missing prmtop flags {missing}")
    atoms = _parse_a4(flags["ATOM_NAME"])
    labels = _parse_a4(flags["RESIDUE_LABEL"])
    pointers = [int(x) - 1 for line in flags["RESIDUE_POINTER"] for x in line.split()]
    residue_by_atom = [-1] * len(atoms)
    for residue_i, start in enumerate(pointers):
        end = pointers[residue_i + 1] if residue_i + 1 < len(pointers) else len(atoms)
        residue_by_atom[start:end] = [residue_i] * (end - start)
    if any(x < 0 for x in residue_by_atom):
        raise ValueError(f"{path}: invalid residue pointers")
    return PrmtopTopology(tuple(atoms), tuple(labels), tuple(residue_by_atom))


def _initial_key(global_i: int, ligand: set[int], topology: PrmtopTopology) -> tuple[str, int]:
    return ("ligand", 0) if global_i in ligand else ("residue", topology.residue_index_by_atom[global_i])


def _fragment_id(role: str, real_indices: list[int], residue_ids: tuple[int, ...], labels: tuple[str, ...]) -> str:
    if role == "ligand":
        return "ligand"
    first_residue = residue_ids[0] + 1
    first_atom = real_indices[0] + 1
    label = labels[0] if labels else "RES"
    return f"pocket_r{first_residue:04d}_{label}_{first_atom:06d}"


def _amber_system(
    topology: PrmtopTopology,
    xyz_elements: tuple[str, ...],
    xyz_coords: np.ndarray,
    orcaff: OrcaFFTopology,
) -> AmberSystem:
    if len(topology.atom_names) != len(xyz_coords) or len(orcaff.charges) != len(xyz_coords):
        raise ValueError("QMMM XYZ, prmtop, and ORCAFF atom counts differ")
    normalized_xyz = tuple(norm_element(x) for x in xyz_elements)
    if normalized_xyz != orcaff.elements:
        mismatch = next(
            i for i, (xyz_element, ff_element) in enumerate(zip(normalized_xyz, orcaff.elements))
            if xyz_element != ff_element
        )
        raise ValueError(
            f"QMMM XYZ/ORCAFF element order differs at atom {mismatch}: "
            f"{normalized_xyz[mismatch]} != {orcaff.elements[mismatch]}"
        )
    residue_ids = np.asarray(topology.residue_index_by_atom, dtype=np.int32)
    residue_names = np.asarray([topology.residue_labels[i] for i in residue_ids], dtype=object)
    atomic_numbers = np.asarray([ELEMENT_TO_Z[norm_element(x)] for x in xyz_elements], dtype=np.int16)
    return AmberSystem(
        atom_names=np.asarray(topology.atom_names, dtype=object),
        residue_names=residue_names,
        residue_ids=residue_ids,
        atomic_numbers=atomic_numbers,
        charges=orcaff.charges.astype(np.float32),
        coords=xyz_coords.astype(np.float32),
        bonds=np.asarray(orcaff.bonds, dtype=np.int32),
    )


def _charge_for_fragment(
    *,
    role: str,
    real_indices: tuple[int, ...],
    labels: tuple[str, ...],
    amber: AmberSystem,
    ligand_report_charge: int | None,
    tolerance: float,
) -> tuple[int, str, float]:
    raw = float(np.sum(amber.charges[list(real_indices)], dtype=np.float64))
    rounded = int(round(raw))
    residual = abs(raw - rounded)
    if role == "ligand":
        if ligand_report_charge is not None:
            if abs(raw - int(ligand_report_charge)) > tolerance:
                raise ValueError(
                    f"Ligand ORCAFF charge {raw:.6f} conflicts with original report {ligand_report_charge}"
                )
            return int(ligand_report_charge), "original_orca_input_report", raw
        if residual > tolerance:
            raise ValueError(f"Ligand ORCAFF charge residual is too large: {raw:.6f}")
        return rounded, "orcaff_fallback", raw

    known = PROTEIN_RESIDUES | CAP_RESIDUES | WATER_RESIDUES
    if all(label.upper() in known for label in labels):
        formal, _records = protein_formal_charge_from_indices(amber, real_indices)
        if abs(raw - formal) <= tolerance:
            return int(formal), "amber_formal_markers", raw
        if residual <= tolerance:
            return rounded, "orcaff_fallback_formal_conflict", raw
        raise ValueError(
            f"Protein formal charge {formal} conflicts with non-integer ORCAFF charge "
            f"for residues {labels} (raw={raw:.6f})"
        )
    if residual > tolerance:
        raise ValueError(f"Unknown-residue ORCAFF charge residual is too large: {labels}, raw={raw:.6f}")
    return rounded, "orcaff_fallback_unknown_residue", raw


def build_fragments(
    *,
    manifest: dict[str, Any],
    topology: PrmtopTopology,
    amber: AmberSystem,
    orcaff: OrcaFFTopology,
    original_charge: int,
    ligand_report_charge: int | None,
    config: Fmo2Config,
) -> tuple[list[FragmentSpec], np.ndarray, dict[str, Any]]:
    definition = manifest["qmmm_definition"]
    model = manifest["model_inputs"]
    qm_real_global = [int(x) for x in definition["qm_real_global_idx"]]
    n_real = len(qm_real_global)
    local_from_global = {global_i: local_i for local_i, global_i in enumerate(qm_real_global)}
    model_z = np.asarray(model["qm_model_z"], dtype=np.int64).reshape(-1)
    fragment_mask = np.asarray(model["fragment_mask"], dtype=np.int8).reshape(-1)
    if len(fragment_mask) != len(model_z):
        raise ValueError("fragment_mask and qm_model_z lengths differ")
    unsupported = sorted(set(int(z) for z in model_z) - set(config.allowed_qm_atomic_numbers))
    if unsupported:
        raise ValueError(f"QM model contains disallowed/unsupported atomic numbers: {unsupported}")
    ligand = {qm_real_global[i] for i in range(n_real) if int(fragment_mask[i]) == 0}
    if not ligand:
        raise ValueError("No ligand atoms are marked in qmmm_region.json")
    qm_set = set(qm_real_global)
    keys = {_initial_key(i, ligand, topology) for i in qm_real_global}
    dsu = DSU(keys)
    merged_bonds: list[tuple[int, int]] = []
    for a, b in orcaff.bonds:
        if a not in qm_set or b not in qm_set:
            continue
        left, right = _initial_key(a, ligand, topology), _initial_key(b, ligand, topology)
        if left != right:
            if left[0] == "ligand" or right[0] == "ligand":
                raise ValueError(f"Covalent ligand-pocket bond detected between global atoms {a} and {b}")
            dsu.union(left, right)
            merged_bonds.append((a, b))
    grouped: dict[tuple[str, int], list[int]] = {}
    initial_members: dict[tuple[str, int], set[tuple[str, int]]] = {}
    for global_i in qm_real_global:
        initial = _initial_key(global_i, ligand, topology)
        root = dsu.find(initial)
        grouped.setdefault(root, []).append(global_i)
        initial_members.setdefault(root, set()).add(initial)
    links_by_anchor: dict[int, list[int]] = {}
    for record in definition.get("link_atoms", []):
        local_i = n_real + int(record["link_index"])
        if not n_real <= local_i < len(model_z):
            raise ValueError(f"Link atom local index out of range: {local_i}")
        links_by_anchor.setdefault(int(record["anchor_qm_index"]), []).append(local_i)
    fragments: list[FragmentSpec] = []
    initial_charges = np.zeros(len(model_z), dtype=np.float64)
    for root, unsorted in grouped.items():
        real = tuple(sorted(unsorted, key=local_from_global.__getitem__))
        role = "ligand" if any(i in ligand for i in real) else "pocket"
        residues = tuple(sorted({topology.residue_index_by_atom[i] for i in real}))
        labels = tuple(topology.residue_labels[i] for i in residues)
        model_idx = [local_from_global[i] for i in real]
        for global_i in real:
            model_idx.extend(links_by_anchor.get(global_i, ()))
        model_local = tuple(sorted(set(model_idx)))
        charge, charge_source, raw_charge = _charge_for_fragment(
            role=role,
            real_indices=real,
            labels=labels,
            amber=amber,
            ligand_report_charge=ligand_report_charge,
            tolerance=config.fragment_charge_tolerance,
        )
        electron_count = int(np.sum(model_z[list(model_local)])) - charge
        if electron_count % 2:
            raise ValueError(f"Fragment {_fragment_id(role, list(real), residues, labels)} is not closed-shell")
        fragment = FragmentSpec(
            fragment_id=_fragment_id(role, list(real), residues, labels),
            role=role,  # type: ignore[arg-type]
            real_global_idx=real,
            model_local_idx=model_local,
            residue_ids=residues,
            residue_labels=labels,
            charge=charge,
            charge_source=charge_source,
            orcaff_charge_raw=raw_charge,
            initial_group_count=len(initial_members[root]),
        )
        fragments.append(fragment)
        real_locals = np.asarray([local_from_global[i] for i in real], dtype=np.int64)
        initial_charges[real_locals] = amber.charges[list(real)]
        correction = (charge - float(np.sum(initial_charges[list(model_local)]))) / len(real_locals)
        initial_charges[real_locals] += correction
    fragments.sort(key=lambda x: (0 if x.role == "ligand" else 1, x.model_local_idx[0]))
    if sum(x.role == "ligand" for x in fragments) != 1:
        raise ValueError("Expected exactly one ligand fragment")
    if len(fragments) < 2:
        raise ValueError("FMO2 requires at least two fragments")
    covered = [i for fragment in fragments for i in fragment.model_local_idx]
    if sorted(covered) != list(range(len(model_z))):
        raise ValueError("FMO fragments do not partition all QM-model atoms exactly once")
    if sum(x.charge for x in fragments) != original_charge:
        raise ValueError(
            f"Sum of fragment charges {sum(x.charge for x in fragments)} != original QM charge {original_charge}"
        )
    charge_sources: dict[str, int] = {}
    for fragment in fragments:
        charge_sources[fragment.charge_source] = charge_sources.get(fragment.charge_source, 0) + 1
    audit = {
        "initial_group_count": len(keys),
        "fragment_count": len(fragments),
        "merged_covalent_bond_count": len(merged_bonds),
        "merged_covalent_bonds": [list(x) for x in merged_bonds],
        "fragment_charge_sum": sum(x.charge for x in fragments),
        "fragment_charge_sources": charge_sources,
        "original_qm_charge": original_charge,
        "all_fragments_closed_shell": True,
        "full_dimer_count": len(fragments) * (len(fragments) - 1) // 2,
    }
    return fragments, initial_charges, audit


def _resource_for_atoms(atom_count: int, config: Fmo2Config) -> dict[str, Any]:
    buckets = buckets_from_config(list(config.resource_buckets) if config.resource_buckets else None)
    return bucket_for_qm_count(atom_count, buckets).to_dict()


def _job(
    *,
    campaign_root: Path,
    system_dir: Path,
    fragments: dict[str, FragmentSpec],
    kind: str,
    fragment_ids: tuple[str, ...],
    cycle: int | None,
    charge_state: Path,
    attempt: int = 1,
) -> JobSpec:
    active = sorted({i for fragment_id in fragment_ids for i in fragments[fragment_id].model_local_idx})
    charge = sum(fragments[x].charge for x in fragment_ids)
    job_id = ("mono_" + fragment_ids[0]) if len(fragment_ids) == 1 else ("dimer_" + "__".join(fragment_ids))
    if kind == "scc_monomer":
        result_dir = system_dir / "results" / "scc" / f"cycle_{int(cycle):03d}" / job_id
    else:
        result_dir = system_dir / "results" / "final" / job_id
    config = Fmo2Config.from_dict(read_json(system_dir / "system_manifest.json")["config"])
    resource = _resource_for_atoms(len(active), config)
    return JobSpec(
        schema_version=SCHEMA_VERSION,
        campaign_root=str(campaign_root),
        system_id=system_dir.name,
        system_dir=str(system_dir),
        job_id=job_id,
        job_kind=kind,  # type: ignore[arg-type]
        cycle=cycle,
        fragment_ids=fragment_ids,
        charge_state=str(charge_state.relative_to(system_dir)),
        result_dir=str(result_dir),
        atom_count=len(active),
        charge=charge,
        multiplicity=1,
        nprocs=int(resource["nprocs"]),
        maxcore_mb=int(resource["maxcore_mb"]),
        resource_bucket=str(resource["name"]),
        partition=str(resource["partition"]),
        memory=str(resource["mem"]),
        max_concurrent=int(resource.get("max_concurrent", 1)),
        walltime=str(resource.get("walltime", "")),
        attempt=attempt,
        retain_wavefunction=kind != "scc_monomer" or config.retain_scc_gbw,
    )


def _monomer_jobs(
    campaign_root: Path,
    system_dir: Path,
    fragments: list[FragmentSpec],
    *,
    cycle: int,
    charge_state: Path,
    kind: str = "scc_monomer",
) -> list[JobSpec]:
    by_id = {x.fragment_id: x for x in fragments}
    return [
        _job(
            campaign_root=campaign_root,
            system_dir=system_dir,
            fragments=by_id,
            kind=kind,
            fragment_ids=(fragment.fragment_id,),
            cycle=cycle if kind == "scc_monomer" else None,
            charge_state=charge_state,
        )
        for fragment in fragments
    ]


def build_final_jobs(
    campaign_root: Path,
    system_dir: Path,
    fragments: list[FragmentSpec],
    charge_state: Path,
) -> list[JobSpec]:
    by_id = {x.fragment_id: x for x in fragments}
    jobs = _monomer_jobs(
        campaign_root,
        system_dir,
        fragments,
        cycle=0,
        charge_state=charge_state,
        kind="final_monomer",
    )
    for left, right in itertools.combinations(fragments, 2):
        jobs.append(
            _job(
                campaign_root=campaign_root,
                system_dir=system_dir,
                fragments=by_id,
                kind="dimer",
                fragment_ids=(left.fragment_id, right.fragment_id),
                cycle=None,
                charge_state=charge_state,
            )
        )
    return jobs


def _jobs_from_final_manifest(system_dir: Path, kind: str) -> list[JobSpec]:
    manifest = read_json(system_dir / "final_fmo2_manifest.json")
    return [
        JobSpec.from_dict(raw)
        for raw in manifest["jobs"]
        if str(raw["job_kind"]) == kind
    ]


def prepare_system(
    *,
    source: SystemSource,
    system_dir: Path,
    campaign_root: Path,
    config: Fmo2Config,
    overwrite: bool = False,
) -> list[JobSpec]:
    manifest_path = system_dir / "system_manifest.json"
    if overwrite and system_dir.exists():
        shutil.rmtree(system_dir)
    if manifest_path.exists() and not overwrite:
        state_path = system_dir / "state.json"
        if not state_path.exists():
            raise RuntimeError(f"Incomplete prior FMO2 preparation: {system_dir}")
        current = read_json(state_path)
        return [JobSpec.from_dict(x) for x in current.get("pending_jobs", [])]
    system_dir.mkdir(parents=True, exist_ok=True)
    raw_manifest = json.loads(source.manifest_path.read_text(encoding="utf-8"))
    charge_shift_integrity = validate_orca_charge_shift(raw_manifest)
    if not charge_shift_integrity["ok"]:
        raise ValueError(
            f"{source.system_id}: invalid ORCA charge-shift manifest; regenerate qmmm_region.json: "
            f"{charge_shift_integrity['issues']}"
        )
    orca_enn_validation = (raw_manifest.get("validation") or {}).get("orca_enn") or {}
    if orca_enn_validation.get("passed") is False:
        raise ValueError(
            f"{source.system_id}: reconstructed QM/MM field failed source ORCA ENN validation: "
            f"{orca_enn_validation}"
        )
    input_info = parse_orca_input(source.inp_path)
    if input_info.multiplicity != 1:
        raise ValueError(f"{source.system_id}: original multiplicity is not 1")
    report = read_json(source.report_path) if source.report_path else {}
    report_charge = report.get("charge") or {}
    if report_charge.get("qm_total_charge") is not None and int(report_charge["qm_total_charge"]) != input_info.charge:
        raise ValueError(f"{source.system_id}: input/report QM charges disagree")
    topology = parse_prmtop(source.prmtop_path)
    xyz_elements, xyz_coords = parse_xyz(source.xyz_path)
    orcaff = parse_orcaff(source.orcaff_path)
    amber = _amber_system(topology, xyz_elements, xyz_coords, orcaff)
    manifest_qm_indices = tuple(int(x) for x in raw_manifest["qmmm_definition"]["qm_real_global_idx"])
    if input_info.qm_indices and tuple(input_info.qm_indices) != manifest_qm_indices:
        raise ValueError(f"{source.system_id}: ORCA input and qmmm_region QM atom lists differ")
    fragments, initial_charges, audit = build_fragments(
        manifest=raw_manifest,
        topology=topology,
        amber=amber,
        orcaff=orcaff,
        original_charge=input_info.charge,
        ligand_report_charge=(
            None if report_charge.get("ligand_charge_rounded") is None else int(report_charge["ligand_charge_rounded"])
        ),
        config=config,
    )
    model = raw_manifest["model_inputs"]
    model_coords = np.asarray(model["qm_model_coords"], dtype=np.float64).reshape((-1, 3))
    model_z = np.asarray(model["qm_model_z"], dtype=np.int16).reshape(-1)
    mm_coords = np.asarray(model["mm_point_coords"], dtype=np.float64).reshape((-1, 3))
    mm_charges = np.asarray(model["mm_point_charges"], dtype=np.float64).reshape(-1)
    if len(model_coords) != len(model_z) or len(mm_coords) != len(mm_charges):
        raise ValueError(f"{source.system_id}: manifest coordinate/charge array lengths differ")
    if not (
        bool(np.all(np.isfinite(model_coords)))
        and bool(np.all(np.isfinite(mm_coords)))
        and bool(np.all(np.isfinite(mm_charges)))
    ):
        raise ValueError(f"{source.system_id}: manifest contains non-finite coordinates or MM charges")
    write_npz_atomic(
        system_dir / "system_data.npz",
        qm_model_coords=model_coords,
        qm_model_z=model_z,
        mm_point_coords=mm_coords,
        mm_point_charges=mm_charges,
    )
    cycle_dir = system_dir / "scc" / "cycle_000"
    charge_state = write_npz_atomic(cycle_dir / "input_charges.npz", charges=initial_charges)
    system_manifest = {
        "schema_version": SCHEMA_VERSION,
        "method": "orca_r2scan3c_pc_mulliken_scc_fmo2",
        "system_id": source.system_id,
        "config": config.to_dict(),
        "config_hash": canonical_hash(config.to_dict()),
        "source": {
            "kind": source.source_kind,
            "path": str(source.source_path),
            "manifest": str(source.manifest_path),
            "input": str(source.inp_path),
            "prmtop": str(source.prmtop_path),
            "orcaff": str(source.orcaff_path),
            "xyz": str(source.xyz_path),
            "report": None if source.report_path is None else str(source.report_path),
        },
        "original_qm_charge": input_info.charge,
        "original_multiplicity": input_info.multiplicity,
        "fragments": [x.to_dict() for x in fragments],
        "audit": audit,
        "density_formula": "sum_i rho_i + sum_{i<j}(rho_ij-rho_i-rho_j)",
        "energy_formula": "sum_i E_i + sum_{i<j}(E_ij-E_i-E_j)",
    }
    write_json_atomic(manifest_path, system_manifest)
    jobs = _monomer_jobs(campaign_root, system_dir, fragments, cycle=0, charge_state=charge_state)
    state = {
        "schema_version": SCHEMA_VERSION,
        "system_id": source.system_id,
        "status": "scc",
        "cycle": 0,
        "consecutive_converged": 0,
        "previous_total_monomer_energy": None,
        "previous_monomer_energies": None,
        "pending_jobs": [x.to_dict() for x in jobs],
        "history": [],
    }
    write_json_atomic(system_dir / "state.json", state)
    return jobs


def _retry_or_fail(state: dict[str, Any], jobs: list[JobSpec], config: Fmo2Config) -> AdvanceResult | None:
    retry_stage: list[JobSpec] = []
    retried_job_ids: list[str] = []
    exhausted: list[str] = []
    for job in jobs:
        result_path = Path(job.result_dir) / "result.json"
        result = read_json(result_path) if result_path.exists() else {"status": "missing"}
        passed = result.get("status") == "pass"
        if passed and job.retain_wavefunction and not (Path(job.result_dir) / "job.gbw").is_file():
            passed = False
            result = {**result, "status": "missing_gbw"}
        if passed:
            # Keep cached successes in the retry-stage manifest. Array workers
            # return them without launching ORCA, while SCC collection still
            # receives the complete monomer set needed to build one charge
            # update after a partial failure.
            retry_stage.append(job)
            continue
        if job.attempt < config.max_job_attempts:
            retry_stage.append(JobSpec.from_dict({**job.to_dict(), "attempt": job.attempt + 1}))
            retried_job_ids.append(job.job_id)
        else:
            exhausted.append(f"{job.job_id}:{result.get('status')}")
    if exhausted:
        state["status"] = "failed"
        state["failure"] = {"reason": "job_attempts_exhausted", "jobs": exhausted}
        state["pending_jobs"] = []
        return AdvanceResult(str(state["system_id"]), "failed", [], ", ".join(exhausted))
    if retried_job_ids:
        state["pending_jobs"] = [x.to_dict() for x in retry_stage]
        return AdvanceResult(
            str(state["system_id"]),
            str(state["status"]),
            retry_stage,
            "retrying failed jobs: " + ", ".join(retried_job_ids),
        )
    return None


def _parse_scc_jobs(
    jobs: list[JobSpec],
    fragments: dict[str, FragmentSpec],
    model_z: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    calculated = np.zeros(len(model_z), dtype=np.float64)
    seen = np.zeros(len(model_z), dtype=bool)
    energies: dict[str, float] = {}
    for job in jobs:
        result = read_json(Path(job.result_dir) / "result.json")
        charge_path_raw = result.get("mulliken_charges")
        if result.get("status") != "pass" or result.get("energy") is None or not charge_path_raw:
            raise ValueError(f"{job.system_id}/{job.job_id}: incomplete SCC result metadata")
        charge_path = Path(str(charge_path_raw))
        if not charge_path.is_absolute():
            charge_path = Path(job.result_dir) / charge_path
        data = np.load(charge_path)
        charges = np.asarray(data["charges"], dtype=np.float64).reshape(-1)
        elements = tuple(str(x) for x in np.asarray(data["elements"]).reshape(-1))
        fragment = fragments[job.fragment_ids[0]]
        local = np.asarray(fragment.model_local_idx, dtype=np.int64)
        if bool(np.any(seen[local])):
            raise ValueError(f"{job.system_id}/{job.job_id}: duplicate SCC fragment coverage")
        expected_elements = tuple(norm_element(z_to_element(int(model_z[i]))) for i in local)
        if len(charges) != len(local) or elements != expected_elements:
            raise ValueError(f"{job.system_id}/{job.job_id}: Mulliken atom order/count mismatch")
        if not bool(np.all(np.isfinite(charges))):
            raise ValueError(f"{job.system_id}/{job.job_id}: non-finite Mulliken charges")
        if abs(float(np.sum(charges)) - fragment.charge) > max(5.0e-4, 2.0e-6 * len(charges)):
            raise ValueError(f"{job.system_id}/{job.job_id}: Mulliken charges do not conserve fragment charge")
        calculated[local] = charges
        seen[local] = True
        energy = float(result["energy"])
        if not math.isfinite(energy):
            raise ValueError(f"{job.system_id}/{job.job_id}: non-finite monomer energy")
        energies[fragment.fragment_id] = energy
    if not bool(np.all(seen)):
        raise ValueError("SCC outputs do not cover every QM-model atom")
    return calculated, energies


def advance_system(
    system_dir: Path,
    campaign_root: Path,
    *,
    campaign_stage: int | None = None,
) -> AdvanceResult:
    system_manifest = read_json(system_dir / "system_manifest.json")
    state_path = system_dir / "state.json"
    state = read_json(state_path)
    config = Fmo2Config.from_dict(system_manifest["config"])
    fragments_list = [FragmentSpec.from_dict(x) for x in system_manifest["fragments"]]
    fragments = {x.fragment_id: x for x in fragments_list}
    jobs = [JobSpec.from_dict(x) for x in state.get("pending_jobs", [])]
    if campaign_stage is not None and state.get("last_collected_campaign_stage") == int(campaign_stage):
        return AdvanceResult(system_dir.name, str(state["status"]), jobs, "campaign stage already consumed")

    def persist(result: AdvanceResult) -> AdvanceResult:
        if campaign_stage is not None:
            state["last_collected_campaign_stage"] = int(campaign_stage)
        write_json_atomic(state_path, state)
        return result

    if state["status"] in {"complete", "failed", "nonconverged"}:
        return AdvanceResult(system_dir.name, state["status"], [])
    retry_result = _retry_or_fail(state, jobs, config)
    if retry_result is not None:
        return persist(retry_result)
    if state["status"] == "final_monomer":
        dimer_jobs = _jobs_from_final_manifest(system_dir, "dimer")
        wave = dimer_jobs[: config.dimer_wave_size]
        if not wave:
            state["status"] = "complete"
            state["pending_jobs"] = []
            state["completed_final_job_count"] = len(jobs)
            return persist(AdvanceResult(system_dir.name, "complete", []))
        state.update(
            {
                "status": "dimer",
                "dimer_wave_index": 0,
                "dimer_job_cursor": len(wave),
                "pending_jobs": [job.to_dict() for job in wave],
            }
        )
        return persist(
            AdvanceResult(
                system_dir.name,
                "dimer",
                wave,
                f"created dimer wave 0 with {len(wave)} jobs",
            )
        )
    if state["status"] == "dimer":
        dimer_jobs = _jobs_from_final_manifest(system_dir, "dimer")
        cursor = int(state.get("dimer_job_cursor", 0))
        wave_index = int(state.get("dimer_wave_index", 0)) + 1
        wave = dimer_jobs[cursor : cursor + config.dimer_wave_size]
        if not wave:
            final_jobs = _jobs_from_final_manifest(system_dir, "final_monomer")
            state["status"] = "complete"
            state["pending_jobs"] = []
            state["completed_final_job_count"] = len(final_jobs) + len(dimer_jobs)
            return persist(AdvanceResult(system_dir.name, "complete", []))
        state.update(
            {
                "dimer_wave_index": wave_index,
                "dimer_job_cursor": cursor + len(wave),
                "pending_jobs": [job.to_dict() for job in wave],
            }
        )
        return persist(
            AdvanceResult(
                system_dir.name,
                "dimer",
                wave,
                f"created dimer wave {wave_index} with {len(wave)} jobs",
            )
        )

    cycle = int(state["cycle"])
    charge_states = {job.charge_state for job in jobs}
    if len(charge_states) != 1:
        state["status"] = "failed"
        state["failure"] = {"reason": "inconsistent_scc_charge_states", "states": sorted(charge_states)}
        state["pending_jobs"] = []
        return persist(AdvanceResult(system_dir.name, "failed", [], "SCC jobs do not share one charge state"))
    input_path = system_dir / next(iter(charge_states))
    old_charges = np.load(input_path)["charges"].astype(np.float64)
    model_z = np.load(system_dir / "system_data.npz")["qm_model_z"].astype(np.int64)
    if len(old_charges) != len(model_z) or not bool(np.all(np.isfinite(old_charges))):
        state["status"] = "failed"
        state["failure"] = {"reason": "invalid_scc_input_charge_state", "path": str(input_path)}
        state["pending_jobs"] = []
        return persist(AdvanceResult(system_dir.name, "failed", [], state["failure"]["reason"]))
    try:
        calculated, monomer_energies = _parse_scc_jobs(jobs, fragments, model_z)
    except Exception as exc:
        state["status"] = "failed"
        state["failure"] = {"reason": "scc_output_validation", "error": repr(exc)}
        state["pending_jobs"] = []
        return persist(AdvanceResult(system_dir.name, "failed", [], str(exc)))
    total_energy = float(sum(monomer_energies.values()))
    mixed = (1.0 - config.mixing_alpha) * old_charges + config.mixing_alpha * calculated
    for fragment in fragments_list:
        local = np.asarray(fragment.model_local_idx, dtype=np.int64)
        mixed[local] += (fragment.charge - float(np.sum(mixed[local]))) / len(local)
    delta = mixed - old_charges
    rms = float(math.sqrt(float(np.mean(delta * delta))))
    maximum = float(np.max(np.abs(delta)))
    previous_energy = state.get("previous_total_monomer_energy")
    total_energy_delta = None if previous_energy is None else abs(total_energy - float(previous_energy))
    previous_monomer_energies = state.get("previous_monomer_energies")
    if previous_monomer_energies is None:
        monomer_energy_deltas: dict[str, float] | None = None
        max_monomer_energy_delta = None
    else:
        previous_keys = set(str(x) for x in previous_monomer_energies)
        if previous_keys != set(monomer_energies):
            state["status"] = "failed"
            state["failure"] = {
                "reason": "scc_energy_validation",
                "error": "Previous/current SCC monomer energy keys differ",
            }
            state["pending_jobs"] = []
            return persist(AdvanceResult(system_dir.name, "failed", [], state["failure"]["error"]))
        monomer_energy_deltas = {
            fragment_id: abs(energy - float(previous_monomer_energies[fragment_id]))
            for fragment_id, energy in monomer_energies.items()
        }
        max_monomer_energy_delta = max(monomer_energy_deltas.values(), default=0.0)
    converged_now = (
        rms <= config.charge_rms_tolerance
        and maximum <= config.charge_max_tolerance
        and max_monomer_energy_delta is not None
        and max_monomer_energy_delta <= config.monomer_energy_tolerance
    )
    consecutive = int(state.get("consecutive_converged", 0)) + 1 if converged_now else 0
    summary = {
        "cycle": cycle,
        "charge_rms_delta": rms,
        "charge_max_delta": maximum,
        "total_monomer_energy": total_energy,
        "total_monomer_energy_delta": total_energy_delta,
        "max_monomer_energy_delta": max_monomer_energy_delta,
        "monomer_energies": monomer_energies,
        "monomer_energy_deltas": monomer_energy_deltas,
        "converged_now": converged_now,
        "consecutive_converged": consecutive,
    }
    cycle_dir = system_dir / f"scc/cycle_{cycle:03d}"
    write_npz_atomic(cycle_dir / "raw_mulliken_charges.npz", charges=calculated)
    write_json_atomic(cycle_dir / "summary.json", summary)
    state.setdefault("history", []).append(summary)
    state["previous_total_monomer_energy"] = total_energy
    state["previous_monomer_energies"] = monomer_energies
    state["consecutive_converged"] = consecutive
    if consecutive >= config.consecutive_converged_cycles:
        converged_path = write_npz_atomic(system_dir / "scc/converged_charges.npz", charges=mixed)
        final_jobs = build_final_jobs(campaign_root, system_dir, fragments_list, converged_path)
        final_monomer_jobs = [job for job in final_jobs if job.job_kind == "final_monomer"]
        monomer_coefficient = 2 - len(fragments_list)
        final_manifest_path = system_dir / "final_fmo2_manifest.json"
        write_json_atomic(
            final_manifest_path,
            {
                "schema_version": SCHEMA_VERSION,
                "system_id": system_dir.name,
                "fragment_count": len(fragments_list),
                "frozen_charge_state": str(converged_path.relative_to(system_dir)),
                "density_expansion": "sum_i rho_i + sum_{i<j}(rho_ij-rho_i-rho_j)",
                "jobs": [
                    {
                        **job.to_dict(),
                        "density_coefficient": monomer_coefficient if job.job_kind == "final_monomer" else 1,
                    }
                    for job in final_jobs
                ],
            },
        )
        state.update(
            {
                "status": "final_monomer",
                "converged_cycle": cycle,
                "final_manifest": str(final_manifest_path),
                "pending_jobs": [x.to_dict() for x in final_monomer_jobs],
            }
        )
        if not config.retain_scc_outputs:
            shutil.rmtree(system_dir / "results" / "scc" / f"cycle_{cycle:03d}", ignore_errors=True)
        return persist(
            AdvanceResult(
                system_dir.name,
                "final_monomer",
                final_monomer_jobs,
                "SCC converged; created the final-monomer validation stage",
            )
        )
    next_cycle = cycle + 1
    if next_cycle >= config.max_scc_cycles:
        state["status"] = "nonconverged"
        state["pending_jobs"] = []
        state["failure"] = {"reason": "max_scc_cycles", "last_summary": summary}
        if not config.retain_scc_outputs:
            shutil.rmtree(system_dir / "results" / "scc" / f"cycle_{cycle:03d}", ignore_errors=True)
        return persist(AdvanceResult(system_dir.name, "nonconverged", [], "maximum SCC cycles reached"))
    charge_state = write_npz_atomic(cycle_dir / "output_charges.npz", charges=mixed)
    next_jobs = _monomer_jobs(campaign_root, system_dir, fragments_list, cycle=next_cycle, charge_state=charge_state)
    state["cycle"] = next_cycle
    state["pending_jobs"] = [x.to_dict() for x in next_jobs]
    if not config.retain_scc_outputs:
        shutil.rmtree(system_dir / "results" / "scc" / f"cycle_{cycle:03d}", ignore_errors=True)
    return persist(AdvanceResult(system_dir.name, "scc", next_jobs, f"created SCC cycle {next_cycle}"))
