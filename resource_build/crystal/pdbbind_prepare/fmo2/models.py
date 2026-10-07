"""Typed records for the ORCA point-charge SCC-FMO2 workflow."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


JobKind = Literal["scc_monomer", "final_monomer", "dimer"]


@dataclass(frozen=True)
class Fmo2Config:
    method_line: str = "! r2scan-3c MiniPrint NoTRAH"
    max_scf_iterations: int = 300
    mixing_alpha: float = 0.5
    max_scc_cycles: int = 30
    charge_rms_tolerance: float = 1.0e-5
    charge_max_tolerance: float = 5.0e-5
    monomer_energy_tolerance: float = 1.0e-6
    consecutive_converged_cycles: int = 2
    fragment_charge_tolerance: float = 0.30
    max_job_attempts: int = 2
    dimer_wave_size: int = 32
    retain_scc_gbw: bool = False
    retain_scc_outputs: bool = False
    retry_scf_keyword: str = "VerySlowConv"
    allowed_qm_atomic_numbers: tuple[int, ...] = (1, 6, 7, 8, 9, 15, 16, 17, 35, 53)
    resource_buckets: tuple[dict[str, Any], ...] = ()

    def validate(self) -> None:
        if not 0.0 < self.mixing_alpha <= 1.0:
            raise ValueError("mixing_alpha must be in (0, 1]")
        if self.max_scc_cycles <= 0 or self.max_scf_iterations <= 0:
            raise ValueError("SCF/SCC iteration limits must be positive")
        if self.consecutive_converged_cycles <= 0:
            raise ValueError("consecutive_converged_cycles must be positive")
        if min(
            self.charge_rms_tolerance,
            self.charge_max_tolerance,
            self.monomer_energy_tolerance,
        ) <= 0:
            raise ValueError("SCC convergence tolerances must be positive")
        if self.max_job_attempts <= 0:
            raise ValueError("max_job_attempts must be positive")
        if self.dimer_wave_size <= 0:
            raise ValueError("dimer_wave_size must be positive")
        if not self.method_line.strip():
            raise ValueError("method_line must not be empty")

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "Fmo2Config":
        raw = dict(raw or {})
        if "allowed_qm_atomic_numbers" in raw:
            raw["allowed_qm_atomic_numbers"] = tuple(int(x) for x in raw["allowed_qm_atomic_numbers"])
        if "resource_buckets" in raw:
            raw["resource_buckets"] = tuple(dict(x) for x in raw["resource_buckets"])
        value = cls(**raw)
        value.validate()
        return value

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SystemSource:
    system_id: str
    source_kind: Literal["directory", "archive_cache"]
    source_path: Path
    system_dir: Path
    manifest_path: Path
    inp_path: Path
    prmtop_path: Path
    orcaff_path: Path
    xyz_path: Path
    report_path: Path | None = None


@dataclass(frozen=True)
class FragmentSpec:
    fragment_id: str
    role: Literal["ligand", "pocket"]
    real_global_idx: tuple[int, ...]
    model_local_idx: tuple[int, ...]
    residue_ids: tuple[int, ...]
    residue_labels: tuple[str, ...]
    charge: int
    charge_source: str
    orcaff_charge_raw: float
    initial_group_count: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("real_global_idx", "model_local_idx", "residue_ids", "residue_labels"):
            data[key] = list(data[key])
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "FragmentSpec":
        return cls(
            fragment_id=str(raw["fragment_id"]),
            role=str(raw["role"]),  # type: ignore[arg-type]
            real_global_idx=tuple(int(x) for x in raw["real_global_idx"]),
            model_local_idx=tuple(int(x) for x in raw["model_local_idx"]),
            residue_ids=tuple(int(x) for x in raw["residue_ids"]),
            residue_labels=tuple(str(x) for x in raw["residue_labels"]),
            charge=int(raw["charge"]),
            charge_source=str(raw["charge_source"]),
            orcaff_charge_raw=float(raw["orcaff_charge_raw"]),
            initial_group_count=int(raw["initial_group_count"]),
        )


@dataclass(frozen=True)
class JobSpec:
    schema_version: int
    campaign_root: str
    system_id: str
    system_dir: str
    job_id: str
    job_kind: JobKind
    cycle: int | None
    fragment_ids: tuple[str, ...]
    charge_state: str
    result_dir: str
    atom_count: int
    charge: int
    multiplicity: int
    nprocs: int
    maxcore_mb: int
    resource_bucket: str
    partition: str
    memory: str
    max_concurrent: int = 1
    walltime: str = ""
    attempt: int = 1
    retain_wavefunction: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["fragment_ids"] = list(self.fragment_ids)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "JobSpec":
        return cls(
            schema_version=int(raw["schema_version"]),
            campaign_root=str(raw["campaign_root"]),
            system_id=str(raw["system_id"]),
            system_dir=str(raw["system_dir"]),
            job_id=str(raw["job_id"]),
            job_kind=str(raw["job_kind"]),  # type: ignore[arg-type]
            cycle=None if raw.get("cycle") is None else int(raw["cycle"]),
            fragment_ids=tuple(str(x) for x in raw["fragment_ids"]),
            charge_state=str(raw["charge_state"]),
            result_dir=str(raw["result_dir"]),
            atom_count=int(raw["atom_count"]),
            charge=int(raw["charge"]),
            multiplicity=int(raw["multiplicity"]),
            nprocs=int(raw["nprocs"]),
            maxcore_mb=int(raw["maxcore_mb"]),
            resource_bucket=str(raw["resource_bucket"]),
            partition=str(raw["partition"]),
            memory=str(raw["memory"]),
            max_concurrent=int(raw.get("max_concurrent", 1)),
            walltime=str(raw.get("walltime", "")),
            attempt=int(raw.get("attempt", 1)),
            retain_wavefunction=bool(raw.get("retain_wavefunction", False)),
        )


@dataclass
class AdvanceResult:
    system_id: str
    status: str
    jobs: list[JobSpec] = field(default_factory=list)
    message: str = ""
