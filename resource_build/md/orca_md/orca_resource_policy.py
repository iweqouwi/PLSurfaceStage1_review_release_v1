import math
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass(frozen=True)
class OrcaResourcePlan:
    qm_atoms: int
    nprocs: int
    maxcore_mb: int
    recommended_mem_gb: int
    recommended_mem_mb: int
    bin_label: str
    completed_p90_maxrss_gb: Optional[float]
    source: str

    def as_dict(self) -> dict:
        return asdict(self)


# The target memory is the Slurm/job-level total memory to request. ORCA's
# %maxcore is intentionally capped at 75% of that total divided by nprocs,
# because ORCA can allocate memory outside the maxcore-controlled arrays.
#
# Inputs behind these bins:
# - User-provided complex benchmark: QM atom bin vs pass/fail/killed/OOM and
#   completed p90 MaxRSS.
# - qmmm_crossdocked_phase1/work/orca_results_protein_microstates_v1 records:
#   fixed %maxcore=2048/nprocs=8 shows signal-9 failures start in the 481-520
#   bin and become common above 521 QM atoms.
_MAXCORE_FRACTION = 0.75

_EXPERIMENTAL_BINS = [
    # lower, upper, label, completed_p90_maxrss_gb, target_mem_gb, nprocs
    (0, 200, "<=200", None, 8, 8),
    (201, 240, "201-240", None, 10, 8),
    (241, 280, "241-280", None, 12, 8),
    (281, 320, "281-320", None, 14, 8),
    (321, 360, "321-360", None, 16, 8),
    (361, 400, "361-400", None, 20, 8),
    (401, 440, "401-440", None, 22, 8),
    (441, 480, "441-480", None, 24, 8),
    (481, 520, "481-520", 14.48, 48, 16),
    (521, 580, "521-580", None, 48, 16),
    (581, 650, "581-650", None, 64, 16),
    (651, 760, "651-760", None, 72, 16),
    (761, 850, "761-850", None, 96, 16),
    (851, 1000, "851-1000", None, 104, 16),
    # Oversized inputs can still be generated and inspected, but the current
    # pre-submit gate excludes QM regions above 1000 atoms.
    (1001, 1200, "1001-1200", None, 384, 16),
    (1201, 1500, "1201-1500", None, 512, 16),
    (1501, 2000, "1501-2000", None, 768, 16),
    (2001, 3000, "2001-3000", None, 1024, 16),
    (3001, 4500, "3001-4500", None, 1536, 16),
    (4501, 10**9, ">4500", None, 2048, 16),
]


def _ceil_to_step(value: float, step: int) -> int:
    return int(math.ceil(value / step) * step)


def _parse_nprocs(nthreads: object) -> Optional[int]:
    if nthreads is None:
        return None
    text = str(nthreads).strip().lower()
    if text in {"", "auto", "dynamic", "experimental"}:
        return None
    try:
        nprocs = int(text)
    except (TypeError, ValueError):
        return None
    return max(1, nprocs)


def experimental_orca_resource_plan(qm_atoms: int, nthreads: object = None) -> OrcaResourcePlan:
    """Choose total memory, ORCA %maxcore, and nprocs from QM atom count.

    ``nthreads`` is an optional explicit override kept for static/backward
    compatibility.  The experimental policy defaults to dynamic nprocs:
    <=480 QM atoms use 8 processes, larger bins use 16.
    """
    qm_atoms = int(qm_atoms)
    explicit_nprocs = _parse_nprocs(nthreads)

    for lower, upper, label, p90_maxrss_gb, target_mem_gb, policy_nprocs in _EXPERIMENTAL_BINS:
        if lower <= qm_atoms <= upper:
            nprocs = explicit_nprocs or policy_nprocs
            raw_maxcore_mb = target_mem_gb * 1024 * _MAXCORE_FRACTION / nprocs
            maxcore_mb = max(512, _ceil_to_step(raw_maxcore_mb, 64))
            return OrcaResourcePlan(
                qm_atoms=qm_atoms,
                nprocs=nprocs,
                maxcore_mb=maxcore_mb,
                recommended_mem_gb=target_mem_gb,
                recommended_mem_mb=target_mem_gb * 1024,
                bin_label=label,
                completed_p90_maxrss_gb=p90_maxrss_gb,
                source="user_calibrated_orca_gas_md_policy_202607",
            )

    raise ValueError(f"Unable to choose ORCA resource plan for {qm_atoms} QM atoms")
