#!/usr/bin/env python3
"""Build the final ORCA calculation list for the MD-complex project.

This script is the pre-submit gate.  It scans generated ORCA input folders,
drops jobs already present in the historical ``already_calc`` list, drops jobs
that have already reached terminal result states in the current result root,
applies the QM atom-count ceiling, and writes both:

* a plain ORCA job list: ``<source_dir> <inp_file>``
* a TSV resource manifest consumed by Slurm submit scripts

The configured ORCA resource policy controls the final step: ``experimental``
may refresh the cluster-calibrated resources, while ``static`` records the
resources already present in each input and never rewrites that input.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional


PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent
WORKFLOW_DIR = PROJECT_DIR / "scripts" / "workflow"
for candidate in (PROJECT_DIR, WORKFLOW_DIR):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from config_loader import DEFAULT_CONFIG_PATH, load_project_config  # noqa: E402
from get_single_file import load_already_calc_index, make_job_id, normalize_endpoint  # noqa: E402
from orca_resource_policy import experimental_orca_resource_plan  # noqa: E402
from refresh_orca_resources import refresh_one  # noqa: E402


INPUT_RE = re.compile(r"^([A-Za-z0-9]+)_(\d+)_(\d+)(?:_([A-Za-z0-9]+))?\.inp$")
NPROCS_RE = re.compile(r"%pal\s+nprocs\s+(\d+)", flags=re.IGNORECASE)
MAXCORE_RE = re.compile(r"%maxcore\s+([0-9]+)", flags=re.IGNORECASE)
XYZFILE_RE = re.compile(r"\*\s*xyzfile\s+(-?\d+)\s+(\d+)", flags=re.IGNORECASE)
MAX_ATOMS_DEFAULT = 1000
DEFAULT_RESULT_ROOT = ROOT_DIR / "orca_gas_MD_complex_results"
RECORD_ONLY_TERMINAL_STATUSES = {"fail", "killed_delta_e"}


def parse_scf_max_iter_text(text: str) -> Optional[int]:
    in_scf = False
    for raw in text.splitlines():
        stripped = raw.strip()
        lower = stripped.lower()
        if lower.startswith("%scf"):
            in_scf = True
        if in_scf:
            match = re.search(r"\bmaxiter\s+(\d+)\b", stripped, flags=re.IGNORECASE)
            if match:
                return int(match.group(1))
            if lower == "end":
                in_scf = False
    return None


def validate_campaign_input(inp_path: Path, qm_atoms: int, job_id: str, config: dict[str, Any]) -> dict[str, Any]:
    """Return fatal protocol errors and expected electronic-state exclusions."""

    workflow = config.get("workflow", {})
    qm_region = config.get("qm_region", {})
    orca = config.get("orca", {})
    require_strict = bool(workflow.get("require_strict_unbound_in_place", False))
    if not require_strict:
        return {"fatal": [], "exclude": [], "region": {}}

    fatal: list[str] = []
    exclude: list[str] = []
    text = inp_path.read_text(encoding="utf-8", errors="replace")
    bang_lines = [line.strip().lower() for line in text.splitlines() if line.strip().startswith("!")]
    expected_method = str(orca.get("method", "r2scan-3c")).lower()
    if not any(expected_method in line.split() for line in bang_lines):
        fatal.append(f"missing_method:{expected_method}")
    if not any("qmmm" in line.split() for line in bang_lines):
        fatal.append("missing_qmmm_keyword")
    if bool(workflow.get("require_no_veryslowconv", False)) and any(
        "veryslowconv" in line.split() for line in bang_lines
    ):
        fatal.append("veryslowconv_forbidden")

    expected_max_iter = (
        (orca.get("input_blocks") or {}).get("scf", {}).get("MaxIter")
        if isinstance((orca.get("input_blocks") or {}).get("scf", {}), dict)
        else None
    )
    actual_max_iter = parse_scf_max_iter_text(text)
    if expected_max_iter is not None and actual_max_iter != int(expected_max_iter):
        fatal.append(f"scf_max_iter:{actual_max_iter}!={int(expected_max_iter)}")

    region_paths = sorted(inp_path.parent.glob("*.qmmm_region.json"))
    if len(region_paths) != 1:
        fatal.append(f"qmmm_region_sidecars:{len(region_paths)}")
        return {"fatal": fatal, "exclude": exclude, "region": {}}
    try:
        region = json.loads(region_paths[0].read_text(encoding="utf-8"))
    except Exception as exc:
        fatal.append(f"invalid_qmmm_region_json:{exc}")
        return {"fatal": fatal, "exclude": exclude, "region": {}}

    if int(qm_region.get("mode", -1)) != 1 or int(region.get("qm_mode", -1)) != 1:
        fatal.append("qm_mode_is_not_1")
    if not bool(region.get("strict_unbound_in_place_passed")):
        fatal.append("strict_unbound_in_place_failed")
    if int(region.get("remaining_ligand_atom_count", -1)) != 0:
        fatal.append("ligand_atoms_remain")
    original_ligand_atoms = int(region.get("original_ligand_atom_count", -1))
    removed_atoms = int(region.get("removed_atom_count", -2))
    if original_ligand_atoms <= 0 or removed_atoms != original_ligand_atoms:
        fatal.append("ligand_removal_count_mismatch")
    dry_atoms = int(region.get("dry_complex_atom_count", -1))
    calculation_atoms = int(region.get("calculation_atom_count", -1))
    if dry_atoms - original_ligand_atoms != calculation_atoms:
        fatal.append("calculation_atom_count_mismatch")
    if region.get("retained_coordinates_before_strip_sha256") != region.get(
        "retained_coordinates_after_strip_sha256"
    ):
        fatal.append("receptor_coordinates_changed")
    if int(region.get("qm_atom_count", -1)) != int(qm_atoms):
        fatal.append("qm_atom_count_mismatch")
    if str(region.get("job_id") or "") != job_id:
        fatal.append("job_id_mismatch")
    if region.get("scf_max_iter") != actual_max_iter:
        fatal.append("region_scf_max_iter_mismatch")

    xyz_match = XYZFILE_RE.search(text)
    if xyz_match is None:
        fatal.append("missing_xyzfile_charge_multiplicity")
    else:
        if int(xyz_match.group(1)) != int(region.get("total_charge", 10**9)):
            fatal.append("total_charge_mismatch")
        if int(xyz_match.group(2)) != int(region.get("multiplicity", -1)):
            fatal.append("multiplicity_mismatch")

    if bool(workflow.get("exclude_singlet_incompatible", False)) and not bool(
        region.get("multiplicity_parity_compatible")
    ):
        exclude.append("singlet_incompatible")
    metals = sorted(str(value) for value in (region.get("qm_metal_elements") or []))
    if bool(workflow.get("exclude_qm_metals", False)) and metals:
        exclude.append("qm_metals:" + ",".join(metals))
    return {"fatal": sorted(set(fatal)), "exclude": sorted(set(exclude)), "region": region}


def write_exclusion_manifest(rows: list[dict[str, str]], path: Path) -> None:
    fields = ["job_id", "input", "disposition", "reasons"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_input_name(path: Path, endpoint: str) -> Optional[tuple[str, int, int, str]]:
    match = INPUT_RE.match(path.name)
    if not match:
        return None
    pdb_id, frame, atom_count, found_endpoint = match.groups()
    found_endpoint = normalize_endpoint(found_endpoint)
    endpoint = normalize_endpoint(endpoint)
    if endpoint and found_endpoint != endpoint:
        return None
    job_id = make_job_id(pdb_id, int(frame), int(atom_count), endpoint)
    return job_id, int(frame), int(atom_count), pdb_id.lower()


def strip_archive_suffix(name: str) -> str:
    base = Path(str(name).strip()).name
    for suffix in (".tar.gz", ".json", ".inp", ".out", ".log"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    if base.endswith("_results"):
        base = base[: -len("_results")]
    return base


def existing_archive_for_job(result_root: Path, job_id: str) -> Optional[Path]:
    for subdir in ("success", "fail"):
        path = result_root / subdir / f"{job_id}.tar.gz"
        if path.exists():
            return path
    return None


def terminal_result_job_ids(result_root: Optional[Path], skip_statuses: Iterable[str]) -> set[str]:
    """Return jobs that should not be submitted again.

    Success archives are always terminal.  JSON records are considered terminal
    when their status is in ``skip_statuses`` and their archive exists; for
    ``fail`` and ``killed_delta_e`` records are terminal by themselves because
    rerunning the same input is disabled for this campaign. Their archives may
    have been moved or removed after the record was written.
    """

    if result_root is None or not result_root.exists():
        return set()
    skip_statuses = {str(status).strip() for status in skip_statuses if str(status).strip()}
    done: set[str] = set()
    success_dir = result_root / "success"
    if success_dir.exists():
        for archive in success_dir.glob("*.tar.gz"):
            done.add(strip_archive_suffix(archive.name))

    records_dir = result_root / "records"
    if not records_dir.exists():
        return done

    for record_path in records_dir.glob("*.json"):
        try:
            payload = json.loads(record_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        status = str(payload.get("status") or "").strip()
        status_is_skipped = status in skip_statuses or (
            "fail" in skip_statuses and status.startswith("fail")
        )
        if not status_is_skipped:
            continue
        job_id = strip_archive_suffix(record_path.name)
        archive_exists = False
        archive_value = str(payload.get("archive") or "").strip()
        if archive_value:
            archive = Path(archive_value)
            archive_exists = archive.exists() if archive.is_absolute() else (result_root / archive).exists()
        archive_exists = archive_exists or existing_archive_for_job(result_root, job_id) is not None
        if archive_exists or status in RECORD_ONLY_TERMINAL_STATUSES or status.startswith("fail"):
            done.add(job_id)
    return done


def _static_resource_from_input(inp_path: Path, qm_atoms: int) -> dict[str, object]:
    """Read the fixed resources already present in a generated ORCA input.

    A static local run is intentionally authoritative: the pre-submit gate
    must not silently replace a reproducible one-core test input with the
    cluster calibration policy.  Static inputs do not claim a scheduler-wide
    memory recommendation, so those manifest columns are left blank.
    """

    text = inp_path.read_text(encoding="utf-8", errors="replace")
    nprocs_match = NPROCS_RE.search(text)
    maxcore_match = MAXCORE_RE.search(text)
    if nprocs_match is None or maxcore_match is None:
        missing = []
        if nprocs_match is None:
            missing.append("%pal nprocs")
        if maxcore_match is None:
            missing.append("%maxcore")
        raise ValueError(f"static resource policy requires {' and '.join(missing)} in {inp_path}")

    nprocs = int(nprocs_match.group(1))
    maxcore_mb = int(maxcore_match.group(1))
    if nprocs <= 0 or maxcore_mb <= 0:
        raise ValueError(
            f"static resources must be positive in {inp_path}: nprocs={nprocs}, maxcore={maxcore_mb}"
        )
    return {
        "qm_atoms": int(qm_atoms),
        "nprocs": nprocs,
        "maxcore_mb": maxcore_mb,
        "recommended_mem_gb": "",
        "recommended_mem_mb": "",
        "bin_label": "static",
        "completed_p90_maxrss_gb": None,
        "source": "input_static",
    }


def resource_for_input(
    inp_path: Path,
    qm_atoms: int,
    endpoint: str,
    refresh_resources: bool,
    config: Optional[dict[str, Any]] = None,
) -> dict[str, object]:
    """Return the manifest resource row while honoring the configured policy.

    ``experimental`` is the cluster policy and may refresh generated inputs.
    ``static`` is used by local/reproducible runs and reads the input without
    changing it, even when the caller leaves resource refreshing enabled.
    """

    orca_config = (config or {}).get("orca", {})
    policy = str(orca_config.get("resource_policy", "experimental")).strip().lower()
    if policy == "static":
        return _static_resource_from_input(inp_path, qm_atoms)
    if policy != "experimental":
        raise ValueError(f"unsupported ORCA resource_policy {policy!r} in configuration")

    if refresh_resources:
        refreshed = refresh_one(inp_path, endpoint=endpoint, dry_run=False)
        if refreshed is None:
            raise ValueError(f"unable to refresh resource metadata for {inp_path}")

    plan = experimental_orca_resource_plan(qm_atoms)
    return plan.as_dict()


def write_manifest(rows: list[dict[str, object]], manifest_path: Path) -> None:
    fields = [
        "job_id",
        "source_dir",
        "inp_file",
        "qm_atoms",
        "qm_bin",
        "nprocs",
        "maxcore_mb",
        "recommended_mem_gb",
        "recommended_mem_mb",
        "resource_source",
    ]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Project JSON config")
    parser.add_argument("--input_root", "--input-dir", default=None, help="Root containing generated ORCA input folders")
    parser.add_argument("--already_calc", default=None, help="Historical already-calculated complex list")
    parser.add_argument("--result_root", default=None, help="Current ORCA result root used to skip terminal jobs")
    parser.add_argument("--output", "--job-list", default=None, help="Plain job-list output")
    parser.add_argument("--manifest", default=None, help="Resource manifest TSV output")
    parser.add_argument("--endpoint", default=None, help="Endpoint suffix to accept, default from config")
    parser.add_argument("--max_atoms", type=int, default=None, help="Maximum QM atoms to include; default 1000")
    parser.add_argument(
        "--skip_statuses",
        default="pass,skipped_existing,killed_delta_e,fail",
        help="Record statuses in result_root/records that should be skipped",
    )
    parser.add_argument(
        "--no-refresh-resources",
        dest="refresh_resources",
        action="store_false",
        help="For experimental policy, do not rewrite .inp %%maxcore/.resource.json before building the manifest",
    )
    parser.set_defaults(refresh_resources=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_project_config(args.config)
    paths = config.get("paths", {})
    workflow = config.get("workflow", {})

    input_root = Path(args.input_root or paths.get("output_dir")).resolve()
    already_calc = args.already_calc or paths.get("already_calc")
    endpoint = normalize_endpoint(args.endpoint or workflow.get("endpoint", "complex")) or "complex"
    max_atoms = (
        int(args.max_atoms)
        if args.max_atoms is not None
        else int(workflow.get("max_atoms_for_job_list", MAX_ATOMS_DEFAULT) or MAX_ATOMS_DEFAULT)
    )
    result_root = Path(args.result_root or paths.get("result_root") or DEFAULT_RESULT_ROOT).resolve()
    output_path = Path(args.output or paths.get("job_list") or ROOT_DIR / "job_list_complex_pending.txt").resolve()
    manifest_path = Path(
        args.manifest
        or paths.get("resource_manifest")
        or ROOT_DIR / "job_list_complex_pending.resources.tsv"
    ).resolve()

    if not input_root.exists():
        raise FileNotFoundError(f"input root does not exist: {input_root}")
    if not already_calc:
        raise ValueError("already_calc is required in config or --already_calc")

    already_full_keys, already_frame_keys = load_already_calc_index(already_calc, endpoint=endpoint)
    terminal_result_ids = terminal_result_job_ids(
        result_root,
        skip_statuses=[part.strip() for part in str(args.skip_statuses).split(",")],
    )

    jobs: list[str] = []
    rows: list[dict[str, object]] = []
    exclusion_rows: list[dict[str, str]] = []
    seen: set[str] = set()
    counts = Counter()
    by_bin = Counter()

    for inp_path in sorted(input_root.rglob("*.inp")):
        parsed = parse_input_name(inp_path, endpoint=endpoint)
        if parsed is None:
            counts["skipped_nonmatching_or_endpoint"] += 1
            continue
        counts["scanned_matching_inputs"] += 1
        job_id, frame, qm_atoms, pdb_id = parsed
        frame_key = f"{pdb_id}_{frame}"

        if qm_atoms > max_atoms:
            counts["skipped_atom_ceiling"] += 1
            exclusion_rows.append(
                {
                    "job_id": job_id,
                    "input": str(inp_path),
                    "disposition": "excluded_atom_ceiling",
                    "reasons": f"qm_atoms:{qm_atoms}>{max_atoms}",
                }
            )
            continue
        if job_id in already_full_keys or frame_key in already_frame_keys:
            counts["skipped_already_calc"] += 1
            continue
        if job_id in terminal_result_ids:
            counts["skipped_terminal_result"] += 1
            continue
        if job_id in seen:
            counts["skipped_duplicate"] += 1
            continue

        validation = validate_campaign_input(inp_path, qm_atoms, job_id, config)
        if validation["fatal"]:
            counts["fatal_protocol_input"] += 1
            exclusion_rows.append(
                {
                    "job_id": job_id,
                    "input": str(inp_path),
                    "disposition": "fatal_protocol_input",
                    "reasons": ";".join(validation["fatal"]),
                }
            )
            continue
        if validation["exclude"]:
            counts["excluded_electronic_state"] += 1
            exclusion_rows.append(
                {
                    "job_id": job_id,
                    "input": str(inp_path),
                    "disposition": "excluded_electronic_state",
                    "reasons": ";".join(validation["exclude"]),
                }
            )
            continue

        resource = resource_for_input(
            inp_path,
            qm_atoms,
            endpoint=endpoint,
            refresh_resources=args.refresh_resources,
            config=config,
        )
        seen.add(job_id)
        by_bin[str(resource.get("bin_label", ""))] += 1
        jobs.append(f"{inp_path.parent} {inp_path.name}")
        rows.append(
            {
                "job_id": job_id,
                "source_dir": str(inp_path.parent),
                "inp_file": inp_path.name,
                "qm_atoms": qm_atoms,
                "qm_bin": resource.get("bin_label", ""),
                "nprocs": resource.get("nprocs", ""),
                "maxcore_mb": resource.get("maxcore_mb", ""),
                "recommended_mem_gb": resource.get("recommended_mem_gb", ""),
                "recommended_mem_mb": resource.get("recommended_mem_mb", ""),
                "resource_source": resource.get("source", ""),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(jobs) + ("\n" if jobs else ""), encoding="utf-8")
    write_manifest(rows, manifest_path)
    exclusion_path = manifest_path.with_suffix(manifest_path.suffix + ".excluded.tsv")
    write_exclusion_manifest(exclusion_rows, exclusion_path)

    print("-" * 60)
    print(f"input_root: {input_root}")
    print(f"result_root: {result_root}")
    print(f"max_atoms: {max_atoms}")
    print(f"already_calc full/frame: {len(already_full_keys)}/{len(already_frame_keys)}")
    print(f"terminal result ids: {len(terminal_result_ids)}")
    for key in (
        "scanned_matching_inputs",
        "skipped_atom_ceiling",
        "skipped_already_calc",
        "skipped_terminal_result",
        "skipped_duplicate",
        "skipped_nonmatching_or_endpoint",
        "excluded_electronic_state",
        "fatal_protocol_input",
    ):
        print(f"{key}: {counts[key]}")
    print(f"pending ORCA jobs: {len(rows)}")
    print(f"job list: {output_path}")
    print(f"resource manifest: {manifest_path}")
    print(f"exclusion manifest: {exclusion_path}")
    for label, count in sorted(by_bin.items()):
        print(f"{label}\t{count}")
    return 2 if counts["fatal_protocol_input"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
