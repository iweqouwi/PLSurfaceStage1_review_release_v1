#!/usr/bin/env python3
"""Run a bundled MD example and optional real-data preprocessing smoke tests.

The script never runs an ORCA electronic-structure calculation or a Slurm
command.  It writes all outputs below the requested directory and verifies the
reports and input artifacts that the two preparation workflows promise.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


RELEASE_ROOT = Path(__file__).resolve().parents[2]
CRYSTAL_ROOT = RELEASE_ROOT / "crystal"
MD_ROOT = RELEASE_ROOT / "md" / "orca_md"
CRYSTAL_LOCAL_CONFIG = CRYSTAL_ROOT / "pdbbind_prepare" / "configs" / "batch_qmmm_orca.cpu.example.json"


def run(command: list[str], *, env: dict[str, str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, env=env)


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def assert_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"Expected non-empty file: {path}")


def assert_single_md_job(generated: Path, endpoint: str) -> Path:
    """Return the one MD job and verify the input artifacts it must contain."""

    jobs = sorted(generated.glob(f"11gs_0_*_{endpoint}"))
    if len(jobs) != 1:
        raise AssertionError(f"Expected one MD job directory, found: {jobs}")
    job_dir = jobs[0]
    for suffix in (".inp", ".ORCAFF.prms", ".qmmm_region.json"):
        matches = list(job_dir.glob(f"*{suffix}"))
        if len(matches) != 1:
            raise AssertionError(f"Expected one {suffix} in {job_dir}, found: {matches}")
        assert_file(matches[0])
    return job_dir


def write_md_job_manifest(
    *,
    root: Path,
    python: str,
    generated: Path,
    endpoint: str,
    config: Path,
    env: dict[str, str],
) -> None:
    """Build a pending-job manifest without submitting an ORCA or Slurm job."""

    already = root / "already_calc.txt"
    already.write_text("", encoding="utf-8")
    run(
        [
            python,
            str(MD_ROOT / "pre_orca_check.py"),
            "--config",
            str(config),
            "--input_root",
            str(generated),
            "--already_calc",
            str(already),
            "--result_root",
            str(root / "results"),
            "--output",
            str(root / "orca_jobs.txt"),
            "--manifest",
            str(root / "orca_jobs.tsv"),
            "--endpoint",
            endpoint,
            "--max_atoms",
            "1000",
        ],
        env=env,
    )
    assert_file(root / "orca_jobs.txt")
    assert_file(root / "orca_jobs.tsv")


def assert_static_resource_policy(job_dir: Path, manifest_path: Path) -> None:
    """Ensure local pre-submit validation preserves fixed input resources."""

    inputs = sorted(job_dir.glob("*.inp"))
    if len(inputs) != 1:
        raise AssertionError(f"Expected one ORCA input for static-policy check, found: {inputs}")
    text = inputs[0].read_text(encoding="utf-8")
    if "%pal nprocs 1 end" not in text.lower():
        raise AssertionError("Static local input was rewritten away from one process")
    if "%maxcore 512" not in text.lower():
        raise AssertionError("Static local input was rewritten away from 512 MB")
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 1:
        raise AssertionError(f"Expected one static resource row, found {len(rows)}")
    row = rows[0]
    if row.get("nprocs") != "1" or row.get("maxcore_mb") != "512":
        raise AssertionError(f"Static resource manifest does not match input: {row}")
    if row.get("qm_bin") != "static" or row.get("resource_source") != "input_static":
        raise AssertionError(f"Static resource provenance is missing: {row}")


def assert_strict_protein_job(job_dir: Path, manifest_path: Path) -> None:
    """Verify the receptor-only contract and its dynamic resource manifest.

    Receptor-only preprocessing is intentionally a strip-in-place operation:
    the ligand must disappear from the calculation topology while all retained
    coordinates stay byte-for-byte equivalent according to the region audit.
    The production protein template uses the calibrated resource policy, so
    this check also ensures that pre-submit validation did not silently fall
    back to the local static policy.
    """

    region_paths = sorted(job_dir.glob("*.qmmm_region.json"))
    if len(region_paths) != 1:
        raise AssertionError(f"Expected one region audit in {job_dir}, found: {region_paths}")
    region = load_json(region_paths[0])
    expected = {
        "qm_mode": 1,
        "strict_unbound_in_place_passed": True,
        "remaining_ligand_atom_count": 0,
    }
    for key, value in expected.items():
        if region.get(key) != value:
            raise AssertionError(f"Strict receptor-only audit has {key}={region.get(key)!r}, expected {value!r}")
    original_ligand_atoms = int(region.get("original_ligand_atom_count", 0))
    removed_atoms = int(region.get("removed_atom_count", -1))
    if original_ligand_atoms <= 0 or removed_atoms != original_ligand_atoms:
        raise AssertionError(
            "Strict receptor-only audit did not remove exactly the original ligand: "
            f"original={original_ligand_atoms}, removed={removed_atoms}"
        )
    if region.get("retained_coordinates_before_strip_sha256") != region.get(
        "retained_coordinates_after_strip_sha256"
    ):
        raise AssertionError("Strict receptor-only strip changed retained coordinates")
    qmmm_pdb = sorted(job_dir.glob("*_QMMM.pdb"))
    if len(qmmm_pdb) != 1:
        raise AssertionError(f"Expected one receptor-only QMMM PDB in {job_dir}, found: {qmmm_pdb}")
    assert_file(qmmm_pdb[0])

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 1:
        raise AssertionError(f"Expected one strict receptor-only resource row, found {len(rows)}")
    row = rows[0]
    if int(row.get("qm_atoms", 0)) != int(region.get("qm_atom_count", -1)):
        raise AssertionError(f"Strict resource row disagrees with region audit: {row}")
    if int(row.get("nprocs", 0)) <= 0 or int(row.get("maxcore_mb", 0)) <= 0:
        raise AssertionError(f"Strict resource row has non-positive resources: {row}")
    if row.get("qm_bin") == "static" or row.get("resource_source") in {"", "input_static"}:
        raise AssertionError(f"Strict resource row did not retain calibrated provenance: {row}")


def crystal_smoke(output_root: Path, python: str, pdbbind_root: Path, env: dict[str, str]) -> None:
    root = output_root / "crystal"
    root.mkdir(parents=True, exist_ok=True)
    ids = root / "ids.txt"
    ids.write_text("1o0h\n", encoding="utf-8")
    manifest = root / "manifest.jsonl"
    prepared = root / "prepared"
    orca_inputs = root / "orca_inputs"

    run(
        [
            python,
            "-m",
            "pdbbind_prepare.batch_pipeline",
            "discover",
            "--input-root",
            str(pdbbind_root),
            "--include-pdb-id-file",
            str(ids),
            "--manifest",
            str(manifest),
            "--config",
            str(CRYSTAL_LOCAL_CONFIG),
            "--max-depth",
            "1",
        ],
        env=env,
    )
    run(
        [
            python,
            "-m",
            "pdbbind_prepare.batch_pipeline",
            "prepare",
            "--manifest",
            str(manifest),
            "--output-root",
            str(prepared),
            "--config",
            str(CRYSTAL_LOCAL_CONFIG),
            "--workers",
            "1",
        ],
        env=env,
    )
    run(
        [
            python,
            "-m",
            "pdbbind_prepare.batch_pipeline",
            "write-orca",
            "--pdb-id",
            "1o0h",
            "--prepared-root",
            str(prepared),
            "--orca-output-root",
            str(orca_inputs),
            "--config",
            str(CRYSTAL_LOCAL_CONFIG),
            "--workers",
            "1",
        ],
        env=env,
    )

    prep_report = load_json(prepared / "1o0h" / "prep_report.json")
    orca_report = load_json(orca_inputs / "1o0h" / "orca_input_report.json")
    if prep_report.get("status") != "pass" or orca_report.get("status") != "pass":
        raise AssertionError("Crystal smoke report is not pass")
    for key in ("inp", "xyz", "orcaff", "qmmm_manifest", "plain_prmtop"):
        assert_file(Path(orca_report[key]))
    crystal_input = Path(orca_report["inp"])
    crystal_text = crystal_input.read_text(encoding="utf-8").lower()
    if "%pal nprocs 1 end" not in crystal_text or "%maxcore 512" not in crystal_text:
        raise AssertionError("Crystal CPU example did not preserve its local resource bucket")
    if (orca_report.get("resource_bucket") or {}).get("name") != "local_cpu":
        raise AssertionError("Crystal CPU report does not identify the local resource bucket")


def md_example_smoke(output_root: Path, python: str, env: dict[str, str]) -> None:
    """Run the checked-in MD example without requiring PDBbind or NAS data."""

    root = output_root / "md_example"
    example_dir = MD_ROOT / "examples" / "11gs"
    dataset = MD_ROOT / "examples" / "tiny_11gs.hdf5"
    config = MD_ROOT / "config" / "orca_gas_md_local.example.json"
    assert_file(example_dir / "production.top")
    assert_file(example_dir / "production.rst")
    assert_file(dataset)

    generated = root / "orca_inputs"
    run(
        [
            python,
            str(MD_ROOT / "get_single_file.py"),
            "--config",
            str(config),
            "--dir",
            str(example_dir),
            "--frames",
            "0",
            "--output",
            str(generated),
            "--datasetMD",
            str(dataset),
            "--qm_mode",
            "0",
            "--endpoint",
            "example",
            "--output_layout",
            "job",
            "--no-skip-already-by-frame",
            "--resource_policy",
            "static",
            "--mem",
            "512MB",
            "--orca_nthreads",
            "1",
        ],
        env=env,
    )
    job_dir = assert_single_md_job(generated, "example")
    write_md_job_manifest(
        root=root,
        python=python,
        generated=generated,
        endpoint="example",
        config=config,
        env=env,
    )
    assert_static_resource_policy(job_dir, root / "orca_jobs.tsv")


def md_real_data_smoke(
    output_root: Path,
    python: str,
    md_hdf5: Path,
    md_parameter_root: Path,
    env: dict[str, str],
) -> None:
    """Run a real MD snapshot after copying the required source inputs locally."""

    root = output_root / "md"
    source = md_parameter_root / "11gs"
    work = root / "11gs"
    work.mkdir(parents=True, exist_ok=True)
    for name in ("production.top.gz", "production.rst"):
        source_file = source / name
        assert_file(source_file)
        shutil.copy2(source_file, work / name)

    generated = root / "orca_inputs"
    run(
        [
            python,
            str(MD_ROOT / "get_single_file.py"),
            "--dir",
            str(work),
            "--frames",
            "0",
            "--output",
            str(generated),
            "--datasetMD",
            str(md_hdf5),
            "--mapdir",
            str(MD_ROOT / "Maps"),
            "--qm_mode",
            "0",
            "--endpoint",
            "smoke",
            "--output_layout",
            "job",
            "--no-skip-already-by-frame",
            "--resource_policy",
            "static",
            "--mem",
            "512MB",
            "--orca_nthreads",
            "1",
        ],
        env=env,
    )
    assert_single_md_job(generated, "smoke")
    write_md_job_manifest(
        root=root,
        python=python,
        generated=generated,
        endpoint="smoke",
        config=MD_ROOT / "config" / "orca_gas_md_complex.json",
        env=env,
    )


def md_real_protein_smoke(
    output_root: Path,
    python: str,
    md_hdf5: Path,
    md_parameter_root: Path,
    env: dict[str, str],
) -> None:
    """Exercise strict receptor-only preprocessing on the real MD snapshot.

    The config deliberately leaves ``mapdir`` null.  Omitting a CLI override
    here proves that a copied release can resolve its bundled ``Maps/``
    directory without relying on the caller's working directory.
    """

    root = output_root / "md_protein"
    source = md_parameter_root / "11gs"
    work = root / "11gs"
    work.mkdir(parents=True, exist_ok=True)
    for name in ("production.top.gz", "production.rst"):
        source_file = source / name
        assert_file(source_file)
        shutil.copy2(source_file, work / name)

    config = MD_ROOT / "config" / "orca_gas_md_protein_unbound_in_place.json"
    generated = root / "orca_inputs"
    run(
        [
            python,
            str(MD_ROOT / "get_single_file.py"),
            "--config",
            str(config),
            "--dir",
            str(work),
            "--frames",
            "0",
            "--output",
            str(generated),
            "--datasetMD",
            str(md_hdf5),
            "--qm_mode",
            "1",
            "--endpoint",
            "protein",
            "--output_layout",
            "job",
            "--no-skip-already-by-frame",
        ],
        env=env,
    )
    job_dir = assert_single_md_job(generated, "protein")
    write_md_job_manifest(
        root=root,
        python=python,
        generated=generated,
        endpoint="protein",
        config=config,
        env=env,
    )
    assert_strict_protein_job(job_dir, root / "orca_jobs.tsv")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--pdbbind-root", type=Path, default=None)
    parser.add_argument("--md-hdf5", type=Path, default=None)
    parser.add_argument(
        "--md-parameter-root",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--real-data",
        action="store_true",
        help="Also test a real PDBbind complex and NAS MD snapshot; requires all three data paths.",
    )
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(CRYSTAL_ROOT), str(MD_ROOT), env.get("PYTHONPATH", "")]
    )
    md_example_smoke(args.output_root, args.python, env)
    if args.real_data:
        missing = [
            name
            for name, value in (
                ("--pdbbind-root", args.pdbbind_root),
                ("--md-hdf5", args.md_hdf5),
                ("--md-parameter-root", args.md_parameter_root),
            )
            if value is None
        ]
        if missing:
            parser.error("--real-data requires " + ", ".join(missing))
        crystal_smoke(args.output_root, args.python, args.pdbbind_root, env)
        md_real_data_smoke(
            args.output_root,
            args.python,
            args.md_hdf5,
            args.md_parameter_root,
            env,
        )
        md_real_protein_smoke(
            args.output_root,
            args.python,
            args.md_hdf5,
            args.md_parameter_root,
            env,
        )
    print(f"Smoke tests passed. Outputs: {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
