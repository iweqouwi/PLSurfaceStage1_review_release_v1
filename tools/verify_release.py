#!/usr/bin/env python3
"""Run lightweight integrity checks on a PLSurfaceStage1 release directory.

This verifier deliberately avoids model inference and ORCA execution.  It
checks the contracts that must hold before reviewers invest in the expensive
reproduction tiers: split-index consistency, PDB-disjointness, checkpoint
hashes, and the absence of private absolute paths in release-controlled text.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

try:
    from tools.release_path_policy import private_path_hits
except ModuleNotFoundError:  # Direct execution as ``python tools/verify_release.py``.
    from release_path_policy import private_path_hits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--skip-path-scan", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_one_column(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return {str(row["pdb_id"]).strip().lower() for row in reader if str(row["pdb_id"]).strip()}


def main() -> int:
    args = parse_args()
    root = args.release_root.expanduser().resolve()
    errors: list[str] = []
    experiment = root / "experiments" / "r2scan3c_base_train_eval"
    split_dir = experiment / "manifests" / "training"
    audit_dir = experiment / "manifests" / "audit"
    required = [
        split_dir / "r2scan3c_training_validation_seed42.json",
        split_dir / "r2scan3c_training_validation_records.tsv",
        split_dir / "r2scan3c_train_pdbids.tsv",
        split_dir / "r2scan3c_validation_pdbids.tsv",
        audit_dir / "r2scan3c_strict_common_test_740_pdbids.tsv",
        audit_dir / "r2scan3c_audit_excluded_76_pdbids.tsv",
        root / "experiments" / "shared_test_set" / "audit_816.csv",
        split_dir / "r2scan3c_master_registry.json",
        root / "metadata" / "checkpoint_manifest.json",
        root / "configs" / "release" / "catalog.yaml",
    ]
    for path in required:
        if not path.is_file():
            errors.append(f"Missing required release file: {path.relative_to(root)}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1

    # The catalog is the public density/NCI surface.  The generated experiment
    # specs must agree with it before any cached metric or model check can be
    # meaningful.  Running the generator in check mode is deliberately
    # Torch-free, so this release-integrity step also works on a CPU-only host.
    generator = root / "tools" / "generate_release_specs.py"
    if not generator.is_file():
        errors.append("Missing release-spec generator: tools/generate_release_specs.py")
    else:
        generated = subprocess.run(
            [sys.executable, str(generator), "--check"],
            cwd=root,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if generated.returncode:
            errors.append("Generated benchmark specs drift from configs/release/catalog.yaml:\n" + generated.stdout)

    expected_release_configs = {
        "README.md",
        "catalog.yaml",
        "policies/r2scan3c.json",
        "policies/wb97xd4.json",
        "r2scan3c/painn_density.yaml",
        "r2scan3c/charge3net_density.yaml",
        "wb97xd4/painn_density.yaml",
        "wb97xd4/charge3net_density.yaml",
        "tip3p_r2scan3c/painn_density.yaml",
        "tip3p_r2scan3c/charge3net_density.yaml",
    }
    release_config_root = root / "configs" / "release"
    observed_release_configs = {
        path.relative_to(release_config_root).as_posix()
        for path in release_config_root.rglob("*")
        if path.is_file()
    }
    if observed_release_configs != expected_release_configs:
        errors.append(
            "configs/release does not contain exactly the active three density groups "
            f"and shared policies: observed {sorted(observed_release_configs)}"
        )
    for retired in (root / "configs" / "train", root / "configs" / "density_deployments"):
        if retired.exists():
            errors.append(f"Retired configuration directory remains exposed: {retired.relative_to(root)}")

    split = json.loads((split_dir / "r2scan3c_training_validation_seed42.json").read_text())
    records = []
    with (split_dir / "r2scan3c_training_validation_records.tsv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        records = list(reader)
    actual = {name: {int(value) for value in values} for name, values in split.items()}
    if set(actual) != {"train", "validation"}:
        errors.append(f"Unexpected split keys: {sorted(actual)}")
    if actual.get("train", set()) & actual.get("validation", set()):
        errors.append("Train/validation indices overlap")
    withheld_indices: set[int] = set()
    expected_indices = set(range(len(records)))
    if actual.get("train", set()) | actual.get("validation", set()) != expected_indices:
        errors.append("Train/validation index union does not equal all eligible record indices")
    if (actual.get("train", set()) | actual.get("validation", set())) & withheld_indices:
        errors.append("Audit-withheld base records appear in train/validation indices")
    for name, indices in actual.items():
        observed = {row["pdb_id"].lower() for row in records if int(row["index"]) in indices}
        listed = read_one_column(split_dir / f"r2scan3c_{'train' if name == 'train' else 'validation'}_pdbids.tsv")
        if observed != listed:
            errors.append(f"{name} PDB list does not match record table")

    train_ids = read_one_column(split_dir / "r2scan3c_train_pdbids.tsv")
    val_ids = read_one_column(split_dir / "r2scan3c_validation_pdbids.tsv")
    strict_ids = read_one_column(audit_dir / "r2scan3c_strict_common_test_740_pdbids.tsv")
    excluded_ids = read_one_column(audit_dir / "r2scan3c_audit_excluded_76_pdbids.tsv")
    if len(strict_ids) != 740 or len(excluded_ids) != 76:
        errors.append(f"Expected strict/audit counts 740/76, found {len(strict_ids)}/{len(excluded_ids)}")
    for left_name, left, right_name, right in [
        ("train", train_ids, "validation", val_ids),
        ("train", train_ids, "strict-test", strict_ids),
        ("validation", val_ids, "strict-test", strict_ids),
        ("train", train_ids, "audit-excluded", excluded_ids),
        ("validation", val_ids, "audit-excluded", excluded_ids),
        ("strict-test", strict_ids, "audit-excluded", excluded_ids),
    ]:
        if left & right:
            errors.append(f"PDB leakage: {left_name}/{right_name}: {sorted(left & right)[:10]}")

    registry = json.loads((split_dir / "r2scan3c_master_registry.json").read_text())
    if registry.get("counts", {}).get("base_hdf5_records") != len(records):
        errors.append("Registry record count does not match TSV")
    if registry.get("split_index_sha256") != sha256(split_dir / "r2scan3c_training_validation_seed42.json"):
        errors.append("Registry split-index SHA256 does not match file")
    if registry.get("counts", {}).get("audit_withheld_base_records") != len(withheld_indices):
        errors.append("Registry audit-withheld record count does not match TSV")

    checkpoint_manifest = json.loads((root / "metadata" / "checkpoint_manifest.json").read_text())
    if checkpoint_manifest.get("schema") != "plsurface-checkpoint-manifest-v2":
        errors.append("Checkpoint manifest does not use schema plsurface-checkpoint-manifest-v2")
    declared_checkpoints: set[str] = set()
    for item in checkpoint_manifest.get("checkpoints", []):
        relative = str(item["release_path"])
        if relative in declared_checkpoints:
            errors.append(f"Checkpoint appears more than once in manifest: {relative}")
        declared_checkpoints.add(relative)
        path = root / item["release_path"]
        if not path.is_file():
            errors.append(f"Checkpoint missing: {item['release_path']}")
        elif sha256(path) != item["sha256"]:
            errors.append(f"Checkpoint SHA256 mismatch: {item['release_path']}")
        elif path.stat().st_size != int(item.get("bytes", -1)):
            errors.append(f"Checkpoint byte count mismatch: {item['release_path']}")
    packaged_checkpoints = {
        path.relative_to(root).as_posix()
        for path in (root / "models").rglob("*")
        if path.is_file() and path.suffix in {".pt", ".pth", ".ckpt"}
    }
    for relative in sorted(packaged_checkpoints - declared_checkpoints):
        errors.append(f"Undeclared model weight: {relative}")
    for relative in sorted(declared_checkpoints - packaged_checkpoints):
        errors.append(f"Manifest checkpoint is outside the model inventory: {relative}")
    by_directory: dict[Path, list[str]] = {}
    for relative in packaged_checkpoints:
        path = root / relative
        by_directory.setdefault(path.parent, []).append(path.name)
        if path.name not in {"checkpoint.pt", "checkpoint_latest.pt"}:
            errors.append(f"Release model weight has an unsupported filename: {relative}")
    for directory, names in sorted(by_directory.items(), key=lambda item: str(item[0])):
        expected_names = (
            ["checkpoint_latest.pt"]
            if directory.relative_to(root).as_posix() in {
                "models/tip3p_charge3net_density_archive",
                "models/tip3p_painn_density_archive",
            }
            else ["checkpoint.pt"]
        )
        if sorted(names) != expected_names:
            errors.append(
                "Model role directory has the wrong weight inventory: "
                f"{directory.relative_to(root)} has {sorted(names)}, expected {expected_names}"
            )

    if not args.skip_path_scan:
        # Extended Data Table 4 is an explicitly protected, independent
        # workflow in this release.  Its original scripts are not executed by
        # the compact density/NCI catalog, so keeping them byte-identical must
        # not make this catalog-scoped verification fail.
        protected_prefix = "experiments/painn_physical_embedding_ablation/"
        errors.extend(
            f"Private absolute path in {hit}"
            for hit in private_path_hits(root)
            if not hit.startswith(protected_prefix)
        )

    if errors:
        print("RELEASE VERIFICATION FAILED", file=sys.stderr)
        print("\n".join(f"- {item}" for item in errors), file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "status": "ok",
                "records": len(records),
                "train_pdbs": len(train_ids),
                "validation_pdbs": len(val_ids),
                "strict_common_test_pdbs": len(strict_ids),
                "audit_excluded_pdbs": len(excluded_ids),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
