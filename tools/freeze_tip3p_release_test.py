#!/usr/bin/env python3
"""Freeze the published single-file TIP3P test-set contract.

The paper reports the 715-system PDB-disjoint TIP3P applicability-domain test
partition, not an arbitrary subset of the full TIP3P training collection.
This tool copies the frozen split indices and their PDB IDs into the release,
but changes no membership. The resulting manifest is deliberately separate
from the r2SCAN-3c retraining split because it is a test-set contract.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


SCHEMA = "plsurface-tip3p-applicability-domain-test-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-split", type=Path, required=True)
    parser.add_argument("--source-dataset-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_split = args.source_split.expanduser().resolve()
    source_dataset = args.source_dataset_manifest.expanduser().resolve()
    out = args.output_dir.expanduser().resolve()
    split = json.loads(source_split.read_text(encoding="utf-8"))
    dataset = json.loads(source_dataset.read_text(encoding="utf-8"))
    test_indices = split.get("test")
    test_ids = (dataset.get("pdb_groups") or {}).get("test")
    test_systems = (dataset.get("systems") or {}).get("test")
    if not isinstance(test_indices, list) or not all(isinstance(value, int) for value in test_indices):
        raise ValueError("source split has no integer test-index list")
    if not isinstance(test_ids, list) or not all(isinstance(value, str) for value in test_ids):
        raise ValueError("source dataset manifest has no test PDB-ID list")
    if not isinstance(test_systems, list) or not all(isinstance(value, str) for value in test_systems):
        raise ValueError("source dataset manifest has no test system-key list")
    if len(test_indices) != 715 or len(test_ids) != 715 or len(set(test_ids)) != 715:
        raise ValueError(
            "Expected the paper's 715 unique PDB-disjoint TIP3P test systems; "
            f"got indices={len(test_indices)}, ids={len(test_ids)}, unique={len(set(test_ids))}"
        )
    if len(set(test_indices)) != len(test_indices):
        raise ValueError("source split test partition contains duplicate indices")
    derived_ids = [value.split("_", 1)[0].lower() for value in test_systems]
    normalized_ids = [value.lower() for value in test_ids]
    if derived_ids != normalized_ids:
        raise ValueError(
            "source test system-key order does not match its published PDB-ID order; "
            "refusing to freeze an ambiguous single-file selection"
        )

    out.mkdir(parents=True, exist_ok=True)
    test_split = {"test": test_indices}
    split_path = out / "tip3p_applicability_domain_test_715_indices.json"
    split_path.write_text(json.dumps(test_split, separators=(",", ":")) + "\n", encoding="utf-8")
    ids_path = out / "tip3p_applicability_domain_test_715_pdbids.tsv"
    with ids_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["reader_index", "system_key", "pdb_id"])
        writer.writerows(zip(test_indices, test_systems, normalized_ids))
    manifest = {
        "schema": SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "description": (
            "Frozen 715-system PDB-disjoint TIP3P/r2SCAN-3c applicability-domain "
            "test partition."
        ),
        "source_split_file": source_split.name,
        "source_split_sha256": sha256(source_split),
        "source_dataset_manifest": source_dataset.name,
        "source_dataset_manifest_sha256": sha256(source_dataset),
        "counts": {"systems": 715, "pdb_ids": 715},
        "partition": "test",
        "usage_note": (
            "The single-file HDF5 named in DATA_LAYOUT.md contains exactly these systems. "
            "This file preserves the original source-reader indices for auditability; it is "
            "not a split file to be applied to the packaged single-file HDF5."
        ),
        "packaged_hdf5_relative_path": "${PLSURFACE_DATA_ROOT}/hdf5/qmfield_tip3p_r2scan3c_test_715.h5",
        "index_file": split_path.name,
        "pdb_id_file": ids_path.name,
        "selection_contract": (
            "Create the single-file HDF5 by applying reader_index exactly once to the "
            "original sorted shard/group inventory. Verify its sorted group names against "
            "system_key; never apply reader_index to the packaged single-file HDF5."
        ),
    }
    manifest_path = out / "tip3p_applicability_domain_test_715_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "manifest": str(manifest_path), "systems": 715}, indent=2))


if __name__ == "__main__":
    main()
