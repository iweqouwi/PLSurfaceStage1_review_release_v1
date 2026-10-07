#!/usr/bin/env python3
"""Build one portable, auditable QMField HDF5 file for a frozen test set.

The internal QMField collections are sharded so that data generation can run
in parallel.  A reviewer, however, should receive exactly the systems used by
one reported benchmark, in one HDF5 file.  This tool copies only selected,
complete top-level system groups to a temporary HDF5 file on the destination
filesystem, removes machine-local provenance paths, validates the copied
group inventory, and atomically publishes the result.

Two selection modes are intentionally supported:

* ``--audit-csv`` selects every PDB ID in a sequence-identity audit list.
  This is used for the r2SCAN-3c / wB97X-D4 816-system benchmark.
* ``--split-json`` plus ``--partition`` selects original reader-order indices
  from a frozen training split.  This is used for the TIP3P 715-system
  applicability-domain test partition.

The tool never changes source files.  It also rejects incomplete groups,
duplicate output names, missing requested PDB IDs, and unexpected selected
counts, so a partial or broadened benchmark cannot silently be published.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py

from sanitize_qmfield_hdf5 import SCHEMA as SANITIZATION_SCHEMA
from sanitize_qmfield_hdf5 import sanitize_one


SCHEMA = "plsurface-frozen-qmfield-test-package-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="Directory containing source .h5/.hdf5 shards.")
    parser.add_argument("--output-h5", type=Path, required=True, help="New single-file HDF5 destination.")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--audit-csv", type=Path, help="CSV with a required pdb_id column.")
    selection.add_argument("--split-json", type=Path, help="JSON mapping partition names to reader-order indices.")
    parser.add_argument("--partition", help="Required with --split-json; for example, test.")
    parser.add_argument("--expected-system-count", type=int, required=True)
    parser.add_argument("--expected-pdb-count", type=int, required=True)
    parser.add_argument("--selection-name", required=True, help="Stable human-readable benchmark identifier.")
    parser.add_argument(
        "--source-label",
        required=True,
        help="Portable raw-data URI prefix used when replacing private source paths.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def is_complete(value: Any) -> bool:
    """Interpret the explicit completion flag used by QMField HDF5 groups."""

    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def source_records(source_dir: Path) -> list[dict[str, str]]:
    """Return complete source groups in the reader's frozen ordering."""

    paths = sorted([*source_dir.glob("*.h5"), *source_dir.glob("*.hdf5")])
    if not paths:
        raise FileNotFoundError(f"No HDF5 shards found under {source_dir}")
    records: list[dict[str, str]] = []
    for path in paths:
        with h5py.File(path, "r") as handle:
            for group_name in sorted(handle.keys()):
                group = handle[group_name]
                if not isinstance(group, h5py.Group):
                    continue
                if not is_complete(group.attrs.get("complete", False)):
                    continue
                records.append(
                    {
                        "source_file": path.name,
                        "source_path": str(path),
                        "source_group": group_name,
                        "pdb_id": group_name.split("_", 1)[0].lower(),
                    }
                )
    if not records:
        raise RuntimeError(f"No complete system groups found under {source_dir}")
    return records


def read_audit_pdb_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "pdb_id" not in reader.fieldnames:
            raise ValueError(f"{path}: required pdb_id column is missing")
        values = [str(row["pdb_id"]).strip().lower() for row in reader if str(row["pdb_id"]).strip()]
    if len(values) != len(set(values)):
        raise ValueError(f"{path}: duplicate pdb_id values are not allowed")
    return values


def select_records(args: argparse.Namespace, records: list[dict[str, str]]) -> tuple[list[dict[str, str]], dict[str, Any]]:
    if args.audit_csv is not None:
        requested_ids = read_audit_pdb_ids(args.audit_csv)
        requested = set(requested_ids)
        selected = [record for record in records if record["pdb_id"] in requested]
        selected_ids = {record["pdb_id"] for record in selected}
        missing = sorted(requested - selected_ids)
        if missing:
            raise RuntimeError(f"Audit PDB IDs absent from source: {missing[:20]} (total={len(missing)})")
        extras = sorted({record["pdb_id"] for record in selected} - requested)
        if extras:
            raise RuntimeError(f"Internal error: selected unexpected PDB IDs: {extras[:20]}")
        return selected, {
            "mode": "audit_csv",
            # The audit list itself is copied into the experiment's manifests/
            # directory for the release.  Keep only its basename here: reviewers
            # need a stable
            # reference and a checksum, not the path on the build machine.
            "audit_csv_file": args.audit_csv.name,
            "audit_csv_sha256": sha256(args.audit_csv),
            "requested_pdb_ids": requested_ids,
        }

    if not args.partition:
        raise ValueError("--partition is required with --split-json")
    payload = json.loads(args.split_json.read_text(encoding="utf-8"))
    indices = payload.get(args.partition)
    if not isinstance(indices, list) or not all(isinstance(index, int) for index in indices):
        raise ValueError(f"{args.split_json}: partition {args.partition!r} is not a list of integer indices")
    if len(indices) != len(set(indices)):
        raise ValueError(f"{args.split_json}: partition {args.partition!r} has duplicate indices")
    if any(index < 0 or index >= len(records) for index in indices):
        raise IndexError(f"{args.split_json}: partition {args.partition!r} contains an out-of-range index")
    selected = [records[index] for index in indices]
    return selected, {
        "mode": "split_json",
        # These are the source-reader indices used exactly once while making
        # the package.  The published one-file HDF5 is addressed by group
        # name, so retaining an absolute source path would add no audit value.
        "split_json_file": args.split_json.name,
        "split_json_sha256": sha256(args.split_json),
        "partition": args.partition,
        "reader_indices": indices,
    }


def copy_selected_groups(selected: list[dict[str, str]], output: Path) -> None:
    """Copy selected groups without materializing numerical arrays in Python."""

    open_sources: dict[str, h5py.File] = {}
    try:
        with h5py.File(output, "w", libver="latest") as destination:
            destination.attrs["schema"] = SCHEMA
            destination.attrs["complete"] = True
            destination.attrs["selection_group_count"] = len(selected)
            for ordinal, record in enumerate(selected, start=1):
                source_path = record["source_path"]
                source = open_sources.get(source_path)
                if source is None:
                    source = h5py.File(source_path, "r")
                    open_sources[source_path] = source
                name = record["source_group"]
                if name in destination:
                    raise RuntimeError(f"Duplicate output group name {name!r}")
                source.copy(name, destination, name=name, shallow=False, expand_soft=True, expand_external=True)
                if ordinal % 25 == 0 or ordinal == len(selected):
                    destination.flush()
                    print(f"[package_test_hdf5] copied {ordinal}/{len(selected)} groups", flush=True)
    finally:
        for source in open_sources.values():
            source.close()


def validate_output(output: Path, selected: list[dict[str, str]]) -> None:
    expected_names = [record["source_group"] for record in selected]
    with h5py.File(output, "r") as handle:
        actual_names = sorted(
            name
            for name in handle.keys()
            if isinstance(handle[name], h5py.Group) and is_complete(handle[name].attrs.get("complete", False))
        )
    if actual_names != sorted(expected_names):
        missing = sorted(set(expected_names) - set(actual_names))
        unexpected = sorted(set(actual_names) - set(expected_names))
        raise RuntimeError(
            "Copied HDF5 group inventory differs from selection: "
            f"missing={missing[:10]} unexpected={unexpected[:10]}"
        )


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.expanduser().resolve()
    output = args.output_h5.expanduser().resolve()
    if not source_dir.is_dir():
        raise NotADirectoryError(source_dir)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite {output}; pass --overwrite explicitly")
    if output.suffix.lower() not in {".h5", ".hdf5"}:
        raise ValueError("--output-h5 must end in .h5 or .hdf5")

    records = source_records(source_dir)
    selected, selection = select_records(args, records)
    selected_ids = [record["pdb_id"] for record in selected]
    if len(selected) != int(args.expected_system_count):
        raise RuntimeError(f"Expected {args.expected_system_count} selected systems; found {len(selected)}")
    if len(set(selected_ids)) != int(args.expected_pdb_count):
        raise RuntimeError(f"Expected {args.expected_pdb_count} selected PDB IDs; found {len(set(selected_ids))}")
    if len({record["source_group"] for record in selected}) != len(selected):
        raise RuntimeError("Selection contains duplicate source group names")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output.parent, prefix=f".{output.name}.", suffix=".partial", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        copy_selected_groups(selected, temporary)
        path_dataset_count, manifest_count, path_attribute_count = sanitize_one(temporary, label=args.source_label)
        validate_output(temporary, selected)
        with h5py.File(temporary, "r+") as handle:
            handle.attrs["selection_name"] = args.selection_name
            handle.attrs["selection_system_count"] = len(selected)
            handle.attrs["selection_pdb_count"] = len(set(selected_ids))
            handle.attrs["selection_created_at_utc"] = datetime.now(timezone.utc).isoformat()
            handle.attrs["sanitization_schema"] = SANITIZATION_SCHEMA
            handle.flush()
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()

    records_out = [
        {
            "ordinal": ordinal,
            "source_file": record["source_file"],
            "source_group": record["source_group"],
            "output_group": record["source_group"],
            "pdb_id": record["pdb_id"],
        }
        for ordinal, record in enumerate(selected)
    ]
    manifest = {
        "schema": SCHEMA,
        "selection_name": args.selection_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "portable_uri": args.source_label,
            "inventory_system_count": len(records),
            "inventory_file_count": len({record["source_file"] for record in records}),
        },
        "output_file": output.name,
        "output_bytes": output.stat().st_size,
        "output_sha256": sha256(output),
        "selection": selection,
        "counts": {
            "systems": len(selected),
            "pdb_ids": len(set(selected_ids)),
        },
        "sanitization": {
            "schema": SANITIZATION_SCHEMA,
            "source_label": args.source_label,
            "metadata_path_datasets_rewritten": path_dataset_count,
            "manifest_json_records_rewritten": manifest_count,
            "path_attributes_rewritten": path_attribute_count,
        },
        "records": records_out,
    }
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_h5": str(output), "manifest": str(manifest_path), "counts": manifest["counts"]}, indent=2))


if __name__ == "__main__":
    main()
