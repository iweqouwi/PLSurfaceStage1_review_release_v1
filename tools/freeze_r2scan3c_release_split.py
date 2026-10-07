#!/usr/bin/env python3
"""Freeze the public r2SCAN-3c retraining split without touching weights.

The two archived r2SCAN-3c checkpoints reproduce the reported results.  They
are not retrained and this script does not claim to reconstruct their original
training/validation split.  It creates a separate, deterministic 90/10 PDB-
group split for future retraining from the public base QMField HDF5 collection.

The 816-PDB audit belongs to a separate benchmark collection.  Its 740-system
strict common subset is the formal test set; its remaining 76 PDB IDs are
listed as audit-excluded.  They are deliberately not inserted into the base
HDF5 index JSON, because they are not records in that training collection.

The integer index order is a release contract.  It exactly matches the current
``DensityData`` reader: sorted HDF5 filenames, then sorted complete group names
inside each HDF5 file.  For a release refresh, ``--member-cache-dir`` reads the
previously frozen group-name inventories instead of opening HDF5 files at all.
That route only uses file names and file sizes to select the matching cache
record, which is appropriate while the shared NAS is serving large data files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

SCHEMA = "plsurface-r2scan3c-release-split-v4"


@dataclass(frozen=True)
class Record:
    """One complete base-QMField system in runtime-reader order."""

    index: int
    shard: str
    group: str
    pdb_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Base r2SCAN-3c HDF5 directory. The member-cache route only stats its shard files.",
    )
    parser.add_argument(
        "--member-cache-dir",
        type=Path,
        default=None,
        help=(
            "Directory of *.members.json inventories. When supplied, no HDF5 file is opened; "
            "the cache item matching each shard name and byte size is used."
        ),
    )
    parser.add_argument("--audit-csv", type=Path, required=True)
    parser.add_argument("--coverage-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    return parser.parse_args()


def inventory_hdf5(data_root: Path) -> list[Record]:
    """Enumerate complete HDF5 groups in the exact training-reader order.

    This legacy route is retained for maintainers who intentionally refresh a
    member cache. Importing h5py here rather than at module import time keeps
    the normal release route independent of HDF5 bindings and guarantees that
    ``--member-cache-dir`` does not open HDF5 files.
    """

    import h5py

    paths = sorted([*data_root.glob("*.h5"), *data_root.glob("*.hdf5")])
    if not paths:
        raise FileNotFoundError(f"No HDF5 files found under {data_root}")
    records: list[Record] = []
    for shard in paths:
        with h5py.File(shard, "r") as handle:
            for group_name in sorted(handle.keys()):
                obj = handle[group_name]
                if not isinstance(obj, h5py.Group) or not is_complete(obj.attrs.get("complete", False)):
                    continue
                records.append(
                    Record(
                        index=len(records),
                        shard=shard.name,
                        group=group_name,
                        pdb_id=group_name.split("_", 1)[0].lower(),
                    )
                )
    if not records:
        raise RuntimeError(f"No complete QMField records found under {data_root}")
    return records


def _member_cache_candidates(cache_dir: Path, shard: Path) -> list[dict[str, object]]:
    """Return cache records whose source basename and byte count match *shard*.

    A source workspace can hold inventories from multiple conversion attempts.
    Matching both immutable shard name and byte count prevents a stale inventory
    from silently defining a new release split.  If differently populated
    candidates remain after this test, callers must stop rather than guess.
    """

    candidates: list[dict[str, object]] = []
    for path in sorted(cache_dir.glob(f"{shard.stem}.*.members.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: member-cache payload must be an object")
        source_name = Path(str(payload.get("filepath", ""))).name
        if source_name != shard.name or int(payload.get("size", -1)) != shard.stat().st_size:
            continue
        members = payload.get("members")
        if not isinstance(members, list) or not all(isinstance(value, str) and value for value in members):
            raise ValueError(f"{path}: members must be a nonempty string list")
        candidates.append({"path": path, "members": sorted(set(members))})
    return candidates


def inventory_member_cache(data_root: Path, cache_dir: Path) -> tuple[list[Record], list[dict[str, object]]]:
    """Build reader-order records exclusively from frozen member-cache JSON.

    The function deliberately does not import h5py or inspect HDF5 contents.
    Its returned provenance entries are included in the registry so an auditor
    can see exactly which cache files fixed the split.
    """

    if not cache_dir.is_dir():
        raise NotADirectoryError(f"Member-cache directory does not exist: {cache_dir}")
    shards = sorted([*data_root.glob("*.h5"), *data_root.glob("*.hdf5")])
    if not shards:
        raise FileNotFoundError(f"No HDF5 files found under {data_root}")

    records: list[Record] = []
    selected: list[dict[str, object]] = []
    for shard in shards:
        candidates = _member_cache_candidates(cache_dir, shard)
        if not candidates:
            raise FileNotFoundError(
                f"No member-cache record matches {shard.name} ({shard.stat().st_size} bytes)"
            )
        fingerprints = {
            hashlib.sha256("\n".join(item["members"]).encode("utf-8")).hexdigest()
            for item in candidates
        }
        if len(fingerprints) != 1:
            names = ", ".join(str(item["path"]) for item in candidates)
            raise ValueError(
                f"Ambiguous member-cache inventories for {shard.name}; candidates disagree: {names}"
            )
        chosen = candidates[0]
        members = chosen["members"]
        assert isinstance(members, list)
        selected.append(
            {
                "shard": shard.name,
                "bytes": shard.stat().st_size,
                "member_cache": Path(str(chosen["path"])).name,
                "member_count": len(members),
                "members_sha256": next(iter(fingerprints)),
            }
        )
        for group_name in members:
            records.append(
                Record(
                    index=len(records),
                    shard=shard.name,
                    group=group_name,
                    pdb_id=group_name.split("_", 1)[0].lower(),
                )
            )
    if not records:
        raise RuntimeError(f"No member-cache records found under {cache_dir}")
    return records, selected


def is_complete(value: object) -> bool:
    """Interpret the small set of completion flags used by release HDF5 files.

    HDF5 attributes sometimes arrive as NumPy booleans, integers or UTF-8
    strings.  Treating a non-empty string such as ``"false"`` with Python's
    ``bool`` would silently include an incomplete record, so the release
    inventory accepts only explicit true values.
    """

    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def read_audit_ids(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "pdb_id" not in reader.fieldnames:
            raise ValueError(f"{path}: required pdb_id column is missing")
        ids = {str(row["pdb_id"]).strip().lower() for row in reader if str(row["pdb_id"]).strip()}
    if len(ids) != 816:
        raise ValueError(f"Expected 816 audit PDB IDs; found {len(ids)}")
    return ids


def strict_and_excluded_ids(coverage_json: Path, audit_ids: set[str]) -> tuple[set[str], set[str]]:
    payload = json.loads(coverage_json.read_text(encoding="utf-8"))
    cached = {str(value).lower() for value in payload.get("cached_ids", [])}
    declared = {str(value).lower() for value in payload.get("audit_ids", [])}
    excluded = {str(value).lower() for value in payload.get("unavailable_for_common_scoring", [])}
    if declared != audit_ids or cached != audit_ids:
        raise ValueError("Coverage registry and audit CSV do not name the same 816 PDB IDs")
    strict = audit_ids - excluded
    if len(strict) != 740 or len(excluded) != 76:
        raise ValueError(f"Expected strict/excluded PDB counts 740/76; got {len(strict)}/{len(excluded)}")
    return strict, excluded


def seeded_rank(seed: int, label: str) -> str:
    return hashlib.sha256(f"{seed}:{label}".encode("utf-8")).hexdigest()


def select_validation_pdbs(
    grouped: dict[str, list[Record]], *, seed: int, validation_fraction: float
) -> set[str]:
    """Choose a PDB-disjoint validation set stratified by conformation count.

    A PDB can have one, two, or three accepted QM/MM conformations.  Selecting
    proportionally within these count strata avoids a validation set dominated
    by a different accepted-frame distribution while keeping the unit of
    assignment at the PDB level.  Seeded SHA256 ranks make membership stable
    across Python versions and machines.
    """

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    strata: dict[int, list[str]] = defaultdict(list)
    for pdb_id, rows in grouped.items():
        strata[len(rows)].append(pdb_id)
    target = int(round(len(grouped) * validation_fraction))
    quotas: dict[int, int] = {}
    remainders: list[tuple[float, int]] = []
    assigned = 0
    for count, ids in sorted(strata.items()):
        exact = len(ids) * validation_fraction
        quotas[count] = int(math.floor(exact))
        assigned += quotas[count]
        remainders.append((exact - quotas[count], count))
    for _remainder, count in sorted(remainders, key=lambda item: (-item[0], item[1])):
        if assigned >= target:
            break
        if quotas[count] < len(strata[count]):
            quotas[count] += 1
            assigned += 1
    if assigned != target:
        raise RuntimeError(f"Could not assign {target} validation PDBs; assigned {assigned}")
    selected: set[str] = set()
    for count, ids in strata.items():
        ranked = sorted(ids, key=lambda value: (seeded_rank(seed, f"n={count}:{value}"), value))
        selected.update(ranked[: quotas[count]])
    if len(selected) != target:
        raise RuntimeError("Validation PDB selection unexpectedly changed size")
    return selected


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_pdb_list(path: Path, pdb_ids: Iterable[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["pdb_id"])
        writer.writerows((pdb_id,) for pdb_id in sorted(pdb_ids))


def main() -> None:
    args = parse_args()
    root = args.data_root.expanduser().resolve()
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    member_cache_dir = (
        args.member_cache_dir.expanduser().resolve() if args.member_cache_dir is not None else None
    )
    if member_cache_dir is None:
        records = inventory_hdf5(root)
        inventory_source = "hdf5_group_enumeration"
        member_cache_provenance: list[dict[str, object]] = []
    else:
        records, member_cache_provenance = inventory_member_cache(root, member_cache_dir)
        inventory_source = "frozen_member_cache"
    grouped: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        grouped[record.pdb_id].append(record)
    audit_ids = read_audit_ids(args.audit_csv)
    strict_ids, audit_excluded_ids = strict_and_excluded_ids(args.coverage_json, audit_ids)
    base_ids = set(grouped)
    audit_overlap = base_ids & audit_ids

    # The formal 740-system test and the 76-system coverage-audit remainder
    # must both remain unavailable to a future retraining run.  Normally the
    # base HDF5 collection has no overlap with the independent audit HDF5
    # collection.  If a later data import introduces one, exclude it rather
    # than silently training on it; record the fact so the release can be
    # audited without reconstructing the source tree.
    eligible_grouped = {
        pdb_id: rows for pdb_id, rows in grouped.items() if pdb_id not in audit_ids
    }
    if not eligible_grouped:
        raise RuntimeError("No base HDF5 PDB groups remain after audit exclusion")

    validation_ids = select_validation_pdbs(
        eligible_grouped, seed=int(args.seed), validation_fraction=float(args.validation_fraction)
    )
    eligible_ids = set(eligible_grouped)
    train_ids = eligible_ids - validation_ids
    if not train_ids or train_ids & validation_ids:
        raise RuntimeError("Invalid train/validation PDB partition")
    splits = {
        "train": [record.index for record in records if record.pdb_id in train_ids],
        "validation": [record.index for record in records if record.pdb_id in validation_ids],
    }
    if set(splits["train"]) & set(splits["validation"]):
        raise RuntimeError("Train/validation index overlap")
    eligible_records = [record for record in records if record.pdb_id in eligible_ids]
    withheld_records = [record for record in records if record.pdb_id in audit_overlap]
    if len(splits["train"]) + len(splits["validation"]) != len(eligible_records):
        raise RuntimeError("Train/validation indices are not exhaustive over eligible records")

    split_path = out / "r2scan3c_training_validation_seed42.json"
    split_path.write_text(json.dumps(splits, separators=(",", ":")) + "\n", encoding="utf-8")
    with (out / "r2scan3c_training_validation_records.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["index", "shard", "group", "pdb_id", "split"])
        writer.writerows(
            (
                record.index,
                record.shard,
                record.group,
                record.pdb_id,
                (
                    "validation"
                    if record.pdb_id in validation_ids
                    else "train"
                    if record.pdb_id in train_ids
                    else "audit_withheld"
                ),
            )
            for record in records
        )
    write_pdb_list(out / "r2scan3c_train_pdbids.tsv", train_ids)
    write_pdb_list(out / "r2scan3c_validation_pdbids.tsv", validation_ids)
    write_pdb_list(out / "r2scan3c_strict_common_test_740_pdbids.tsv", strict_ids)
    write_pdb_list(out / "r2scan3c_audit_excluded_76_pdbids.tsv", audit_excluded_ids)
    with (out / "r2scan3c_audit_withheld_base_records.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["index", "shard", "group", "pdb_id", "reason"])
        writer.writerows(
            (record.index, record.shard, record.group, record.pdb_id, "audit_pdb_excluded_from_retraining")
            for record in withheld_records
        )

    strata: dict[int, list[str]] = defaultdict(list)
    for pdb_id, rows in eligible_grouped.items():
        strata[len(rows)].append(pdb_id)
    by_count = {
        str(count): {
            "eligible_pdbs": len(ids),
            "train_pdbs": sum(pdb_id in train_ids for pdb_id in ids),
            "validation_pdbs": sum(pdb_id in validation_ids for pdb_id in ids),
        }
        for count, ids in sorted(strata.items())
    }
    inventory_lines = [f"{row.index}\t{row.shard}\t{row.group}\t{row.pdb_id}" for row in records]
    registry = {
        "schema": SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root_uri": "${PLSURFACE_DATA_ROOT}/hdf5/r2scan3c_train",
        "inventory_source": inventory_source,
        "member_cache_uri": (
            "${PLSURFACE_MEMBER_CACHE_DIR}" if member_cache_dir is not None else None
        ),
        "member_cache_shards": member_cache_provenance,
        "reader_order": "sorted HDF5 shard filename, then sorted complete group name",
        "group_rule": "lowercase token before the first underscore in a HDF5 group name",
        "seed": int(args.seed),
        "validation_fraction_by_pdb": float(args.validation_fraction),
        "counts": {
            "base_hdf5_records": len(records),
            "base_hdf5_pdb_groups": len(base_ids),
            "eligible_records_after_audit_exclusion": len(eligible_records),
            "eligible_pdb_groups_after_audit_exclusion": len(eligible_ids),
            "audit_withheld_base_records": len(withheld_records),
            "audit_withheld_base_pdb_groups": len(audit_overlap),
            "train_records": len(splits["train"]),
            "validation_records": len(splits["validation"]),
            "train_pdb_groups": len(train_ids),
            "validation_pdb_groups": len(validation_ids),
            "strict_common_test_pdb_groups": len(strict_ids),
            "audit_excluded_pdb_groups": len(audit_excluded_ids),
        },
        "conformation_count_strata": by_count,
        "leakage_policy": {
            "unit_of_assignment": "PDB identifier",
            "base_training_hdf5_overlap_with_816_audit_pdbs": len(audit_overlap),
            "base_audit_overlap_is_withheld": True,
            "strict_common_test_pdb_count": 740,
            "audit_excluded_pdb_count": 76,
            "audit_pdbs_are_not_training_indices": True,
        },
        "inventory_sha256": hashlib.sha256("\n".join(inventory_lines).encode("utf-8")).hexdigest(),
        "split_index_sha256": sha256(split_path),
        "audit_csv_sha256": sha256(args.audit_csv),
        "coverage_json_sha256": sha256(args.coverage_json),
        "usage_note": (
            "This release split is for future retraining. It is not asserted to "
            "be the historical split used for the archived charge3net-3-500-4 "
            "or painn_r2scan3c_native_qmmm checkpoints."
        ),
    }
    (out / "r2scan3c_master_registry.json").write_text(
        json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(registry["counts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
