"""Resource buckets for ORCA QMMM calculations."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class ResourceBucket:
    name: str
    min_atoms: int
    max_atoms: int
    nprocs: int
    mem: str
    maxcore_mb: int
    partition: str = "hpc-resource"
    max_concurrent: int = 1
    walltime: str = ""

    def matches(self, qm_atom_count: int) -> bool:
        return self.min_atoms <= int(qm_atom_count) <= self.max_atoms

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_RESOURCE_BUCKETS: tuple[ResourceBucket, ...] = (
    ResourceBucket("0001_0300", 1, 300, 8, "12G", 1152, "hpc-resource"),
    ResourceBucket("0301_0360", 301, 360, 8, "16G", 1536, "hpc-resource"),
    ResourceBucket("0361_0420", 361, 420, 8, "20G", 1920, "hpc-resource"),
    ResourceBucket("0421_0480", 421, 480, 8, "24G", 2304, "hpc-resource"),
    ResourceBucket("0481_0520", 481, 520, 16, "48G", 2304, "hpc-resource"),
    ResourceBucket("0521_0580", 521, 580, 16, "48G", 2304, "hpc-resource"),
    ResourceBucket("0581_0650", 581, 650, 16, "64G", 3072, "hpc-resource"),
    ResourceBucket("0651_0760", 651, 760, 16, "72G", 3456, "hpc-resource"),
    ResourceBucket("0761_0850", 761, 850, 16, "96G", 4608, "hpc-resource"),
    ResourceBucket("0851_1000", 851, 1000, 16, "104G", 4992, "hpc-resource"),
    ResourceBucket("1001_1200", 1001, 1200, 16, "144G", 6912, "hpc-fat"),
    ResourceBucket("1201_1500", 1201, 1500, 16, "192G", 9216, "hpc-fat"),
)


def buckets_from_config(config: dict[str, Any] | Sequence[dict[str, Any]] | None) -> list[ResourceBucket]:
    """Return resource buckets from config, falling back to project defaults."""

    if config is None:
        return list(DEFAULT_RESOURCE_BUCKETS)
    raw_buckets: Any
    if isinstance(config, dict):
        raw_buckets = config.get("resource_buckets")
    else:
        raw_buckets = config
    if not raw_buckets:
        return list(DEFAULT_RESOURCE_BUCKETS)

    buckets: list[ResourceBucket] = []
    for raw in raw_buckets:
        if not isinstance(raw, dict):
            raise ValueError(f"Resource bucket must be an object, got: {raw!r}")
        min_atoms = int(raw.get("min_atoms", 1))
        max_atoms = int(raw["max_atoms"])
        name = str(raw.get("name") or f"{min_atoms:04d}_{max_atoms:04d}")
        buckets.append(
            ResourceBucket(
                name=name,
                min_atoms=min_atoms,
                max_atoms=max_atoms,
                nprocs=int(raw["nprocs"]),
                mem=str(raw["mem"]),
                maxcore_mb=int(raw["maxcore_mb"]),
                partition=str(raw.get("partition", "hpc-resource")),
                max_concurrent=int(raw.get("max_concurrent", 1)),
                walltime=str(raw.get("walltime", "")),
            )
        )
    validate_buckets(buckets)
    return buckets


def validate_buckets(buckets: Sequence[ResourceBucket]) -> None:
    if not buckets:
        raise ValueError("At least one ORCA resource bucket is required")
    ordered = sorted(buckets, key=lambda b: (b.min_atoms, b.max_atoms))
    previous_max = 0
    names: set[str] = set()
    for bucket in ordered:
        if bucket.name in names:
            raise ValueError(f"Duplicate resource bucket name: {bucket.name}")
        names.add(bucket.name)
        if bucket.min_atoms <= 0 or bucket.max_atoms < bucket.min_atoms:
            raise ValueError(f"Invalid atom range for bucket {bucket.name}")
        if bucket.min_atoms <= previous_max:
            raise ValueError(f"Overlapping resource bucket range near {bucket.name}")
        if bucket.nprocs <= 0 or bucket.maxcore_mb <= 0:
            raise ValueError(f"Invalid resources for bucket {bucket.name}")
        if bucket.max_concurrent <= 0:
            raise ValueError(f"Invalid max_concurrent for bucket {bucket.name}")
        previous_max = bucket.max_atoms


def bucket_for_qm_count(qm_atom_count: int, buckets: Sequence[ResourceBucket]) -> ResourceBucket:
    count = int(qm_atom_count)
    for bucket in sorted(buckets, key=lambda b: (b.min_atoms, b.max_atoms)):
        if bucket.matches(count):
            return bucket
    max_bucket = max(buckets, key=lambda b: b.max_atoms)
    raise ValueError(
        f"QM atom count {count} is outside configured ORCA resource buckets; "
        f"largest supported bucket is {max_bucket.name} ({max_bucket.max_atoms} atoms)"
    )


def write_bucket_manifest(
    *,
    records: Iterable[dict[str, Any]],
    output_root: str | Path,
) -> dict[str, Any]:
    """Write per-bucket PDB ID lists from ORCA input report records."""

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict[str, Any]]] = {}
    rejected: list[dict[str, Any]] = []
    for record in records:
        bucket = record.get("resource_bucket") or {}
        name = bucket.get("name") if isinstance(bucket, dict) else None
        if not name:
            rejected.append({**record, "reject_reason": "missing_resource_bucket"})
            continue
        grouped.setdefault(str(name), []).append(record)

    bucket_summaries: list[dict[str, Any]] = []
    for name, items in sorted(grouped.items()):
        bucket_dir = root / name
        bucket_dir.mkdir(parents=True, exist_ok=True)
        items = sorted(items, key=lambda r: str(r.get("pdb_id", "")))
        pdb_ids = [str(item["pdb_id"]).lower() for item in items]
        first_bucket = dict(items[0]["resource_bucket"])
        pdb_id_path = bucket_dir / "pdb_ids.txt"
        pdb_id_path.write_text("\n".join(pdb_ids) + ("\n" if pdb_ids else ""), encoding="utf-8")
        resources_path = bucket_dir / "resources.json"
        resources_path.write_text(json.dumps(first_bucket, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        details_path = bucket_dir / "records.jsonl"
        with details_path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, sort_keys=True) + "\n")
        bucket_summaries.append(
            {
                "bucket": name,
                "count": len(items),
                "pdb_id_list": str(pdb_id_path),
                "resources": str(resources_path),
                "records": str(details_path),
                "resource_bucket": first_bucket,
            }
        )

    rejected_path = root / "rejected.jsonl"
    with rejected_path.open("w", encoding="utf-8") as f:
        for item in rejected:
            f.write(json.dumps(item, sort_keys=True) + "\n")

    summary = {
        "bucket_root": str(root),
        "bucket_count": len(bucket_summaries),
        "record_count": sum(int(item["count"]) for item in bucket_summaries),
        "rejected_count": len(rejected),
        "rejected": str(rejected_path),
        "buckets": bucket_summaries,
    }
    summary_path = root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary["summary"] = str(summary_path)
    return summary
