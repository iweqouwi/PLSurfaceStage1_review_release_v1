#!/usr/bin/env python3
"""Create a portable public copy of a QMField HDF5 collection.

The private construction HDF5 files preserve absolute paths to the original
ORCA wavefunction and manifest directories.  Those paths are useful during
internal recovery but disclose infrastructure details and make a copied HDF5
file falsely appear tied to one machine.  This tool copies every HDF5 object
without changing numerical arrays, then replaces only the two path datasets
and the path-bearing fields inside ``metadata/manifest_json``.

The resulting HDF5 remains compatible with the training reader: only
``metadata`` provenance is changed.  A per-file SHA256 manifest is written
after copying, so an access provider can verify the transfer independently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import h5py


SCHEMA = "plsurface-portable-qmfield-hdf5-v1"
PATH_KEYS = {
    "chk_path",
    "system_dir",
    "manifest_path",
    "topology_dir",
    "ligand_index_sidecar",
    "coordinate_source",
    "source_chk_path",
    "source_report_path",
    "source_path",
    "source_dir",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--destination-dir", type=Path, required=True)
    parser.add_argument(
        "--source-label",
        required=True,
        help="Portable data URI prefix, e.g. plsurface://raw_orca/r2scan3c_dry/",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--limit-files",
        type=int,
        default=0,
        help="Copy only the first N sorted HDF5 files; intended for smoke checks.",
    )
    return parser.parse_args()


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def _decode_scalar(dataset: h5py.Dataset) -> str | None:
    value = dataset[()]
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, str):
        return value
    return None


def _write_string(dataset: h5py.Dataset, text: str) -> None:
    dtype = h5py.string_dtype(encoding="utf-8")
    parent = dataset.parent
    name = dataset.name.rsplit("/", 1)[-1]
    attrs = dict(dataset.attrs)
    del parent[name]
    replacement = parent.create_dataset(name, data=text, dtype=dtype)
    for key, value in attrs.items():
        replacement.attrs[key] = value


def _is_path_key(key: str) -> bool:
    """Return whether a metadata field names a machine-specific path.

    Several historical QMField extensions stored input paths as HDF5
    attributes rather than under ``metadata``.  Treating only the original
    three metadata datasets would leave paths such as
    ``wb97xd4_def2_tzvp.attrs['source_chk_path']`` in a public file.
    """

    normalized = key.strip().lower()
    return normalized in PATH_KEYS or normalized.endswith(("_path", "_dir", "_root"))


def _decode_attribute(value: Any) -> str | None:
    """Decode only scalar text attributes; numerical provenance is untouched."""

    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    return None


def portable_uri(label: str, system_id: str, leaf: str) -> str:
    return f"{label.rstrip('/')}/{system_id}/{leaf}"


def sanitize_manifest(value: Any, *, label: str, system_id: str) -> Any:
    """Recursively replace absolute-path values while preserving all metadata."""

    if isinstance(value, dict):
        sanitized = {}
        for key, child in value.items():
            if _is_path_key(str(key)) and isinstance(child, str):
                leaf = Path(child).name or key
                sanitized[key] = portable_uri(label, system_id, leaf)
            else:
                sanitized[key] = sanitize_manifest(child, label=label, system_id=system_id)
        return sanitized
    if isinstance(value, list):
        return [sanitize_manifest(child, label=label, system_id=system_id) for child in value]
    return value


def sanitize_path_attributes(group: h5py.Group, *, label: str, system_id: str) -> int:
    """Replace path-bearing attributes throughout one copied system group.

    This intentionally changes only attributes whose names explicitly denote
    filesystem locations.  Scientific string attributes such as method names,
    coordinate units and formula descriptions remain byte-for-byte unchanged.
    """

    rewritten = 0

    def visit(_name: str, obj: h5py.Group | h5py.Dataset) -> None:
        nonlocal rewritten
        for key in list(obj.attrs):
            if not _is_path_key(str(key)):
                continue
            text = _decode_attribute(obj.attrs[key])
            if text is None:
                continue
            obj.attrs.modify(key, portable_uri(label, system_id, Path(text).name or str(key)))
            rewritten += 1

    visit("", group)
    group.visititems(visit)
    return rewritten


def sanitize_one(path: Path, *, label: str) -> tuple[int, int, int]:
    path_dataset_count = 0
    manifest_count = 0
    path_attribute_count = 0
    with h5py.File(path, "r+") as handle:
        for system_id in sorted(handle.keys()):
            group = handle[system_id]
            if not isinstance(group, h5py.Group):
                continue
            path_attribute_count += sanitize_path_attributes(group, label=label, system_id=system_id)
            if "metadata" not in group:
                continue
            metadata = group["metadata"]
            for name in ("chk_path", "system_dir", "manifest_path"):
                if name not in metadata or not isinstance(metadata[name], h5py.Dataset):
                    continue
                old = _decode_scalar(metadata[name])
                if old is None:
                    continue
                _write_string(metadata[name], portable_uri(label, system_id, Path(old).name or name))
                path_dataset_count += 1
            if "manifest_json" in metadata and isinstance(metadata["manifest_json"], h5py.Dataset):
                old = _decode_scalar(metadata["manifest_json"])
                if old:
                    manifest = json.loads(old)
                    sanitized = sanitize_manifest(manifest, label=label, system_id=system_id)
                    sanitized.setdefault("release_provenance", {})
                    sanitized["release_provenance"].update(
                        {
                            "schema": SCHEMA,
                            "raw_source_uri": portable_uri(label, system_id, ""),
                            "absolute_paths_removed": True,
                        }
                    )
                    _write_string(
                        metadata["manifest_json"],
                        json.dumps(sanitized, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                    )
                    manifest_count += 1
        handle.attrs["release_schema"] = SCHEMA
        handle.attrs["absolute_paths_removed"] = True
        handle.attrs["raw_source_uri_prefix"] = label
    return path_dataset_count, manifest_count, path_attribute_count


def main() -> None:
    args = parse_args()
    source = args.source_dir.expanduser().resolve()
    destination = args.destination_dir.expanduser().resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    destination.mkdir(parents=True, exist_ok=True)
    paths = sorted(source.glob("*.h5")) + sorted(source.glob("*.hdf5"))
    if args.limit_files:
        paths = paths[: args.limit_files]
    if not paths:
        raise RuntimeError(f"No HDF5 files selected under {source}")

    records = []
    for source_path in paths:
        destination_path = destination / source_path.name
        if destination_path.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {destination_path}; use --overwrite explicitly")
        with tempfile.NamedTemporaryFile(
            dir=destination, prefix=f".{source_path.name}.", suffix=".partial", delete=False
        ) as handle:
            temp_path = Path(handle.name)
        try:
            shutil.copy2(source_path, temp_path)
            path_count, manifest_count, attribute_count = sanitize_one(temp_path, label=args.source_label)
            os.replace(temp_path, destination_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()
        records.append(
            {
                "file": destination_path.name,
                "bytes": destination_path.stat().st_size,
                "sha256": sha256(destination_path),
                "metadata_path_datasets_rewritten": path_count,
                "manifest_json_records_rewritten": manifest_count,
                "path_attributes_rewritten": attribute_count,
            }
        )
        print(json.dumps(records[-1], sort_keys=True), flush=True)

    manifest = {
        "schema": SCHEMA,
        "source_uri": args.source_label,
        "files": records,
        "file_count": len(records),
        "total_bytes": sum(item["bytes"] for item in records),
        "aggregate_sha256": hashlib.sha256(
            "\n".join(f"{item['file']}\t{item['sha256']}" for item in records).encode("utf-8")
        ).hexdigest(),
    }
    (destination / "PORTABLE_HDF5_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
