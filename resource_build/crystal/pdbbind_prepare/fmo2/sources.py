"""Resolve successful QMMM calculations into lightweight FMO2 inputs."""

from __future__ import annotations

import json
import re
import shutil
import tarfile
from pathlib import Path, PurePosixPath
from typing import Iterable

from ..qmmm_region import (
    attach_orca_reference_validation,
    load_qmmm_manifest,
    parse_orca_qmmm_reference,
    regenerate_orca_charge_shift,
    write_qmmm_manifest,
)
from .models import SystemSource


SUCCESS_ARCHIVE_RE = re.compile(r"^(?P<system>.+?)_(?P<qm_atoms>\d+)_complex\.tar\.gz$")
ORCA_OUTPUT_READ_LIMIT = 32 * 1024 * 1024


def system_id_from_archive(path: Path) -> str:
    match = SUCCESS_ARCHIVE_RE.match(path.name)
    if match is None:
        raise ValueError(f"Not a successful QMMM archive name: {path.name}")
    return match.group("system").lower()


def _safe_member_basename(member: tarfile.TarInfo, system_id: str) -> str | None:
    if not member.isfile():
        return None
    pure = PurePosixPath(member.name)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Unsafe archive member path: {member.name}")
    if not pure.parts or pure.parts[0].lower() != system_id.lower():
        return None
    name = pure.name
    if name in {"qmmm_region.json", "orca_input_report.json"}:
        return name
    if name.endswith((".inp", ".prmtop", ".ORCAFF.prms")) or name.endswith("QMMM.xyz"):
        return name
    return None


def _orca_output_member(member: tarfile.TarInfo, system_id: str) -> bool:
    if not member.isfile():
        return False
    pure = PurePosixPath(member.name)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Unsafe archive member path: {member.name}")
    return bool(pure.parts and pure.parts[0].lower() == system_id.lower() and pure.name.endswith(".out"))


def _read_output_member(tf: tarfile.TarFile, member: tarfile.TarInfo) -> str:
    source = tf.extractfile(member)
    if source is None:
        return ""
    return source.read(min(int(member.size), ORCA_OUTPUT_READ_LIMIT)).decode("utf-8", errors="replace")


def _source_output_from_archive(archive: Path, system_id: str) -> str:
    fallback = ""
    with tarfile.open(archive, mode="r|gz") as tf:
        for member in tf:
            if _orca_output_member(member, system_id):
                candidate = _read_output_member(tf, member)
                if not fallback:
                    fallback = candidate
                if parse_orca_qmmm_reference(candidate).get("point_charge_enn_eh") is not None:
                    return candidate
    return fallback


def _refresh_cached_manifest(cache_dir: Path, output_text: str = "") -> dict[str, object]:
    manifest_path = cache_dir / "qmmm_region.json"
    manifest = load_qmmm_manifest(manifest_path)
    regeneration = regenerate_orca_charge_shift(manifest)
    validation: dict[str, object] | None = None
    if output_text:
        validation = attach_orca_reference_validation(manifest, output_text)
        if not validation["ok"]:
            raise ValueError(
                f"{cache_dir.name}: archive-backed manifest failed source ORCA validation: "
                f"{validation.get('orca_enn')}"
            )
    write_qmmm_manifest(manifest, manifest_path)
    return {"regeneration": regeneration, "validation": validation}


def _cache_is_complete(cache_dir: Path) -> bool:
    if not cache_dir.is_dir():
        return False
    names = {p.name for p in cache_dir.iterdir() if p.is_file()}
    return (
        "qmmm_region.json" in names
        and any(x.endswith(".inp") for x in names)
        and any(x.endswith(".prmtop") for x in names)
        and any(x.endswith(".ORCAFF.prms") for x in names)
        and any(x.endswith("QMMM.xyz") for x in names)
    )


def materialize_archive_inputs(archive: Path, cache_root: Path, *, overwrite: bool = False) -> Path:
    """Extract only the input-side members needed by FMO2.

    Successful archives are gzip streams, so locating late members can still
    require reading the preceding GBW bytes. The cache makes that cost a
    one-time operation and never extracts the original GBW or output.
    """

    system_id = system_id_from_archive(archive)
    cache_dir = cache_root / system_id
    if _cache_is_complete(cache_dir) and not overwrite:
        _refresh_cached_manifest(cache_dir, _source_output_from_archive(archive, system_id))
        return cache_dir
    staging = cache_root / f".{system_id}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    extracted: set[str] = set()
    output_text = ""
    with tarfile.open(archive, mode="r|gz") as tf:
        for member in tf:
            if _orca_output_member(member, system_id):
                if parse_orca_qmmm_reference(output_text).get("point_charge_enn_eh") is None:
                    candidate = _read_output_member(tf, member)
                    if (
                        not output_text
                        or parse_orca_qmmm_reference(candidate).get("point_charge_enn_eh") is not None
                    ):
                        output_text = candidate
                continue
            basename = _safe_member_basename(member, system_id)
            if basename is None or basename in extracted:
                continue
            source = tf.extractfile(member)
            if source is None:
                continue
            target = staging / basename
            with target.open("wb") as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)
            extracted.add(basename)
    if not _cache_is_complete(staging):
        shutil.rmtree(staging, ignore_errors=True)
        raise ValueError(f"{archive}: required FMO2 source members are incomplete: {sorted(extracted)}")
    refresh = _refresh_cached_manifest(staging, output_text)
    provenance = {
        "archive": str(archive.resolve()),
        "archive_size": archive.stat().st_size,
        "archive_mtime_ns": archive.stat().st_mtime_ns,
        "members": sorted(extracted),
        "qmmm_manifest_refresh": refresh,
    }
    (staging / "source_archive.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    staging.replace(cache_dir)
    return cache_dir


def _find_exactly_one(directory: Path, predicate, label: str) -> Path:
    matches = sorted(p for p in directory.iterdir() if p.is_file() and predicate(p.name))
    if len(matches) != 1:
        raise ValueError(f"{directory}: expected exactly one {label}, found {[p.name for p in matches]}")
    return matches[0]


def source_from_directory(system_id: str, directory: Path, *, source_kind: str = "directory") -> SystemSource:
    manifest = directory / "qmmm_region.json"
    report = directory / "orca_input_report.json"
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    return SystemSource(
        system_id=system_id,
        source_kind=source_kind,  # type: ignore[arg-type]
        source_path=directory,
        system_dir=directory,
        manifest_path=manifest,
        inp_path=_find_exactly_one(directory, lambda x: x.endswith(".inp"), "ORCA input"),
        prmtop_path=_find_exactly_one(directory, lambda x: x.endswith(".prmtop"), "AMBER prmtop"),
        orcaff_path=_find_exactly_one(directory, lambda x: x.endswith(".ORCAFF.prms"), "ORCAFF file"),
        xyz_path=_find_exactly_one(directory, lambda x: x.endswith("QMMM.xyz"), "QMMM XYZ"),
        report_path=report if report.exists() else None,
    )


def discover_sources(
    *,
    success_dir: Path,
    input_root: Path,
    cache_root: Path,
    only: Iterable[str] = (),
    limit: int = 0,
) -> list[SystemSource]:
    selected = {str(x).lower() for x in only if str(x).strip()}
    archives: dict[str, Path] = {}
    for archive in sorted(success_dir.glob("*_complex.tar.gz")):
        system_id = system_id_from_archive(archive)
        if selected and system_id not in selected:
            continue
        if system_id in archives:
            raise ValueError(f"Duplicate successful archive for {system_id}")
        archives[system_id] = archive
    sources: list[SystemSource] = []
    for system_id, archive in sorted(archives.items()):
        direct = input_root / system_id
        if _cache_is_complete(direct):
            manifest = load_qmmm_manifest(direct / "qmmm_region.json")
            orca_enn = (manifest.get("validation") or {}).get("orca_enn") or {}
            if orca_enn.get("passed") is False:
                _refresh_cached_manifest(direct, _source_output_from_archive(archive, system_id))
            source = source_from_directory(system_id, direct)
        else:
            cached = materialize_archive_inputs(archive, cache_root)
            source = source_from_directory(system_id, cached, source_kind="archive_cache")
        sources.append(source)
        if limit > 0 and len(sources) >= limit:
            break
    return sources
