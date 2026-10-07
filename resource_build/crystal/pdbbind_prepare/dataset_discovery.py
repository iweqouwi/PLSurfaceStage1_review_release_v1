"""Discover PDBbind-style complexes that still need QM calculations."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .pdbbind_locator import PDBbindInputs
from .report import prepared_complex_is_complete


PDB_ID_RE = re.compile(r"^[A-Za-z0-9]{4}$")
COMPLEX_ARCHIVE_RE = re.compile(r"^([A-Za-z0-9]{4})_.*_complex\.tar\.gz$")


@dataclass(frozen=True)
class DiscoveryRecord:
    pdb_id: str
    input_root: str
    complex_dir: str
    protein_pdb: str
    ligand_file: str
    ligand_format: str
    selected: bool
    skip_reason: str | None = None
    duplicate_of: str | None = None


def completed_pdb_ids(result_dir: str | Path) -> set[str]:
    """Return unique PDB IDs from completed ``*_complex.tar.gz`` archives."""

    root = Path(result_dir)
    if not root.exists():
        return set()
    ids: set[str] = set()
    for path in root.glob("*_complex.tar.gz"):
        match = COMPLEX_ARCHIVE_RE.match(path.name)
        if match:
            ids.add(match.group(1).lower())
        elif len(path.name) >= 4:
            ids.add(path.name[:4].lower())
    return ids


def read_pdb_id_list(path: str | Path) -> list[str]:
    """Read a text file containing one PDB ID per line.

    Blank lines and ``#`` comments are ignored. If a line has extra columns,
    the first whitespace- or comma-separated token is treated as the PDB ID.
    """

    ids: list[str] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            token = re.split(r"[\s,]+", line, maxsplit=1)[0].strip().lower()
            if token:
                ids.append(token)
    return ids


def read_completed_csv_pdb_ids(path: str | Path, *, column: str = "pdbid") -> set[str]:
    """Read completed PDB IDs from a small CSV file with a ``pdbid`` column."""

    import csv

    ids: set[str] = set()
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames and column in reader.fieldnames:
            for row in reader:
                value = (row.get(column) or "").strip().lower()
                if value:
                    ids.add(value)
            return ids

    # Fallback for headerless CSV-like files.
    return set(read_pdb_id_list(path))


def processed_pdb_ids(
    output_root: str | Path,
    *,
    require_minimized: bool = True,
) -> set[str]:
    """Return PDB IDs already complete in a prepared-complex output root."""

    root = Path(output_root)
    if not root.exists():
        return set()

    ids: set[str] = set()
    for child in root.iterdir():
        if not child.is_dir() or not PDB_ID_RE.match(child.name):
            continue
        if prepared_complex_is_complete(child, require_minimized=require_minimized):
            ids.add(child.name.lower())
    return ids


def _candidate_dirs(root: Path, *, max_depth: int = 2) -> Iterable[Path]:
    """Yield plausible complex directories below ``root`` in stable order."""

    root = root.resolve()
    if PDB_ID_RE.match(root.name):
        yield root
    if max_depth <= 0 or not root.exists():
        return
    frontier = [(root, 0)]
    seen = {root}
    while frontier:
        current, depth = frontier.pop(0)
        if depth >= max_depth:
            continue
        for child in sorted(current.iterdir(), key=lambda p: p.name.lower()):
            if not child.is_dir():
                continue
            resolved = child.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if PDB_ID_RE.match(child.name):
                yield child
            frontier.append((child, depth + 1))


def _inputs_from_complex_dir(
    complex_dir: Path,
    pdb_id: str,
    *,
    ligand_formats: Sequence[str] | None = None,
) -> PDBbindInputs | None:
    protein_candidates = [
        complex_dir / f"{pdb_id.lower()}_protein.pdb",
        complex_dir / f"{pdb_id.upper()}_protein.pdb",
    ]
    protein = next((p for p in protein_candidates if p.exists()), None)
    if protein is None:
        matches = sorted(complex_dir.glob("*_protein.pdb"))
        protein = matches[0] if matches else None

    formats = [fmt.lower().lstrip(".") for fmt in (ligand_formats or ["sdf", "mol2"])]
    ligand_candidates: list[Path] = []
    for fmt in formats:
        ligand_candidates.extend(
            [
                complex_dir / f"{pdb_id.lower()}_ligand.{fmt}",
                complex_dir / f"{pdb_id.upper()}_ligand.{fmt}",
            ]
        )
    ligand = next((p for p in ligand_candidates if p.exists()), None)
    if ligand is None:
        matches: list[Path] = []
        for fmt in formats:
            matches.extend(sorted(complex_dir.glob(f"*_ligand.{fmt}")))
        ligand = matches[0] if matches else None

    if protein is None or ligand is None or not protein.exists() or not ligand.exists():
        return None
    return PDBbindInputs(
        pdb_id=pdb_id,
        complex_dir=complex_dir.resolve(),
        protein_pdb=protein.resolve(),
        ligand_file=ligand.resolve(),
        ligand_format=ligand.suffix.lower().lstrip("."),
    )


def discover_input_complexes(
    input_roots: Sequence[str | Path],
    *,
    include_ids: set[str] | None = None,
    completed_ids: set[str] | None = None,
    processed_ids: set[str] | None = None,
    excluded_ids: Mapping[str, str] | None = None,
    ligand_formats: Sequence[str] | None = None,
    max_depth: int = 2,
) -> list[DiscoveryRecord]:
    """Discover valid input complexes and mark the first uncomputed copy selected."""

    include = {x.lower() for x in include_ids} if include_ids is not None else None
    completed = {x.lower() for x in (completed_ids or set())}
    processed = {x.lower() for x in (processed_ids or set())}
    excluded = {k.lower(): v for k, v in (excluded_ids or {}).items()}
    seen_selected: dict[str, str] = {}
    records: list[DiscoveryRecord] = []
    seen_dirs: set[Path] = set()

    for root_raw in input_roots:
        root = Path(root_raw).resolve()
        if not root.exists():
            raise FileNotFoundError(f"Input root does not exist: {root}")
        for complex_dir in _candidate_dirs(root, max_depth=max_depth):
            resolved_dir = complex_dir.resolve()
            if resolved_dir in seen_dirs:
                continue
            seen_dirs.add(resolved_dir)
            pdb_id = complex_dir.name.lower()
            if include is not None and pdb_id not in include:
                continue
            inputs = _inputs_from_complex_dir(
                complex_dir,
                pdb_id,
                ligand_formats=ligand_formats,
            )
            if inputs is None:
                continue

            selected = False
            skip_reason = None
            duplicate_of = None
            if pdb_id in excluded:
                skip_reason = excluded[pdb_id]
            elif pdb_id in completed:
                skip_reason = "already_computed"
            elif pdb_id in processed:
                skip_reason = "already_processed"
            elif pdb_id in seen_selected:
                skip_reason = "duplicate_input"
                duplicate_of = seen_selected[pdb_id]
            else:
                selected = True
                seen_selected[pdb_id] = str(inputs.complex_dir)

            records.append(
                DiscoveryRecord(
                    pdb_id=pdb_id,
                    input_root=str(root),
                    complex_dir=str(inputs.complex_dir),
                    protein_pdb=str(inputs.protein_pdb),
                    ligand_file=str(inputs.ligand_file),
                    ligand_format=inputs.ligand_format,
                    selected=selected,
                    skip_reason=skip_reason,
                    duplicate_of=duplicate_of,
                )
            )
    records.sort(key=lambda r: (not r.selected, r.pdb_id, r.input_root, r.complex_dir))
    return records


def write_manifest(records: Sequence[DiscoveryRecord | dict], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for record in records:
            payload = asdict(record) if isinstance(record, DiscoveryRecord) else dict(record)
            f.write(json.dumps(payload, sort_keys=True) + "\n")
    return out


def read_manifest(path: str | Path) -> list[dict]:
    records: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            data = json.loads(line)
            if not isinstance(data, dict):
                raise ValueError(f"Manifest line {line_no} is not a JSON object: {path}")
            records.append(data)
    return records


def discovery_summary(
    records: Sequence[DiscoveryRecord | dict],
    completed_count: int,
    processed_count: int = 0,
) -> dict:
    def get(record: DiscoveryRecord | dict, key: str):
        return getattr(record, key) if isinstance(record, DiscoveryRecord) else record.get(key)

    selected = sum(1 for r in records if bool(get(r, "selected")))
    skipped: dict[str, int] = {}
    for record in records:
        reason = get(record, "skip_reason")
        if reason:
            skipped[str(reason)] = skipped.get(str(reason), 0) + 1
    return {
        "completed_pdb_id_count": int(completed_count),
        "processed_pdb_id_count": int(processed_count),
        "record_count": int(len(records)),
        "selected_count": int(selected),
        "skipped": skipped,
    }
