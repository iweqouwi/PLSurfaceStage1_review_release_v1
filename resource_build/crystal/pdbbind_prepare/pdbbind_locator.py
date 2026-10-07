"""Locate PDBbind protein/ligand files for one complex."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class PDBbindInputs:
    pdb_id: str
    complex_dir: Path
    protein_pdb: Path
    ligand_file: Path
    ligand_format: str


def _candidate_dirs(
    root: Path,
    pdb_id: str,
    preferred_subdirs: Sequence[str] | None = None,
) -> Iterable[Path]:
    ids = {pdb_id, pdb_id.lower(), pdb_id.upper()}
    for subdir in preferred_subdirs or []:
        split_root = root / subdir
        for name in ids:
            nested = split_root / name
            if nested.is_dir():
                yield nested
    for name in ids:
        direct = root / name
        if direct.is_dir():
            yield direct
    for split_dir in root.iterdir() if root.exists() else []:
        if not split_dir.is_dir():
            continue
        for name in ids:
            nested = split_dir / name
            if nested.is_dir():
                yield nested


def locate_pdbbind_inputs(
    root: str | Path,
    pdb_id: str,
    *,
    preferred_subdirs: Sequence[str] | None = None,
    ligand_formats: Sequence[str] | None = None,
) -> PDBbindInputs:
    """Find the canonical PDBbind protein PDB and ligand SDF/MOL2."""

    root_path = Path(root)
    seen: set[Path] = set()
    for complex_dir in _candidate_dirs(root_path, pdb_id, preferred_subdirs=preferred_subdirs):
        complex_dir = complex_dir.resolve()
        if complex_dir in seen:
            continue
        seen.add(complex_dir)
        lower = complex_dir / f"{pdb_id.lower()}_protein.pdb"
        upper = complex_dir / f"{pdb_id.upper()}_protein.pdb"
        protein = lower if lower.exists() else upper
        if not protein.exists():
            matches = sorted(complex_dir.glob("*_protein.pdb"))
            protein = matches[0] if matches else protein

        formats = [fmt.lower().lstrip(".") for fmt in (ligand_formats or ["sdf", "mol2"])]
        ligand_candidates = []
        for fmt in formats:
            ligand_candidates.extend(
                [
                    complex_dir / f"{pdb_id.lower()}_ligand.{fmt}",
                    complex_dir / f"{pdb_id.upper()}_ligand.{fmt}",
                ]
            )
        ligand = next((p for p in ligand_candidates if p.exists()), None)
        if ligand is None:
            matches = sorted(complex_dir.glob("*_ligand.sdf")) + sorted(
                complex_dir.glob("*_ligand.mol2")
            )
            ligand = matches[0] if matches else None

        if protein.exists() and ligand is not None and ligand.exists():
            return PDBbindInputs(
                pdb_id=pdb_id,
                complex_dir=complex_dir,
                protein_pdb=protein,
                ligand_file=ligand,
                ligand_format=ligand.suffix.lower().lstrip("."),
            )

    raise FileNotFoundError(f"Could not locate PDBbind inputs for {pdb_id} under {root_path}")
