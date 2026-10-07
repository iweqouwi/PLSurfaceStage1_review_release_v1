"""Ligand identity helpers for PDBbind AMBER preparation.

The Stage 1 pipeline must not infer ligand atoms from residue names alone:
PDBbind ligand MOL2 files can carry substructure names that are identical to
standard amino-acid residue names.  These helpers normalize prepared ligand
MOL2 files and persist explicit ligand atom indices after tleap assembly.
"""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path
from typing import Any


LIGAND_RESIDUE_NAME = "MOL"
LIGAND_INDEX_SIDECAR = "ligand_atom_indices.json"


def _open_text(path: str | Path):
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding="utf-8", errors="replace")
    return p.open("r", encoding="utf-8", errors="replace")


def _section_name(line: str) -> str | None:
    if line.startswith("@<TRIPOS>"):
        return line[len("@<TRIPOS>"):].strip().upper()
    return None


def count_mol2_atoms(mol2_path: str | Path) -> int:
    """Count atoms in the MOL2 ATOM section."""

    count = 0
    in_atom = False
    with open(mol2_path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            section = _section_name(raw)
            if section is not None:
                in_atom = section == "ATOM"
                continue
            if in_atom and raw.strip():
                count += 1
    return count


def _read_mol2_lines(mol2_path: str | Path) -> list[str]:
    return Path(mol2_path).read_text(encoding="utf-8", errors="replace").splitlines()


def _format_atom_line(parts: list[str], residue_name: str) -> str:
    if len(parts) < 9:
        if len(parts) >= 8:
            parts = list(parts)
            parts[6] = "1"
            parts[7] = residue_name
        return " ".join(parts)
    parts = list(parts)
    parts[6] = "1"
    parts[7] = residue_name
    return (
        f"{int(parts[0]):>7d} "
        f"{parts[1]:<8s} "
        f"{float(parts[2]):>10.4f} "
        f"{float(parts[3]):>10.4f} "
        f"{float(parts[4]):>10.4f} "
        f"{parts[5]:<8s} "
        f"{int(parts[6]):>5d} "
        f"{parts[7]:<8s} "
        f"{float(parts[8]):>10.6f}"
        + ((" " + " ".join(parts[9:])) if len(parts) > 9 else "")
    )


def normalize_ligand_mol2_substructure(
    mol2_path: str | Path,
    *,
    residue_name: str = LIGAND_RESIDUE_NAME,
) -> dict[str, Any]:
    """Rewrite all ligand atom substructure names in a MOL2 file.

    The MOL2 is edited in place.  All ATOM records are assigned to substructure
    id 1 and substructure name ``MOL``.  The SUBSTRUCTURE section is collapsed
    to a single ``MOL`` entry.  The function returns a compact report for
    ``prep_report.json``.
    """

    path = Path(mol2_path)
    lines = _read_mol2_lines(path)
    out: list[str] = []
    section: str | None = None
    atom_count = 0
    original_substructures: list[str] = []
    saw_substructure_section = False
    wrote_substructure = False

    for raw in lines:
        next_section = _section_name(raw)
        if next_section is not None:
            if section == "SUBSTRUCTURE" and not wrote_substructure:
                out.append(f"{1:>6d} {residue_name:<8s} {1:>5d} TEMP              0 ****  ****    0 ROOT")
                wrote_substructure = True
            section = next_section
            out.append(raw)
            if section == "SUBSTRUCTURE":
                saw_substructure_section = True
            continue

        if section == "ATOM":
            stripped = raw.strip()
            if not stripped:
                out.append(raw)
                continue
            parts = stripped.split()
            if len(parts) >= 8:
                original_substructures.append(parts[7])
            out.append(_format_atom_line(parts, residue_name))
            atom_count += 1
            continue

        if section == "SUBSTRUCTURE":
            stripped = raw.strip()
            if stripped and not stripped.startswith("#"):
                if not wrote_substructure:
                    out.append(f"{1:>6d} {residue_name:<8s} {1:>5d} TEMP              0 ****  ****    0 ROOT")
                    wrote_substructure = True
                continue
            out.append(raw)
            continue

        out.append(raw)

    if section == "SUBSTRUCTURE" and not wrote_substructure:
        out.append(f"{1:>6d} {residue_name:<8s} {1:>5d} TEMP              0 ****  ****    0 ROOT")
        wrote_substructure = True
    if not saw_substructure_section:
        out.extend(
            [
                "@<TRIPOS>SUBSTRUCTURE",
                f"{1:>6d} {residue_name:<8s} {1:>5d} TEMP              0 ****  ****    0 ROOT",
            ]
        )

    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return {
        "normalized": True,
        "residue_name": residue_name,
        "mol2_atom_count": int(atom_count),
        "original_substructure_names": sorted(set(original_substructures)),
    }


def count_prmtop_atoms(top_path: str | Path) -> int:
    """Read NATOM from an AMBER topology file."""

    with _open_text(top_path) as f:
        in_pointers = False
        for raw in f:
            if raw.startswith("%FLAG "):
                in_pointers = raw.split(maxsplit=1)[1].strip() == "POINTERS"
                continue
            if not in_pointers or raw.startswith("%FORMAT"):
                continue
            parts = raw.split()
            if parts:
                return int(parts[0])
    raise ValueError(f"Could not read NATOM from {top_path}")


def count_sdf_atoms(sdf_path: str | Path) -> int:
    """Count atoms in the first SDF/MOL record."""

    try:
        from rdkit import Chem  # type: ignore

        supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mol = next((m for m in supplier if m is not None), None)
        if mol is not None:
            return int(mol.GetNumAtoms())
    except Exception:
        pass

    lines = Path(sdf_path).read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) >= 4:
        counts_line = lines[3]
        try:
            return int(counts_line[:3])
        except ValueError:
            parts = counts_line.split()
            if parts:
                return int(parts[0])
    raise ValueError(f"Could not count atoms from SDF {sdf_path}")


def count_structure_atoms(path: str | Path) -> int:
    suffix = Path(path).suffix.lower()
    if suffix == ".mol2":
        return count_mol2_atoms(path)
    if suffix in {".sdf", ".mol"}:
        return count_sdf_atoms(path)
    raise ValueError(f"Unsupported ligand atom-count format: {path}")


def _read_topology_text(path: str | Path) -> str:
    with _open_text(path) as f:
        return f.read()


def _write_topology_text(path: str | Path, text: str) -> None:
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "wt", encoding="utf-8") as f:
            f.write(text)
    else:
        p.write_text(text, encoding="utf-8")


def _parse_prmtop_int_flag(lines: list[str], flag: str) -> list[int]:
    values: list[int] = []
    active = False
    for raw in lines:
        if raw.startswith("%FLAG "):
            active = raw.split(maxsplit=1)[1].strip() == flag
            continue
        if not active or raw.startswith("%FORMAT"):
            continue
        if raw.startswith("%"):
            break
        values.extend(int(x) for x in raw.split())
    return values


def _parse_residue_labels(lines: list[str]) -> list[str]:
    labels: list[str] = []
    active = False
    for raw in lines:
        if raw.startswith("%FLAG "):
            active = raw.split(maxsplit=1)[1].strip() == "RESIDUE_LABEL"
            continue
        if not active or raw.startswith("%FORMAT"):
            continue
        if raw.startswith("%"):
            break
        line = raw.rstrip("\n")
        for i in range(0, len(line), 4):
            item = line[i:i + 4].strip()
            if item:
                labels.append(item)
    return labels


def _format_residue_labels(labels: list[str]) -> list[str]:
    out: list[str] = []
    for start in range(0, len(labels), 20):
        out.append("".join(f"{label[:4]:<4s}" for label in labels[start:start + 20]))
    return out


def ligand_residue_indices_from_prmtop(
    top_path: str | Path,
    ligand_global_indices: list[int],
) -> list[int]:
    """Return 0-based residue indices overlapping ligand atom indices."""

    text = _read_topology_text(top_path)
    lines = text.splitlines()
    labels = _parse_residue_labels(lines)
    pointers = [x - 1 for x in _parse_prmtop_int_flag(lines, "RESIDUE_POINTER")]
    if not labels or not pointers:
        raise ValueError(f"Could not read residue labels/pointers from {top_path}")
    n_atoms = count_prmtop_atoms(top_path)
    lig = set(int(i) for i in ligand_global_indices)
    residues: list[int] = []
    for ridx, start in enumerate(pointers):
        end = pointers[ridx + 1] if ridx + 1 < len(pointers) else n_atoms
        if any(start <= atom_idx < end for atom_idx in lig):
            residues.append(ridx)
    return residues


def patch_prmtop_ligand_residue_names(
    top_path: str | Path,
    ligand_global_indices: list[int],
    *,
    residue_name: str = LIGAND_RESIDUE_NAME,
    backup: bool = True,
) -> dict[str, Any]:
    """Patch AMBER topology residue labels overlapping ligand indices."""

    path = Path(top_path)
    text = _read_topology_text(path)
    lines = text.splitlines()
    labels = _parse_residue_labels(lines)
    if not labels:
        raise ValueError(f"Could not read RESIDUE_LABEL from {top_path}")
    ligand_residues = ligand_residue_indices_from_prmtop(path, ligand_global_indices)
    old_labels = {int(i): labels[int(i)] for i in ligand_residues}
    for ridx in ligand_residues:
        labels[int(ridx)] = residue_name

    out: list[str] = []
    active = False
    replaced = False
    for raw in lines:
        if raw.startswith("%FLAG "):
            if active and not replaced:
                out.extend(_format_residue_labels(labels))
                replaced = True
            active = raw.split(maxsplit=1)[1].strip() == "RESIDUE_LABEL"
            out.append(raw)
            continue
        if active:
            if raw.startswith("%FORMAT"):
                out.append(raw)
                continue
            if raw.startswith("%"):
                if not replaced:
                    out.extend(_format_residue_labels(labels))
                    replaced = True
                active = False
                out.append(raw)
                continue
            continue
        out.append(raw)
    if active and not replaced:
        out.extend(_format_residue_labels(labels))

    if backup and path.exists():
        backup_path = path.with_name(path.name + ".bak_ligand_identity")
        if not backup_path.exists():
            shutil.copy2(path, backup_path)
    _write_topology_text(path, "\n".join(out) + "\n")
    return {
        "patched_topology": str(path),
        "patched_residue_count": len(ligand_residues),
        "patched_residue_indices": [int(i) for i in ligand_residues],
        "old_residue_labels": {str(k): v for k, v in old_labels.items()},
        "new_residue_name": residue_name,
    }


def build_ligand_index_payload(
    *,
    pdb_id: str,
    total_atoms: int,
    ligand_atom_count: int,
    ligand_mol2: str | Path,
    topology: str | Path,
    index_base: int = 0,
) -> dict[str, Any]:
    """Create the ligand global-index sidecar payload."""

    if ligand_atom_count <= 0:
        raise ValueError(f"Invalid ligand atom count: {ligand_atom_count}")
    if ligand_atom_count > total_atoms:
        raise ValueError(
            f"Ligand atom count exceeds topology atom count: ligand={ligand_atom_count} total={total_atoms}"
        )
    start = int(total_atoms) - int(ligand_atom_count)
    indices = list(range(start, int(total_atoms)))
    if index_base == 1:
        stored = [i + 1 for i in indices]
    elif index_base == 0:
        stored = indices
    else:
        raise ValueError(f"Unsupported index_base={index_base}")
    return {
        "schema_version": 1,
        "pdb_id": pdb_id,
        "index_base": int(index_base),
        "selection": "explicit_contiguous_tail_from_tleap_combine",
        "combine_order": ["protein", "ligand"],
        "residue_name": LIGAND_RESIDUE_NAME,
        "topology": str(topology),
        "ligand_mol2": str(ligand_mol2),
        "total_atoms": int(total_atoms),
        "ligand_atom_count": int(ligand_atom_count),
        "ligand_global_indices": stored,
        "ligand_global_index_start": int(start + index_base),
        "ligand_global_index_stop_exclusive": int(total_atoms + index_base),
    }


def write_ligand_index_sidecar(payload: dict[str, Any], out_dir: str | Path) -> Path:
    path = Path(out_dir) / LIGAND_INDEX_SIDECAR
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def read_ligand_index_sidecar(topology_dir: str | Path, pdb_id: str) -> dict[str, Any] | None:
    for cid in (pdb_id.lower(), pdb_id.upper(), pdb_id):
        path = Path(topology_dir) / cid / LIGAND_INDEX_SIDECAR
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def indices_from_payload(payload: dict[str, Any]) -> list[int]:
    indices = [int(i) for i in payload.get("ligand_global_indices", [])]
    if int(payload.get("index_base", 0)) == 1:
        indices = [i - 1 for i in indices]
    return indices
