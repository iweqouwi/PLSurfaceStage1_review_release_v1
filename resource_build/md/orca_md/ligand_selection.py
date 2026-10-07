from dataclasses import dataclass
from typing import Iterable, List, Sequence, Set, Union


@dataclass(frozen=True)
class LigandSelection:
    """Concrete ligand selection shared across topology, cutting, and charge steps."""

    mask: str
    atom_ids: tuple
    residue_names: tuple
    residue_labels: tuple
    description: str
    selection_type: str = "auto"

    def __str__(self) -> str:
        return self.description or self.mask


LigandLike = Union[LigandSelection, str, Sequence[int]]


def format_atom_mask(atom_ids: Iterable[int]) -> str:
    ids = sorted(set(int(atom_id) for atom_id in atom_ids))
    if not ids:
        return ""

    ranges = []
    start = prev = ids[0]
    for atom_id in ids[1:]:
        if atom_id == prev + 1:
            prev = atom_id
            continue
        ranges.append((start, prev))
        start = prev = atom_id
    ranges.append((start, prev))

    return "@" + ",".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)


def parse_atom_mask(mask: str) -> List[int]:
    mask = str(mask).strip()
    if not mask.startswith("@"):
        return []

    ids = []
    for part in mask[1:].split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            ids.extend(range(int(start), int(end) + 1))
        else:
            ids.append(int(part))
    return sorted(set(ids))


def ligand_mask(ligand: LigandLike) -> str:
    if isinstance(ligand, LigandSelection):
        return ligand.mask
    if isinstance(ligand, str):
        value = ligand.strip()
        if value.startswith("@") or value.startswith(":"):
            return value
        return f":{value}"
    return format_atom_mask(ligand)


def ligand_atom_ids(ligand: LigandLike) -> List[int]:
    if isinstance(ligand, LigandSelection):
        return list(ligand.atom_ids)
    if isinstance(ligand, str):
        return parse_atom_mask(ligand)
    return sorted(set(int(atom_id) for atom_id in ligand))


def ligand_description(ligand: LigandLike) -> str:
    if isinstance(ligand, LigandSelection):
        return ligand.description
    return str(ligand)


def dataframe_ligand_indices(df, ligand: LigandLike) -> List[int]:
    atom_ids = set(ligand_atom_ids(ligand))
    if atom_ids:
        return [int(idx) for idx in df.index if int(idx) in atom_ids]

    if isinstance(ligand, str):
        name = ligand.strip().lstrip(":")
        if name and not name.startswith("@") and "PDB_RES" in df.columns:
            return [
                int(idx)
                for idx, value in df["PDB_RES"].items()
                if name in str(value)
            ]

    return []


def atom_id_set(values: Iterable[int]) -> Set[int]:
    return {int(value) for value in values}
