"""Read QM/MM source systems without modifying the wavefunction archive.

The neural model consumes the compact QM region and ORCA point-charge cloud,
whereas an SBDD receptor surface must be built from the full protein geometry.
This module joins those two views and preserves atom roles from the source CIF.
"""

from __future__ import annotations

import shlex
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from deepdft_dataset.orca_qmmm_manifest import build_orca_manifest
from qmmm_region import load_qmmm_manifest


_LIGAND_RESNAMES = {"MOL", "LIG", "UNL", "UNK", "DRG"}
_WATER_RESNAMES = {"HOH", "WAT", "SOL", "TIP3", "TIP3P"}


@dataclass(frozen=True)
class StructureAtoms:
    """Full QMMM structure atoms in the global ORCA coordinate order."""

    coords_angs: np.ndarray
    atomic_numbers: np.ndarray
    elements: np.ndarray
    group_pdb: np.ndarray
    residue_names: np.ndarray
    residue_ids: np.ndarray


@dataclass(frozen=True)
class SurfaceAtomSet:
    """Atoms that define one receptor SES plus the bound ligand reference."""

    receptor_coords_angs: np.ndarray
    receptor_z: np.ndarray
    receptor_elements: np.ndarray
    ligand_coords_angs: np.ndarray
    ligand_z: np.ndarray
    receptor_selection: str
    semantics: str
    # This records whether the ligand is part of the QM model, or is only a
    # frozen holo geometry used to select a protein-only surface patch.
    ligand_reference_source: str = "qm_model_ligand"


@dataclass(frozen=True)
class QMMMSystem:
    """Validated model inputs, source metadata, and full receptor geometry."""

    system_id: str
    source_dir: Path
    manifest: dict[str, Any]
    manifest_source: str
    qm_coords_angs: np.ndarray
    qm_z: np.ndarray
    fragment_mask: np.ndarray
    link_atom_mask: np.ndarray
    atom_role: np.ndarray
    mm_coords_angs: np.ndarray
    mm_charges_e: np.ndarray
    qm_charge: int
    multiplicity: int
    chk_path: Path | None
    full_structure: StructureAtoms
    qm_real_global_idx: np.ndarray

    @property
    def ligand_local_mask(self) -> np.ndarray:
        return (self.atom_role == 1) & (self.link_atom_mask == 0)

    @property
    def water_local_mask(self) -> np.ndarray:
        return (self.atom_role == 3) & (self.link_atom_mask == 0)

    def surface_atoms(self, receptor_selection: str = "protein_only") -> SurfaceAtomSet:
        """Return the explicit protein receptor SES atom set and ligand anchor.

        The production workflow has one receptor definition: full-structure
        protein ``ATOM`` records.  The holo ligand selects the patch but never
        becomes a neural-density or electrostatic source for a protein-only
        source calculation.
        """

        receptor_selection = str(receptor_selection).strip().lower()
        if receptor_selection != "protein_only":
            raise ValueError("production surface receptor_selection must be protein_only")
        full = self.full_structure
        receptor = np.char.upper(np.char.strip(full.group_pdb.astype(str))) == "ATOM"
        semantics = (
            "SES of protein atoms only; it represents intrinsic pocket geometry "
            "and is comparable across source wavefunctions."
        )
        ligand_global = self._ligand_global_indices()
        if ligand_global.size:
            if int(ligand_global.max()) >= len(full.coords_angs):
                raise ValueError(f"{self.system_id}: QM-ligand global index is outside full structure")
            ligand_coords = full.coords_angs[ligand_global]
            ligand_z = full.atomic_numbers[ligand_global]
            ligand_source = "qm_model_ligand"
        else:
            ligand_global = self._cif_holo_reference_ligand_indices()
            if ligand_global.size:
                ligand_coords = full.coords_angs[ligand_global]
                ligand_z = full.atomic_numbers[ligand_global]
                ligand_source = "cif_holo_reference_ligand"
                semantics += (
                    " The ligand-facing patch is selected with frozen holo-ligand "
                    "coordinates recovered from the full QMMM CIF; that ligand is "
                    "a geometry-only reference and is absent from the QM density and "
                    "MM point-charge sources."
                )
            else:
                ligand_coords = self.qm_coords_angs[self.ligand_local_mask]
                ligand_z = self.qm_z[self.ligand_local_mask]
                ligand_source = "qm_model_ligand_local_fallback"
        if ligand_coords.size == 0:
            raise ValueError(f"{self.system_id}: no ligand atoms available for patch selection")
        if not np.any(receptor):
            raise ValueError(f"{self.system_id}: source structure has no protein ATOM records")
        return SurfaceAtomSet(
            receptor_coords_angs=np.ascontiguousarray(full.coords_angs[receptor]),
            receptor_z=np.ascontiguousarray(full.atomic_numbers[receptor]),
            receptor_elements=np.ascontiguousarray(full.elements[receptor]),
            ligand_coords_angs=np.ascontiguousarray(ligand_coords),
            ligand_z=np.ascontiguousarray(ligand_z),
            receptor_selection=receptor_selection,
            semantics=semantics,
            ligand_reference_source=ligand_source,
        )

    def _ligand_global_indices(self) -> np.ndarray:
        roles = self.atom_role[self.link_atom_mask == 0]
        return self.qm_real_global_idx[roles == 1]

    def _cif_holo_reference_ligand_indices(self) -> np.ndarray:
        """Return one unambiguous ligand component from the full QMMM CIF.

        This is intentionally a *surface-anchor* fallback only.  A protein
        calculation has no QM ligand, so using these atoms to alter
        ``atom_role``, the neural input, or the MM point-charge cloud would
        silently turn the requested unbound-in-place state into a different
        Hamiltonian.
        """

        full = self.full_structure
        groups = np.char.upper(np.char.strip(full.group_pdb.astype(str)))
        resnames = np.char.upper(np.char.strip(full.residue_names.astype(str)))
        candidate = (groups == "HETATM") & np.isin(resnames, tuple(_LIGAND_RESNAMES))
        indices = np.flatnonzero(candidate).astype(np.int64)
        if not indices.size:
            return indices

        # A single named ligand component is safe to use automatically.  If
        # a CIF contains multiple ligand residue IDs, selecting their union
        # would change the scientific question; require an explicit selector
        # rather than guessing which molecule is the binding ligand.
        residue_ids = np.char.strip(full.residue_ids.astype(str))[indices]
        unusable = np.isin(residue_ids, ("", ".", "?"))
        if np.any(unusable):
            raise ValueError(
                f"{self.system_id}: CIF ligand reference lacks a residue identifier; "
                "supply an explicit ligand selector instead of guessing"
            )
        component_keys = {
            (str(name), str(residue_id))
            for name, residue_id in zip(resnames[indices], residue_ids)
        }
        if len(component_keys) != 1:
            formatted = ", ".join(f"{name}:{residue_id}" for name, residue_id in sorted(component_keys))
            raise ValueError(
                f"{self.system_id}: ambiguous CIF holo-ligand reference components "
                f"({formatted}); supply an explicit ligand selector"
            )
        return indices


def _normalise_element(raw: str) -> str:
    text = "".join(ch for ch in str(raw).strip() if ch.isalpha())
    if not text:
        return "C"
    return text[0].upper() + text[1:].lower()


def _parse_atom_site_cif(path: Path) -> StructureAtoms:
    """Parse the atom-site loop fields needed for receptor role selection."""

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for start, line in enumerate(lines):
        if line.strip().lower() != "loop_":
            continue
        i = start + 1
        headers: list[str] = []
        while i < len(lines) and lines[i].strip().startswith("_"):
            headers.append(lines[i].strip())
            i += 1
        if "_atom_site.Cartn_x" not in headers:
            continue
        h = {name: j for j, name in enumerate(headers)}
        required = (
            "_atom_site.type_symbol",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
        )
        if any(key not in h for key in required):
            continue

        rows: list[list[str]] = []
        while i < len(lines):
            raw = lines[i].strip()
            if not raw or raw.startswith("#") or raw.startswith("_") or raw.lower() == "loop_":
                break
            try:
                fields = shlex.split(raw)
            except ValueError:
                i += 1
                continue
            if len(fields) >= len(headers):
                rows.append(fields)
            i += 1
        if not rows:
            continue

        def column(name: str, default: str) -> np.ndarray:
            idx = h.get(name)
            if idx is None:
                return np.asarray([default] * len(rows), dtype="U8")
            return np.asarray([row[idx] for row in rows], dtype="U8")

        elements = np.asarray(
            [_normalise_element(value) for value in column("_atom_site.type_symbol", "C")],
            dtype="U3",
        )
        coords = np.asarray(
            [
                [
                    float(row[h["_atom_site.Cartn_x"]]),
                    float(row[h["_atom_site.Cartn_y"]]),
                    float(row[h["_atom_site.Cartn_z"]]),
                ]
                for row in rows
            ],
            dtype=np.float64,
        )
        # ``auth_seq_id`` is the most stable residue-component key in these
        # ORCA QMMM CIFs.  Some exporters only provide ``label_seq_id``; use
        # it as a deterministic fallback so ambiguity is still detectable.
        residue_ids = column("_atom_site.auth_seq_id", "")
        label_ids = column("_atom_site.label_seq_id", "")
        missing_residue_id = np.isin(np.char.strip(residue_ids), ("", ".", "?"))
        residue_ids[missing_residue_id] = label_ids[missing_residue_id]
        return StructureAtoms(
            coords_angs=coords,
            atomic_numbers=np.asarray([_element_to_z(e) for e in elements], dtype=np.int16),
            elements=elements,
            group_pdb=column("_atom_site.group_PDB", "ATOM"),
            residue_names=column("_atom_site.label_comp_id", "UNK"),
            residue_ids=residue_ids,
        )
    raise ValueError(f"{path}: no usable _atom_site loop")


def _parse_xyz_structure(path: Path) -> StructureAtoms:
    """Parse a full-structure XYZ when CIF atom-site annotations are absent.

    CASF protein source packages contain ``qmmm_region.json`` plus the ORCA
    ``xyzfile`` geometry, but not the CIF/chk artifacts used by the original
    exact-reference workflow.  The XYZ has the same global atom order as the
    QMMM selections, so it is sufficient for protein-only receptor SES
    geometry.  All atoms are marked as ``ATOM`` because the endpoint is a
    protein-only structure.
    """

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        raise ValueError(f"{path}: empty XYZ")
    try:
        expected = int(lines[0].strip().split()[0])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"{path}: first XYZ line must be an atom count") from exc
    rows = []
    for raw in lines[2:]:
        fields = raw.split()
        if len(fields) < 4:
            continue
        try:
            rows.append((fields[0], float(fields[1]), float(fields[2]), float(fields[3])))
        except ValueError:
            continue
    if len(rows) != expected:
        raise ValueError(f"{path}: header says {expected} atoms, parsed {len(rows)}")
    elements = np.asarray([_normalise_element(row[0]) for row in rows], dtype="U3")
    coords = np.asarray([[row[1], row[2], row[3]] for row in rows], dtype=np.float64)
    return StructureAtoms(
        coords_angs=coords,
        atomic_numbers=np.asarray([_element_to_z(e) for e in elements], dtype=np.int16),
        elements=elements,
        group_pdb=np.asarray(["ATOM"] * len(rows), dtype="U8"),
        residue_names=np.asarray(["PRO"] * len(rows), dtype="U8"),
        residue_ids=np.asarray([str(i) for i in range(len(rows))], dtype="U8"),
    )


def _element_to_z(element: str) -> int:
    # Importing PySCF here would make lightweight surface-only tools pay its
    # startup cost.  ASE already ships the complete periodic-table mapping.
    from ase.data import atomic_numbers

    try:
        return int(atomic_numbers[_normalise_element(element)])
    except KeyError as exc:
        raise ValueError(f"unsupported element symbol {element!r}") from exc


def _first_existing(candidates: Iterable[str | Path | None], source_dir: Path) -> Path:
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if not path.is_absolute():
            path = source_dir / path
        if path.exists():
            return path
    raise FileNotFoundError(f"{source_dir}: none of the required source files exists")


def _parse_orca_inp_charge_multiplicity(path: Path) -> tuple[int, int]:
    pattern = re.compile(r"^\s*\*\s+xyz(?:file)?\s+(-?\d+)\s+(\d+)\b", re.IGNORECASE)
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            match = pattern.match(raw)
            if match:
                return int(match.group(1)), int(match.group(2))
    raise ValueError(f"{path}: cannot find '* xyz[file] charge multiplicity' line")


def _infer_atom_roles(model: dict[str, Any]) -> np.ndarray:
    z = np.asarray(model["qm_model_z"], dtype=np.int16)
    link = np.asarray(model.get("link_atom_mask", np.zeros(len(z))), dtype=np.uint8)
    if "atom_role" in model:
        role = np.asarray(model["atom_role"], dtype=np.uint8)
    else:
        fragment = np.asarray(model.get("fragment_mask", np.ones(len(z))), dtype=np.uint8)
        role = np.zeros(len(z), dtype=np.uint8)
        role[(fragment == 0) & (link == 0)] = 1
        role[link != 0] = 2
        water = np.asarray(model.get("water_atom_mask", np.zeros(len(z))), dtype=np.uint8)
        role[(water != 0) & (link == 0)] = 3
    if role.shape != z.shape:
        raise ValueError("model_inputs.atom_role length does not match qm_model_z")
    return role


def load_qmmm_system(
    system_dir: str | Path,
    *,
    manifest_name: str = "qmmm_region.json",
    require_chk: bool = True,
) -> QMMMSystem:
    """Load a source system and reconstruct a missing manifest in memory only."""

    source_dir = Path(system_dir).expanduser().resolve()
    manifest_path = source_dir / manifest_name
    if not manifest_path.exists():
        candidates = sorted(source_dir.glob("*qmmm_region.json"))
        if len(candidates) == 1:
            manifest_path = candidates[0]
    if manifest_path.exists():
        manifest = load_qmmm_manifest(manifest_path)
        manifest_source = str(manifest_path)
    else:
        manifest = build_orca_manifest(
            source_dir,
            manifest_name=manifest_name,
            strict=True,
            rebuild=True,
            write_manifest=False,
        )
        manifest_source = "in_memory_from_raw_orca_files"

    model = manifest.get("model_inputs", {})
    required = (
        "qm_model_coords",
        "qm_model_z",
        "fragment_mask",
        "mm_point_coords",
        "mm_point_charges",
    )
    missing = [key for key in required if key not in model]
    if missing:
        raise KeyError(f"{source_dir.name}: manifest model_inputs missing {missing}")

    qm_coords = np.asarray(model["qm_model_coords"], dtype=np.float64).reshape((-1, 3))
    qm_z = np.asarray(model["qm_model_z"], dtype=np.int16).reshape((-1,))
    fragment = np.asarray(model["fragment_mask"], dtype=np.uint8).reshape((-1,))
    link = np.asarray(model.get("link_atom_mask", np.zeros(len(qm_z))), dtype=np.uint8)
    atom_role = _infer_atom_roles(model)
    mm_coords = np.asarray(model["mm_point_coords"], dtype=np.float64).reshape((-1, 3))
    mm_charges = np.asarray(model["mm_point_charges"], dtype=np.float64).reshape((-1,))
    if not (len(qm_coords) == len(qm_z) == len(fragment) == len(link) == len(atom_role)):
        raise ValueError(f"{source_dir.name}: inconsistent QM model input lengths")
    if len(mm_coords) != len(mm_charges):
        raise ValueError(f"{source_dir.name}: inconsistent MM point-charge lengths")

    source_files = manifest.get("source_files", {})
    try:
        cif_path = _first_existing(
            (
                source_files.get("qmmm_cif"),
                *sorted(source_dir.glob("*QMMM.cif")),
                *sorted(source_dir.glob("*.cif")),
            ),
            source_dir,
        )
        full = _parse_atom_site_cif(cif_path)
    except FileNotFoundError:
        xyz_path = _first_existing(
            (
                source_files.get("qmmm_xyz"),
                source_files.get("xyz"),
                *sorted(source_dir.glob("*QMMM.xyz")),
                *sorted(source_dir.glob("*.xyz")),
            ),
            source_dir,
        )
        full = _parse_xyz_structure(xyz_path)
    qdef = manifest.get("qmmm_definition", {})
    qm_global = np.asarray(qdef.get("qm_real_global_idx", []), dtype=np.int64)
    real_count = int(np.sum(link == 0))
    if len(qm_global) != real_count:
        raise ValueError(
            f"{source_dir.name}: {len(qm_global)} QM global indices but {real_count} real QM atoms"
        )
    if len(full.coords_angs) != int(manifest.get("validation", {}).get("total_atoms", len(full.coords_angs))):
        raise ValueError(f"{source_dir.name}: CIF atom count disagrees with manifest validation")
    mapped = full.coords_angs[qm_global]
    max_delta = float(
        np.max(np.linalg.norm(mapped - qm_coords[link == 0], axis=1))
    )
    if max_delta > 0.02:
        raise ValueError(
            f"{source_dir.name}: full/QM coordinate mapping differs by {max_delta:.4f} Å"
        )

    if require_chk:
        chk_path: Path | None = _first_existing(
            (source_files.get("chk"), *sorted(source_dir.glob("*.chk"))),
            source_dir,
        )
    else:
        try:
            chk_path = _first_existing(
                (source_files.get("chk"), *sorted(source_dir.glob("*.chk"))),
                source_dir,
            )
        except FileNotFoundError:
            chk_path = None
    orca_input = manifest.get("orca_input", {})
    charge = orca_input.get("charge")
    multiplicity = orca_input.get("multiplicity")
    if charge is None or multiplicity is None:
        inp_path = _first_existing(
            (
                source_files.get("inp"),
                source_files.get("orca_input"),
                *sorted(source_dir.glob("*.inp")),
            ),
            source_dir,
        )
        charge, multiplicity = _parse_orca_inp_charge_multiplicity(inp_path)

    return QMMMSystem(
        system_id=str(manifest.get("system_id", source_dir.name)),
        source_dir=source_dir,
        manifest=manifest,
        manifest_source=manifest_source,
        qm_coords_angs=qm_coords,
        qm_z=qm_z,
        fragment_mask=fragment,
        link_atom_mask=link,
        atom_role=atom_role,
        mm_coords_angs=mm_coords,
        mm_charges_e=mm_charges,
        qm_charge=int(charge),
        multiplicity=int(multiplicity),
        chk_path=chk_path,
        full_structure=full,
        qm_real_global_idx=qm_global,
    )
