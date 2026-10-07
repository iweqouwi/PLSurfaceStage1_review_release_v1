"""Protein structure repair for PDBbind complexes."""

from __future__ import annotations

from pathlib import Path

from pdbbind_prepare.tools import run_command, write_command_log


def prepare_protein(
    protein_pdb: str | Path,
    work_dir: str | Path,
    *,
    ph: float = 7.4,
    add_missing_residues: bool = False,
) -> dict:
    """Repair a protein PDB and produce an AMBER-friendly PDB.

    PDBFixer/OpenMM handles missing heavy atoms and hydrogens. Missing residues
    are intentionally disabled by default because rebuilding unresolved pocket
    loops can move the binding-site model farther from the deposited complex.
    """

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    raw_fixed = work / "protein_pdbfixer.pdb"
    amber_pdb = work / "protein_amber.pdb"

    try:
        from pdbfixer import PDBFixer  # type: ignore
        from openmm.app import PDBFile  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("PDBFixer/OpenMM are required in the active environment") from exc

    fixer = PDBFixer(filename=str(protein_pdb))
    fixer.findMissingResidues()
    missing_residues = {
        f"{chain_index}:{residue_index}": [
            str(getattr(residue, "name", residue)) for residue in residues
        ]
        for (chain_index, residue_index), residues in fixer.missingResidues.items()
    }
    if not add_missing_residues:
        fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    nonstandard = [
        (str(res.name), str(replacement)) for res, replacement in fixer.nonstandardResidues
    ]
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    missing_atoms = {
        str(residue): [atom.name for atom in atoms]
        for residue, atoms in fixer.missingAtoms.items()
    }
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(pH=float(ph))
    with open(raw_fixed, "w", encoding="utf-8") as f:
        PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)

    result = run_command(
        [
            "pdb4amber",
            "-i",
            str(raw_fixed),
            "-o",
            str(amber_pdb),
            "-y",
        ],
        cwd=work,
        check=True,
    )
    write_command_log(result, work / "pdb4amber.log")

    return {
        "input": str(protein_pdb),
        "pdbfixer_pdb": str(raw_fixed),
        "amber_pdb": str(amber_pdb),
        "ph": float(ph),
        "add_missing_residues": bool(add_missing_residues),
        "missing_residues": missing_residues,
        "nonstandard_residues": nonstandard,
        "missing_atoms": missing_atoms,
        "pdb4amber_returncode": result.returncode,
    }
