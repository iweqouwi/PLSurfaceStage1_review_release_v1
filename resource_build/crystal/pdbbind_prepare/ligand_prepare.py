"""Ligand GAFF2 preparation with fast approximate charges."""

from __future__ import annotations

import shutil
from pathlib import Path

from pdbbind_prepare.ligand_identity import normalize_ligand_mol2_substructure
from pdbbind_prepare.tools import run_command, write_command_log


def infer_formal_charge(ligand_file: str | Path) -> int:
    """Infer ligand formal charge from RDKit, falling back to neutral."""

    try:
        from rdkit import Chem  # type: ignore
    except Exception:
        return 0

    path = str(ligand_file)
    suffix = Path(path).suffix.lower()
    mol = None
    if suffix == ".sdf":
        supplier = Chem.SDMolSupplier(path, removeHs=False, sanitize=True)
        mol = next((m for m in supplier if m is not None), None)
    elif suffix == ".mol2":
        mol = Chem.MolFromMol2File(path, removeHs=False, sanitize=True)
    if mol is None:
        return 0
    return int(sum(atom.GetFormalCharge() for atom in mol.GetAtoms()))


def charge_candidates(charge: int) -> list[int]:
    """Return accepted net-charge candidates.

    The net charge is a chemical label, not an antechamber convergence
    parameter.  Keep this helper intentionally exact so callers do not
    silently relabel ligands by trying nearby integer charges.
    """

    return [int(charge)]


def prepare_ligand(
    ligand_file: str | Path,
    work_dir: str | Path,
    *,
    net_charge: int | None = None,
    charge_method: str = "bcc",
) -> dict:
    """Generate GAFF2 ligand mol2/frcmod using AmberTools.

    ``charge_method`` defaults to AM1-BCC (``bcc``), the standard GAFF/GAFF2
    ligand charge workflow for production preparation.
    """

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    ligand_path = Path(ligand_file)
    charge = infer_formal_charge(ligand_path) if net_charge is None else int(net_charge)
    out_mol2 = work / "ligand.gaff2.mol2"
    frcmod = work / "ligand.frcmod"
    for stale in (out_mol2, frcmod):
        if stale.exists():
            stale.unlink()

    method_candidates = [str(charge_method)]
    failures: list[str] = []
    antechamber = None
    used_charge = charge
    used_method = str(charge_method)
    attempt_no = 0
    for method in method_candidates:
        for candidate_charge in charge_candidates(charge):
            attempt_no += 1
            attempt_dir = work / f"antechamber_attempt_{attempt_no:02d}_{method}_q{candidate_charge:+d}"
            attempt_dir.mkdir(parents=True, exist_ok=True)
            result = run_command(
                [
                    "antechamber",
                    "-i",
                    str(ligand_path),
                    "-fi",
                    ligand_path.suffix.lower().lstrip("."),
                    "-o",
                    str(out_mol2),
                    "-fo",
                    "mol2",
                    "-at",
                    "gaff2",
                    "-c",
                    method,
                    "-nc",
                    str(candidate_charge),
                    "-s",
                    "2",
                ],
                cwd=attempt_dir,
                check=False,
            )
            write_command_log(result, attempt_dir / "antechamber.log")
            if result.ok and out_mol2.exists():
                antechamber = result
                used_charge = candidate_charge
                used_method = method
                shutil.copy2(attempt_dir / "antechamber.log", work / "antechamber.log")
                break
            failures.append(
                f"method={method} charge={candidate_charge} rc={result.returncode}\n"
                f"stdout:\n{result.stdout[-2000:]}\nstderr:\n{result.stderr[-2000:]}"
            )
            if out_mol2.exists():
                out_mol2.unlink()
        if antechamber is not None:
            break
    if antechamber is None:
        raise RuntimeError(
            "All antechamber ligand charge attempts failed for "
            f"{ligand_path}; initial_charge={charge}\n" + "\n\n".join(failures)
        )
    mol2_identity = normalize_ligand_mol2_substructure(out_mol2)

    parmchk = run_command(
        [
            "parmchk2",
            "-i",
            str(out_mol2),
            "-f",
            "mol2",
            "-o",
            str(frcmod),
            "-s",
            "gaff2",
        ],
        cwd=work,
        check=True,
    )
    write_command_log(parmchk, work / "parmchk2.log")

    return {
        "input": str(ligand_path),
        "gaff2_mol2": str(out_mol2),
        "frcmod": str(frcmod),
        "net_charge": used_charge,
        "charge_method": used_method,
        "initial_net_charge": charge,
        "requested_charge_method": str(charge_method),
        "antechamber_attempts": attempt_no,
        "identity": mol2_identity,
        "mol2_atom_count": int(mol2_identity["mol2_atom_count"]),
        "antechamber_returncode": antechamber.returncode,
        "parmchk2_returncode": parmchk.returncode,
    }
