"""Build AMBER topology/restart files for prepared protein-ligand complexes."""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path

from pdbbind_prepare.ligand_identity import (
    LIGAND_INDEX_SIDECAR,
    build_ligand_index_payload,
    count_prmtop_atoms,
    write_ligand_index_sidecar,
)
from pdbbind_prepare.tools import run_command, write_command_log


def gzip_file(src: str | Path, dst: str | Path) -> None:
    with open(src, "rb") as f_in, gzip.open(dst, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def build_amber_complex(
    protein_pdb: str | Path,
    ligand_mol2: str | Path,
    ligand_frcmod: str | Path,
    work_dir: str | Path,
    *,
    output_prefix: str = "production",
    pdb_id: str | None = None,
    ligand_atom_count: int | None = None,
) -> dict:
    """Run tleap and write ``production.top`` plus ``production.rst``."""

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    top = work / f"{output_prefix}.top"
    rst = work / f"{output_prefix}.rst"
    top_gz = work / f"{output_prefix}.top.gz"
    leap_in = work / "tleap.in"

    leap_in.write_text(
        "\n".join(
            [
                "source leaprc.protein.ff14SB",
                "source leaprc.gaff2",
                f"loadamberparams {Path(ligand_frcmod)}",
                f"protein = loadpdb {Path(protein_pdb)}",
                f"ligand = loadmol2 {Path(ligand_mol2)}",
                "complex = combine {protein ligand}",
                "check complex",
                f"saveamberparm complex {top} {rst}",
                "quit",
                "",
            ]
        ),
        encoding="utf-8",
    )
    result = run_command(["tleap", "-f", str(leap_in)], cwd=work, check=True)
    write_command_log(result, work / "tleap.log")
    gzip_file(top, top_gz)
    ligand_index_payload = None
    ligand_index_sidecar = None
    if ligand_atom_count is not None:
        total_atoms = count_prmtop_atoms(top)
        ligand_index_payload = build_ligand_index_payload(
            pdb_id=str(pdb_id or work.name),
            total_atoms=total_atoms,
            ligand_atom_count=int(ligand_atom_count),
            ligand_mol2=ligand_mol2,
            topology=top_gz,
        )
        ligand_index_sidecar = write_ligand_index_sidecar(ligand_index_payload, work)

    report = {
        "tleap_in": str(leap_in),
        "topology": str(top),
        "topology_gz": str(top_gz),
        "restart": str(rst),
        "tleap_returncode": result.returncode,
    }
    if ligand_index_payload is not None:
        report["ligand_index_sidecar"] = str(ligand_index_sidecar or (work / LIGAND_INDEX_SIDECAR))
        report["ligand_indices"] = ligand_index_payload
    return report
