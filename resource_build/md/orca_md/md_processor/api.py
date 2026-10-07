import h5py
import numpy as np
from pathlib import Path
import subprocess

import parmed as pmd

from . import tools
from .h5_to_pdb import process_hdf5_to_pdb


def _subset_indices_for_hdf5_layout(
    top_atoms: int,
    hdf5_atoms: int,
    molecule_starts: np.ndarray,
) -> np.ndarray | None:
    """Return the supported compact-fixture subset, or ``None``.

    Production Amber topologies and HDF5 coordinate frames normally have the
    same atom count and therefore need no subset.  The checked-in ``11GS``
    example deliberately stores two equivalent protein copies followed by a
    ligand, while its compact Amber topology contains one protein copy plus
    that ligand.  The HDF5 molecule-boundary table makes this layout explicit,
    so selecting the first copy and final ligand is deterministic and preserves
    their original atom order.

    The checks below are intentionally narrow.  A generic atom-count mismatch
    must still fail instead of silently dropping coordinates from user data.
    """

    if int(top_atoms) == int(hdf5_atoms):
        return None
    if len(molecule_starts) < 3 or int(molecule_starts[0]) != 0:
        return None

    first_copy_end = int(molecule_starts[1])
    ligand_start = int(molecule_starts[-1])
    if not (0 < first_copy_end < ligand_start < int(hdf5_atoms)):
        return None
    if first_copy_end + (int(hdf5_atoms) - ligand_start) != int(top_atoms):
        return None

    return np.concatenate(
        [
            np.arange(first_copy_end, dtype=np.int64),
            np.arange(ligand_start, int(hdf5_atoms), dtype=np.int64),
        ]
    )


def hdf5_atom_indices_for_topology(top_path, dataset_path, struct):
    """Match an HDF5 frame to an Amber topology by its atom count.

    Standard production data use identical atom order and return ``None``.
    The bundled MD example is the one documented compact exception: it stores
    two protein copies followed by ligand and is reduced to first-copy-plus-
    ligand using its HDF5 molecule boundaries.
    """

    top = pmd.load_file(str(top_path))
    top_atoms = int(len(top.atoms))
    with h5py.File(dataset_path, "r") as h5:
        group = h5[struct]
        n_atoms = int(group["trajectory_coordinates"].shape[1])
        begins = np.asarray(group["molecules_begin_atom_index"][:], dtype=np.int64)
    selected = _subset_indices_for_hdf5_layout(top_atoms, n_atoms, begins)
    if n_atoms == top_atoms or selected is not None:
        return selected
    raise ValueError(
        f"HDF5/topology atom-count mismatch for {struct}: HDF5={n_atoms}, topology={top_atoms}. "
        "Use matching production.top(.gz) and MD.hdf5 inputs."
    )


def dry_topology_for_hdf5(top_path, work_dir, dataset_path, struct):
    """Create a dry Amber topology when HDF5 coordinates omit solvent/ions.

    The supplied MD HDF5 stores the dry solute system, whereas the companion
    ``production.top.gz`` may still include explicit water and counterions.
    Deriving a matching dry topology here preserves the source atom order and
    avoids requiring users to maintain a second topology tree by hand.
    """

    top = pmd.load_file(str(top_path))
    with h5py.File(dataset_path, "r") as h5:
        group = h5[struct]
        h5_atoms = int(group["trajectory_coordinates"].shape[1])
        begins = np.asarray(group["molecules_begin_atom_index"][:], dtype=np.int64)
    if int(len(top.atoms)) == h5_atoms or _subset_indices_for_hdf5_layout(
        int(len(top.atoms)), h5_atoms, begins
    ) is not None:
        return Path(top_path)

    dry_path = Path(work_dir) / "production.dry.top"
    dry_topology = pmd.load_file(str(top_path))
    solvent_residue_names = {
        str(atom.residue.name).strip()
        for atom in dry_topology.atoms
        if str(atom.residue.name).strip().upper() in tools.solvent_names_upper
    }
    if solvent_residue_names:
        # cpptraj retains AMBER molecule-boundary flags that the later ligand
        # selector needs. ParmEd can strip the atoms correctly, but rewrites a
        # topology without those flags, so use the AmberTools executable that
        # is already a required release dependency for this conversion.
        solvent_mask = ":" + ",".join(sorted(solvent_residue_names))
        script_path = Path(work_dir) / "strip_to_hdf5_dry_topology.in"
        script_path.write_text(
            "\n".join(
                [
                    f"parm {Path(top_path).resolve()}",
                    f"parmstrip {solvent_mask}",
                    f"parmwrite out {dry_path.resolve()}",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        completed = subprocess.run(
            ["cpptraj", "-i", str(script_path)],
            cwd=work_dir,
            check=False,
            capture_output=True,
            text=True,
        )
        (Path(work_dir) / "strip_to_hdf5_dry_topology.log").write_text(
            completed.stdout + completed.stderr,
            encoding="utf-8",
        )
        if completed.returncode != 0 or not dry_path.exists():
            raise RuntimeError(
                "cpptraj could not create a dry topology for the HDF5 frame: "
                + (completed.stderr.strip() or completed.stdout.strip())
            )
        dry_topology = pmd.load_file(str(dry_path))
    else:
        # The source is already dry. Copy it rather than rewriting it so the
        # input retains all AMBER metadata used for molecule-boundary parsing.
        dry_path.write_bytes(Path(top_path).read_bytes())
    if int(len(dry_topology.atoms)) != h5_atoms and _subset_indices_for_hdf5_layout(
        int(len(dry_topology.atoms)), h5_atoms, begins
    ) is None:
        raise ValueError(
            f"HDF5/topology atom-count mismatch for {struct}: HDF5={h5_atoms}, "
            f"full topology={len(top.atoms)}, dry topology={len(dry_topology.atoms)}. "
            "Use matching production.top(.gz) and MD.hdf5 inputs."
        )
    return dry_path

def run_analysis_pipeline(
    input_dir,
    pdb_frame_id="SYSTEM_0",
    mapdir=None,
    datasetMD=None,
):
    """
    [接口函数] 执行完整的 MD 后处理管线。
    
    Args:
        input_dir (str): 包含 production.top.gz 和 production.rst 的目录路径
        pdb_id (str): 输出文件的前缀 ID
        water_cutoff (float): 液滴模型保留的水分子距离 (Angstrom)
        
    Returns:
        dict: 包含生成文件路径的字典
    """
    if mapdir is None or datasetMD is None:
        raise ValueError("mapdir and datasetMD are required; pass them from the project config or CLI")

    pdb_id = pdb_frame_id.split('_')[0]
    frame = int(pdb_frame_id.split('_')[1])
    work_dir = Path(input_dir).resolve()
    target_pdb_filename = pdb_id+'_'+str(frame)+'.pdb'
    # 1. 路径定义
    files = {
        "gz_top": work_dir / "production.top.gz",
        "top": work_dir / "production.top",
        "target_pdb": work_dir / target_pdb_filename,
    }

    print(f"\n=== 开始处理任务: {pdb_frame_id} ===")
    
    # 2. 准备拓扑
    if not files["top"].exists():
        tools.decompress_top(files["gz_top"], files["top"])

    matching_top = dry_topology_for_hdf5(files["top"], work_dir, datasetMD, pdb_id.upper())
    atom_indices = hdf5_atom_indices_for_topology(matching_top, datasetMD, pdb_id.upper())
    
    # 3. 获取相应的pdb文件作为坐标文件传入

    process_hdf5_to_pdb(
        struct=pdb_id.upper(),
        target_pdb_path=files["target_pdb"],
        datasetMD=datasetMD,
        frame=frame,
        mapdir=mapdir,
        atom_indices=atom_indices,
    )

    result_paths = tools.process_dry_system_and_export(
        top_file=matching_top,
        coord_file=files["target_pdb"],
        output_dir=work_dir,
        pdb_frame_id=pdb_frame_id
    )

    # 4. 在实际 dry/QMMM 拓扑上识别配体，确保 atom id 与后续切割、电荷文件一致
    ligand_selection = tools.find_ligand_selection(result_paths["prmtop"])
    print(f"[*] 识别配体: {ligand_selection.description}")
    print(f"[*] 配体 Amber mask: {ligand_selection.mask}")
    return (ligand_selection, result_paths)
