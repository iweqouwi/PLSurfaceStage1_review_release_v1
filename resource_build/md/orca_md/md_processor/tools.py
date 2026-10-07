import os
import gzip
import shutil
import subprocess
import csv
import numpy as np
import parmed as pmd
from pathlib import Path
from scipy.spatial.distance import cdist
# 引入周期表用于将原子序数转为元素符号 (ORCA必须使用标准元素符号)
from parmed.periodic_table import Element
from ligand_selection import LigandSelection, format_atom_mask, ligand_mask

# 2. 定义溶剂名称 (用于最后提取干复合物) => 包括传统PDB和AMBER/CHARMM力场初始化后的PDB文件中的名称(全部防住)
solvent_names = {
    'WAT', 'HOH', 'TIP3', 'TIP4P', 'SOL',              # 水
    'NA', 'NA+', 'Na+', 'CL', 'CL-', 'Cl-',            # 常见盐
    'SOD', 'CLA', 'CAL'                                # Charmm/Amber 其他命名
}
# ParmEd residue matching is case-sensitive, whereas Amber topologies seen in
# this workflow use mixed capitalization for common ions.  Normalize the
# release-wide solvent/ion vocabulary once before using it in Amber masks.
solvent_names_upper = {name.upper() for name in solvent_names}
# 常用非配体残基
standard_residues = {
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
    'HID', 'HIE', 'HIP', 'CYX', 'CYM', 'ASH', 'GLH', 'LYN', 'ARN', # Amber variants
    'ACE', 'NME', 'NHE', # Caps
    'WAT', 'HOH', 'TIP3', 'TP3', 'TIP4P', 'T4P', # Water
    'NA', 'CL', 'K', 'MG', 'CA', 'ZN', 'LI', 'CS', 'RB', 'IB', # Ions
    'CIO', 'IB', 'K+', 'NA+', 'CL-', 'MG2+', 'CA2+' # Common Ion variants
}

aa_residues = {
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
    'HID', 'HIE', 'HIP', 'CYX', 'CYM', 'ASH', 'GLH', 'LYN', 'ARN',
    'ACE', 'NME', 'NHE'
}

nucleic_residues = {
    'A', 'C', 'G', 'U', 'DA', 'DC', 'DG', 'DT', 'DI',
    'RA', 'RC', 'RG', 'RU'
}

ion_names = {
    'NA', 'NA+', 'Na+', 'SOD', 'K', 'K+', 'CL', 'CL-', 'Cl-', 'CLA',
    'MG', 'MG2+', 'CA', 'CA2+', 'CAL', 'ZN', 'MN', 'FE', 'CU', 'CO',
    'CD', 'NI', 'LI', 'CS', 'RB', 'BR', 'IOD', 'F'
}

preferred_ligand_resnames = {'MOL', 'LIG', 'UNK'}

# --- 基础辅助 ---

def decompress_top(gz_path, top_path):
    """解压拓扑文件"""
    gz_path = Path(gz_path)
    top_path = Path(top_path)
    if not top_path.exists():
        if not gz_path.exists():
            raise FileNotFoundError(f"找不到拓扑文件: {gz_path}")
        print(f"[*] 正在解压: {gz_path.name}")
        with gzip.open(gz_path, 'rb') as f_in, open(top_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
    return top_path

def get_amber_formal_charge(atom):
    """计算形式电荷 (硬编码逻辑)"""
    resn = atom.residue.name.upper()
    name = atom.name.upper()
    
    # C-末端 / 酸性侧链
    if name == 'OXT': return -1
    if resn == 'ASP' and name == 'OD2': return -1
    if resn == 'GLU' and name == 'OE2': return -1
    if resn == 'CYM' and name == 'SG': return -1 
    if resn == 'CYX' and name == 'SG': return 0 
    
    # 碱性侧链
    if resn in ('LYS', 'ARG', 'HIP') and name in ('NZ', 'NH2', 'ND1'): return 1
    
    # [新增] N-末端处理 (NH3+)
    # 逻辑：如果是骨架 N 原子，且该残基包含原子 H3 (AMBER标准N端会有H1, H2, H3)，则判定为 +1
    if name == 'N':
        # 获取同一残基内所有原子的名称集合
        sibling_names = {a.name.upper() for a in atom.residue.atoms}
        # 如果存在 H3，说明是质子化的 N-末端 (NH3 或 Proline NH2+)
        if 'H3' in sibling_names:
            return 1

    return 0

def _read_prmtop_flags(top_file, wanted):
    data = {name: [] for name in wanted}
    current = None
    opener = gzip.open if str(top_file).endswith(".gz") else open
    with opener(top_file, "rt", encoding="ascii", errors="replace") as fh:
        for line in fh:
            if line.startswith("%FLAG"):
                parts = line.split(None, 1)
                name = parts[1].strip() if len(parts) > 1 else ""
                current = name if name in wanted else None
                continue
            if line.startswith("%FORMAT"):
                continue
            if current:
                data[current].append(line)
    return data


def _parse_int_flag(lines):
    values = []
    for line in lines:
        values.extend(int(value) for value in line.split())
    return values


def _classify_ligand_molecule(residue_names):
    names = {name.upper().strip() for name in residue_names}
    if not names:
        return "empty"
    if names <= solvent_names:
        return "solvent"
    if names <= ion_names:
        return "ion"
    if names & preferred_ligand_resnames:
        return "preferred_ligand"
    if names <= aa_residues:
        return "peptide_like"
    if names <= nucleic_residues:
        return "nucleic_like"
    if names <= (aa_residues | nucleic_residues):
        return "mixed_biopolymer"
    return "other_ligand"


def _residues_for_atom_range(struct, atom_start, atom_end):
    residues = []
    seen = set()
    for atom in struct.atoms[atom_start - 1:atom_end]:
        residue = atom.residue
        key = id(residue)
        if key not in seen:
            residues.append(residue)
            seen.add(key)
    return residues


def _molecule_summary(mol_index, residues, atom_start, atom_end):
    names = [res.name.upper().strip() for res in residues]
    atom_ids = list(range(atom_start, atom_end + 1))
    residue_labels = tuple(f"{res.name}{res.number}" for res in residues)
    return {
        "index": mol_index,
        "atom_start": atom_start,
        "atom_end": atom_end,
        "atom_ids": atom_ids,
        "residues": residues,
        "residue_count": len(residues),
        "residue_names": names,
        "residue_labels": residue_labels,
        "kind": _classify_ligand_molecule(names),
    }


def _select_ligand_molecules(molecules, max_polymer_ligand_residues=50):
    nontrivial = [
        mol for mol in molecules
        if mol["kind"] not in {"empty", "solvent", "ion"}
    ]
    if not nontrivial:
        return []

    preferred = [mol for mol in nontrivial if mol["kind"] == "preferred_ligand"]
    if preferred:
        return preferred

    other_ligands = [mol for mol in nontrivial if mol["kind"] == "other_ligand"]
    if other_ligands:
        return other_ligands

    polymer_like = [
        mol for mol in nontrivial
        if mol["kind"] in {"peptide_like", "nucleic_like", "mixed_biopolymer"}
    ]
    if not polymer_like:
        return []

    terminal = polymer_like[-1]
    if terminal["residue_count"] > max_polymer_ligand_residues:
        return []

    terminal_sequence = tuple(terminal["residue_names"])
    terminal_kind = terminal["kind"]
    return [
        mol for mol in polymer_like
        if mol["kind"] == terminal_kind
        and tuple(mol["residue_names"]) == terminal_sequence
    ]


def find_ligand_selection(top_file, max_polymer_ligand_residues=50):
    """Identify ligand atoms by Amber molecule boundaries, including peptide ligands."""
    struct = pmd.load_file(str(top_file))
    flags = _read_prmtop_flags(
        top_file,
        {"ATOMS_PER_MOLECULE", "SOLVENT_POINTERS"}
    )
    atoms_per_molecule = _parse_int_flag(flags["ATOMS_PER_MOLECULE"])
    solvent_pointers = _parse_int_flag(flags["SOLVENT_POINTERS"])

    if not atoms_per_molecule:
        raise ValueError(f"在 {top_file} 中无法读取 ATOMS_PER_MOLECULE，不能可靠识别配体。")

    first_solvent_molecule = solvent_pointers[2] if len(solvent_pointers) >= 3 else 0
    solute_molecule_count = first_solvent_molecule - 1 if first_solvent_molecule > 0 else len(atoms_per_molecule)

    molecules = []
    atom_start = 1
    for mol_index, atom_count in enumerate(atoms_per_molecule, start=1):
        atom_end = atom_start + atom_count - 1
        if mol_index <= solute_molecule_count:
            residues = _residues_for_atom_range(struct, atom_start, atom_end)
            molecules.append(_molecule_summary(mol_index, residues, atom_start, atom_end))
        atom_start = atom_end + 1

    selected = _select_ligand_molecules(
        molecules,
        max_polymer_ligand_residues=max_polymer_ligand_residues
    )
    if not selected:
        raise ValueError(f"在 {top_file} 中未发现任何潜在的配体 molecule！")

    atom_ids = []
    residue_names = []
    residue_labels = []
    molecule_indices = []
    kinds = set()
    for mol in selected:
        atom_ids.extend(mol["atom_ids"])
        residue_names.extend(mol["residue_names"])
        residue_labels.extend(mol["residue_labels"])
        molecule_indices.append(mol["index"])
        kinds.add(mol["kind"])

    unique_names = tuple(dict.fromkeys(residue_names))
    unique_labels = tuple(dict.fromkeys(residue_labels))
    mask = format_atom_mask(atom_ids)

    if len(unique_labels) <= 8:
        label_text = ",".join(unique_labels)
    else:
        label_text = ",".join(unique_labels[:8]) + f"...(+{len(unique_labels) - 8})"

    description = (
        f"{'/'.join(sorted(kinds))}: molecules={','.join(map(str, molecule_indices))}; "
        f"residues={label_text}; atoms={len(set(atom_ids))}"
    )

    return LigandSelection(
        mask=mask,
        atom_ids=tuple(sorted(set(atom_ids))),
        residue_names=unique_names,
        residue_labels=unique_labels,
        description=description,
        selection_type="/".join(sorted(kinds)),
    )


def find_ligand_resname(top_file):
    """Backward-compatible ligand label helper."""
    selection = find_ligand_selection(top_file)
    if len(selection.residue_names) == 1:
        return selection.residue_names[0]
    return selection.description

# --- 外部程序调用 (Sander/Cpptraj) ---

def run_cmd(cmd_list, cwd, desc):
    """通用命令执行器"""
    try:
        subprocess.run(
            cmd_list, check=True, cwd=cwd, 
            capture_output=True, text=True
        )
    except subprocess.CalledProcessError as e:
        error_msg = f"{desc} 失败 (Code {e.returncode})\nSTDERR: {e.stderr}"
        raise RuntimeError(error_msg)

def run_sander_optimization(top_file, input_coord, output_coord, n_threads=1):
    """执行 MD 优化流程"""
    top_file = Path(top_file).resolve()
    work_dir = Path(output_coord).parent
    prefix = Path(output_coord).stem
    
    exe = ["mpirun", "-np", str(n_threads), "sander.MPI"] if n_threads > 1 else ["sander"]
    
    # 简化的三步流程配置
    steps = [
        ("min1", output_coord.with_name(f"{prefix}_step1.rst"), 
         "&cntrl imin=1, maxcyc=100, ncyc=10, ntb=1, cut=10.0, ntpr=5, /"),
        ("quench", output_coord.with_name(f"{prefix}_step2.rst"), 
         "&cntrl imin=0, nstlim=1000, dt=0.002, ntx=1, irest=0, ntt=3, temp0=100.0, tempi=100.0, ntb=1, cut=10.0, /"),
        ("min2", output_coord, # 最后一步直接输出到目标文件
         "&cntrl imin=1, maxcyc=100, ncyc=10, drms=0.1, ntb=1, cut=10.0, /")
    ]
    
    curr_c = input_coord
    print(f"[*] 启动 Sander 优化 ({n_threads} 线程)...")
    
    for name, out_rst, content in steps:
        in_file = work_dir / f"sander_{name}.in"
        with open(in_file, 'w') as f: f.write(f"Step {name}\n{content}")
        
        cmd = exe + ["-O", "-i", str(in_file), "-p", str(top_file), "-c", str(curr_c), "-r", str(out_rst)]
        run_cmd(cmd, work_dir, f"Sander-{name}")
        curr_c = out_rst # 更新下一轮输入
        in_file.unlink() # 清理

def run_cpptraj_center(top_file, traj_file, output_file, ligand_resname):
    """Cpptraj 居中处理"""
    work_dir = Path(output_file).parent
    in_file = work_dir / "center.in"
    
    # 自动判断输出格式
    ext = Path(output_file).suffix
    fmt = "restart" if ext in ['.rst', '.nc'] else "pdb"
    
    center_mask = ligand_mask(ligand_resname)
    content = f"""
    parm {top_file}
    trajin {traj_file}
    center {center_mask} origin mass
    image origin center
    trajout {output_file} {fmt}
    run
    """
    with open(in_file, 'w') as f: f.write(content)
    run_cmd(["cpptraj", "-i", str(in_file)], work_dir, "Cpptraj-Center")
    in_file.unlink()

def _get_clean_element_symbol(atom):
    """
    辅助函数：根据原子序数或名称返回标准的元素符号。
    解决 AMBER 原子名 (CA, OW, HA) 在 ORCA 中识别错误的问题。
    """
    if atom.atomic_number > 0:
        # 优先使用原子序数: 6 -> C, 20 -> Ca
        return Element[atom.atomic_number]
    else:
        # 回退策略：从名字中去数字
        raw = ''.join(c for c in atom.name if not c.isdigit())
        # 手动修正典型 AMBER 命名
        if raw.upper() == "CA": return "C"  # Alpha Carbon -> Carbon
        if raw.upper() == "CB": return "C"
        if raw.upper() == "OW": return "O"  # Water Oxygen -> Oxygen
        if raw.upper() == "OH": return "O"
        if raw.upper() == "MW": return "H"  # Water dummy mass -> Hydrogen (or skip)
        return raw


def process_dry_system_and_export(top_file, coord_file, output_dir, pdb_frame_id):
    """
    核心逻辑：
    1. 使用 ParmEd 读取原始拓扑 (含水)
    2. 使用 ParmEd 根据 solvent_names 剔除溶剂并保存新拓扑
    3. 使用 ParMed 赋值不含水的坐标
    4. 导出所有格式 (全部为 Dry 状态)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 文件路径定义
    csv_path = output_dir / "dataframe.csv"
    droplet_MM_top_path = output_dir / f"{pdb_frame_id}_QMMM.prmtop"
    droplet_MM_cif_path = output_dir / f"{pdb_frame_id}_QMMM.cif"
    droplet_MM_xyz_path = output_dir / f"{pdb_frame_id}_QMMM.xyz"
    
    print(f"[*] 正在处理数据: {pdb_frame_id} (去除溶剂模式)")
    
    # ParmEd is already required for topology/coordinate writing elsewhere in
    # the workflow.  Using it here avoids making the core preprocessing path
    # depend on a separate pytraj build that is difficult to reproduce on a
    # fresh Python 3.10 environment.
    print(f"    -> [ParmEd] 加载原始拓扑: {top_file}")
    dry_struct = pmd.load_file(str(top_file))
    solvent_selection = [
        int(str(atom.residue.name).strip().upper() in solvent_names_upper)
        for atom in dry_struct.atoms
    ]
    if any(solvent_selection):
        print("    -> [ParmEd] 正在按残基名剔除溶剂和常见离子。")
        # Boolean selections avoid Amber-mask edge cases for charged residue
        # labels such as ``Na+`` and preserve original atom ordering.
        dry_struct.strip(solvent_selection)
    else:
        print("    -> [ParmEd] 输入拓扑已无溶剂/常见离子，跳过 strip。")

    # Saving before coordinate assignment preserves the AMBER topology terms;
    # the coordinate-bearing formats are written after the HDF5 frame is read.
    print(f"    -> [ParmEd] 保存干复合物拓扑: {droplet_MM_top_path}")
    dry_struct.save(str(droplet_MM_top_path), overwrite=True)
    
    print(f"    -> 剔除溶剂后原子数: {len(dry_struct.atoms)}")

    # 5. 加载不含水的坐标并赋值
    print(f"    -> 加载坐标: {coord_file}")
    traj = pmd.load_file(str(coord_file))
    
    # 校验原子数量是否匹配
    if len(dry_struct.atoms) != len(traj.atoms):
        raise ValueError(f"原子数不匹配错误! \n"
                         f"剔除溶剂后的拓扑原子数: {len(dry_struct.atoms)}\n"
                         f"输入的PDB坐标原子数: {len(traj.atoms)}\n"
                         f"请检查 solvent_names 列表是否覆盖了拓扑中所有的溶剂类型。")
    
    # 修复 PDB 格式坐标赋值问题 (保留您提供的逻辑)
    if hasattr(traj, 'coordinates'):
        coords = traj.coordinates
        # 检查是否为单一结构 (N, 3) 还是轨迹列表 (Frames, N, 3)
        if isinstance(coords, list) or (isinstance(coords, np.ndarray) and len(coords.shape) == 3):
            # 如果是轨迹/列表，取第一帧
            dry_struct.coordinates = coords[0]
            print("    -> 检测到多帧/轨迹格式，取第0帧坐标。")
        else:
            # 如果是 PDB 读取的 Structure，直接赋值
            dry_struct.coordinates = coords
            print("    -> 检测到单帧/PDB格式，直接赋值坐标。")
    else:
         raise ValueError(f"无法从 {coord_file} 中读取 coordinates 属性")

    # 6. 写入 CSV (同时清洗 Element 列)
    print(f"[*] 写入 CSV: {csv_path}")
    headers = ["CX_PDB_ID", "PDB_AT", "PDB_RES", "X", "Y", "Z", "q", "FORMAL_Q", "ELEMENT"]
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i, atom in enumerate(dry_struct.atoms):
            # 假设外部有 _get_clean_element_symbol 和 get_amber_formal_charge 函数
            elem_symbol = _get_clean_element_symbol(atom)
            formal_q = get_amber_formal_charge(atom)
            writer.writerow([
                i + 1, atom.name, f"{atom.residue.name}{atom.residue.number}",
                f"{atom.xx:.3f}", f"{atom.xy:.3f}", f"{atom.xz:.3f}",
                f"{atom.charge:.4f}", formal_q, elem_symbol
            ])
            
    # 7. 生成 ORCA 专用的 XYZ 文件
    print(f"[*] 写入 ORCA XYZ: {droplet_MM_xyz_path}")
    n_atoms = len(dry_struct.atoms)
    with open(droplet_MM_xyz_path, 'w', encoding='utf-8') as f_xyz:
        f_xyz.write(f"{n_atoms}\n")
        f_xyz.write(f"Generated by Dry Script: {pdb_frame_id} (Implicit Solvent Ready)\n")
        
        for atom in dry_struct.atoms:
            elem_symbol = _get_clean_element_symbol(atom)
            # ORCA XYZ 格式: Element X Y Z
            f_xyz.write(f"{elem_symbol: <4} {atom.xx:12.6f} {atom.xy:12.6f} {atom.xz:12.6f}\n")

    # 8. 保存 CIF (Top已经在第3步保存过了)
    print("[*] 保存干复合物结构 (CIF)...")
    # 注意：prmtop已经在上面通过pt_top.save保存了，这里只需要保存cif
    # 如果 parmed 修改了坐标，这里保存 cif 会包含正确的坐标
    dry_struct.save(str(droplet_MM_cif_path), overwrite=True)
    
    # 为了保险起见，如果 parmed 加载后有任何属性变动，也可以重新保存一遍 prmtop
    # dry_struct.save(str(droplet_MM_top_path), overwrite=True)
    
    print(f"[+] 处理完成。最终保留原子数: {len(dry_struct.atoms)}")
    return {
        "csv": str(csv_path),
        "prmtop": str(droplet_MM_top_path),
        "cif": str(droplet_MM_cif_path),
        "xyz": str(droplet_MM_xyz_path), 
    }
