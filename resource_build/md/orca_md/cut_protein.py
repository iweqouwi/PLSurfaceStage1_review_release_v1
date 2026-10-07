import parmed as pmd
import hashlib
import json
import os
import csv
from typing import List
import numpy as np
from parmed.periodic_table import Element
from ligand_selection import LigandLike, ligand_description, ligand_mask


METAL_ELEMENTS = {
    'LI', 'BE', 'NA', 'MG', 'AL', 'K', 'CA', 'SC', 'TI', 'V', 'CR', 'MN',
    'FE', 'CO', 'NI', 'CU', 'ZN', 'GA', 'RB', 'SR', 'Y', 'ZR', 'NB', 'MO',
    'TC', 'RU', 'RH', 'PD', 'AG', 'CD', 'IN', 'SN', 'CS', 'BA', 'LA', 'CE',
    'PR', 'ND', 'PM', 'SM', 'EU', 'GD', 'TB', 'DY', 'HO', 'ER', 'TM', 'YB',
    'LU', 'HF', 'TA', 'W', 'RE', 'OS', 'IR', 'PT', 'AU', 'HG', 'TL', 'PB',
    'BI', 'PO', 'FR', 'RA', 'AC', 'TH', 'PA', 'U', 'NP', 'PU', 'AM', 'CM',
    'BK', 'CF', 'ES', 'FM', 'MD', 'NO', 'LR',
}


def _get_clean_element_symbol(atom):
    if atom.atomic_number > 0:
        return Element[atom.atomic_number]

    raw = ''.join(c for c in atom.name if not c.isdigit())
    if raw.upper() == "CA":
        return "C"
    if raw.upper() == "CB":
        return "C"
    if raw.upper() == "OW":
        return "O"
    if raw.upper() == "OH":
        return "O"
    if raw.upper() == "MW":
        return "H"
    return raw


def _get_amber_formal_charge(atom):
    resn = atom.residue.name.upper()
    name = atom.name.upper()

    if name == 'OXT':
        return -1
    if resn == 'ASP' and name == 'OD2':
        return -1
    if resn == 'GLU' and name == 'OE2':
        return -1
    if resn == 'CYM' and name == 'SG':
        return -1
    if resn == 'CYX' and name == 'SG':
        return 0

    if resn in ('LYS', 'ARG', 'HIP') and name in ('NZ', 'NH2', 'ND1'):
        return 1

    if name == 'N':
        sibling_names = {a.name.upper() for a in atom.residue.atoms}
        if 'H3' in sibling_names:
            return 1

    return 0


def _format_atom_mask(atom_ids: List[int]) -> str:
    atom_ids = sorted(set(int(i) for i in atom_ids))
    if not atom_ids:
        return ""

    ranges = []
    start = prev = atom_ids[0]
    for atom_id in atom_ids[1:]:
        if atom_id == prev + 1:
            prev = atom_id
            continue
        ranges.append((start, prev))
        start = prev = atom_id
    ranges.append((start, prev))

    parts = [str(a) if a == b else f"{a}-{b}" for a, b in ranges]
    return "@" + ",".join(parts)


def _old_to_new_atom_ids(struct, atom_ids_to_remove: List[int]) -> dict:
    remove_ids = set(atom_ids_to_remove)
    mapping = {}
    next_id = 1
    for atom in struct.atoms:
        old_id = atom.idx + 1
        if old_id in remove_ids:
            continue
        mapping[old_id] = next_id
        next_id += 1
    return mapping


def _write_mode_dataframe(struct, csv_path: str):
    headers = ["CX_PDB_ID", "PDB_AT", "PDB_RES", "X", "Y", "Z", "q", "FORMAL_Q", "ELEMENT"]
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i, atom in enumerate(struct.atoms):
            writer.writerow([
                i + 1, atom.name, f"{atom.residue.name}{atom.residue.number}",
                f"{atom.xx:.3f}", f"{atom.xy:.3f}", f"{atom.xz:.3f}",
                f"{atom.charge:.4f}", _get_amber_formal_charge(atom),
                _get_clean_element_symbol(atom)
            ])


def _write_orca_xyz(struct, xyz_path: str, comment: str):
    with open(xyz_path, 'w', encoding='utf-8') as f:
        f.write(f"{len(struct.atoms)}\n")
        f.write(f"{comment}\n")
        for atom in struct.atoms:
            elem_symbol = _get_clean_element_symbol(atom)
            f.write(f"{elem_symbol: <4} {atom.xx:12.6f} {atom.xy:12.6f} {atom.xz:12.6f}\n")


def _coordinate_sha256(atoms) -> str:
    """Hash atom identity and coordinates to prove strip-only transformations."""

    digest = hashlib.sha256()
    for atom in atoms:
        digest.update(
            (
                f"{int(atom.atomic_number)}\t{float(atom.xx):.9f}\t"
                f"{float(atom.xy):.9f}\t{float(atom.xz):.9f}\n"
            ).encode("ascii")
        )
    return digest.hexdigest()


def _export_calculation_system(struct, pdb_frame_id: str, comment: str):
    prmtop_file = f"{pdb_frame_id}_QMMM.prmtop"
    cif_file = f"{pdb_frame_id}_QMMM.cif"
    xyz_file = f"{pdb_frame_id}_QMMM.xyz"

    struct.save(prmtop_file, overwrite=True)
    struct.save(cif_file, overwrite=True)
    struct.save(f"{pdb_frame_id}_QMMM.pdb", overwrite=True)
    _write_orca_xyz(struct, xyz_file, comment)
    _write_mode_dataframe(struct, "dataframe.csv")


def _select_residues_within_cutoff(struct, center_atoms, ligand_residues, cutoff: float):
    center_coords = np.array([[atom.xx, atom.xy, atom.xz] for atom in center_atoms], dtype=float)
    cutoff2 = float(cutoff) * float(cutoff)
    pocket_residues = set()

    if center_coords.size == 0:
        return pocket_residues

    chunk_size = 4096
    atoms = list(struct.atoms)
    for start in range(0, len(atoms), chunk_size):
        chunk = atoms[start:start + chunk_size]
        coords = np.array([[atom.xx, atom.xy, atom.xz] for atom in chunk], dtype=float)
        d2 = ((coords[:, None, :] - center_coords[None, :, :]) ** 2).sum(axis=2)
        close_positions = np.where(d2.min(axis=1) <= cutoff2)[0]
        for pos in close_positions:
            residue = chunk[pos].residue
            if residue not in ligand_residues:
                pocket_residues.add(residue)

    return pocket_residues

# QM区域模式，0表示默认的蛋白质+配体QM区域，1表示只包含QM蛋白质部分，2表示只包含QM配体部分
def run_cut_protein_parmed(cutoff: float, ligand_residue_name: LigandLike, pdb_frame_id: str, QM_mode: int = 0) -> int:
    """
    1. 基于距离选择初始 QM 残基 (统一计算蛋白质口袋)。
    2. 剔除抗衡离子，防止伪影。
    3. 强制检查二硫键完整性。
    4. 调整骨架边界为 CA-C 键。
    5. 根据 QM_mode 生成实际参与 ORCA 计算的体系。
       模式 1 会从 MM 区彻底移除配体；模式 2 会只保留真空配体。
    """
    prmtop_file = f"{pdb_frame_id}_QMMM.prmtop"
    cif_file = f"{pdb_frame_id}_QMMM.cif"
    if not os.path.exists(prmtop_file):
        raise FileNotFoundError(f"未找到拓扑文件 {prmtop_file}")

    print(f"[Cut] 正在加载拓扑文件 {prmtop_file} 和坐标文件 {cif_file} ...")
    
    struct = pmd.load_file(prmtop_file, xyz=cif_file)
    dry_complex_atom_count = len(struct.atoms)
    
    # 获取配体
    center_mask = ligand_mask(ligand_residue_name)
    print(f"[Cut] 配体选择: {ligand_description(ligand_residue_name)}")
    print(f"[Cut] 配体 Mask: {center_mask}")
    try:
        view = struct.view[center_mask]
    except Exception as e:
        raise ValueError(f"Mask {center_mask} 错误或未找到残基。Err: {e}")

    center_atoms = [a for a in view.atoms]
    if not center_atoms:
        raise ValueError(f"在结构中未找到配体: {ligand_description(ligand_residue_name)}")
    ligand_residues = set(atom.residue for atom in center_atoms)
    old_ligand_ids = sorted({atom.idx + 1 for res in ligand_residues for atom in res.atoms})
    ligand_atom_object_ids = {id(atom) for res in ligand_residues for atom in res.atoms}

    # =========================================================================
    # 第一步：无论哪种模式，统一算出“蛋白质口袋残基”(pocket_residues)
    # =========================================================================
    print(f"[Cut] 正在根据 cutoff={cutoff}A 选择初始口袋残基...")
    pocket_residues = _select_residues_within_cutoff(
        struct=struct,
        center_atoms=center_atoms,
        ligand_residues=ligand_residues,
        cutoff=cutoff
    )
        
    # 确保口袋中不包含配体本身
    pocket_residues.difference_update(ligand_residues)

    print("[Cut] 正在清洗抗衡离子 (Cleaning Counter Ions)...")
    BLOCK_LIST_IONS = {'NA', 'NA+', 'SOD', 'CL', 'CL-', 'CLA'}
    residues_to_remove = set()
    for res in pocket_residues:
        if res.name.upper().strip() in BLOCK_LIST_IONS:
            residues_to_remove.add(res)
    if residues_to_remove:
        pocket_residues.difference_update(residues_to_remove)

    print("[Cut] 正在检查二硫键完整性 (Check Disulfide Integrity)...")
    while True:
        added_new_residue = False
        for res in list(pocket_residues):
            for atom in res.atoms:
                if atom.name == 'SG' and res.name.upper() in ['CYS', 'CYX', 'CYM']:
                    for partner in atom.bond_partners:
                        if partner.name == 'SG':
                            partner_res = partner.residue
                            if partner_res not in pocket_residues and partner_res not in ligand_residues:
                                pocket_residues.add(partner_res)
                                added_new_residue = True
        if not added_new_residue:
            break

    pocket_atom_set = set()
    for res in pocket_residues:
        for atom in res.atoms:
            pocket_atom_set.add(atom)

    print("[Cut] 正在调整蛋白质骨架切割位置 (Target: CA-C bond)...")
    pocket_atoms_to_remove = set()
    atoms_to_add = set()

    for atom in pocket_atom_set:
        if atom.name == 'C': 
            is_boundary = False
            for partner in atom.bond_partners:
                if partner.name == 'N' and partner not in pocket_atom_set:
                    is_boundary = True
                    break
            if is_boundary:
                pocket_atoms_to_remove.add(atom)
                for partner in atom.bond_partners:
                    if partner.element_name == 'O' or partner.name.startswith('O'):
                        pocket_atoms_to_remove.add(partner)

        if atom.name == 'N':
            for partner in atom.bond_partners:
                if partner.name == 'C' and partner not in pocket_atom_set:
                    atoms_to_add.add(partner) # C
                    for c_partner in partner.bond_partners:
                        if c_partner.name == 'O' or c_partner.element_name == 'O':
                            atoms_to_add.add(c_partner) # O

    pocket_atom_set.update(atoms_to_add)
    pocket_atom_set.difference_update(pocket_atoms_to_remove)

    # =========================================================================
    # 第二步：根据 QM_mode 分配真正的 QM 区域，和需要从体系中剥离的原子
    # =========================================================================
    qm_atom_set = set()
    atoms_to_remove = set()

    if QM_mode == 0:
        print("[Cut] 模式 0: QM = 口袋 + 配体。MM背景 = 剩余蛋白质。")
        qm_atom_set.update(pocket_atom_set)
        for res in ligand_residues:
            qm_atom_set.update(res.atoms)
            
    elif QM_mode == 1:
        print("[Cut] 模式 1: QM = 仅口袋。配体将从受体 QM/MM 体系中彻底移除。")
        qm_atom_set.update(pocket_atom_set)
        for res in ligand_residues:
            atoms_to_remove.update(res.atoms)
            
    elif QM_mode == 2:
        print("[Cut] 模式 2: QM = 仅配体。将移除所有蛋白质/MM 环境，生成真空配体体系。")
        for res in ligand_residues:
            qm_atom_set.update(res.atoms)
        qm_atom_ids = {atom.idx + 1 for atom in qm_atom_set}
        for atom in struct.atoms:
            if atom.idx + 1 not in qm_atom_ids:
                atoms_to_remove.add(atom)
    else:
        raise ValueError(f"未知 QM_mode: {QM_mode}")

    # =========================================================================
    # [核心修复] 执行真实体系剥离，而不是把不需要的区域保留为 0 电荷 MM 原子
    # =========================================================================
    old_qm_ids = sorted([a.idx + 1 for a in qm_atom_set])
    remove_object_ids = {id(atom) for atom in atoms_to_remove}
    retained_atoms_before_strip = [atom for atom in struct.atoms if id(atom) not in remove_object_ids]
    retained_coordinates_before_strip = _coordinate_sha256(retained_atoms_before_strip)
    if atoms_to_remove:
        remove_ids = sorted([a.idx + 1 for a in atoms_to_remove])
        old_to_new = _old_to_new_atom_ids(struct, remove_ids)
        missing_qm_ids = [atom_id for atom_id in old_qm_ids if atom_id not in old_to_new]
        if missing_qm_ids:
            raise ValueError(f"QM 区原子被错误剥离: {missing_qm_ids[:10]}")

        strip_mask = _format_atom_mask(remove_ids)
        print(f"[Cut] 正在从计算体系中移除 {len(remove_ids)} 个原子，Mask: {strip_mask[:120]}{'...' if len(strip_mask) > 120 else ''}")
        struct.strip(strip_mask)

        qm_ids = sorted([old_to_new[atom_id] for atom_id in old_qm_ids])
        if QM_mode == 1:
            comment = f"Receptor-only QMMM system without ligand: {pdb_frame_id}"
            ligand_ids = []
        else:
            comment = f"Vacuum ligand-only QM system: {pdb_frame_id}"
            ligand_ids = sorted([old_to_new[atom_id] for atom_id in old_ligand_ids if atom_id in old_to_new])
        _export_calculation_system(struct, pdb_frame_id, comment)
    else:
        qm_ids = old_qm_ids
        ligand_ids = old_ligand_ids

    # =========================================================================
    # 第三步：后续边界识别和文件生成
    # =========================================================================
    boundary_bonds = []
    for atom in qm_atom_set:
        for bonded_atom in atom.bond_partners:
            if bonded_atom not in qm_atom_set:
                boundary_bonds.append((atom, bonded_atom))
                if atom.element_name == 'S' and bonded_atom.element_name == 'S':
                     print(f"[FATAL ERROR] 依然检测到 S-S 键切割！Atom {atom.idx} - {bonded_atom.idx}")

    print(f"[Cut] 最终 QM 区域包含 {len(qm_atom_set)} 个原子。")
    print(f"[Cut] 识别到 {len(boundary_bonds)} 处切断的化学键 (Link Atoms 将被添加于此)。")

    calculation_atom_count = len(struct.atoms)
    remaining_ligand_atom_count = sum(id(atom) in ligand_atom_object_ids for atom in struct.atoms)
    retained_coordinates_after_strip = _coordinate_sha256(struct.atoms)
    qm_elements = sorted({_get_clean_element_symbol(atom).upper() for atom in qm_atom_set})
    qm_metal_elements = sorted(set(qm_elements).intersection(METAL_ELEMENTS))
    qm_nuclear_charge = sum(int(atom.atomic_number) for atom in qm_atom_set)
    strict_unbound_in_place_passed = bool(
        QM_mode == 1
        and len(atoms_to_remove) == len(old_ligand_ids)
        and calculation_atom_count == dry_complex_atom_count - len(old_ligand_ids)
        and remaining_ligand_atom_count == 0
        and retained_coordinates_before_strip == retained_coordinates_after_strip
    )

    # 生成 JSON
    bond_dict = {}
    bond_dict['QM'] = qm_ids
    bond_dict['LIGAND'] = ligand_ids

    with open('pre-dictionary.dat', 'w') as f:
        json.dump(bond_dict, f, indent=2)

    qmmm_region = {
        "schema_version": 1,
        "pdb_frame_id": pdb_frame_id,
        "qm_mode": int(QM_mode),
        "cutoff_angstrom": float(cutoff),
        "ligand_description": ligand_description(ligand_residue_name),
        "original_ligand_atom_ids_1based": old_ligand_ids,
        "original_ligand_atom_count": len(old_ligand_ids),
        "removed_atom_count": len(atoms_to_remove),
        "remaining_ligand_atom_count": remaining_ligand_atom_count,
        "dry_complex_atom_count": dry_complex_atom_count,
        "calculation_atom_count": calculation_atom_count,
        "qm_atom_ids_1based": qm_ids,
        "qm_atom_count": len(qm_ids),
        "qm_elements": qm_elements,
        "qm_metal_elements": qm_metal_elements,
        "qm_nuclear_charge_without_links": qm_nuclear_charge,
        "link_atom_count": len(boundary_bonds),
        "retained_coordinates_before_strip_sha256": retained_coordinates_before_strip,
        "retained_coordinates_after_strip_sha256": retained_coordinates_after_strip,
        "strict_unbound_in_place_passed": strict_unbound_in_place_passed,
    }
    with open(f"{pdb_frame_id}.qmmm_region.json", 'w', encoding='utf-8') as f:
        json.dump(qmmm_region, f, indent=2, sort_keys=True)
        f.write("\n")

    # 保存 PDB
    if qm_ids:
        qm_mask_str = "@" + ",".join(map(str, qm_ids))
        struct[qm_mask_str].save(f"{pdb_frame_id}_QM.pdb", overwrite=True)
    else:
        print("[Error] QM 区域为空！")

    return len(qm_ids)
