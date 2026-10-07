import pandas as pd
import json
import sys
from typing import List, Dict, Tuple
import numpy as np
from ligand_selection import LigandLike, dataframe_ligand_indices


# QM区域模式，0表示默认的蛋白质+配体QM区域，1表示只包含QM蛋白质部分，2表示只包含QM配体部分。计算电荷的时候会根据这个模式来决定是否把配体的电荷统计在内
def make_monomers(charge_method: str = 'Z2', ligand_residue_name: LigandLike = "MOL", QM_mode: int = 0) -> Tuple[List[str], str, List[str], int]:
    """
    Creates XYZs for QM and MM regions; gets charge of QM protein region.
    
    Ligand Logic:
    1. Prefer concrete ligand atom ids written by the cut step.
    2. Fall back to the ligand selection object/string for backward compatibility.
    with_HL.dat 中存储的是当前计算体系的 QM 原子列表；QM_mode 决定它对应复合物、
    去配体受体，或真空配体。
    """
    
    # 1. 加载数据
    try:
        df = pd.read_csv('dataframe.csv', index_col='CX_PDB_ID')
        with open('with_HL.dat', 'r') as dictfile:
            with_HL = json.load(dictfile)
    except FileNotFoundError as e:
        print(f"Error loading files: {e}")
        sys.exit(1)
    except KeyError as e:
        print(f"Key error in dataframe (missing column?): {e}")
        sys.exit(1)

    # 2. 确定切断的键数量 (用于后续 QM Protein 组装)
    num_bonds_broken = 0
    for key in with_HL.keys():
        if key.startswith('Q1_'):
            try:
                num = int(key.split('_')[-1])
                if num > num_bonds_broken:
                    num_bonds_broken = num
            except:
                pass

    # =========================================================
    # 3. 计算 QM 区域电荷 (核心修改区)
    # =========================================================
    protein_charge = 0.0
    ligand_charge = 0.0
    if 'LIGAND' in with_HL:
        ligand_indices = [int(x) for x in with_HL.get('LIGAND', [])]
    else:
        ligand_indices = dataframe_ligand_indices(df, ligand_residue_name)
    ligand_index_set = set(ligand_indices)

    # 模式 0 和 1：包含蛋白质QM区域的电荷
    if QM_mode in [0, 1]:
        for x in with_HL.get('QM', []):
            x = int(x) # 确保 ID 格式统一
            if x in df.index and x not in ligand_index_set:
                # 把配体的形式电荷统计排除在外
                charge = float(df.loc[x, 'FORMAL_Q'])
                protein_charge += charge

    # 模式 0 和 2：包含配体区域的电荷
    if QM_mode in [0, 2]:
        valid_ligand_indices = [idx for idx in ligand_indices if idx in df.index]
        ligand_charge = df.loc[valid_ligand_indices, 'q'].astype(float).sum() if valid_ligand_indices else 0.0
        print(f"计算得到的配体电荷为: {ligand_charge}")

    # 汇总总电荷
    total_charge_float = protein_charge + ligand_charge
    print(f"QM区域总电荷(未取整): {total_charge_float} (蛋白贡献: {protein_charge}, 配体贡献: {ligand_charge})")
    
    # 将累加的浮点数电荷四舍五入为最接近的整数，作为 QM 区域的总电荷
    total_charge = str(int(round(total_charge_float)))

    # =========================================================
    # 4. 获取 QM 区域的所有的原子坐标 (保留原逻辑)
    # =========================================================
    qm_indices = []
    qm_indices.extend(with_HL.get('QM', []))
    for bond in range(1, num_bonds_broken + 1):
        hl_key = f'HL_{bond}'
        if hl_key in with_HL: #把封端的氢原子也纳入QM区域进行计算
            qm_indices.extend(with_HL[hl_key])
    qm_indices.sort()
    qm_indices = list(set(qm_indices))  # 去重
    
    # 假设 get_xyz_from_df 在外部已定义
    qm_atoms = get_xyz_from_df(df, qm_indices)
    
    # 6. 获取 MM 环境点电荷 (mm_env)
    # 假设 Z2 在外部已定义
    if charge_method == 'Z2':
        mm_env = Z2(df, with_HL, num_bonds_broken)
    else: # 默认回退到 Z2
        mm_env = Z2(df, with_HL, num_bonds_broken)
        
    return qm_atoms, total_charge, mm_env, len(qm_atoms)

def get_xyz_from_df(df: pd.DataFrame, atoms: List[int]) -> List[str]:
    """
    从 DataFrame 中提取指定原子的 XYZ 坐标，并格式化为 "Element X Y Z"
    """
    xyz_lines = []
    for idx in atoms:
        if idx in df.index:
            # 获取元素
            if 'ELEMENT' in df.columns:
                element = str(df.at[idx, 'ELEMENT']).strip()
            else:
                # 尝试从 AT_LABEL 解析 (例如 N3 -> N)
                raw_label = str(df.at[idx, 'AT_LABEL'])
                element = ''.join([i for i in raw_label if not i.isdigit() and i not in ['.', '+', '-']])
            
            x = df.at[idx, 'X']
            y = df.at[idx, 'Y']
            z = df.at[idx, 'Z']
            xyz_lines.append(f"{element:<3} {x:>12.6f} {y:>12.6f} {z:>12.6f}\n")
        else:
            print(f"出现重大错误{idx}不在csv文件中")
            sys.exit(1)
    return xyz_lines

def Z2_atoms_charge(num_bonds_broken:int, with_HL:Dict[str,List[int]]) -> List[str]:
    """
    returns the M3 atoms 

    Parameters
    ----------
    num_bonds_broken: int
        number of bonds broken that need to be capped
    with_HL: Dict[str, List[int]]
        Dictionary with key of the region and value with a list of atoms in that region

    Returns
    -------
    MM_atoms: List[int]
        list of the MM atoms to keep
    """
    MM_atoms = []
    for bond in range(1,num_bonds_broken+1):
        if f'M3_{bond}' in with_HL.keys():
            MM_atoms += with_HL[f'M3_{bond}']
    return MM_atoms

def Z2(df: pd.DataFrame, with_HL: Dict[str, List[int]], num_bonds_broken: int) -> List[str]:
    """
    Z2 方法实现：M1/M2 层电荷归零，其余 MM 电荷保留。
    """
    MM_for_array = []
    
    # 1. 识别需要归零的原子 (M1 和 M2 层)
    z2_zero_indices = []
    for i in range(1, num_bonds_broken + 1):
        m1_key = f'M1_{i}'
        m2_key = f'M2_{i}'
        if m1_key in with_HL:
            z2_zero_indices.extend(with_HL[m1_key])
        if m2_key in with_HL:
            z2_zero_indices.extend(with_HL[m2_key])
            
    # 2. 识别保留电荷的原子
    mm_all_indices = with_HL.get('MM', [])
    z2_charge_indices = [x for x in mm_all_indices if x not in z2_zero_indices]

    ext_list = z2_zero_indices + z2_charge_indices
    
    # 3. 处理显式水分子 (WAT) - 将不在 MM 列表中的水也加入背景电荷
    # 如果系统包含离子，且不在 QM 区域，它们通常也应该作为 MM 电荷的一部分
    # 这里简单地将所有非配体、非 QM 的剩余原子视为环境电荷（包括水和离子）
    # 但为了稳健，我们先只加 WAT，避免重复添加
    
    existing_mm_set = set(ext_list)
    wat_indices = []
    
    # 查找水分子行
    if 'PDB_RES' in df.columns:
         wat_df = df[df['PDB_RES'].isin(['WAT', 'HOH', 'TIP3', 'SOL'])]
         for idx in wat_df.index:
             if idx not in existing_mm_set:
                 wat_indices.append(idx)

    final_indices = ext_list + wat_indices
    
    # 4. 构建输出
    target_df = df.loc[df.index.isin(final_indices)].copy()
    
    # 将 M1/M2 区域电荷设为 0
    target_df.loc[target_df.index.isin(z2_zero_indices), 'q'] = 0.0

    for idx in final_indices:
        if idx in target_df.index:
            row = target_df.loc[idx]
            MM_for_array.append(f"{row['q']:.6f} {row['X']:.6f} {row['Y']:.6f} {row['Z']:.6f}\n")
            
    return MM_for_array
