"""
这个脚本的目的是验证从 HDF5 数据中提取的坐标是否正确，并且能够成功匹配到 Molden 文件中的原子序号，
从而顺利执行 Multiwfn 的 IGMH 分析流程。
主要步骤包括：
1. 从指定目录中找到 molden.input 和 *QM.pdb 文件。
2. 解析 PDB 文件，提取指定配体的坐标并转换为原子单位制 (Bohr)。
3. 解析 Molden 文件的 [Atoms] 头部部分，提取所有原子坐标。
4. 对比两组坐标，返回匹配到的 Molden 原子序号列表。
5. 构建 Multiwfn 输入脚本，并调用 Multiwfn 计算 IGMH 格点。
6. 生成 VMD 自动化可视化脚本，方便用户查看结果。
请确保在运行此脚本前，已经安装了 Multiwfn，并且系统环境变量中能够直接调用 Multiwfn 命令。
如果 Multiwfn 不在系统路径中，请将 multiwfn_exe 参数设置为 Multiwfn 可执行文件的完整路径。
"""
import os
import argparse
import subprocess
import glob
import itertools
import math

# 1 Angstrom = 1.8897259886 Bohr
ANG_TO_BOHR = 1.8897259886

def get_compact_ranges(indices):
    """
    将 [1, 2, 3, 5, 6, 7] 压缩为 '1-3,5-7'。
    防止 Multiwfn 读取单行字符过长导致崩溃。
    """
    ranges = []
    # 确保原子序号是有序的
    for k, g in itertools.groupby(enumerate(sorted(list(set(indices)))), lambda x: x[0] - x[1]):
        group = list(map(lambda x: x[1], g))
        if len(group) == 1:
            ranges.append(str(group[0]))
        else:
            ranges.append(f"{group[0]}-{group[-1]}")
    return ",".join(ranges)

def parse_pdb_for_ligand_coords(pdb_path, ligand_name="MOL"):
    """
    解析 PDB 文件，提取指定配体的坐标并换算到原子单位制 (Bohr)
    """
    ligand_coords_au = []
    
    with open(pdb_path, 'r') as f:
        for line in f:
            if line.startswith("ATOM") or line.startswith("HETATM"):
                # PDB 严格格式: 18-20列是残基名称 (索引17:20)
                res_name = line[17:20].strip()
                if res_name == ligand_name:
                    # 提取 X, Y, Z (列号 31-38, 39-46, 47-54)
                    try:
                        x = float(line[30:38].strip()) * ANG_TO_BOHR
                        y = float(line[38:46].strip()) * ANG_TO_BOHR
                        z = float(line[46:54].strip()) * ANG_TO_BOHR
                        ligand_coords_au.append((x, y, z))
                    except ValueError:
                        continue
                        
    return ligand_coords_au

def parse_molden_atoms(molden_path):
    """
    仅读取 Molden 文件的 [Atoms] 头部部分，提取所有原子坐标 (假定已经是 Bohr)
    返回 list: [(原子序号, (x, y, z)), ...]
    """
    molden_atoms = []
    in_atoms = False
    atom_idx = 1  # 记录基于读取顺序的 1-based 原子序号
    
    with open(molden_path, 'r') as f:
        for line in f:
            line = line.strip()
            # 跳过空行
            if not line:
                continue
                
            # 标记进入 [Atoms] 区块
            if line.upper().startswith("[ATOMS]"):
                in_atoms = True
                continue
                
            if in_atoms:
                # 遇到下一个块的标志符，比如 [GTO] 或 [5D7F]，停止读取后面的巨大数据
                if line.startswith("["):
                    break
                    
                # 解析原子行 (通常格式: 元素符号 序号 原子序数 X Y Z)
                parts = line.split()
                if len(parts) >= 6:
                    try:
                        x, y, z = float(parts[3]), float(parts[4]), float(parts[5])
                        molden_atoms.append((atom_idx, (x, y, z)))
                        atom_idx += 1
                    except ValueError:
                        continue
                        
    return molden_atoms

def match_coordinates(pdb_coords_au, molden_atoms, threshold=0.05):
    """
    对比两组坐标，返回匹配到的 Molden 原子序号列表
    threshold 为欧氏距离阈值 (Bohr)，考虑到浮点数精度截断，通常 0.05 足矣
    """
    matched_indices = []
    
    for px, py, pz in pdb_coords_au:
        matched = False
        for idx, (mx, my, mz) in molden_atoms:
            # 计算欧几里得距离
            dist = math.sqrt((px - mx)**2 + (py - my)**2 + (pz - mz)**2)
            if dist <= threshold:
                matched_indices.append(idx)
                matched = True
                break # 找到匹配就跳出，寻找下一个PDB原子的匹配
                
        if not matched:
            print(f"警告: PDB 中坐标为 ({px/ANG_TO_BOHR:.3f}, {py/ANG_TO_BOHR:.3f}, {pz/ANG_TO_BOHR:.3f}) A 的原子未在 Molden 文件中找到匹配项！")
            
    return matched_indices

def run_igmh_pipeline(system_dir, ligand_name="MOL", multiwfn_exe="Multiwfn"):
    """
    执行整个 IGMH 分析流程
    """
    print(f"开始处理体系: {system_dir}")
    
    # 1. 寻找必要文件
    molden_files = glob.glob(os.path.join(system_dir, "*.molden.input")) + glob.glob(os.path.join(system_dir, "molden.input"))
    pdb_files = glob.glob(os.path.join(system_dir, "*QM.pdb"))
    
    if not molden_files or not pdb_files:
        raise FileNotFoundError("在指定目录中未同时找到 molden.input 和 *QM.pdb 文件！")
        
    molden_file = molden_files[0]
    pdb_file = pdb_files[0]
    
    # 2. 从 PDB 读取配体坐标 (并转换为 AU)
    print(f"正在读取 {pdb_file} 获取配体坐标并转换为 AU...")
    ligand_coords_au = parse_pdb_for_ligand_coords(pdb_file, ligand_name)
    
    if not ligand_coords_au:
        raise ValueError(f"在 PDB 文件中未找到残基名为 {ligand_name} 的配体原子！")
    print(f"在 PDB 中找到了 {len(ligand_coords_au)} 个配体原子。")

    # 3. 从 Molden 读取原子列表 (截断读取，速度飞快)
    print(f"正在扫描 {molden_file} (仅提取 [Atoms] 头部)...")
    molden_atoms = parse_molden_atoms(molden_file)
    print(f"成功从 Molden 文件头部提取 {len(molden_atoms)} 个总原子。")
    
    # 4. 坐标匹配求交集
    print(f"正在进行坐标匹配 (容差 = 0.05 Bohr)...")
    ligand_indices = match_coordinates(ligand_coords_au, molden_atoms)
    
    if not ligand_indices:
        raise ValueError("坐标匹配完全失败！请检查文件坐标体系是否一致。")
    
    print(f"成功匹配到 {len(ligand_indices)} 个对应 Molden 序号。")
    
    # 将序号压缩为范围格式，避免单行输入过长
    lig_str = get_compact_ranges(ligand_indices)
    print(f"优化后的输入片段字符串: {lig_str}")
    
    # 5. 构建 Multiwfn 输入脚本
    multiwfn_script = f"""20
11
2
{lig_str}
c
2
3
0
0
q
"""
    command_file = os.path.join(system_dir, "multiwfn_cmd.txt")
    with open(command_file, "w") as f:
        f.write(multiwfn_script)
        
    # 6. 调用 Multiwfn，并将输出写入日志，方便排错
    log_file_path = os.path.join(system_dir, "multiwfn_run.log")
    print(f"正在调用 Multiwfn 计算 IGMH 格点 (可能需要几分钟)...")
    print(f"计算细节将保存在 {log_file_path} 中。")
    try:
        with open(command_file, "r") as f_in, open(log_file_path, "w") as f_out:
            subprocess.run([multiwfn_exe, molden_file], stdin=f_in, stdout=f_out, stderr=subprocess.STDOUT, cwd=system_dir, check=True)
        print("Multiwfn 计算完成！成功生成 .cub 文件。")
    except subprocess.CalledProcessError as e:
        print(f"Multiwfn 运行失败，返回码: {e.returncode}。")
        print(f"请检查目录下的 multiwfn_run.log 文件，翻到最后几行查看 Multiwfn 是卡在哪一步退出的！")
        return

    # 7. 生成 VMD 自动化可视化脚本
    vmd_script = """color Display Background white
axes off
display projection Orthographic

# Load grids (这里的绝对路径如果需要可以自行改为相对路径)
mol new D:/Desktop/sl2r.cub type cube first 0 last -1 step 1 filebonds 1 autobonds 1 waitfor all
mol addfile D:/Desktop/dg_inter.cub type cube first 0 last -1 step 1 filebonds 1 autobonds 1 waitfor all
mol new E:/Desktop/sl2r.cub type cube first 0 last -1 step 1 filebonds 1 autobonds 1 waitfor all
mol addfile E:/Desktop/dg_inter.cub type cube first 0 last -1 step 1 filebonds 1 autobonds 1 waitfor all

# Setup representation for molecules
mol modstyle 0 0 Licorice 0.150000 12.000000 12.000000
mol modcolor 0 0 Element

# Setup IGMH isosurface
mol addrep 0
mol modstyle 1 0 Isosurface 0.015000 1 0 0 1 1
mol modcolor 1 0 Volume 0
mol modmaterial 1 0 Transparent

# Adjust color scale for interaction type
color scale method BGR
color scale min -0.04
color scale max 0.04
"""
    vmd_file = os.path.join(system_dir, "visualize_igmh.vmd")
    with open(vmd_file, "w") as f:
        f.write(vmd_script)
        
    print(f"全部完成！")
    print(f"请使用 VMD 打开 {system_dir} 目录下的 visualize_igmh.vmd 文件查看结果。")

# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system_dir")
    parser.add_argument("--ligand-name", default="MOL")
    parser.add_argument("--multiwfn-exe", default="Multiwfn")
    args = parser.parse_args()
    run_igmh_pipeline(
        system_dir=args.system_dir,
        ligand_name=args.ligand_name,
        multiwfn_exe=args.multiwfn_exe,
    )
