from typing import List
import os
import re
import subprocess

def write_orca_file(qm_indices: List[int], total_charge: str, 
                    prmtop_path: str, xyz_path: str, 
                    ORCA_FILE_PATH: str, 
                    method: str, mem: str, nthreads: str, 
                    multiplicity: str = "1", orca_options: dict = None,
                    qmmm: bool = True, resource_metadata: dict = None):
    """
    生成 ORCA 6.1.1 输入文件。
    qmmm=True 时生成 QM/MM 输入；qmmm=False 时生成真空纯 QM 输入。
    """
    if orca_options is None:
        orca_options = {}

    # 1. 路径处理
    if not ORCA_FILE_PATH.endswith('.inp'):
        ORCA_FILE_PATH = ORCA_FILE_PATH + '.inp'
    
    base_dir = os.path.dirname(os.path.abspath(ORCA_FILE_PATH))
    base_name = os.path.basename(ORCA_FILE_PATH).replace('.inp', '')
    
    # 确保 base_dir 存在
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)

    target_orcaff_file = os.path.join(base_dir, f"{base_name}.ORCAFF.prms")
    if qmmm:
        # 2. 调用 orca_mm 将 Amber prmtop 转换为 ORCAFF 参数文件
        prmtop_abs_path = os.path.abspath(prmtop_path)
        
        print(f"[*] 正在调用 orca_mm 转换力场参数: {prmtop_path} -> {target_orcaff_file}")
        
        try:
            # 运行 orca_mm，工作目录设为 base_dir，这样生成的文件会在该目录下
            subprocess.run(
                ["orca_mm", "-convff", "-AMBER", prmtop_abs_path], 
                cwd=base_dir, 
                check=True, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.PIPE
            )
            
            # orca_mm 生成的文件名是基于输入的 prmtop 文件名的。
            prmtop_filename = os.path.basename(prmtop_path)
            
            possible_output_1 = os.path.join(base_dir, prmtop_filename + ".ORCAFF.prms")
            possible_output_2 = os.path.join(base_dir, os.path.splitext(prmtop_filename)[0] + ".ORCAFF.prms")

            found_generated_file = None
            if os.path.exists(possible_output_1):
                found_generated_file = possible_output_1
            elif os.path.exists(possible_output_2):
                found_generated_file = possible_output_2
                
            if found_generated_file:
                print(f"[*] 找到 orca_mm 输出文件: {found_generated_file}")
                if os.path.abspath(found_generated_file) != os.path.abspath(target_orcaff_file):
                    if os.path.exists(target_orcaff_file):
                        os.remove(target_orcaff_file)
                    os.rename(found_generated_file, target_orcaff_file)
                    print(f"[*] 已重命名为: {target_orcaff_file}")
            else:
                prms_files = [f for f in os.listdir(base_dir) if f.endswith('.prms')]
                print(f"[-] 错误: orca_mm 执行完成但未找到预期的输出文件。")
                print(f"    预期的原文件名逻辑基于: {prmtop_filename}")
                print(f"    当前目录下存在的 .prms 文件: {prms_files}")
                raise FileNotFoundError(f"无法定位 orca_mm 生成的参数文件")

        except subprocess.CalledProcessError as e:
            print(f"[-] orca_mm 力场转换失败: {e}")
            print(f"[-] 错误输出: {e.stderr.decode('utf-8') if e.stderr else '无'}")
            if not os.path.exists(target_orcaff_file):
                 raise e

    # 3. 处理内存格式
    try:
        mem_match = re.search(r'\d+', mem)
        mem_num = int(mem_match.group()) if mem_match else 4000
        mem_mb = mem_num * 1024 if 'GB' in mem.upper() else mem_num
    except:
        mem_mb = 4000 

    # 4. 生成 QM 原子列表字符串
    qm_atoms_str = " ".join(map(str, qm_indices))

    # 5. 写入 ORCA 输入文件
    with open(ORCA_FILE_PATH, 'w') as inp:
        # Header
        if qmmm:
            inp.write(f"! {method} QMMM MiniPrint NoTRAH\n\n")
        else:
            inp.write(f"! {method} MiniPrint NoTRAH\n\n")

        if resource_metadata:
            parts = []
            for key in (
                "qm_atoms",
                "bin_label",
                "recommended_mem_gb",
                "maxcore_mb",
                "nprocs",
                "source",
            ):
                if key in resource_metadata:
                    parts.append(f"{key}={resource_metadata[key]}")
            if parts:
                inp.write("# resource_policy " + " ".join(parts) + "\n\n")
        
        planned_nprocs = resource_metadata.get("nprocs", nthreads) if resource_metadata else nthreads
        inp.write(f"%pal nprocs {planned_nprocs} end\n")
        inp.write(f"%maxcore {mem_mb}\n\n")

        if qmmm:
            inp.write("%qmmm\n")
            inp.write(f"  QMAtoms {{ {qm_atoms_str} }} end\n") 
            inp.write(f'  ORCAFFFilename "{os.path.basename(target_orcaff_file)}"\n') 
            inp.write("end\n\n")

        # 用户自定义选项
        if orca_options:
            for block, content in orca_options.items():
                if isinstance(content, dict):
                    inp.write(f"%{block}\n")
                    for k, v in content.items():
                        inp.write(f"  {k} {v}\n")
                    inp.write("end\n")
                else:
                    inp.write(f"%{block} {content}\n")

        # Coordinate Block
        # 确保 xyz_path 是文件名，因为 ORCA 会在当前目录找
        structure_filename = os.path.basename(xyz_path)
        inp.write(f"\n* xyzfile {total_charge} {multiplicity} {structure_filename}\n")

    if qmmm:
        print(f"ORCA QMMM input generated: {ORCA_FILE_PATH}")
    else:
        print(f"ORCA gas-phase QM input generated: {ORCA_FILE_PATH}")
    print(f"  - Coordinate file: {os.path.basename(xyz_path)}")
    print(f"  - QM Atoms count: {len(qm_indices)}")
    if resource_metadata:
        print(
            "  - Resource plan: "
            f"bin={resource_metadata.get('bin_label')} "
            f"nprocs={resource_metadata.get('nprocs')} "
            f"maxcore={resource_metadata.get('maxcore_mb')}MB "
            f"recommended_mem={resource_metadata.get('recommended_mem_gb')}GB"
        )
    if qmmm:
        print(f"  - Forcefield: {os.path.basename(target_orcaff_file)}")
