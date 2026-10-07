import sys
import traceback
import os
import argparse
import shutil
import random
import json
import re
from typing import Dict, Any, List, Optional, Set, Tuple
from pathlib import Path
from md_processor import run_analysis_pipeline
# 导入自定义模块
from cut_protein import run_cut_protein_parmed 
from create_est_inp import make_monomers
# from cap import run_cap # 放弃 cap 步骤
from write_out_files import write_orca_file
from cluster import cluster_frames_misato
from config_loader import DEFAULT_CONFIG_PATH, load_project_config, single_file_options
from orca_resource_policy import experimental_orca_resource_plan

def copy_inputs_to_local(source_dir: Path, target_dir: Path):
    """Copy only the Amber inputs needed for one frame into local scratch.

    A production source directory can contain historical logs and generated
    ORCA folders.  Copying all of it makes a local test slow and may recurse
    into its own output, while this preprocessing path only reads topology and
    restart files.
    """

    if not source_dir.exists():
        raise FileNotFoundError(f"源目录不存在: {source_dir}")
    required_names = ("production.top", "production.top.gz", "production.rst")
    copied = []
    for name in required_names:
        item = source_dir / name
        if item.is_file():
            shutil.copy2(item, target_dir / item.name)
            copied.append(name)
    if "production.rst" not in copied or not ({"production.top", "production.top.gz"} & set(copied)):
        raise FileNotFoundError(
            f"{source_dir} must contain production.rst and production.top or production.top.gz; found: {copied}"
        )

def parse_frames_arg(frame_values: Optional[List[str]]) -> Optional[List[int]]:
    if not frame_values:
        return None

    frames = []
    for value in frame_values:
        for item in value.split(","):
            item = item.strip()
            if not item:
                continue
            frames.append(int(item))

    if not frames:
        raise ValueError("--frames was provided but no valid frame index was found")

    return frames


def normalize_endpoint(endpoint: Optional[str]) -> str:
    if endpoint is None:
        return ""
    return str(endpoint).strip().strip("_").lower()


def make_job_id(pdb_id: str, frame: int, atom_count: int, endpoint: str = "") -> str:
    endpoint = normalize_endpoint(endpoint)
    base_id = f"{pdb_id.lower()}_{int(frame)}_{int(atom_count)}"
    return f"{base_id}_{endpoint}" if endpoint else base_id


def finalize_qmmm_region_metadata(
    path: Path,
    *,
    job_id: str,
    total_charge: str,
    multiplicity: int,
    method: str,
    max_iter: Optional[int],
) -> dict:
    """Attach electronic-state and campaign metadata to the structural audit."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    charge = int(total_charge)
    nuclear_charge = int(payload.get("qm_nuclear_charge_without_links", 0))
    link_atoms = int(payload.get("link_atom_count", 0))
    electron_count = nuclear_charge + link_atoms - charge
    payload.update(
        {
            "job_id": job_id,
            "method": str(method),
            "total_charge": charge,
            "multiplicity": int(multiplicity),
            "scf_max_iter": int(max_iter) if max_iter is not None else None,
            "electron_count_with_links": electron_count,
            "multiplicity_parity_compatible": bool(
                electron_count % 2 == (int(multiplicity) - 1) % 2
            ),
        }
    )
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _strip_known_suffixes(name: str) -> str:
    base = os.path.basename(name.strip())
    for suffix in (".tar.gz", ".inp", ".out", ".log"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base


def parse_calc_record(record: str, endpoint: str = "complex") -> Optional[Tuple[str, int, int]]:
    """Parse records such as 5jah_49_163_complex or 5jah_49_163_results."""
    base = _strip_known_suffixes(record)
    match = re.match(r"^([A-Za-z0-9]+)_(\d+)_(\d+)_(?:[A-Za-z0-9]+)$", base)
    if not match:
        match = re.match(r"^([A-Za-z0-9]+)_(\d+)_(\d+)$", base)
    if not match:
        return None

    pdb_id, frame, atom_count = match.groups()
    return pdb_id.lower(), int(frame), int(atom_count)


def load_already_calc_index(
    already_calc_path: Optional[str],
    endpoint: str = "complex",
) -> Tuple[Set[str], Set[str]]:
    full_keys: Set[str] = set()
    frame_keys: Set[str] = set()
    if not already_calc_path:
        return full_keys, frame_keys

    path = Path(already_calc_path)
    if not path.exists():
        raise FileNotFoundError(f"已算清单不存在: {path}")

    endpoint = normalize_endpoint(endpoint)
    with path.open("r") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parsed = parse_calc_record(line, endpoint=endpoint)
            if not parsed:
                continue
            pdb_id, frame, atom_count = parsed
            full_keys.add(make_job_id(pdb_id, frame, atom_count, endpoint))
            frame_keys.add(f"{pdb_id}_{frame}")

    return full_keys, frame_keys


def process_single_directory(
    work_dir: str,
    config: Dict[str, Any],
    output_dir: Path = None,
    md_threads: int = 1,
    n_clusters: int = 3,
    frames: Optional[List[int]] = None,
    already_calc_full_keys: Optional[Set[str]] = None,
    already_calc_frame_keys: Optional[Set[str]] = None,
    skip_already_by_frame: bool = True,
):
    # 保存当前工作目录和标准输出/错误流
    original_cwd = os.getcwd()
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    
    # 保存源目录路径
    source_path = Path(work_dir).resolve()    
    
    # 获取要处理的蛋白质id名称(小写)
    pdb_id = source_path.name.lower()

    if frames is not None:
        best_frames = frames
        print(f"[Info] 使用显式指定的 frames: {best_frames}")
    else:
        # 聚类抽帧
        try:
            best_frames, _ = cluster_frames_misato(config.get('datasetMD',None), pdb_id.upper(), n_clusters=n_clusters)
        except Exception as e:
            print(f"[Error] {source_path.name} 聚类抽帧失败: {e}")
            return False, f"{work_dir} Cluster Failed: {e}"

    processed_count = 0
    skipped_count = 0
    errors = []
    endpoint = normalize_endpoint(config.get("endpoint_suffix", ""))
    output_layout = str(config.get("output_layout", "frame")).lower()
    already_calc_full_keys = already_calc_full_keys or set()
    already_calc_frame_keys = already_calc_frame_keys or set()

    for frame in best_frames:   
        log_file_obj = None
        local_work_path = None
        qm_mode = config.get('QM_mode', 0)
        frame_key = f"{pdb_id}_{frame}"

        if skip_already_by_frame and frame_key in already_calc_frame_keys:
            print(f"[Skip] {frame_key} 已在已算清单中，跳过预处理。")
            skipped_count += 1
            continue
        
        try:
            local_scratch_root = os.environ.get("SLURM_TMPDIR", os.environ.get("TMPDIR", "/tmp")) # 使用SLURM环境变量指定的临时目录（占用节点本地存储）
            # local_scratch_root = Path('./').resolve()  # 使用当前目录作为本地暂存盘根目录
            local_work_dir_name = f"job_{source_path.name}_{frame}_{random.randint(1000,9999)}"
            local_work_path = Path(local_scratch_root) / local_work_dir_name
            local_work_path.mkdir(parents=True, exist_ok=True)
            copy_inputs_to_local(source_path, local_work_path)
            print(f"[{source_path.name}] Frame {frame} 输入文件已复制到本地暂存盘: {local_work_path}")
            pdb_frame_id = f"{pdb_id}_{frame}"

            # 切换到对应的(集群)本地工作目录
            os.chdir(local_work_path)
            
            log_file_path = local_work_path / "log.out"
            log_file_obj = open(log_file_path, 'w', buffering=1)
            sys.stdout = log_file_obj
            sys.stderr = log_file_obj 
            
            print(f"作业运行节点: {os.uname().nodename}")
            print(f"=== 开始计算任务 (ORCA QM/MM 模式) Frame: {frame} ===")
            
            # --- 1. 预处理 (Sander/Cpptraj) ---
            ligand_residue_name,_ = run_analysis_pipeline(str(local_work_path), pdb_frame_id = pdb_frame_id, mapdir = config.get('mapdir','Maps/'), datasetMD = config.get('datasetMD',None))
            
            # --- 2. 定义 QM 区域 (Cut) ---
            # 这一步生成 pre-dictionary.dat，包含 QM 原子索引 (1-based)
            # 注意：不再运行 run_cap，因为 ORCA 内部会处理 Link Atom
            run_cut_protein_parmed(
                cutoff=float(config.get("qm_cutoff", 5.0)),
                ligand_residue_name=ligand_residue_name,
                pdb_frame_id=pdb_frame_id,
                QM_mode=qm_mode,
            )
            
            # --- 3. 准备电荷计算所需文件 ---
            # 将 pre-dictionary.dat 复制为 with_HL.dat，以便 make_monomers 读取
            # (因为 make_monomers 设计时是读取 cap 后的 with_HL.dat，但我们现在不食用cap逻辑，因此只需要它来算 QM 电荷)
            if os.path.exists("pre-dictionary.dat"):
                shutil.copy("pre-dictionary.dat", "with_HL.dat")
            else:
                raise FileNotFoundError("未生成 pre-dictionary.dat，切割步骤可能失败")

            # --- 4. 计算 QM 区域总电荷 ---
            # 我们只关心返回的 total_charge。忽略 qm_atoms(坐标), mm_env(点电荷) make_monomers 内部的逻辑是你验证过正确的
            print("[*] 正在计算 QM 区域总电荷...")
            _, total_charge, _, _ = make_monomers('Z2', ligand_residue_name, QM_mode = qm_mode)
            print(f"[+] 计算得到的 QM 区域总电荷: {total_charge}")

            # --- 5. 获取 QM 原子索引并转换格式 ---
            with open("with_HL.dat", 'r') as f:
                qmmm_dict = json.load(f)
            
            # 获取 1-based 索引并转换为 0-based (ORCA 要求)
            qm_indices_1based = qmmm_dict.get('QM', [])
            if not qm_indices_1based:
                raise ValueError("QM 区域原子列表为空！")
                
            qm_indices_0based = [int(i) - 1 for i in qm_indices_1based]
            
            # --- 6. 生成 ORCA 输入文件 ---
            # 文件名加入 frame 和 endpoint，防止循环中被覆盖，也和计算结果命名保持一致
            job_id = make_job_id(pdb_id, frame, len(qm_indices_0based), endpoint)
            if job_id in already_calc_full_keys:
                print(f"[Skip] {job_id} 已在已算清单中，跳过 ORCA 输入文件写出。")
                sys.stdout = original_stdout
                sys.stderr = original_stderr
                if log_file_obj:
                    log_file_obj.close()
                    log_file_obj = None
                skipped_count += 1
                continue

            scf_options = config.get('orca_input_blocks', {}).get('scf', {})
            scf_max_iter = scf_options.get('MaxIter') if isinstance(scf_options, dict) else None
            region_path = Path(f"{pdb_frame_id}.qmmm_region.json")
            if not region_path.exists():
                raise FileNotFoundError(f"未生成严格 QMMM 区域审计文件: {region_path}")
            region_metadata = finalize_qmmm_region_metadata(
                region_path,
                job_id=job_id,
                total_charge=total_charge,
                multiplicity=1,
                method=config['method'],
                max_iter=scf_max_iter,
            )
            if qm_mode == 1 and not region_metadata.get("strict_unbound_in_place_passed"):
                raise ValueError(f"{job_id} 未通过 strict unbound-in-place 结构审计")

            if output_dir:
                final_dest_name = job_id if output_layout == "job" else pdb_frame_id
                final_dest_path = output_dir / final_dest_name
            else:
                final_dest_path = source_path

            cx_inp_filename = f'{job_id}.inp'
            resource_metadata = None
            orca_mem = config['mem']
            orca_nthreads = config['nthreads']
            if str(config.get("resource_policy", "experimental")).lower() == "experimental":
                resource_plan = experimental_orca_resource_plan(
                    len(qm_indices_0based)
                )
                resource_metadata = resource_plan.as_dict()
                orca_mem = f"{resource_plan.maxcore_mb}MB"
                orca_nthreads = str(resource_plan.nprocs)
                with open(f"{job_id}.resource.json", "w") as resource_file:
                    json.dump(resource_metadata, resource_file, indent=2)
                print(
                    "[Resource] 动态 CPU+内存策略: "
                    f"QM={resource_plan.qm_atoms}, bin={resource_plan.bin_label}, "
                    f"nprocs={resource_plan.nprocs}, "
                    f"%maxcore={resource_plan.maxcore_mb} MB, "
                    f"推荐总内存={resource_plan.recommended_mem_gb} GB"
                )
            
            write_orca_file(
                qm_indices=qm_indices_0based,
                total_charge=total_charge,
                prmtop_path=f"{pdb_frame_id}_QMMM.prmtop",
                xyz_path=f'{pdb_frame_id}_QMMM.xyz',
                ORCA_FILE_PATH=cx_inp_filename,
                method=config['method'],
                mem=orca_mem,
                nthreads=orca_nthreads,
                # 其他选项传递给 orca_options
                orca_options=config.get('orca_input_blocks', {}),
                qmmm=(qm_mode != 2),
                resource_metadata=resource_metadata,
            )
            print("=== 计算任务结束 ===")

            # 恢复标准输出以便处理回传和日志
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            if log_file_obj:
                log_file_obj.close()
                log_file_obj = None
            
            print(f"[{source_path.name}] Frame {frame} 计算完成，开始回传...")

            # --- 结果回传 (根据需要调整回传后缀) ---
            # 增加 .ORCAFF.prms 和 _full.pdb 回传以便调试
            transfer_suffixes = [
                'log.out', '.inp', '.ORCAFF.prms', '.resource.json',
                '.qmmm_region.json', 'QMMM.prmtop', 'QMMM.cif', 'QMMM.xyz',
                'QMMM.pdb', 'QM.pdb', 'dry.pdb'
            ]
            
            final_dest_path.mkdir(parents=True, exist_ok=True)

            files_copied_count = 0
            for file_obj in local_work_path.iterdir():
                if file_obj.is_file():
                    should_copy = False
                    target_name = file_obj.name # 默认使用原文件名

                    for suffix in transfer_suffixes:
                        if file_obj.name.endswith(suffix):
                            should_copy = True
                            # 修改：如果是 log.out，添加 frame id 前缀防止覆盖
                            if file_obj.name == 'log.out':
                                target_name = f"{pdb_frame_id}.log"
                            break
                    
                    if should_copy:
                        try:
                            shutil.copy2(file_obj, final_dest_path / target_name)
                            files_copied_count += 1
                        except Exception as e:
                            print(f" [Error] 回传文件 {file_obj.name} 失败: {e}")

            processed_count += 1
        
        except Exception as e:
            # 异常处理：先恢复输出流，记录错误，然后 continue 继续下一个 frame
            if sys.stdout != original_stdout:
                sys.stdout = original_stdout
                sys.stderr = original_stderr
            if log_file_obj and not log_file_obj.closed:
                log_file_obj.close()
                log_file_obj = None
            
            error_msg = f"Frame {frame} 失败: {str(e)}"
            print(f"\n[Error] 处理目录 {source_path.name} 时失败: {error_msg}")
            traceback.print_exc()
            errors.append(error_msg)
            # 这里不能 return，而是 continue,因为要处理多帧数据
            continue
            
        finally:
            os.chdir(original_cwd)
            # 双重保险：恢复流
            if sys.stdout != original_stdout:
                sys.stdout = original_stdout
                sys.stderr = original_stderr
            if log_file_obj and not log_file_obj.closed:
                log_file_obj.close()
                
            if local_work_path and local_work_path.exists():
                try:
                    shutil.rmtree(local_work_path)
                except Exception:
                    pass

    # 循环结束后，根据处理情况返回
    if processed_count > 0:
        if errors:
            print(f"警告: 部分 frame 失败 ({len(errors)}/{len(best_frames)}).")
        if skipped_count:
            print(f"提示: 已跳过 {skipped_count} 个已算 frame.")
        return True, work_dir
    elif skipped_count > 0 and not errors:
        print(f"全部 {skipped_count} 个 frame 均已在已算清单中，未重新生成。")
        return True, work_dir
    else:
        # 如果一个都没成功
        return False, f"{work_dir}: 所有 Frame 均失败或无 Frame. Errors: {errors}"

if __name__ == "__main__":
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="项目 JSON 配置文件")
    pre_args, _ = pre_parser.parse_known_args()

    project_config = load_project_config(pre_args.config)
    options = single_file_options(project_config)
    paths = project_config.get("paths", {})
    workflow = project_config.get("workflow", {})

    parser = argparse.ArgumentParser(
        description="处理单个复合物文件夹并生成 ORCA 输入文件",
        parents=[pre_parser],
    )
    parser.add_argument("--dir", type=str, required=True, help="要处理的单个复合物文件夹路径")
    parser.add_argument("--output", type=str, default=paths.get("output_dir"), help="输出目录路径")
    parser.add_argument("--md_cpu", type=int, default=1, help="用于 Amber/Sander 预处理的 CPU 核心数")
    parser.add_argument("--n_clusters", type=int, default=int(workflow.get("n_clusters", 3)), help="每个轨迹聚成几类")
    parser.add_argument("--qm_mode", type=int, choices=[0, 1, 2], default=options["QM_mode"], help="QM区域模式: 0=complex, 1=protein, 2=ligand")
    parser.add_argument("--endpoint", type=str, default=options.get("endpoint_suffix", ""), help="写入输入文件名的 endpoint 后缀，例如 complex")
    parser.add_argument("--output_layout", choices=["frame", "job"], default=options.get("output_layout", "job"), help="输出目录布局: frame=<pdb>_<frame>, job=<pdb>_<frame>_<atoms>_<endpoint>")
    parser.add_argument("--already_calc", type=str, default=paths.get("already_calc"), help="已计算任务清单，用于跳过重复 complex")
    parser.add_argument("--skip_already_by_frame", action=argparse.BooleanOptionalAction, default=bool(workflow.get("skip_already_by_frame", True)), help="按 PDB+frame 在预处理前跳过已算任务")
    parser.add_argument(
        "--no_skip_already_by_frame",
        "--no-skip-already-by-frame",
        action="store_true",
        help="兼容旧参数: 只按完整 job id 跳过，不按 PDB+frame 预跳过",
    )
    parser.add_argument("--datasetMD", type=str, default=options.get("datasetMD"), help="覆盖 MD.hdf5 路径")
    parser.add_argument("--mapdir", type=str, default=options.get("mapdir"), help="覆盖 Maps 路径")
    parser.add_argument("--method", type=str, default=options.get("method"), help="覆盖 ORCA 方法")
    parser.add_argument("--mem", type=str, default=options.get("mem"), help="静态 ORCA maxcore 内存，例如 2GB")
    parser.add_argument("--orca_nthreads", type=str, default=options.get("nthreads"), help="覆盖 ORCA 输入中的 nprocs")
    parser.add_argument("--resource_policy", choices=["experimental", "static"], default=options.get("resource_policy", "experimental"), help="experimental=按 QM 原子数动态写 %%maxcore；static=使用 --mem/config 中的固定值")
    parser.add_argument(
        "--frames",
        nargs="+",
        default=None,
        help="显式指定要处理的 frame；支持空格或逗号分隔，例如 --frames 89 或 --frames 6,61,89",
    )
    args = parser.parse_args()

    options = dict(options)
    options["QM_mode"] = args.qm_mode
    options["endpoint_suffix"] = normalize_endpoint(args.endpoint)
    options["output_layout"] = args.output_layout
    options["datasetMD"] = args.datasetMD
    options["mapdir"] = args.mapdir
    options["method"] = args.method
    options["mem"] = args.mem
    options["nthreads"] = args.orca_nthreads
    options["resource_policy"] = args.resource_policy

    output_path = Path(args.output).resolve() if args.output else None
    explicit_frames = parse_frames_arg(args.frames)
    already_calc_full_keys, already_calc_frame_keys = load_already_calc_index(
        args.already_calc,
        endpoint=options["endpoint_suffix"] or "complex",
    )
    if args.already_calc:
        print(
            f"[Info] 已加载已算清单: 完整任务 {len(already_calc_full_keys)} 个，"
            f"PDB+frame {len(already_calc_frame_keys)} 个"
        )

    skip_by_frame = bool(args.skip_already_by_frame)
    if args.no_skip_already_by_frame:
        skip_by_frame = False

    success, msg = process_single_directory(
        work_dir=args.dir,
        config=options,
        output_dir=output_path,
        md_threads=args.md_cpu,
        n_clusters=args.n_clusters,
        frames=explicit_frames,
        already_calc_full_keys=already_calc_full_keys,
        already_calc_frame_keys=already_calc_frame_keys,
        skip_already_by_frame=skip_by_frame,
    )

    sys.exit(0 if success else 1)
