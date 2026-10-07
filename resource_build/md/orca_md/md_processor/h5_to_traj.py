# Legacy optional utility
#
# The supported release workflow is ``get_single_file.py``.  This historical
# HDF5-to-NetCDF converter is retained for users who already have ``pytraj``;
# it is not part of the minimal release environment or smoke tests.
# ==========================================
# 调用方法 (Function Usage):
# ==========================================
# 1. 保存为文件，例如 src/data/processing/h5_to_traj.py
# 2. 在其他脚本中引用并调用:
#
# from src.data.processing.h5_to_traj import convert_h5_to_traj
#
# convert_h5_to_traj(
#     struct_code="11GS",
#     dataset_md_path="data/MD/h5_files/tiny_md.hdf5",
#     out_filename="test_traj.nc",
#     rst_path="data/MD/restart/"  # 可选，默认为 "data/MD/restart/"
# )
# ==========================================

import pickle
import h5py
import argparse
import numpy as np
import pytraj as pt
import os
import sys

def get_entries(struct, f):
    """
    Get the trajectory coordinates from the h5 file.
    Args:
    struct (str): PDB code of the structure
    f (h5py file): h5py file containing the dataset
    """
    # Fix potential path issue if struct is not directly at root or key needs adjustment
    trajectory_coordinates = f.get(os.path.join(struct, 'trajectory_coordinates'))
    return trajectory_coordinates

def open_restart_file(struct, rstPath):
    """
    Open the restart file of the structure.
    Args:
    struct (str): PDB code of the structure
    rstPath (str): Path to the directory of the structures
    """
    # Ensure struct matches folder naming (usually lower case in filesystem)
    traj = pt.iterload(os.path.join(rstPath, struct, "production.rst"), 
                       os.path.join(rstPath, struct, "production.top"))
    return traj

def create_new_traj(traj, h5_coordinates):
    """
    Coordinates from h5 file are appended as frames to stripped traj.  
    Args:
    traj (pytraj trajectory): Trajectory from the restart file
    h5_coordinates (np.array): Coordinates
    """
    # Note: Depending on input shape, this expand_dims might need verification
    # Assuming h5_coordinates is [Frames, Atoms, 3] or similar
    h5_coordinates = np.expand_dims(h5_coordinates, axis=2)
    
    for frameNum in range(np.shape(h5_coordinates)[0]):
        frame = pt.Frame()
        # Optimization note: looping atoms is slow, but kept to preserve original logic
        for i in range(traj.n_atoms):
            frame.append_xyz(h5_coordinates[frameNum][i])
        traj.append(frame)
    
    # Return from 1: to exclude the initial frame from the restart file if needed
    return traj[1:]

def create_topology(topNameNew, file_top, mask):
    """
    A stripped toplogy is written to file.
    Args:
    topNameNew (str): Name of the new topology file
    file_top (str): Original topology file
    mask (str): Mask to strip the topology
    """
    top = pt.load_topology(file_top)
    top = pt.strip(top, "!({})".format(mask))
    top.save(topNameNew)

def convert_h5_to_traj(struct_code, dataset_md_path, out_filename, rst_path="data/MD/restart/", mask="!:WAT,Na+,Cl-"):
    """
    主处理函数：将 HDF5 数据转换为轨迹文件 (.nc) 并生成对应的拓扑文件 (.top)。
    
    Args:
        struct_code (str): 结构 PDB 代码 (e.g., "11GS").
        dataset_md_path (str): HDF5 数据集路径.
        out_filename (str): 输出轨迹文件名 (e.g., "output.nc").
        rst_path (str): restart 文件目录路径.
        mask (str): 用于剥离拓扑的掩码 (默认: "!:WAT,Na+,Cl-").
    """
    print(f"Processing structure: {struct_code}...")
    
    # Lowercase struct for filesystem paths usually, but keep logic consistent with original
    struct_fs_name = struct_code.lower() 
    
    # 1. Load reference trajectory/topology
    try:
        traj = open_restart_file(struct_fs_name, rst_path)
    except Exception as e:
        print(f"Error loading restart files for {struct_code}: {e}")
        return

    # 2. Read HDF5 coordinates
    try:
        with h5py.File(dataset_md_path, 'r') as f:
            # Note: Original code uses 'struct' (potentially uppercase) for HDF5 key lookup
            h5_coordinates = get_entries(struct_code, f)
            if h5_coordinates is None:
                raise ValueError(f"Could not find coordinates for {struct_code} in HDF5.")
            
            # Read into memory to avoid closed file issues after context exit
            h5_coords_data = np.array(h5_coordinates)
    except Exception as e:
        print(f"Error reading HDF5 file: {e}")
        return

    # 3. Create new trajectory
    # Apply mask to the template trajectory first
    stripped_traj = traj[mask]
    
    print("Creating new trajectory frames (this may take a while)...")
    new_traj = create_new_traj(stripped_traj, h5_coords_data)
    
    # 4. Save Trajectory
    print(f"Saving trajectory to {out_filename}...")
    pt.write_traj(out_filename, new_traj, overwrite=True)
    
    # 5. Save Topology
    out_top_name = out_filename.split(".")[0] + ".top"
    original_top_path = os.path.join(rst_path, struct_fs_name, "production.top")
    
    print(f"Saving topology to {out_top_name}...")
    create_topology(out_top_name, original_top_path, mask)
    
    print("Conversion completed successfully.")

if __name__ == "__main__":
    # 保留命令行调用功能
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--struct", required=True, help="pdb code of struct to convert e.g. 11GS, use capital letters")
    parser.add_argument("-dMD", "--datasetMD", required=False, help="MD dataset in hdf5 format, e.g. MD_dataset_mapped.hdf5", type=str)
    parser.add_argument("-oF", "--outFilename", required=False, help="Name of the outfile. The name specifies the format. Use XXX.nc for netcdf.", type=str)
    parser.add_argument("-r", "--rstPath", required=False, help="Path to the directory of the structures", default="data/MD/restart/", type=str)

    args = parser.parse_args()

    # 调用封装好的函数
    convert_h5_to_traj(
        struct_code=args.struct,
        dataset_md_path=args.datasetMD,
        out_filename=args.outFilename,
        rst_path=args.rstPath
    )
