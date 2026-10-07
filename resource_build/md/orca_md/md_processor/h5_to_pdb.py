import pickle
import h5py
import numpy as np
import os

atomic_numbers_Map = {1:'H', 5:'B', 6:'C', 7:'N', 8:'O', 9:'F',11:'Na',12:'Mg',13:'Al',14:'Si',15:'P',16:'S',17:'Cl',19:'K',20:'Ca',34:'Se',35:'Br',53:'I'}

def get_maps(mapdir):
    """
    Load the maps
    Args:
        mapdir: path to the maps
    """
    # Ensure mapdir ends with / if not present, to match original concatenation logic
    if not mapdir.endswith('/'):
        mapdir += '/'
        
    residueMap = pickle.load(open(mapdir+'atoms_residue_map.pickle','rb'))
    typeMap = pickle.load(open(mapdir+'atoms_type_map.pickle','rb'))
    nameMap = pickle.load(open(mapdir+'atoms_name_map_for_pdb.pickle','rb'))
    return residueMap, typeMap, nameMap

def get_entries(struct, f, frame, atom_indices=None):
    """
    Get the entries of the hdf5 file
    Args:
        struct: pdb code
        f: hdf5 file
        frame: frame of the trajectory
    """
    trajectory_coordinates = f.get(struct+'/'+'trajectory_coordinates')[frame]
    atoms_type = f.get(struct+'/'+'atoms_type')
    atoms_number = f.get(struct+'/'+'atoms_number')
    atoms_residue = f.get(struct+'/'+'atoms_residue')
    molecules_begin_atom_index = f.get(struct+'/'+'molecules_begin_atom_index') 
    if atom_indices is not None:
        atom_indices = np.asarray(atom_indices, dtype=np.int64)
        trajectory_coordinates = trajectory_coordinates[atom_indices]
        atoms_type = atoms_type[atom_indices]
        atoms_number = atoms_number[atom_indices]
        atoms_residue = atoms_residue[atom_indices]
        # Kept molecule boundaries are no longer meaningful after an arbitrary
        # subset, so the PDB writer receives no extra TER boundaries.
        molecules_begin_atom_index = np.asarray([], dtype=np.int64)
    return trajectory_coordinates,atoms_type,atoms_number,atoms_residue,molecules_begin_atom_index

def get_entries_QM(struct, f):
    """
    Get the entries of the hdf5 file
    Args:
        struct: pdb code
        f: hdf5 file
    """
    x = f.get(struct+'/atom_properties/atom_properties_values/')[:,0]
    y = f.get(struct+'/atom_properties/atom_properties_values/')[:,1]
    z = f.get(struct+'/atom_properties/atom_properties_values/')[:,2]
    xyz = np.array([x,y,z]).T
    atoms_number = f.get(struct+'/'+'/atom_properties/atom_names')[:]  
    return xyz, atoms_number


def get_atom_name(i, atoms_number, residue_atom_index, residue_name, type_string, nameMap):
    """
    Get the atom name
    Args:
        i: atom index
        atoms_number: number of the atoms
        residue_atom_index: atom index within the residue
        residue_name: residue name
        type_string: type of the atom
        nameMap: dictionary
    """
    if residue_name == 'MOL':
        try:
            atom_name = atomic_numbers_Map[atoms_number[i]]+str(residue_atom_index)
        except KeyError:
            #print('KeyError', (residue_name, residue_atom_index-1, type_string))
            atom_name = atomic_numbers_Map[atoms_number[i]]+str(residue_atom_index)
    else:
        try:
            atom_name = nameMap[(residue_name, residue_atom_index-1, type_string)]
        except KeyError:
            #print('KeyError', (residue_name, residue_atom_index-1, type_string))
            atom_name = atomic_numbers_Map[atoms_number[i]]+str(residue_atom_index)
    return atom_name

def update_residue_indices(residue_number, i, type_string, atoms_type, atoms_residue, residue_name, residue_atom_index,residue_Map, typeMap):
    """
    If the atom sequence has O-N icnrease the residueNumber
    Args:
        residue_number: residue number
        i: atom index
        type_string: type of the atom
        atoms_type: type of the atoms
        atoms_residue: residue of the atoms
        residue_name: residue name
        residue_atom_index: atom index within the residue
        residue_Map: dictionary
        typeMap: dictionary
    """
    if i < len(atoms_type)-1:
        if type_string[0] == 'O' and typeMap[atoms_type[i+1]][0] == 'N' or residue_Map[atoms_residue[i+1]]=='MOL':
            # GLN and ASN have a O-N sequence within the AA. See nameMap (atoms_name_map_for_pdb.pickle)
            if not ((residue_name == 'GLN' and residue_atom_index in [12, 14]) or (residue_name == 'ASN' and residue_atom_index in [9, 11])):
                residue_number +=1
                residue_atom_index = 0
    return residue_number, residue_atom_index

def insert_TERS(i, molecules_begin_atom_index, residue_number, residue_atom_index, lines):
    """
    Add TER line if the next atom is the first atom of a new molecule
    Args:   
        i: atom index
        molecules_begin_atom_index: list of atom indices where a new molecule starts
        residue_number: residue number
        residue_atom_index: atom index within the residue
        lines: list of pdb lines
    """
    if i+1 in molecules_begin_atom_index:
        lines.append('TER')
        residue_number +=1
        residue_atom_index = 0
    return residue_number, residue_atom_index, lines

def create_pdb_lines_MD(trajectory_coordinates, atoms_type, atoms_number, atoms_residue, molecules_begin_atom_index, typeMap,residue_Map, nameMap):
    """

    Go through each atom line and bring the inputs in the pdb format
    Args:
        trajectory_coordinates: coordinates of the atoms
        atoms_type: type of the atoms
        atoms_number: number of the atoms
        atoms_residue: residue of the atoms
        molecules_begin_atom_index: list of atom indices where a new molecule starts
        typeMap: dictionary of atom types
        residue_Map: dictionary of residue names
        nameMap: dictionary
    
    """
    lines = []
    residue_number = 1
    residue_atom_index = 0
    for i in range(len(atoms_type)):
        residue_atom_index +=1
        type_string = typeMap[atoms_type[i]]
        residue_name = residue_Map[atoms_residue[i]]
        atom_name = get_atom_name(i, atoms_number, residue_atom_index, residue_name, type_string, nameMap)
        x,y,z = trajectory_coordinates[i][0],trajectory_coordinates[i][1],trajectory_coordinates[i][2]
        line = 'ATOM{0:7d}  {1:<4}{2:<4}{3:>5}    {4:8.3f}{5:8.3f}{6:8.3f}  1.00  0.00           {7:<5}'.format(i+1,atom_name,residue_name,residue_number,x,y,z,atomic_numbers_Map[atoms_number[i]])
        residue_number, residue_atom_index = update_residue_indices(residue_number, i, type_string, atoms_type, atoms_residue, residue_name, residue_atom_index,residue_Map, typeMap)
        lines.append(line)
        residue_number, residue_atom_index, lines = insert_TERS(i, molecules_begin_atom_index, residue_number, residue_atom_index, lines)
    return lines

def create_pdb_lines_QM(trajectory_coordinates, atoms_number, nameMap):
    """
    Go through each atom line and bring the inputs in the pdb format
    Args:
        trajectory_coordinates: coordinates of the atoms
        atoms_number: number of the atoms
        nameMap: dictionary
    """
    lines = []
    residue_number = 1
    residue_atom_index = 0
    for i in range(len(trajectory_coordinates[:])):
        residue_atom_index +=1
        x,y,z = trajectory_coordinates[i][0],trajectory_coordinates[i][1],trajectory_coordinates[i][2]
        line = 'ATOM{0:7d}  {1:<4}{2:<4}{3:>5}    {4:8.3f}{5:8.3f}{6:8.3f}  1.00  0.00           {7:<5}'.format(i+1,atomic_numbers_Map[int(atoms_number[i])]+str(i), 'MOL',residue_number,x,y,z,atomic_numbers_Map[int(atoms_number[i])])
        lines.append(line)
    return lines

def write_pdb(filepath, lines):
    """
    Write the pdb file
    Args:
        filename: name of the pdb file
        lines: list of pdb lines
    """
    with open(filepath, 'w') as of:
        for line in lines:
            of.write(line+'\n')

def process_hdf5_to_pdb(
    struct,
    target_pdb_path: str,
    datasetMD=None,
    datasetQM=None,
    frame=0,
    mapdir='Maps/',
    atom_indices=None,
):
    """
    Main function to process HDF5 datasets and generate PDB files.
    
    Args:
        struct (str): pdb code of struct to convert e.g. 11gs
        datasetMD (str, optional): MD dataset in hdf5 format, e.g. MD_dataset_mapped.hdf5
        datasetQM (str, optional): QM dataset in hdf5 format
        frame (int, optional): Frame of trajectory to convert. Defaults to 0.
        mapdir (str, optional): Path to maps. Defaults to 'Maps/'.
    """
    if datasetMD is None and datasetQM is None:
        raise ValueError("Provide datasetMD or datasetQM")
    residue_Map, typeMap, nameMap = get_maps(mapdir)
    target_pdb_filename = struct+'_'+str(frame)+'.pdb' 
    if datasetMD is not None:
        try:
            f = h5py.File(datasetMD, 'r')
            trajectory_coordinates, atoms_type, atoms_number, atoms_residue, molecules_begin_atom_index = get_entries(
                struct, f, frame, atom_indices=atom_indices
            )
            print('Generating pdb for MD dataset for ' + target_pdb_filename)
            lines = create_pdb_lines_MD(trajectory_coordinates, atoms_type, atoms_number, atoms_residue, molecules_begin_atom_index, typeMap,residue_Map, nameMap)
            write_pdb(target_pdb_path, lines)
        finally:
            if 'f' in locals(): f.close()

    if datasetQM is not None:
        print('Generating pdb for QM dataset for '+struct)
        try:
            f = h5py.File(datasetQM, 'r')
            coordinates, atoms_number = get_entries_QM(struct, f)
            print(coordinates, atoms_number)
            lines = create_pdb_lines_QM(coordinates, atoms_number, nameMap)
            write_pdb(struct, '_qm', lines)
        finally:
            if 'f' in locals(): f.close()

    if datasetQM is None and datasetMD is None:
        print('Please provide either a MD or a QM dataset name!')
    
