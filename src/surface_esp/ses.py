"""MSMS solvent-excluded receptor surfaces and ligand-facing SBDD patches.

MaSIF and SurfDock construct a solvent-excluded (Connolly) surface with MSMS.
We reproduce that definition on receptor atoms only, then use the bound ligand
solely to select the 5 Å direct-contact and 8 Å context regions.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .system_loader import SurfaceAtomSet


# These are the explicit-atom radii used by the public MaSIF/SurfDock surface
# preparation code.  Extra elements use standard Bondi/Pauling-style values so
# a cofactor does not silently receive a carbon radius.
MASIF_VDW_RADII_ANGS = {
    "H": 1.20,
    "C": 1.74,
    "N": 1.54,
    "O": 1.40,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "Cl": 1.75,
    "Br": 1.85,
    "I": 1.98,
    "Na": 2.27,
    "Mg": 1.73,
    "K": 2.75,
    "Ca": 2.31,
    "Mn": 1.73,
    "Fe": 1.72,
    "Co": 1.67,
    "Ni": 1.63,
    "Cu": 1.40,
    "Zn": 1.39,
}


@dataclass(frozen=True)
class SurfaceMesh:
    """Triangulated full receptor SES returned by MSMS."""

    vertices_angs: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    nearest_atom_serial: np.ndarray
    probe_radius_angs: float
    density: float
    msms_binary: str
    msms_sha256: str


@dataclass(frozen=True)
class SurfacePatch:
    """Ligand-facing SES points with raw mesh and ~1 Å regular samples."""

    mesh: SurfaceMesh
    ligand_distance_angs: np.ndarray
    core_vertex_mask: np.ndarray
    context_vertex_mask: np.ndarray
    context_faces: np.ndarray
    sample_points_angs: np.ndarray
    sample_normals: np.ndarray
    sample_ligand_distance_angs: np.ndarray
    sample_core_mask: np.ndarray
    sample_context_mask: np.ndarray
    sample_source_vertex: np.ndarray
    sample_spacing_angs: float
    receptor_selection: str
    surface_semantics: str
    ligand_reference_source: str = "qm_model_ligand"


def resolve_msms_binary(explicit: str | Path | None = None) -> Path:
    """Resolve MSMS without downloading or mutating the caller's environment."""

    candidates = [explicit, os.environ.get("MSMS_BIN"), shutil.which("msms")]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser().resolve()
        if path.is_file() and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError(
        "MSMS executable not found. Pass --msms-bin, set MSMS_BIN, or install "
        "MSMS 2.6.x. The pipeline does not replace SES with SASA or a point cloud."
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _element_radius(element: str) -> float:
    key = str(element).strip()
    key = key[:1].upper() + key[1:].lower()
    if key in MASIF_VDW_RADII_ANGS:
        return float(MASIF_VDW_RADII_ANGS[key])
    raise ValueError(
        f"no audited MSMS radius for element {element!r}; add an explicit radius before use"
    )


def _write_xyzrn(path: Path, atoms: SurfaceAtomSet) -> None:
    """Write MSMS spheres with stable atom serials for vertex provenance."""

    with path.open("w", encoding="utf-8") as handle:
        for i, (coord, element) in enumerate(
            zip(atoms.receptor_coords_angs, atoms.receptor_elements), start=1
        ):
            radius = _element_radius(str(element))
            handle.write(
                f"{coord[0]:.8f} {coord[1]:.8f} {coord[2]:.8f} "
                f"{radius:.6f} 1 atom_{i}\n"
            )


def _read_msms_vertices(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 3:
        raise ValueError(f"{path}: incomplete MSMS vertex file")
    expected = int(lines[2].split()[0])
    coords: list[list[float]] = []
    normals: list[list[float]] = []
    atom_serial: list[int] = []
    for line in lines[3:]:
        fields = line.split()
        if len(fields) < 9:
            continue
        coords.append([float(fields[0]), float(fields[1]), float(fields[2])])
        normals.append([float(fields[3]), float(fields[4]), float(fields[5])])
        # Field 8 (one-based) is the closest input sphere number in MSMS 2.6.
        atom_serial.append(int(fields[7]) - 1)
    if len(coords) != expected:
        raise ValueError(f"{path}: header says {expected} vertices, read {len(coords)}")
    return (
        np.asarray(coords, dtype=np.float64).reshape((-1, 3)),
        np.asarray(normals, dtype=np.float64).reshape((-1, 3)),
        np.asarray(atom_serial, dtype=np.int32).reshape((-1,)),
    )


def _read_msms_faces(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 3:
        raise ValueError(f"{path}: incomplete MSMS face file")
    expected = int(lines[2].split()[0])
    faces = [
        [int(fields[0]) - 1, int(fields[1]) - 1, int(fields[2]) - 1]
        for line in lines[3:]
        if len(fields := line.split()) >= 3
    ]
    if len(faces) != expected:
        raise ValueError(f"{path}: header says {expected} faces, read {len(faces)}")
    return np.asarray(faces, dtype=np.int32).reshape((-1, 3))


def _msms_component_paths(root: Path) -> list[tuple[Path, Path]]:
    """Return paired MSMS component files in a stable, numerical order.

    With ``-all_components``, MSMS writes the primary component as
    ``<root>.vert/.face`` and further disconnected components as
    ``<root>_<integer>.vert/.face``.  The component-local face indices must
    not be mixed before their matching vertex files have been identified.
    """

    primary = (root.with_suffix(".vert"), root.with_suffix(".face"))
    if not primary[0].is_file() or not primary[1].is_file():
        missing = [str(path) for path in primary if not path.is_file()]
        raise ValueError(
            "MSMS primary component is incomplete; missing " + ", ".join(missing)
        )

    numbered: dict[int, dict[str, Path]] = {}
    prefix = f"{root.name}_"
    for path in root.parent.iterdir():
        if not path.is_file():
            continue
        suffix = path.suffix
        if suffix not in {".vert", ".face"} or not path.name.startswith(prefix):
            continue
        component_text = path.name[len(prefix) : -len(suffix)]
        if not component_text.isdecimal():
            continue
        component = int(component_text)
        kind = suffix[1:]
        numbered.setdefault(component, {})[kind] = path

    paths = [primary]
    for component in sorted(numbered):
        outputs = numbered[component]
        if "vert" not in outputs or "face" not in outputs:
            missing = ".vert" if "vert" not in outputs else ".face"
            raise ValueError(
                f"MSMS component {component} is incomplete; missing "
                f"{root.name}_{component}{missing}"
            )
        paths.append((outputs["vert"], outputs["face"]))
    return paths


def _read_msms_components(
    root: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load every MSMS component, retaining global atom and face provenance."""

    vertex_parts: list[np.ndarray] = []
    normal_parts: list[np.ndarray] = []
    atom_serial_parts: list[np.ndarray] = []
    face_parts: list[np.ndarray] = []
    vertex_offset = 0
    for vertex_path, face_path in _msms_component_paths(root):
        vertices, normals, atom_serial = _read_msms_vertices(vertex_path)
        faces = _read_msms_faces(face_path)
        if normals.shape != vertices.shape or atom_serial.shape != (len(vertices),):
            raise ValueError(
                f"{vertex_path}: inconsistent MSMS vertex provenance arrays"
            )
        # MSMS resets face indices for every disconnected component.  Validate
        # those local indices before adding an offset: otherwise a bad local
        # index could accidentally refer to a later merged component.
        if faces.size and (np.any(faces < 0) or np.any(faces >= len(vertices))):
            raise ValueError(
                f"{face_path}: face references a vertex outside its MSMS component"
            )
        vertex_parts.append(vertices)
        normal_parts.append(normals)
        # MSMS closest-sphere serials refer to the original xyzrn input, not to
        # a component-local atom list, so they are deliberately not offset.
        atom_serial_parts.append(atom_serial)
        face_parts.append(faces + vertex_offset)
        vertex_offset += len(vertices)

    return (
        np.concatenate(vertex_parts, axis=0),
        np.concatenate(normal_parts, axis=0),
        np.concatenate(atom_serial_parts, axis=0),
        np.concatenate(face_parts, axis=0),
    )


def run_msms(
    atoms: SurfaceAtomSet,
    *,
    msms_binary: str | Path | None = None,
    probe_radius_angs: float = 1.5,
    density: float = 3.0,
) -> SurfaceMesh:
    """Construct the full receptor SES with the MaSIF/SurfDock MSMS settings."""

    if probe_radius_angs <= 0 or density <= 0:
        raise ValueError("MSMS probe radius and density must be positive")
    binary = resolve_msms_binary(msms_binary)
    with tempfile.TemporaryDirectory(prefix="plsurface_msms_") as tmp:
        tmp_path = Path(tmp)
        xyzrn = tmp_path / "receptor.xyzrn"
        root = tmp_path / "receptor_ses"
        _write_xyzrn(xyzrn, atoms)
        command = [
            str(binary),
            "-if",
            str(xyzrn),
            "-of",
            str(root),
            "-probe_radius",
            f"{probe_radius_angs:.8g}",
            "-density",
            f"{density:.8g}",
            "-hdensity",
            f"{density:.8g}",
            "-all_components",
            "-no_area",
        ]
        proc = subprocess.run(command, text=True, capture_output=True, check=False)
        if (
            proc.returncode != 0
            or not root.with_suffix(".vert").exists()
            or not root.with_suffix(".face").exists()
        ):
            raise RuntimeError(
                "MSMS failed with return code "
                f"{proc.returncode}. stdout={proc.stdout[-2000:]!r} "
                f"stderr={proc.stderr[-2000:]!r}"
            )
        vertices, normals, atom_serial, faces = _read_msms_components(root)

    if vertices.size == 0 or faces.size == 0:
        raise RuntimeError("MSMS returned an empty receptor surface")
    if not np.all(np.isfinite(vertices)) or not np.all(np.isfinite(normals)):
        raise ValueError("MSMS returned nonfinite vertices or normals")
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError("MSMS face references a vertex outside the mesh")
    normal_lengths = np.linalg.norm(normals, axis=1)
    if np.any(normal_lengths < 0.95) or np.any(normal_lengths > 1.05):
        raise ValueError("MSMS returned a non-unit surface normal")
    if np.any(atom_serial < 0) or np.any(atom_serial >= len(atoms.receptor_coords_angs)):
        raise ValueError("MSMS vertex provenance contains an invalid input atom serial")
    return SurfaceMesh(
        vertices_angs=vertices,
        normals=normals,
        faces=faces,
        nearest_atom_serial=atom_serial,
        probe_radius_angs=float(probe_radius_angs),
        density=float(density),
        msms_binary=str(binary),
        msms_sha256=_file_sha256(binary),
    )


def _regular_surface_samples(
    vertices: np.ndarray,
    normals: np.ndarray,
    selected: np.ndarray,
    *,
    spacing_angs: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose one real SES vertex per voxel instead of moving points off-surface."""

    source = np.flatnonzero(selected)
    if source.size == 0:
        raise ValueError("ligand-facing SES patch is empty")
    points = vertices[source]
    origin = points.min(axis=0)
    voxels = np.floor((points - origin) / float(spacing_angs)).astype(np.int64)
    _, inverse = np.unique(voxels, axis=0, return_inverse=True)
    chosen: list[int] = []
    for voxel_id in range(int(inverse.max()) + 1):
        members = np.flatnonzero(inverse == voxel_id)
        centroid = points[members].mean(axis=0)
        local = members[np.argmin(np.sum((points[members] - centroid) ** 2, axis=1))]
        chosen.append(int(source[local]))
    chosen_array = np.asarray(chosen, dtype=np.int64)
    return vertices[chosen_array], normals[chosen_array], chosen_array


def build_binding_surface(
    atoms: SurfaceAtomSet,
    *,
    msms_binary: str | Path | None = None,
    probe_radius_angs: float = 1.5,
    density: float = 3.0,
    core_cutoff_angs: float = 5.0,
    context_cutoff_angs: float = 8.0,
    sample_spacing_angs: float = 1.0,
    workers: int = 1,
) -> SurfacePatch:
    """Build an SES and select its ligand-facing core/context patches.

    ``workers`` is deliberately explicit rather than using SciPy's ``-1``
    sentinel.  The strict production runner has four concurrent processes
    assigned six CPU cores each; allowing every KD-tree query to claim all
    host CPUs would defeat that 24-core allocation and cause severe
    oversubscription during MSMS patch construction.
    """

    if not 0 < core_cutoff_angs <= context_cutoff_angs:
        raise ValueError("patch cutoffs must satisfy 0 < core <= context")
    if sample_spacing_angs <= 0:
        raise ValueError("surface sample spacing must be positive")
    if int(workers) <= 0:
        raise ValueError("workers must be positive")
    mesh = run_msms(
        atoms,
        msms_binary=msms_binary,
        probe_radius_angs=probe_radius_angs,
        density=density,
    )
    distance = cKDTree(atoms.ligand_coords_angs).query(
        mesh.vertices_angs, k=1, workers=max(1, int(workers))
    )[0]
    core = distance <= float(core_cutoff_angs)
    context = distance <= float(context_cutoff_angs)
    context_faces = mesh.faces[np.all(context[mesh.faces], axis=1)]
    sample_points, sample_normals, source = _regular_surface_samples(
        mesh.vertices_angs,
        mesh.normals,
        context,
        spacing_angs=sample_spacing_angs,
    )
    sample_distance = distance[source]
    return SurfacePatch(
        mesh=mesh,
        ligand_distance_angs=distance,
        core_vertex_mask=core,
        context_vertex_mask=context,
        context_faces=context_faces,
        sample_points_angs=sample_points,
        sample_normals=sample_normals,
        sample_ligand_distance_angs=sample_distance,
        sample_core_mask=sample_distance <= float(core_cutoff_angs),
        sample_context_mask=sample_distance <= float(context_cutoff_angs),
        sample_source_vertex=source,
        sample_spacing_angs=float(sample_spacing_angs),
        receptor_selection=atoms.receptor_selection,
        surface_semantics=atoms.semantics,
        ligand_reference_source=atoms.ligand_reference_source,
    )
