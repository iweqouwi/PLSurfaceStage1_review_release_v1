"""ORCA/QM-MM manifest 复用与重建工具。

具体功能：
  1. 为新的 QMField 固化流程提供一个很薄的 manifest 入口。
  2. 优先读取每个体系目录中已经生成好的 ``qmmm_region.json``。
  3. 如果 manifest 缺失，可以从 ORCA QMMM 原始文件重建并写出。

用法示例：
  在 Python 中确认某个体系 manifest 可用：

    from deepdft_dataset.orca_qmmm_manifest import ensure_qmmm_manifest, build_orca_manifest

    manifest_path = ensure_qmmm_manifest("/mnt/nas/hk/orca_gas_r2scan3c_complex_dir/4lpf_79_10_complex")
    manifest = build_orca_manifest("/mnt/nas/hk/orca_gas_r2scan3c_complex_dir/4lpf_79_10_complex")

参数说明：
  system_dir:
      单个 ORCA/QM-MM 体系目录。
  manifest_name:
      manifest 文件名，默认 ``qmmm_region.json``。
  strict:
      为 True 时缺失关键字段会抛错；为 False 时只做文件存在性检查。
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from qmmm_region import ELEMENT_TO_Z, build_region_from_arrays, load_qmmm_manifest, write_qmmm_manifest


REQUIRED_TOP_KEYS = ("model_inputs", "qmmm_definition", "source_files", "system_id")
REQUIRED_MODEL_KEYS = ("qm_model_coords", "qm_model_z", "fragment_mask", "mm_point_coords", "mm_point_charges")

_LIGAND_RESNAMES = {"MOL", "LIG", "UNL", "UNK", "DRG"}
_WATER_RESNAMES = {"HOH", "WAT", "SOL", "TIP3", "TIP3P"}
_NON_LIGAND_HETATM_RESNAMES = _WATER_RESNAMES | {
    "LNK", "NA", "K", "CL", "CA", "MG", "ZN", "MN", "FE", "CU", "CO", "NI"
}


def _json_path(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve())
    except FileNotFoundError:
        return str(path)


def _norm_element(raw: str) -> str:
    text = "".join(ch for ch in str(raw).strip().upper() if ch.isalpha())
    if text in ELEMENT_TO_Z:
        return text
    return text[:1] if text else "C"


def _atomic_number(raw: str) -> int:
    text = str(raw).strip()
    if re.fullmatch(r"\d+", text):
        return int(text)
    element = _norm_element(text)
    if element not in ELEMENT_TO_Z:
        raise ValueError(f"unsupported element symbol {raw!r} (normalised={element!r})")
    return int(ELEMENT_TO_Z[element])


def _parse_index_tokens(raw: str) -> list[int]:
    out: list[int] = []
    for tok in re.findall(r"-?\d+\s*[:-]\s*-?\d+|-?\d+", raw):
        compact = re.sub(r"\s+", "", tok)
        if ":" in compact or "-" in compact[1:]:
            sep = ":" if ":" in compact else "-"
            a_s, b_s = compact.split(sep, 1)
            a, b = int(a_s), int(b_s)
            step = 1 if b >= a else -1
            out.extend(range(a, b + step, step))
        else:
            out.append(int(compact))
    return out


def _resolve_reference(system_dir: Path, name: str | None) -> Path | None:
    if not name:
        return None
    cleaned = name.strip().strip('"').strip("'")
    if not cleaned:
        return None
    p = Path(cleaned)
    if p.is_absolute():
        return p if p.exists() else None
    direct = system_dir / p
    if direct.exists():
        return direct
    matches = sorted(system_dir.glob(p.name))
    return matches[0] if matches else None


def _pick_file(system_dir: Path, patterns: Iterable[str], *, prefer: str | None = None) -> Path | None:
    if prefer:
        ref = _resolve_reference(system_dir, prefer)
        if ref is not None:
            return ref
    seen: set[Path] = set()
    out: list[Path] = []
    for pattern in patterns:
        for p in sorted(system_dir.glob(pattern)):
            if p.is_file() and p not in seen:
                out.append(p)
                seen.add(p)
    return out[0] if out else None


def _require_file(system_dir: Path, patterns: Iterable[str], label: str, *, prefer: str | None = None) -> Path:
    path = _pick_file(system_dir, patterns, prefer=prefer)
    if path is None:
        pats = ", ".join(patterns)
        raise FileNotFoundError(f"{system_dir.name}: cannot find {label} ({pats})")
    return path


def _parse_orca_inp(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    qm_match = re.search(r"\bQMAtoms\s*\{(?P<body>.*?)\}\s*end\b", text, flags=re.IGNORECASE | re.DOTALL)
    qm_indices = _parse_index_tokens(qm_match.group("body")) if qm_match else []

    orcaff = None
    m = re.search(r"\bORCAFFFilename\s+(?:\"([^\"]+)\"|'([^']+)'|(\S+))", text, flags=re.IGNORECASE)
    if m:
        orcaff = next(g for g in m.groups() if g)

    charge: int | None = None
    multiplicity: int | None = None
    xyz_filename: str | None = None
    inline_symbols: list[str] = []
    inline_coords: list[list[float]] = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("*"):
            continue
        parts = shlex.split(stripped)
        if len(parts) >= 4 and parts[0] == "*" and parts[1].lower() == "xyzfile":
            charge = int(float(parts[2]))
            multiplicity = int(float(parts[3]))
            xyz_filename = parts[4] if len(parts) >= 5 else None
        elif len(parts) >= 4 and parts[0] == "*" and parts[1].lower() == "xyz":
            charge = int(float(parts[2]))
            multiplicity = int(float(parts[3]))
            for raw in lines[i + 1 :]:
                row = raw.strip()
                if not row:
                    continue
                if row.startswith("*"):
                    break
                fields = row.split()
                if len(fields) < 4:
                    continue
                try:
                    inline_symbols.append(fields[0])
                    inline_coords.append([float(fields[1]), float(fields[2]), float(fields[3])])
                except ValueError:
                    continue

    return {
        "qm_indices": qm_indices,
        "charge": charge,
        "multiplicity": multiplicity,
        "orcaff_filename": orcaff,
        "xyz_filename": xyz_filename,
        "inline_symbols": inline_symbols,
        "inline_coords": inline_coords,
    }


def _parse_xyz(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        raise ValueError(f"{path}: empty xyz file")
    start = 0
    expected: int | None = None
    try:
        expected = int(lines[0].strip().split()[0])
        start = 2
    except (ValueError, IndexError):
        start = 0
    symbols: list[str] = []
    coords: list[list[float]] = []
    for line in lines[start:]:
        fields = line.split()
        if len(fields) < 4:
            continue
        try:
            x, y, z = float(fields[1]), float(fields[2]), float(fields[3])
        except ValueError:
            continue
        symbols.append(fields[0])
        coords.append([x, y, z])
        if expected is not None and len(symbols) >= expected:
            break
    if expected is not None and len(symbols) != expected:
        raise ValueError(f"{path}: xyz header says {expected} atoms, parsed {len(symbols)}")
    return symbols, np.asarray(coords, dtype=np.float32).reshape((-1, 3))


def _parse_cif_atom_site(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    symbols: list[str] = []
    coords: list[list[float]] = []
    i = 0
    while i < len(lines):
        if lines[i].strip().lower() != "loop_":
            i += 1
            continue
        i += 1
        headers: list[str] = []
        while i < len(lines) and lines[i].strip().startswith("_"):
            headers.append(lines[i].strip())
            i += 1
        if not headers or not any(h.startswith("_atom_site.") for h in headers):
            continue
        hmap = {h: j for j, h in enumerate(headers)}
        elem_i = hmap.get("_atom_site.type_symbol")
        x_i = hmap.get("_atom_site.Cartn_x")
        y_i = hmap.get("_atom_site.Cartn_y")
        z_i = hmap.get("_atom_site.Cartn_z")
        if elem_i is None or x_i is None or y_i is None or z_i is None:
            continue
        while i < len(lines):
            row = lines[i].strip()
            if not row or row.startswith("#") or row.startswith("_") or row.lower() == "loop_" or row.startswith("data_"):
                break
            try:
                fields = shlex.split(row)
            except ValueError:
                i += 1
                continue
            if len(fields) > max(elem_i, x_i, y_i, z_i):
                try:
                    symbols.append(fields[elem_i])
                    coords.append([float(fields[x_i]), float(fields[y_i]), float(fields[z_i])])
                except ValueError:
                    pass
            i += 1
        if coords:
            break
    if not coords:
        raise ValueError(f"{path}: cannot parse _atom_site Cartesian coordinates")
    return symbols, np.asarray(coords, dtype=np.float32).reshape((-1, 3))


def _parse_orcaff_prms(path: Path) -> dict[str, Any]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    charges: dict[int, float] = {}
    bonds: list[tuple[int, int]] = []
    atom_count: int | None = None

    i = 0
    while i < len(lines):
        section = lines[i].strip().lower()
        if section == "$atoms":
            i += 1
            if i < len(lines):
                fields = lines[i].split()
                if fields:
                    try:
                        atom_count = int(fields[0])
                    except ValueError:
                        atom_count = None
                i += 1
            while i < len(lines) and not lines[i].lstrip().startswith("$"):
                fields = lines[i].split()
                if len(fields) >= 3:
                    try:
                        idx = int(fields[0]) - 1
                        charges[idx] = float(fields[2])
                    except ValueError:
                        pass
                i += 1
            continue
        if section == "$bonds":
            i += 1
            if i < len(lines):
                i += 1
            while i < len(lines) and not lines[i].lstrip().startswith("$"):
                fields = lines[i].split()
                if len(fields) >= 2:
                    try:
                        a = int(fields[0]) - 1
                        b = int(fields[1]) - 1
                        if a >= 0 and b >= 0:
                            bonds.append((a, b))
                    except ValueError:
                        pass
                i += 1
            continue
        i += 1

    if not charges:
        raise ValueError(f"{path}: missing $atoms charges")
    if not bonds:
        raise ValueError(f"{path}: missing $bonds topology")
    return {"atom_count": atom_count, "charges": charges, "bonds": bonds}


def _parse_orca_out(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    out: dict[str, Any] = {}
    text = path.read_text(encoding="utf-8", errors="replace")
    label_map = {
        "embedding scheme": "embedding_scheme",
        "charge alteration scheme": "charge_alteration_scheme",
        "scaling factor for cs scheme": "charge_shift_scale",
        "point charges in qm calc. from mm atoms": "point_charges_from_mm_atoms",
        "from charge shift scheme": "point_charges_from_charge_shift",
        "orca forcefield filename": "orcaff_filename",
        "size of qmmm system": "size_qmmm_system",
        "size of mm subsystem": "size_mm_subsystem",
        "size of qm subsystem": "size_qm_subsystem",
        "number of link atoms": "num_link_atoms",
        "size of qm subsystem plus link atoms": "size_qm_plus_link",
    }
    for line in text.splitlines():
        m = re.match(r"\s*(.*?)\s*\.\.\.\s*(.*?)\s*$", line)
        if m:
            label = re.sub(r"\s+", " ", m.group(1).strip().lower())
            key = label_map.get(label)
            if key:
                value = m.group(2).strip()
                number = re.search(r"[-+]?\d+(?:\.\d+)?", value)
                if key == "charge_shift_scale" and number:
                    out[key] = float(number.group(0))
                elif key.startswith("point_charges") or key.startswith("size_") or key == "num_link_atoms":
                    if number:
                        out[key] = int(float(number.group(0)))
                else:
                    out[key] = value
        created = re.search(r"Created\s+(\d+)\s+link atoms", line, flags=re.IGNORECASE)
        if created:
            out["created_link_atoms"] = int(created.group(1))
        read_pc = re.search(r"\((\d+)\s+point charges\)", line, flags=re.IGNORECASE)
        if read_pc:
            out["point_charges_read"] = int(read_pc.group(1))
    return out


def _parse_qm_pdb(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        rec_type = line[:6].strip()
        if rec_type not in {"ATOM", "HETATM"}:
            continue
        try:
            coord = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        except ValueError:
            fields = line.split()
            if len(fields) < 9:
                continue
            try:
                coord = [float(fields[5]), float(fields[6]), float(fields[7])]
            except ValueError:
                continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip()
        elem = line[76:78].strip() or re.sub(r"[^A-Za-z]", "", atom_name)[:2]
        records.append(
            {
                "record": rec_type,
                "atom_name": atom_name,
                "resname": resname,
                "element": elem,
                "coord": np.asarray(coord, dtype=np.float32),
                "is_link": resname.upper() == "LNK",
            }
        )
    return records


def _is_ligand_pdb_record(rec: dict[str, Any]) -> bool:
    resname = str(rec.get("resname", "")).upper()
    if resname in _LIGAND_RESNAMES:
        return True
    if rec.get("record") == "HETATM" and resname not in _NON_LIGAND_HETATM_RESNAMES:
        return True
    return False


def _normalise_qm_indices(qm_indices: list[int], n_atoms: int) -> list[int]:
    if not qm_indices:
        raise ValueError("ORCA input did not contain QMAtoms")
    bad = [i for i in qm_indices if i < 0 or i >= n_atoms]
    if bad and all(1 <= i <= n_atoms for i in qm_indices):
        converted = [i - 1 for i in qm_indices]
        if all(0 <= i < n_atoms for i in converted):
            return sorted(set(converted))
    if bad:
        raise ValueError(f"QMAtoms contains indices outside 0..{n_atoms - 1}: {bad[:8]}")
    return sorted(set(qm_indices))


def _qm_pdb_global_mapping(
    records: list[dict[str, Any]],
    qm_indices: list[int],
    coords: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """把 QM PDB 的非 link 记录映射到 QMMM 全局原子索引。"""

    real_records = [rec for rec in records if not rec.get("is_link")]
    if not real_records:
        return real_records, {}
    qm_coords = coords[qm_indices]
    mapping: dict[int, int] = {}
    if len(real_records) == len(qm_indices):
        diffs = [float(np.linalg.norm(rec["coord"] - qm_coords[i])) for i, rec in enumerate(real_records)]
        if diffs and max(diffs) <= 0.35:
            mapping = {i: qm_indices[i] for i in range(len(real_records))}
    if not mapping:
        used: set[int] = set()
        for local_i, rec in enumerate(real_records):
            d = np.linalg.norm(qm_coords - rec["coord"], axis=1)
            order = np.argsort(d)
            for qm_local in order:
                qm_local_int = int(qm_local)
                if qm_local_int not in used and float(d[qm_local_int]) <= 0.35:
                    used.add(qm_local_int)
                    mapping[local_i] = qm_indices[qm_local_int]
                    break
    return real_records, mapping


def _record_indices_from_qm_pdb(
    records: list[dict[str, Any]],
    qm_indices: list[int],
    coords: np.ndarray,
    predicate,
) -> list[int]:
    real_records, mapping = _qm_pdb_global_mapping(records, qm_indices, coords)
    return sorted({mapping[i] for i, rec in enumerate(real_records) if i in mapping and predicate(rec)})


def _ligand_indices_from_qm_pdb(records: list[dict[str, Any]], qm_indices: list[int], coords: np.ndarray) -> list[int]:
    return _record_indices_from_qm_pdb(records, qm_indices, coords, _is_ligand_pdb_record)


def _water_indices_from_qm_pdb(records: list[dict[str, Any]], qm_indices: list[int], coords: np.ndarray) -> list[int]:
    return _record_indices_from_qm_pdb(
        records,
        qm_indices,
        coords,
        lambda rec: str(rec.get("resname", "")).upper() in _WATER_RESNAMES,
    )


def _add_fragment_arrays(
    manifest: dict[str, Any],
    coords: np.ndarray,
    atomic_numbers: np.ndarray,
    qm_indices: list[int],
    ligand_indices: list[int],
    water_indices: list[int],
) -> None:
    ligand = set(int(i) for i in ligand_indices)
    water = set(int(i) for i in water_indices)
    ligand_order = [i for i in qm_indices if i in ligand]
    pocket_order = [i for i in qm_indices if i not in ligand]
    protein_order = [i for i in qm_indices if i not in ligand and i not in water]
    water_order = [i for i in qm_indices if i in water]
    manifest["fragments"] = {
        "ligand_numbers": atomic_numbers[ligand_order].astype(int).tolist(),
        "ligand_positions": coords[ligand_order].astype(float).tolist(),
        # pocket 保持历史语义：配体以外的整个 QM 环境，其中包含显式水。
        "pocket_numbers": atomic_numbers[pocket_order].astype(int).tolist(),
        "pocket_positions": coords[pocket_order].astype(float).tolist(),
        "protein_numbers": atomic_numbers[protein_order].astype(int).tolist(),
        "protein_positions": coords[protein_order].astype(float).tolist(),
        "water_numbers": atomic_numbers[water_order].astype(int).tolist(),
        "water_positions": coords[water_order].astype(float).tolist(),
    }


def _load_coordinates(system_dir: Path, inp_info: dict[str, Any]) -> tuple[list[str], np.ndarray, Path | None, Path | None]:
    xyz_path = _pick_file(system_dir, ("*QMMM.xyz", "*.xyz"), prefer=inp_info.get("xyz_filename"))
    if xyz_path is not None:
        symbols, coords = _parse_xyz(xyz_path)
        cif_path = _pick_file(system_dir, ("*QMMM.cif", "*.cif"))
        return symbols, coords, xyz_path, cif_path
    inline_symbols = list(inp_info.get("inline_symbols") or [])
    inline_coords = np.asarray(inp_info.get("inline_coords") or [], dtype=np.float32).reshape((-1, 3))
    if inline_symbols and len(inline_symbols) == len(inline_coords):
        cif_path = _pick_file(system_dir, ("*QMMM.cif", "*.cif"))
        return inline_symbols, inline_coords, None, cif_path
    cif_path = _require_file(system_dir, ("*QMMM.cif", "*.cif"), "QMMM coordinates")
    symbols, coords = _parse_cif_atom_site(cif_path)
    return symbols, coords, None, cif_path


def _build_orca_manifest_from_raw(
    system_dir: Path,
    manifest_name: str,
    *,
    write_manifest: bool = True,
) -> dict[str, Any]:
    inp_path = _require_file(system_dir, ("*.inp",), "ORCA input")
    inp_info = _parse_orca_inp(inp_path)
    orcaff_path = _require_file(system_dir, ("*.ORCAFF.prms",), "ORCA force-field file", prefer=inp_info.get("orcaff_filename"))
    symbols, coords, xyz_path, cif_path = _load_coordinates(system_dir, inp_info)
    orcaff = _parse_orcaff_prms(orcaff_path)

    n_atoms = len(coords)
    if n_atoms == 0:
        raise ValueError(f"{system_dir.name}: no QMMM coordinates parsed")
    if orcaff.get("atom_count") not in {None, n_atoms}:
        raise ValueError(f"{system_dir.name}: ORCAFF atom count {orcaff.get('atom_count')} != coordinate count {n_atoms}")

    qm_indices = _normalise_qm_indices(list(inp_info.get("qm_indices", [])), n_atoms)
    qm_set = set(qm_indices)

    atomic_numbers = np.asarray([_atomic_number(s) for s in symbols], dtype=np.int16)
    if len(atomic_numbers) != n_atoms:
        raise ValueError(f"{system_dir.name}: atomic number count mismatch")

    charges = np.zeros((n_atoms,), dtype=np.float32)
    known_charge = np.zeros((n_atoms,), dtype=bool)
    for idx, q in orcaff["charges"].items():
        if 0 <= idx < n_atoms:
            charges[idx] = float(q)
            known_charge[idx] = True
    missing_mm = [i for i in range(n_atoms) if i not in qm_set and not bool(known_charge[i])]
    if missing_mm:
        raise ValueError(f"{system_dir.name}: ORCAFF missing MM charges for atoms {missing_mm[:8]}")

    bonds = [(int(a), int(b)) for a, b in orcaff["bonds"] if 0 <= int(a) < n_atoms and 0 <= int(b) < n_atoms]
    out_path = _pick_file(system_dir, (f"{inp_path.stem}.out", "*.out"))
    out_info = _parse_orca_out(out_path)
    scheme = out_info.get("charge_alteration_scheme", "cs")
    cs_scale = float(out_info.get("charge_shift_scale", 0.06))

    qm_pdb_path = _pick_file(system_dir, ("*QM.pdb", "*_QM.pdb"))
    qm_pdb_records = _parse_qm_pdb(qm_pdb_path)
    ligand_indices = _ligand_indices_from_qm_pdb(qm_pdb_records, qm_indices, coords)
    water_indices = _water_indices_from_qm_pdb(qm_pdb_records, qm_indices, coords)

    chk_path = _pick_file(system_dir, (f"{system_dir.name}.chk", "*.chk"))
    source_files = {
        "orca_dir": _json_path(system_dir),
        "inp": _json_path(inp_path),
        "orcaff_prms": _json_path(orcaff_path),
    }
    optional_sources = {
        "qmmm_xyz": xyz_path,
        "qmmm_cif": cif_path,
        "qm_pdb": qm_pdb_path,
        "out": out_path,
        "chk": chk_path,
    }
    for key, path in optional_sources.items():
        value = _json_path(path)
        if value:
            source_files[key] = value

    manifest = build_region_from_arrays(
        system_id=system_dir.name,
        coords=coords,
        atomic_numbers=atomic_numbers,
        charges=charges,
        bonds=bonds,
        qm_indices=qm_indices,
        ligand_real_indices=ligand_indices,
        charge_alteration_scheme=scheme,
        charge_shift_scale=cs_scale,
        source_files=source_files,
        out_info=out_info,
    )
    manifest["orca_input"] = {
        "charge": inp_info.get("charge"),
        "multiplicity": inp_info.get("multiplicity"),
        "orcaff_filename": inp_info.get("orcaff_filename") or (orcaff_path.name if orcaff_path else None),
        "qm_atoms_count": len(qm_indices),
        "xyz_filename": inp_info.get("xyz_filename") or (xyz_path.name if xyz_path else None),
    }
    manifest["model_inputs"]["qm_model_source"] = "reconstructed_orca_qmmm"
    # 原子角色：0=protein/pocket，1=ligand，2=link H，3=explicit water。
    role = np.zeros(len(manifest["model_inputs"]["qm_model_z"]), dtype=np.uint8)
    local_from_global = {int(g): i for i, g in enumerate(qm_indices)}
    for global_i in ligand_indices:
        role[local_from_global[int(global_i)]] = 1
    for global_i in water_indices:
        role[local_from_global[int(global_i)]] = 3
    if len(role) > len(qm_indices):
        role[len(qm_indices) :] = 2
    manifest["model_inputs"]["atom_role"] = role
    manifest["model_inputs"]["water_atom_mask"] = (role == 3).astype(np.uint8)
    manifest["model_inputs"]["atom_role_definition"] = {
        "0": "protein_or_other_environment",
        "1": "ligand",
        "2": "link_hydrogen",
        "3": "explicit_water",
    }
    _add_fragment_arrays(manifest, coords, atomic_numbers, qm_indices, ligand_indices, water_indices)

    # Dataset preparation keeps the historical write-through behavior.  Analysis
    # jobs can disable it because the NAS wavefunction directories are source
    # data, not a cache owned by the analysis pipeline.
    if write_manifest:
        out_path_json = system_dir / manifest_name
        write_qmmm_manifest(manifest, out_path_json)
    return manifest


def ensure_qmmm_manifest(system_dir: str | Path, manifest_name: str = "qmmm_region.json") -> Path:
    """返回体系目录中的 manifest 路径；缺失时从 ORCA 原始文件重建。"""

    path = Path(system_dir) / manifest_name
    if not path.exists():
        build_orca_manifest(system_dir, manifest_name, strict=True, rebuild=True)
    return path


def validate_qmmm_manifest(manifest: dict[str, Any], *, source: str | Path = "<memory>") -> None:
    """检查 QMField 固化所需的最小 manifest 字段。"""

    missing = [key for key in REQUIRED_TOP_KEYS if key not in manifest]
    if missing:
        raise ValueError(f"{source}: manifest missing top-level keys: {missing}")
    model = manifest.get("model_inputs", {})
    missing_model = [key for key in REQUIRED_MODEL_KEYS if key not in model]
    if missing_model:
        raise ValueError(f"{source}: manifest.model_inputs missing keys: {missing_model}")


def build_orca_manifest(
    system_dir: str | Path,
    manifest_name: str = "qmmm_region.json",
    *,
    strict: bool = True,
    rebuild: bool = False,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """
    读取或从 ORCA 原始文件重建 ``qmmm_region.json`` 并返回 manifest 字典。

    默认保留已存在的 manifest，和当前数据流中“已有 manifest 是用户显式提供”
    的语义一致。传入 ``rebuild=True``，或 manifest 缺失时，会解析 `.inp`,
    `.ORCAFF.prms`, `.xyz/.cif`, `.out` 和可选 `QM.pdb`，再调用
    ``qmmm_region.build_region_from_arrays`` 统一构造 link atom 与 charge shift。
    """

    system_path = Path(system_dir)
    path = system_path / manifest_name
    if rebuild or not path.exists():
        manifest = _build_orca_manifest_from_raw(
            system_path,
            manifest_name,
            write_manifest=write_manifest,
        )
    else:
        manifest = load_qmmm_manifest(path)
    if strict:
        validate_qmmm_manifest(manifest, source=path)
    return manifest
