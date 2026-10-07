"""Auditable NPZ/CSV/PLY artifacts for surface electrostatic potentials.

NPZ is the lossless machine-readable result.  CSV makes field semantics easy to
inspect, and PLY provides a lightweight point cloud for PyMOL/MeshLab/ParaView.
Every directory also contains JSON provenance and validation diagnostics.
"""

from __future__ import annotations

import csv
import json
import warnings
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .ses import SurfacePatch


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        if value.size > 200:
            return {"shape": list(value.shape), "dtype": str(value.dtype)}
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write deterministic UTF-8 JSON after converting NumPy/dataclass values."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_surface_mesh_npz(path: str | Path, patch: SurfacePatch) -> None:
    """Store the full SES mesh, patch masks, and regular-sample provenance."""

    np.savez_compressed(
        path,
        vertices_angs=patch.mesh.vertices_angs.astype(np.float32),
        normals=patch.mesh.normals.astype(np.float32),
        faces=patch.mesh.faces.astype(np.int32),
        nearest_atom_serial=patch.mesh.nearest_atom_serial.astype(np.int32),
        ligand_distance_angs=patch.ligand_distance_angs.astype(np.float32),
        core_vertex_mask=patch.core_vertex_mask,
        context_vertex_mask=patch.context_vertex_mask,
        context_faces=patch.context_faces.astype(np.int32),
        sample_points_angs=patch.sample_points_angs.astype(np.float32),
        sample_normals=patch.sample_normals.astype(np.float32),
        sample_ligand_distance_angs=patch.sample_ligand_distance_angs.astype(np.float32),
        sample_core_mask=patch.sample_core_mask,
        sample_context_mask=patch.sample_context_mask,
        sample_source_vertex=patch.sample_source_vertex.astype(np.int64),
    )


def write_sample_table(
    output_dir: str | Path,
    patch: SurfacePatch,
    fields: dict[str, np.ndarray],
) -> None:
    """Write lossless sample arrays plus a flat CSV for downstream analysis."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = len(patch.sample_points_angs)
    arrays = {
        "points_angs": patch.sample_points_angs.astype(np.float64),
        "normals": patch.sample_normals.astype(np.float64),
        "ligand_distance_angs": patch.sample_ligand_distance_angs.astype(np.float64),
        "is_core_5A": patch.sample_core_mask.astype(np.uint8),
        "is_context_8A": patch.sample_context_mask.astype(np.uint8),
        **{name: np.asarray(values, dtype=np.float64) for name, values in fields.items()},
    }
    invalid = {name: value.shape for name, value in arrays.items() if len(value) != n}
    if invalid:
        raise ValueError(f"surface sample field lengths differ: {invalid}")
    np.savez_compressed(out / "surface_esp_samples.npz", **arrays)

    scalar_fields = [name for name, value in arrays.items() if value.ndim == 1]
    headers = ["x_angs", "y_angs", "z_angs", "nx", "ny", "nz", *scalar_fields]
    with (out / "surface_esp_samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for i in range(n):
            writer.writerow(
                [
                    *patch.sample_points_angs[i].tolist(),
                    *patch.sample_normals[i].tolist(),
                    *[arrays[name][i].item() for name in scalar_fields],
                ]
            )
    _write_point_ply(out / "surface_esp_samples.ply", arrays, scalar_fields)


def _write_point_ply(path: Path, arrays: dict[str, np.ndarray], scalar_fields: list[str]) -> None:
    """Write an ASCII PLY point cloud with explicit ESP property names."""

    points = arrays["points_angs"]
    normals = arrays["normals"]
    safe_names = {name: name.replace("-", "_").replace("/", "_") for name in scalar_fields}
    with path.open("w", encoding="utf-8") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        for name in ("x", "y", "z", "nx", "ny", "nz"):
            handle.write(f"property double {name}\n")
        for name in scalar_fields:
            dtype = "uchar" if arrays[name].dtype == np.uint8 else "double"
            handle.write(f"property {dtype} {safe_names[name]}\n")
        handle.write("end_header\n")
        for i in range(len(points)):
            values = [*points[i], *normals[i], *[arrays[name][i] for name in scalar_fields]]
            handle.write(" ".join(str(value.item() if isinstance(value, np.generic) else value) for value in values))
            handle.write("\n")


def finite_metrics(predicted: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Return pointwise ESP error and rank/linear agreement statistics.

    The finite-value mask lets callers retain full surface arrays with NaNs at
    intentionally unreferenced points.  Correlations are undefined for a
    constant vector and are reported as ``nan`` in that degenerate case.
    """

    pred = np.asarray(predicted, dtype=np.float64).reshape((-1,))
    ref = np.asarray(reference, dtype=np.float64).reshape((-1,))
    if pred.shape != ref.shape:
        raise ValueError("predicted and reference arrays have different shapes")
    mask = np.isfinite(pred) & np.isfinite(ref)
    if not np.any(mask):
        raise ValueError("no finite values for validation metrics")
    error = pred[mask] - ref[mask]
    pred_finite = pred[mask]
    ref_finite = ref[mask]
    correlation = (
        float(np.corrcoef(pred_finite, ref_finite)[0, 1])
        if mask.sum() > 1
        and float(np.std(pred_finite)) > 0.0
        and float(np.std(ref_finite)) > 0.0
        else float("nan")
    )
    if mask.sum() > 1 and float(np.std(pred_finite)) > 0.0 and float(np.std(ref_finite)) > 0.0:
        # SciPy is already a core dependency of the SES pipeline.  Suppress
        # its constant-input warning because the explicit standard-deviation
        # guard above defines our public behaviour.
        from scipy.stats import spearmanr

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spearman = float(spearmanr(pred_finite, ref_finite).statistic)
    else:
        spearman = float("nan")
    return {
        "n": int(mask.sum()),
        "mae_au": float(np.mean(np.abs(error))),
        "rmse_au": float(np.sqrt(np.mean(error**2))),
        "max_abs_au": float(np.max(np.abs(error))),
        "p95_abs_au": float(np.quantile(np.abs(error), 0.95)),
        "bias_au": float(np.mean(error)),
        "pearson_r": correlation,
        "spearman_rho": spearman,
    }
