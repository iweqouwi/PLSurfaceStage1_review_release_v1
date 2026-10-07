#!/usr/bin/env python3
"""Evaluate r2SCAN-3c wavefunctions on controlled elemental core shells.

Each rank receives a deterministic stride of selected systems.  Density and
gradient labels are evaluated at the exact float32 coordinates later supplied
to PaiNN, avoiding a target/input coordinate mismatch in the steep core field.
Large NPZ artifacts belong on NAS; rank JSON files make interrupted generation
auditable and mergeable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from deepdft_dataset.utils.calc_density_property import (  # noqa: E402
    eval_rho_grad_with_context,
    load_wavefunction_context,
    release_wavefunction_context,
)
from plsurface_common.surface import DEFAULT_VDW_ANGS, VDW_RADII_ANGS  # noqa: E402
from common import sha256_file  # noqa: E402


# A sub-0.01 shell is intentionally retained only as a numerical-stability
# diagnostic.  Regression tools explicitly exclude it.  Heavy elements keep
# the same inner coverage, then add dense samples across 0.20--0.25 and a
# tail through 0.60 so a selected b_Z is evidence-backed rather than inferred
# from a sparse endpoint.
DEFAULT_LIGHT_RADII = (
    "0.005,0.010,0.015,0.020,0.025,0.030,0.035,0.040,0.045,0.050,"
    "0.055,0.060,0.065,0.070,0.075,0.080,0.085,0.090,0.095,0.100,"
    "0.110,0.120,0.130,0.140,0.150,0.160,0.180,0.200"
)
DEFAULT_HEAVY_RADII = (
    "0.005,0.010,0.015,0.020,0.025,0.030,0.035,0.040,0.045,0.050,"
    "0.055,0.060,0.065,0.070,0.075,0.080,0.085,0.090,0.095,0.100,"
    "0.110,0.120,0.130,0.140,0.150,0.160,0.180,0.200,0.205,0.210,"
    "0.215,0.220,0.225,0.230,0.235,0.240,0.245,0.250,0.275,0.300,"
    "0.350,0.400,0.500,0.600"
)
DEFAULT_HEAVY_ELEMENTS = "15,16,17,35,53"
PARTITIONS = (
    "train",
    "validation",
    "test",
    "prior_fit",
    "prior_degree_select",
    "route_selection",
    "test_audit",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--center-manifest", type=Path, required=True)
    parser.add_argument("--partition", choices=PARTITIONS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--directions", type=int, required=True)
    parser.add_argument(
        "--radii",
        help="Legacy common radius list. When supplied, it overrides the element-aware default plan.",
    )
    parser.add_argument("--light-radii", default=DEFAULT_LIGHT_RADII)
    parser.add_argument("--heavy-radii", default=DEFAULT_HEAVY_RADII)
    parser.add_argument("--heavy-elements", default=DEFAULT_HEAVY_ELEMENTS)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--min-batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def parse_radii(value: str, *, label: str) -> np.ndarray:
    radii = np.asarray([float(item) for item in value.split(",")], dtype=np.float64)
    if not len(radii) or np.any(np.diff(radii) <= 0) or radii[0] <= 0:
        raise ValueError(f"{label} radii must be strictly increasing and positive")
    return radii


def fibonacci_sphere(count: int) -> np.ndarray:
    if count < 1:
        raise ValueError("direction count must be positive")
    index = np.arange(count, dtype=np.float64)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    z = 1.0 - 2.0 * (index + 0.5) / count
    radial = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.column_stack((
        radial * np.cos(golden_angle * index),
        radial * np.sin(golden_angle * index),
        z,
    ))


def rotated_directions(
    base: np.ndarray,
    *,
    seed: int,
    partition: str,
    system_id: str,
    atom_index: int,
) -> np.ndarray:
    payload = f"{seed}:{partition}:{system_id}:{atom_index}".encode("utf-8")
    value = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")
    rng = np.random.default_rng(value)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1.0
    return base @ rotation


def evaluate_with_retry(points: np.ndarray, context, batch_size: int, min_batch: int):
    batch = max(1, int(batch_size))
    minimum = max(1, int(min_batch))
    while True:
        try:
            rho, grad = eval_rho_grad_with_context(points, context, batch)
            return rho, grad, batch
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}".lower()
            memory_error = any(token in message for token in (
                "out of memory", "outofmemory", "memoryallocation",
                "failed to allocate", "cudaerrorinvalidvalue",
            ))
            next_batch = max(minimum, batch // 2)
            if not memory_error or next_batch >= batch:
                raise
            print(f"rho/grad batch={batch} failed; retry={next_batch}: {exc}", flush=True)
            batch = next_batch


def main() -> None:
    args = parse_args()
    if not 0 <= args.rank < args.world_size:
        raise ValueError("rank must satisfy 0 <= rank < world_size")
    manifest = json.loads(args.center_manifest.read_text())
    selections = manifest["partitions"][args.partition]["centers"]
    common_radii = parse_radii(args.radii, label="common") if args.radii else None
    light_radii = parse_radii(args.light_radii, label="light")
    heavy_radii = parse_radii(args.heavy_radii, label="heavy")
    heavy_elements = {
        int(value.strip()) for value in args.heavy_elements.split(",") if value.strip()
    }
    if not heavy_elements:
        raise ValueError("--heavy-elements must not be empty")
    radial_plan_by_element = {
        int(center["element"]): (
            common_radii if common_radii is not None else (
                heavy_radii if int(center["element"]) in heavy_elements else light_radii
            )
        ).tolist()
        for center in selections
    }

    by_system: dict[int, list[dict]] = defaultdict(list)
    for center_id, selection in enumerate(selections):
        row = dict(selection)
        row["center_id"] = center_id
        by_system[int(row["dataset_index"])].append(row)
    assigned = sorted(by_system)[args.rank::args.world_size]

    output_dir = args.output_dir.expanduser().resolve()
    systems_dir = output_dir / "systems"
    systems_dir.mkdir(parents=True, exist_ok=True)
    directions_base = fibonacci_sphere(args.directions)
    records = []
    failures = []
    started = time.time()

    for ordinal, dataset_index in enumerate(assigned, 1):
        centers = sorted(
            by_system[dataset_index],
            key=lambda row: (int(row["element"]), int(row["atom_index"])),
        )
        system_id = centers[0]["system_id"]
        source_h5 = Path(centers[0]["source_h5"])
        context = None
        try:
            if any(row["system_id"] != system_id or Path(row["source_h5"]) != source_h5 for row in centers):
                raise ValueError("one dataset index maps to inconsistent sources")
            with h5py.File(source_h5, "r") as handle:
                group = handle[system_id]
                atom_xyz = group["qm/positions_angs"][:].astype(np.float64)
                atom_numbers = group["qm/atomic_numbers"][:].astype(np.int64)
                raw_chk = group["metadata/chk_path"][()]
                chk_path = Path(raw_chk.decode() if isinstance(raw_chk, bytes) else str(raw_chk))

            point_blocks = []
            element_values = []
            atom_values = []
            center_values = []
            nominal_norm_values = []
            direction_values = []
            center_xyz_values = []
            selection_reason_values = []
            forced_anomaly_values = []
            pdb_group_values = []
            for center in centers:
                element = int(center["element"])
                atom_index = int(center["atom_index"])
                if int(atom_numbers[atom_index]) != element:
                    raise ValueError(f"atomic-number mismatch for center {center}")
                directions = rotated_directions(
                    directions_base,
                    seed=args.seed,
                    partition=args.partition,
                    system_id=system_id,
                    atom_index=atom_index,
                )
                vdw = float(VDW_RADII_ANGS.get(element, DEFAULT_VDW_ANGS))
                center_radii = radial_plan_by_element[element]
                selection_reasons = sorted(
                    {str(value) for value in center.get("selection_reasons", ["stratified"])}
                )
                selection_reason = json.dumps(selection_reasons, separators=(",", ":"))
                forced_anomaly = "forced_anomaly" in selection_reasons
                for radius in center_radii:
                    block = atom_xyz[atom_index] + directions * (vdw * float(radius))
                    point_blocks.append(block)
                    element_values.extend([element] * args.directions)
                    atom_values.extend([atom_index] * args.directions)
                    center_values.extend([int(center["center_id"])] * args.directions)
                    nominal_norm_values.extend([float(radius)] * args.directions)
                    direction_values.extend(range(args.directions))
                    center_xyz_values.extend([atom_xyz[atom_index].tolist()] * args.directions)
                    selection_reason_values.extend([selection_reason] * args.directions)
                    forced_anomaly_values.extend([forced_anomaly] * args.directions)
                    pdb_group_values.extend([str(center["pdb_group"])] * args.directions)

            # PaiNN consumes float32 coordinates, so wavefunction labels are
            # evaluated at those same rounded coordinates rather than the
            # preceding float64 construction.
            points = np.concatenate(point_blocks, axis=0).astype(np.float32)
            center_xyz_array = np.asarray(center_xyz_values, dtype=np.float32)
            element_array = np.asarray(element_values, dtype=np.int16)
            vdw_array = np.asarray(
                [VDW_RADII_ANGS.get(int(z), DEFAULT_VDW_ANGS) for z in element_array],
                dtype=np.float64,
            )
            radius_angs = np.linalg.norm(
                points.astype(np.float64) - center_xyz_array.astype(np.float64),
                axis=1,
            )
            actual_norm = radius_angs / vdw_array

            context = load_wavefunction_context(chk_path, args.gpu_id)
            rho, grad, batch_used = evaluate_with_retry(
                points,
                context,
                args.batch_size,
                args.min_batch_size,
            )
            if not np.all(np.isfinite(rho)) or not np.all(np.isfinite(grad)):
                raise FloatingPointError("nonfinite wavefunction label")

            safe_name = system_id.replace("/", "_")
            npz_path = systems_dir / f"{dataset_index:05d}_{safe_name}.npz"
            np.savez_compressed(
                npz_path,
                probe_xyz=points,
                probe_target=np.asarray(rho, dtype=np.float32),
                probe_grad_target=np.asarray(grad, dtype=np.float32),
                element=element_array,
                atom_index=np.asarray(atom_values, dtype=np.int32),
                center_id=np.asarray(center_values, dtype=np.int32),
                center_xyz=center_xyz_array,
                r_norm_nominal=np.asarray(nominal_norm_values, dtype=np.float32),
                r_norm=np.asarray(actual_norm, dtype=np.float32),
                radius_angs=np.asarray(radius_angs, dtype=np.float32),
                direction_id=np.asarray(direction_values, dtype=np.int16),
                selection_reasons=np.asarray(
                    selection_reason_values,
                    dtype=f"U{max(1, max(map(len, selection_reason_values), default=1))}",
                ),
                forced_anomaly_center=np.asarray(forced_anomaly_values, dtype=bool),
                pdb_group=np.asarray(
                    pdb_group_values,
                    dtype=f"U{max(1, max(map(len, pdb_group_values), default=1))}",
                ),
                dataset_index=np.asarray(dataset_index, dtype=np.int32),
                system_id=np.asarray(system_id),
                partition=np.asarray(args.partition),
            )
            records.append({
                "dataset_index": dataset_index,
                "system_id": system_id,
                "pdb_group": centers[0]["pdb_group"],
                "source_h5": str(source_h5.resolve()),
                "checkpoint": str(chk_path.resolve()),
                "npz": str(npz_path),
                "npz_sha256": sha256_file(npz_path),
                "centers": centers,
                "points": int(len(points)),
                "rho_grad_batch_used": int(batch_used),
            })
        except Exception as exc:
            failures.append({
                "dataset_index": dataset_index,
                "system_id": system_id,
                "source_h5": str(source_h5),
                "error": f"{type(exc).__name__}: {exc}",
            })
        finally:
            release_wavefunction_context(context)
        print(
            f"partition={args.partition} rank={args.rank} {ordinal}/{len(assigned)} "
            f"system={system_id} complete={len(records)} failed={len(failures)}",
            flush=True,
        )

    payload = {
        "schema": "qmfield-controlled-near-core-shell-rank-v1",
        "center_manifest": str(args.center_manifest.resolve()),
        "partition": args.partition,
        "rank": args.rank,
        "world_size": args.world_size,
        "gpu_id": args.gpu_id,
        "seed": args.seed,
        "directions": args.directions,
        "radial_plan": {
            "common_override": common_radii.tolist() if common_radii is not None else None,
            "light_radii": light_radii.tolist(),
            "heavy_radii": heavy_radii.tolist(),
            "heavy_elements": sorted(heavy_elements),
            "radii_by_element": {
                str(element): values
                for element, values in sorted(radial_plan_by_element.items())
            },
        },
        "assigned_systems": len(assigned),
        "completed_systems": len(records),
        "elapsed_seconds": time.time() - started,
        "records": records,
        "failures": failures,
    }
    rank_path = output_dir / f"rank{args.rank}.json"
    rank_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: value for key, value in payload.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
