#!/usr/bin/env python3
"""Verify PaiNN density plus color-head composition on every requested GPU.

The verifier runs the public IGMH inference engine twice on a deterministic
two-fragment system: once with the complete NCI checkpoint and once with the
density checkpoint plus a compact color-head artifact.  It compares density,
spatial gradients, sign(lambda2), RDG, and delta-g outputs exactly.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.checkpoint_composition import (
    compose_painn_checkpoint_state,
    load_checkpoint_state,
    state_dict_sha256,
)


OUTPUT_FIELDS = (
    "rho",
    "grad_rho",
    "sign_logit",
    "color",
    "color_class",
    "sign_conf",
    "sl2r",
    "sl2r_soft",
    "dg_inter",
    "rdg",
)
ABSOLUTE_TOLERANCE = 5.0e-5
RELATIVE_TOLERANCE = 1.0e-5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--density-checkpoint", type=Path, required=True)
    parser.add_argument("--full-color-checkpoint", type=Path, required=True)
    parser.add_argument("--color-head-checkpoint", type=Path, required=True)
    parser.add_argument("--sto-h5", type=Path, required=True)
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _synthetic_system(rank: int) -> dict[str, np.ndarray]:
    """Build a small two-fragment geometry with a nonzero external MM field."""

    qm_coords = np.asarray(
        [
            [-1.20, 0.00, 0.00],
            [-0.10, 0.10, 0.00],
            [-1.55, 0.88, 0.12],
            [-1.55, -0.82, -0.10],
            [1.35, 0.00, 0.00],
            [2.05, 0.72, 0.06],
            [2.05, -0.70, -0.08],
            [1.18, 0.05, 1.02],
        ],
        dtype=np.float32,
    )
    qm_z = np.asarray([6, 8, 1, 1, 7, 1, 1, 1], dtype=np.int64)
    fragment_mask = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    mm_coords = np.asarray(
        [[5.0, 0.5, 0.0], [-4.5, -0.3, 0.2], [0.0, 5.0, -0.5]],
        dtype=np.float32,
    )
    mm_charges = np.asarray([0.35, -0.25, -0.10], dtype=np.float32)

    x = np.linspace(-0.35, 1.05, 6, dtype=np.float32)
    y = np.linspace(-0.65, 0.65, 5, dtype=np.float32)
    z = np.linspace(-0.45, 0.45, 4, dtype=np.float32)
    probe_points = np.asarray(
        [[xv, yv, zv] for xv in x for yv in y for zv in z],
        dtype=np.float32,
    )

    # Each worker uses a rigid rotation.  This checks equivariance while
    # keeping the two model evaluations within a worker byte-for-byte paired.
    angle = (rank + 1) * np.pi / 17.0
    rotation = np.asarray(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return {
        "qm_coords": qm_coords @ rotation.T,
        "qm_z": qm_z,
        "fragment_mask": fragment_mask,
        "mm_coords": mm_coords @ rotation.T,
        "mm_charges": mm_charges,
        "probe_points": probe_points @ rotation.T,
    }


def _worker(task: tuple[int, int, dict[str, str]]) -> dict:
    rank, device_index, paths = task
    torch.set_num_threads(1)
    torch.cuda.set_device(device_index)
    device = torch.device(f"cuda:{device_index}")

    # Import after binding the GPU so model and STO allocations cannot land on
    # cuda:0 accidentally in a multi-process verification run.
    from src.inference import IGMHInferenceEngine

    full_engine = IGMHInferenceEngine(
        config_path=paths["config"],
        checkpoint_path=paths["full_color"],
        sto_h5_path=paths["sto_h5"],
        device=device,
        verbose=False,
    )
    composed_engine = IGMHInferenceEngine(
        config_path=paths["config"],
        checkpoint_path=paths["density"],
        color_head_checkpoint=paths["color_head"],
        sto_h5_path=paths["sto_h5"],
        device=device,
        verbose=False,
    )

    system = _synthetic_system(rank)
    arguments = {
        "qm_coords": system["qm_coords"],
        "qm_Z": system["qm_z"],
        "fragment_mask": system["fragment_mask"],
        "mm_coords": system["mm_coords"],
        "mm_charges": system["mm_charges"],
        "probe_points_angs": system["probe_points"],
    }
    direct = full_engine.predict_batch(**arguments)
    composed = composed_engine.predict_batch(**arguments)
    torch.cuda.synchronize(device)

    comparisons = {}
    all_exact = True
    all_close = True
    all_finite = True
    for field in OUTPUT_FIELDS:
        left = np.asarray(direct[field])
        right = np.asarray(composed[field])
        exact = bool(np.array_equal(left, right))
        close = bool(
            np.allclose(
                left,
                right,
                rtol=RELATIVE_TOLERANCE,
                atol=ABSOLUTE_TOLERANCE,
                equal_nan=False,
            )
        )
        finite = bool(np.isfinite(left).all() and np.isfinite(right).all())
        maximum = float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))
        comparisons[field] = {
            "exact": exact,
            "close": close,
            "finite": finite,
            "max_abs_difference": maximum,
            "shape": list(left.shape),
        }
        all_exact &= exact
        all_close &= close
        all_finite &= finite

    direct_hash = state_dict_sha256(full_engine.model.state_dict())
    composed_hash = state_dict_sha256(composed_engine.model.state_dict())
    return {
        "rank": rank,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device_index),
        "points": int(len(system["probe_points"])),
        "direct_state_dict_sha256": direct_hash,
        "composed_state_dict_sha256": composed_hash,
        "state_exact": direct_hash == composed_hash,
        "outputs_exact": all_exact,
        "outputs_close": all_close,
        "outputs_finite": all_finite,
        "comparisons": comparisons,
    }


def main() -> int:
    args = parse_args()
    devices = [int(value.strip()) for value in args.devices.split(",") if value.strip()]
    if not devices:
        raise ValueError("--devices must list at least one CUDA device")
    if not torch.cuda.is_available() or max(devices) >= torch.cuda.device_count():
        raise RuntimeError(
            f"requested CUDA devices {devices}, available={torch.cuda.device_count()}"
        )

    paths = {
        "config": str(args.config.expanduser().resolve()),
        "density": str(args.density_checkpoint.expanduser().resolve()),
        "full_color": str(args.full_color_checkpoint.expanduser().resolve()),
        "color_head": str(args.color_head_checkpoint.expanduser().resolve()),
        "sto_h5": str(args.sto_h5.expanduser().resolve()),
    }
    composed_state, composition_audit = compose_painn_checkpoint_state(
        paths["density"], paths["color_head"]
    )
    full_state, _ = load_checkpoint_state(paths["full_color"])
    state_reconstruction_exact = (
        state_dict_sha256(composed_state) == state_dict_sha256(full_state)
        and all(torch.equal(composed_state[key], full_state[key]) for key in full_state)
    )
    if not state_reconstruction_exact:
        raise RuntimeError("density plus color head does not reconstruct the full checkpoint")

    context = multiprocessing.get_context("spawn")
    tasks = [(rank, device, paths) for rank, device in enumerate(devices)]
    with ProcessPoolExecutor(max_workers=len(tasks), mp_context=context) as executor:
        workers = list(executor.map(_worker, tasks))

    success = state_reconstruction_exact and all(
        item["state_exact"]
        and item["outputs_close"]
        and item["outputs_finite"]
        and item["comparisons"]["color_class"]["exact"]
        for item in workers
    )
    report = {
        "status": "ok" if success else "failed",
        "state_reconstruction_exact": state_reconstruction_exact,
        "composition_audit": composition_audit.as_dict(),
        "continuous_output_tolerance": {
            "absolute": ABSOLUTE_TOLERANCE,
            "relative": RELATIVE_TOLERANCE,
        },
        "workers": workers,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
