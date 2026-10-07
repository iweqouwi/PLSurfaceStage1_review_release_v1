"""Release contracts for neural IGMH HDF5 input and Gaussian cube export."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from check_quantum_attr.visualize_stage1 import scatter_to_regular_grid, write_cube_file
from src.inference import load_qmfield_model_inputs


def _write_qmfield_fixture(path: Path) -> None:
    manifest = {
        "system_id": "1abc_fixture",
        "model_inputs": {
            "qm_model_coords": [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]],
            "qm_model_z": [6, 8],
            "fragment_mask": [0, 1],
            "link_atom_mask": [0, 0],
            "mm_point_coords": [[5.0, 0.0, 0.0]],
            "mm_point_charges": [-0.2],
        },
    }
    with h5py.File(path, "w") as handle:
        group = handle.create_group("1abc_fixture")
        group.attrs["complete"] = True
        qm = group.create_group("qm")
        qm.create_dataset("positions_angs", data=np.asarray(manifest["model_inputs"]["qm_model_coords"], dtype=np.float32))
        qm.create_dataset("atomic_numbers", data=np.asarray([6, 8], dtype=np.int16))
        qm.create_dataset("component_id", data=np.asarray([0, 1], dtype=np.int16))
        qm.create_dataset("link_atom_mask", data=np.zeros(2, dtype=np.uint8))
        metadata = group.create_group("metadata")
        metadata.create_dataset("manifest_json", data=json.dumps(manifest).encode("utf-8"))


def test_frozen_qmfield_embedded_manifest_is_a_strict_input_adapter(tmp_path: Path) -> None:
    source = tmp_path / "fixture.h5"
    _write_qmfield_fixture(source)
    loaded = load_qmfield_model_inputs(source, "1abc")
    assert loaded["system_id"] == "1abc_fixture"
    np.testing.assert_array_equal(loaded["qm_z"], [6, 8])
    np.testing.assert_array_equal(loaded["fragment_mask"], [0, 1])
    np.testing.assert_allclose(loaded["mm_charges"], [-0.2])


def test_frozen_qmfield_rejects_manifest_dataset_disagreement(tmp_path: Path) -> None:
    source = tmp_path / "fixture.h5"
    _write_qmfield_fixture(source)
    with h5py.File(source, "r+") as handle:
        handle["1abc_fixture/qm/atomic_numbers"][1] = 7
    with pytest.raises(ValueError, match="manifest and QM datasets disagree"):
        load_qmfield_model_inputs(source, "1abc_fixture")


def test_sparse_grid_averages_duplicate_voxels_and_cube_has_exact_payload(tmp_path: Path) -> None:
    coords = np.asarray([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    values = np.asarray([1.0, 3.0, 5.0], dtype=np.float32)
    grid, info = scatter_to_regular_grid(coords, values, 1.0, 0, 100)
    assert grid.shape == (1, 1, 2)
    np.testing.assert_array_equal(grid, np.asarray([[[2.0, 5.0]]], dtype=np.float32))

    output = tmp_path / "field.cube"
    write_cube_file(output, "field", "units", np.zeros((1, 3)), [1], info, grid)
    lines = output.read_text(encoding="utf-8").splitlines()
    # Two comments, four grid/header rows and one atom row precede the values.
    payload = np.fromstring(" ".join(lines[7:]), sep=" ")
    np.testing.assert_array_equal(payload, [2.0, 5.0])
