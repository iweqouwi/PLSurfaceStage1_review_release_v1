from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from deepdft_dataset.Pipeline_qmfield_dataset import scan_system_dirs
from deepdft_dataset.orca_qmmm_manifest import _atomic_number
from deepdft_dataset.samplers.adaptive_qm_field import (
    connected_component_ids,
    parsed_data_from_manifest,
)
from deepdft_dataset.utils.wavefunction_data import validate_wavefunction_structure


class _FakeMol:
    def __init__(self, coords: np.ndarray, z: np.ndarray):
        self._coords = np.asarray(coords, dtype=np.float64)
        self._z = np.asarray(z, dtype=np.int32)

    def atom_coords(self, unit: str = "Angstrom") -> np.ndarray:
        if unit != "Angstrom":
            raise AssertionError(unit)
        return self._coords

    def atom_charges(self) -> np.ndarray:
        return self._z


class Tip3pSupportTests(unittest.TestCase):
    def test_two_letter_sodium_is_not_silently_parsed_as_nitrogen(self) -> None:
        self.assertEqual(_atomic_number("Na"), 11)
        self.assertEqual(_atomic_number("N"), 7)

    def test_connected_component_ids_are_contiguous_and_deterministic(self) -> None:
        bonds = np.asarray([[3, 4], [1, 0], [4, 2]], dtype=np.int32)
        got = connected_component_ids(6, bonds)
        np.testing.assert_array_equal(got, np.asarray([0, 0, 1, 1, 1, 2], dtype=np.int16))

    def test_manifest_policy_preserves_binary_or_builds_components(self) -> None:
        manifest = {
            "system_id": "synthetic",
            "source_files": {"chk": "/tmp/synthetic.chk"},
            "qmmm_definition": {"qm_model_bonds": [[0, 1], [2, 3]]},
            "model_inputs": {
                "qm_model_coords": [[0, 0, 0], [0, 0, 1], [5, 0, 0], [5, 0, 1]],
                "qm_model_z": [8, 1, 8, 1],
                "fragment_mask": [1, 1, 1, 1],
                "mm_point_coords": [],
                "mm_point_charges": [],
            },
        }
        binary = parsed_data_from_manifest(manifest, component_policy="fragment_mask")
        connected = parsed_data_from_manifest(manifest, component_policy="connected_components")
        np.testing.assert_array_equal(binary["qm_component_id"], [1, 1, 1, 1])
        np.testing.assert_array_equal(connected["qm_component_id"], [0, 0, 1, 1])

    def test_scanner_accepts_reconstructable_raw_directory_and_skips_bad_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "good"
            bad = root / "bad"
            good.mkdir()
            bad.mkdir()
            for name in ("x.inp", "x.ORCAFF.prms", "xQMMM.xyz", "x.chk"):
                (good / name).touch()
            jobs = scan_system_dirs(root, "qmmm_region.json", set(), build_missing_manifests=True)
            self.assertEqual([path.name for path in jobs], ["good"])
            strict_jobs = scan_system_dirs(root, "qmmm_region.json", set(), build_missing_manifests=False)
            self.assertEqual(strict_jobs, [])

    def test_wavefunction_structure_validation_checks_coordinates_and_elements(self) -> None:
        coords = np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.9572]])
        z = np.asarray([8, 1])
        metrics = validate_wavefunction_structure(_FakeMol(coords + 1e-7, z), coords, z)
        self.assertEqual(metrics["atom_count"], 2)
        self.assertLess(metrics["coord_max_error_angs"], 1e-6)
        with self.assertRaisesRegex(ValueError, "atomic-number mismatch"):
            validate_wavefunction_structure(_FakeMol(coords, [8, 8]), coords, z)
        with self.assertRaisesRegex(ValueError, "coordinate mismatch"):
            validate_wavefunction_structure(_FakeMol(coords + 0.01, z), coords, z)


if __name__ == "__main__":
    unittest.main()
