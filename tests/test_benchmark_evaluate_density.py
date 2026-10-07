"""Focused contracts for the portable density benchmark evaluator."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from benchmark.evaluate_density import (
    ModelSpec,
    _global_spearman,
    build_parser,
    file_artifact,
    index_systems,
    metric_rows,
    portable_path,
    prediction_cache_artifact,
    resolve,
    select_audit_ids,
    select_model_specs,
)
from benchmark.spec import SystemRef
from benchmark.verify_suite import cache_root


def test_single_frozen_hdf5_is_indexed_without_directory_shards(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen.h5"
    with h5py.File(frozen, "w") as handle:
        handle.create_group("1ABC")
        handle.create_group("2DEF")

    indexed = index_systems(frozen, {"1abc", "2def"})

    assert list(indexed) == ["1abc", "2def"]
    assert {item.h5_path for item in indexed.values()} == {frozen}
    assert indexed["1abc"].system_id == "1ABC"


def test_resolve_expands_release_environment_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "portable data"
    monkeypatch.setenv("PLSURFACE_TEST_DATA_ROOT", str(data_root))

    assert resolve(tmp_path, "${PLSURFACE_TEST_DATA_ROOT}/audit.h5") == (
        data_root / "audit.h5"
    ).resolve()


def test_resolve_rejects_unset_environment_variables(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unresolved environment variable"):
        resolve(tmp_path, "${PLSURFACE_VARIABLE_THAT_DOES_NOT_EXIST}/audit.h5")


def test_artifact_paths_are_portable_under_the_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "release data"
    artifact = data_root / "hdf5" / "audit.h5"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"frozen")
    monkeypatch.setenv("PLSURFACE_DATA_ROOT", str(data_root))

    assert portable_path(artifact) == "${PLSURFACE_DATA_ROOT}/hdf5/audit.h5"
    assert file_artifact(artifact) == {
        "path": "${PLSURFACE_DATA_ROOT}/hdf5/audit.h5",
        "bytes": 6,
        "sha256": "ffb304816a1090313e833215c08dae3d209cfad1ffd1f674f0909a2ae99e1394",
    }


def test_verification_cache_defaults_inside_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PLSURFACE_DATA_ROOT", str(tmp_path / "release"))
    monkeypatch.delenv("PLSURFACE_TEST_CACHE_ROOT", raising=False)

    assert cache_root() == (tmp_path / "release" / "test_caches").resolve()


def test_prediction_cache_artifact_includes_its_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "release"
    cache = data_root / "test_caches" / "audit" / "density"
    cache.mkdir(parents=True)
    manifest = cache.parent / "manifest.json"
    manifest.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("PLSURFACE_DATA_ROOT", str(data_root))

    artifact = prediction_cache_artifact(cache)

    assert artifact["path"] == "${PLSURFACE_DATA_ROOT}/test_caches/audit/density"
    assert artifact["manifest"]["path"] == (
        "${PLSURFACE_DATA_ROOT}/test_caches/audit/manifest.json"
    )
    assert artifact["manifest"]["bytes"] == 3


def test_smoke_limit_is_applied_before_hdf5_indexing() -> None:
    ids = ["a", "b", "c", "d"]

    retained = select_audit_ids(ids, {"b"}, 2)

    assert retained == ["a", "c"]
    assert set(retained) == {"a", "c"}
    with pytest.raises(ValueError, match="non-negative"):
        select_audit_ids(ids, set(), -1)


def test_prediction_only_and_aggregate_only_are_mutually_exclusive() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--spec",
                "benchmark.yaml",
                "--prediction-only",
                "--aggregate-only",
            ]
        )


def test_only_models_selects_in_spec_order_and_rejects_unknown(tmp_path: Path) -> None:
    models = [
        ModelSpec("PaiNN", tmp_path / "p.yaml", tmp_path / "p.pt", None),
        ModelSpec("ChargeE3Net", tmp_path / "c.yaml", tmp_path / "c.pt", None),
    ]

    selected = select_model_specs(models, "ChargeE3Net,PaiNN")

    assert [item.name for item in selected] == ["PaiNN", "ChargeE3Net"]
    assert select_model_specs(models, "") is models
    with pytest.raises(ValueError, match="unknown names"):
        select_model_specs(models, "TypoNet")


def test_global_spearman_parallel_matches_serial(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    truth = rng.uniform(size=5000).astype(np.float32)
    truth_path = tmp_path / "truth.float32.bin"
    truth_memmap = np.memmap(truth_path, mode="w+", dtype=np.float32, shape=(5000,))
    truth_memmap[:] = truth
    truth_memmap.flush()
    del truth_memmap
    inputs = []
    for index in range(3):
        predicted = rng.uniform(size=5000).astype(np.float32)
        path = tmp_path / f"prediction.float32.bin.{index}"
        memmap = np.memmap(path, mode="w+", dtype=np.float32, shape=(5000,))
        memmap[:] = predicted
        memmap.flush()
        del memmap
        inputs.append((f"method-{index}", str(path)))
    serial = _global_spearman(truth_path, inputs, workers=1)
    parallel = _global_spearman(truth_path, inputs, workers=3)
    assert set(serial) == set(parallel)
    for method in serial:
        assert serial[method] == pytest.approx(parallel[method], abs=1e-12)


def test_metric_aggregation_reuses_scored_raw_point_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cache validation must not reread the HDF5 geometry for each model."""

    reference = SystemRef("1abc", tmp_path / "unused.h5")

    def fake_score_arrays(*_args, **_kwargs):
        return (
            {
                "truth": np.array([0.05, 0.2], dtype=np.float32),
                "indices": np.array([0, 2], dtype=np.int64),
            },
            {
                "raw_points": 3,
                "selected_points": 2,
                "iodine_excluded_points": 0,
                "gfn2_excluded_points": 0,
            },
        )

    expected_lengths: list[int] = []

    def fake_load_prediction(_path: Path, expected: int) -> np.ndarray:
        expected_lengths.append(expected)
        return np.array([0.04, 0.10, 0.22], dtype=np.float32)

    def forbidden_geometry_reload(_ref: SystemRef):
        raise AssertionError("metric aggregation must reuse score_arrays.raw_points")

    monkeypatch.setattr("benchmark.evaluate_density.score_arrays", fake_score_arrays)
    monkeypatch.setattr("benchmark.evaluate_density.load_prediction", fake_load_prediction)
    monkeypatch.setattr("benchmark.evaluate_density.load_system", forbidden_geometry_reload)

    metrics, coverage, unavailable = metric_rows(
        [reference],
        {"truth_paths": ["labels/rho_au"], "scoring": {}},
        tmp_path / "cache",
        ["PaiNN", "ChargeE3Net"],
        tmp_path / "scratch",
    )

    assert expected_lengths == [3, 3]
    assert set(metrics) == {"PaiNN", "ChargeE3Net"}
    assert coverage["evaluated_common_points"] == 2
    assert unavailable == []
