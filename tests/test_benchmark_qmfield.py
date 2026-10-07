"""Unit tests for shared QMField sampling helpers."""

from __future__ import annotations

import numpy as np

from benchmark.qmfield import stable_indices


def test_stable_indices_are_deterministic() -> None:
    first = stable_indices(total=1000, size=100, seed=42, system="1abc_1_TIP3P_complex")
    second = stable_indices(total=1000, size=100, seed=42, system="1abc_1_TIP3P_complex")
    np.testing.assert_array_equal(first, second)


def test_stable_indices_vary_with_seed_and_system() -> None:
    base = stable_indices(total=1000, size=100, seed=42, system="1abc_1_TIP3P_complex")
    other_seed = stable_indices(total=1000, size=100, seed=43, system="1abc_1_TIP3P_complex")
    other_system = stable_indices(total=1000, size=100, seed=42, system="2def_2_TIP3P_complex")
    assert not np.array_equal(base, other_seed)
    assert not np.array_equal(base, other_system)


def test_stable_indices_full_range_when_size_exceeds_total() -> None:
    selected = stable_indices(total=10, size=0, seed=42, system="1abc_1_TIP3P_complex")
    np.testing.assert_array_equal(selected, np.arange(10, dtype=np.int64))


def test_stable_indices_are_sorted_and_unique() -> None:
    selected = stable_indices(total=5000, size=700, seed=7, system="3xyz_9_TIP3P_complex")
    assert len(selected) == 700
    assert len(set(selected.tolist())) == 700
    np.testing.assert_array_equal(selected, np.sort(selected))
