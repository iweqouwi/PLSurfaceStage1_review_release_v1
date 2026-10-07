"""Public-release boundary tests for the compact density/NCI interface."""

from __future__ import annotations

from pathlib import Path

import yaml

from benchmark.release_catalog import (
    DENSITY_SUITE_IDS,
    OPTIONAL_NCI_SUITE_IDS,
    density_spec_payload,
    load_catalog,
)
from benchmark.spec import load_spec
from benchmark.verify_suite import cache_reproduction_audit_failures


ROOT = Path(__file__).resolve().parents[1]


def test_catalog_exposes_only_the_three_density_and_three_optional_nci_suites() -> None:
    catalog = load_catalog()
    assert tuple(catalog["density_suites"]) == DENSITY_SUITE_IDS
    assert tuple(catalog["optional_nci_suites"]) == OPTIONAL_NCI_SUITE_IDS
    assert catalog["optional_nci_suites"]["r2scan3c"]["checkpoint"] == (
        "models/r2scan3c_charge3net_paper_archive/checkpoint.pt"
    )

    # A zero-shot model is still an r2SCAN-3c model.  The surrounding wB97X
    # benchmark must not silently replace its method-specific safety policy.
    wb97x_models = catalog["density_suites"]["wb97xd4"]["models"]
    assert [model["policy"] for model in wb97x_models] == [
        "r2scan3c",
        "r2scan3c",
        "wb97xd4",
        "wb97xd4",
    ]

    for suite in catalog["optional_nci_suites"].values():
        assert "color_head_only" not in suite["checkpoint"]
        assert suite["checkpoint"].endswith("checkpoint.pt")


def test_configs_directory_contains_only_active_release_groups_and_preserved_surface_esp() -> None:
    observed = {
        path.relative_to(ROOT / "configs").as_posix()
        for path in (ROOT / "configs").rglob("*")
        if path.is_file()
    }
    assert observed == {
        "release/README.md",
        "release/catalog.yaml",
        "release/policies/r2scan3c.json",
        "release/policies/wb97xd4.json",
        "release/r2scan3c/painn_density.yaml",
        "release/r2scan3c/charge3net_density.yaml",
        "release/wb97xd4/painn_density.yaml",
        "release/wb97xd4/charge3net_density.yaml",
        "release/tip3p_r2scan3c/painn_density.yaml",
        "release/tip3p_r2scan3c/charge3net_density.yaml",
        "surface_esp/deployments/r2scan3c_qmmm_ecp.yaml",
        "surface_esp/protein_only_holo_anchored_r2scan3c.yaml",
    }
    assert not (ROOT / "configs" / "density_deployments").exists()
    assert not (ROOT / "configs" / "train").exists()

    for config_path in (ROOT / "configs" / "release").glob("*/*_density.yaml"):
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert "extends" not in payload
        assert "archive" not in config_path.name


def test_generated_experiment_specs_match_the_catalog() -> None:
    catalog = load_catalog()
    for suite_id in DENSITY_SUITE_IDS:
        target, expected = density_spec_payload(catalog, suite_id)
        actual, _root = load_spec(target)
        assert actual == expected


def test_wb97xd4_rebased_cache_is_provenance_passed(capsys) -> None:
    """The authoritative cache has an independent replay audit."""

    catalog = load_catalog()
    suite = catalog["density_suites"]["wb97xd4"]
    audit = suite["cache_reproduction_audit"]
    assert audit["required_roles"] == {
        "wb97xd4_painn_fine_tuned": "passed_numerical_reproduction"
    }

    assert audit["path"] == "metadata/release_benchmark_four_system_rebaseline.json"
    assert cache_reproduction_audit_failures("wb97xd4", suite, suite["name"]) == 0
    assert capsys.readouterr().out == ""


def test_historical_wb97xd4_smoke_audit_remains_blocked(capsys) -> None:
    """The superseded smoke evidence is retained without being rewritten."""

    catalog = load_catalog()
    suite = dict(catalog["density_suites"]["wb97xd4"])
    suite["cache_reproduction_audit"] = {
        "path": "metadata/release_benchmark_four_system_smoke.json",
        "required_roles": {"wb97xd4_painn_fine_tuned": "passed_numerical_reproduction"},
    }
    assert cache_reproduction_audit_failures("wb97xd4", suite, suite["name"]) == 1
    assert "provenance_blocked" in capsys.readouterr().out
