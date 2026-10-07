"""CPU-only contracts for the explicit single-system surface-ESP API."""

from pathlib import Path

import pytest

from src.surface_esp.contracts import load_surface_esp_profile


def test_strict_profile_is_semantic_and_has_no_model_letter_route() -> None:
    root = Path(__file__).resolve().parents[3]
    profile = load_surface_esp_profile(root / "configs/surface_esp/protein_only_holo_anchored_r2scan3c.yaml")
    assert profile.deployment.name == "r2scan3c_qmmm_ecp"
    assert profile.deployment.nuclear_treatment == "ecp_consistent"
    assert profile.deployment.checkpoint_path == (
        root / "models/r2scan3c_painn_paper_archive/checkpoint.pt"
    ).resolve()
    assert profile.deployment.checkpoint_path.is_file()
    assert profile.deployment.model_config_path == (
        root / "experiments/element_routed_safety_valve/configs/router_safety.yaml"
    ).resolve()
    assert profile.deployment.model_config_path.is_file()
    assert profile.state.name == "protein_only_holo_anchored"
    assert profile.surface.receptor_selection == "protein_only"
    assert profile.reference.enabled and profile.reference.core_rate == profile.reference.context_rate == 1.0


def test_profile_request_has_one_explicit_system_output_path(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    profile = load_surface_esp_profile(root / "configs/surface_esp/protein_only_holo_anchored_r2scan3c.yaml")
    request = profile.request_for(
        system_dir=tmp_path / "source", output_dir=tmp_path / "run" / "systems" / "system_1",
        device="cuda:0", cpu_workers=6, msms_binary="/bin/true",
    )
    assert request.output_dir == (tmp_path / "run" / "systems" / "system_1").resolve()
    assert request.numerics.msms_binary == "/bin/true"
    assert request.numerics.cpu_workers == 6
