"""Integrity contracts for packaged weights and the compact public catalog."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MANIFEST = ROOT / "metadata/checkpoint_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_items() -> list[dict[str, object]]:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert payload["schema"] == "plsurface-checkpoint-manifest-v2"
    return payload["checkpoints"]


def test_every_release_weight_is_declared_once_and_sha_authenticated() -> None:
    items = manifest_items()
    paths = [str(item["release_path"]) for item in items]
    assert len(paths) == len(set(paths))

    on_disk = {
        path.relative_to(ROOT).as_posix()
        for path in MODELS.rglob("*")
        if path.is_file() and path.suffix in {".pt", ".pth", ".ckpt"}
    }
    assert set(paths) == on_disk

    for item in items:
        path = ROOT / str(item["release_path"])
        relative_parent = path.parent.relative_to(MODELS).as_posix()
        expected_name = (
            "checkpoint_latest.pt"
            if relative_parent in {
                "tip3p_painn_density_archive",
                "tip3p_charge3net_density_archive",
            }
            else "checkpoint.pt"
        )
        assert path.name == expected_name
        assert path.stat().st_size == int(item["bytes"])
        assert sha256(path) == item["sha256"]
        assert len(str(item["state_dict_sha256"])) == 64
        assert str(item["role"]).strip()


def test_each_model_role_directory_contains_one_semantically_named_weight() -> None:
    weight_paths = [
        path
        for path in MODELS.rglob("*")
        if path.is_file() and path.suffix in {".pt", ".pth", ".ckpt"}
    ]
    by_directory: dict[Path, list[str]] = {}
    for path in weight_paths:
        by_directory.setdefault(path.parent, []).append(path.name)
    assert by_directory
    latest_roles = {
        MODELS / "tip3p_painn_density_archive",
        MODELS / "tip3p_charge3net_density_archive",
    }
    for directory, names in by_directory.items():
        expected = ["checkpoint_latest.pt"] if directory in latest_roles else ["checkpoint.pt"]
        assert names == expected


def test_ablation_release_contains_only_validation_selected_checkpoints() -> None:
    root = MODELS / "extended_data_table_4"
    expected = {
        f"{variant}/seed{seed}/checkpoint.pt"
        for variant in ("full", "potential_only", "qm_only")
        for seed in (42, 2026, 3407)
    }
    observed = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*.pt")
    }
    assert observed == expected
    assert not list(root.rglob("checkpoint_latest.pt"))


def test_only_the_two_epoch64_tip3p_paper_roles_use_latest_name() -> None:
    observed = {
        path.relative_to(MODELS).as_posix()
        for path in MODELS.rglob("checkpoint_latest.pt")
    }
    assert observed == {
        "tip3p_charge3net_density_archive/checkpoint_latest.pt",
        "tip3p_painn_density_archive/checkpoint_latest.pt",
    }
