from pathlib import Path

from tools.release_path_policy import is_runtime_release_text, private_path_hits


def test_runtime_policy_separates_code_from_frozen_provenance() -> None:
    assert is_runtime_release_text(Path("scripts/evaluate.py"))
    assert is_runtime_release_text(Path("configs/release/model.yaml"))
    assert not is_runtime_release_text(Path("metadata/checkpoint_manifest.json"))
    assert not is_runtime_release_text(Path("experiments/demo/manifests/run.json"))
    assert not is_runtime_release_text(Path("resource_build/tool.py"))


def test_private_path_scan_checks_only_runtime_assets(tmp_path: Path) -> None:
    private = "/home/" + "hk/project/input"
    code = tmp_path / "scripts" / "run.py"
    code.parent.mkdir()
    code.write_text(f"INPUT = {private!r}\n", encoding="utf-8")
    manifest = tmp_path / "experiments" / "demo" / "manifests" / "run.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(f'{{"source": {private!r}}}\n', encoding="utf-8")

    hits = private_path_hits(tmp_path)

    assert len(hits) == 1
    assert hits[0].startswith("scripts/run.py:")
