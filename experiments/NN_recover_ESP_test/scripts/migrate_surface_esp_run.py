#!/usr/bin/env python3
"""Migrate one completed legacy surface-ESP run to the flat v2 layout.

The migration renames terminal artifact directories in-place on the same NAS
filesystem.  The four binary/visual surface artifacts are never rewritten;
only ``metadata.json`` is normalised from the retired v1 interface to the
explicit deployment/state/surface v2 schema.  A root ``migration.json`` keeps
pre/post hashes and records the completed operation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.surface_esp.contracts import SurfaceESPProfile, load_surface_esp_profile

ARTIFACT_FILES = (
    "receptor_ses_patch.npz",
    "surface_esp_samples.npz",
    "surface_esp_samples.csv",
    "surface_esp_samples.ply",
)
RUN_SCHEMA = "plsurface-surface-esp-run-v2"
BATCH_SCHEMA = "plsurface-surface-esp-batch-summary-v2"
TASK_SCHEMA = "plsurface-surface-esp-task-record-v2"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(value)
    temporary.replace(path)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def _legacy_output_for(run_dir: Path, record: dict[str, Any]) -> Path:
    raw = record.get("output_dir")
    if not isinstance(raw, str):
        raise ValueError(f"{record.get('system_id')}: legacy batch record lacks output_dir")
    output = Path(raw).resolve()
    expected_root = (run_dir / "artifacts").resolve()
    try:
        output.relative_to(expected_root)
    except ValueError as exc:
        raise ValueError(f"{record.get('system_id')}: output is outside legacy artifacts tree: {output}") from exc
    return output


def _validate_legacy_metadata(metadata: dict[str, Any], profile: SurfaceESPProfile, system_id: str) -> dict[str, Any]:
    """Convert only well-defined retired v1 provenance into the v2 contract."""

    if metadata.get("schema") != "plsurface-surface-esp-v1":
        raise ValueError(f"{system_id}: expected legacy v1 metadata")
    if str(metadata.get("method")) != profile.deployment.method:
        raise ValueError(f"{system_id}: legacy method disagrees with selected deployment")
    if metadata.get("model_mode") != profile.deployment.nuclear_treatment:
        raise ValueError(f"{system_id}: legacy nuclear treatment disagrees with selected deployment")
    legacy_surface = metadata.get("surface")
    if not isinstance(legacy_surface, dict) or legacy_surface.get("variant") != profile.surface.receptor_selection:
        raise ValueError(f"{system_id}: legacy receptor surface disagrees with selected profile")
    if legacy_surface.get("ligand_reference_source") != profile.state.ligand_anchor_source:
        raise ValueError(f"{system_id}: legacy ligand anchor disagrees with selected profile")
    audit = metadata.get("unbound_holo_reference_audit")
    if not isinstance(audit, dict) or audit.get("result") != "pass":
        raise ValueError(f"{system_id}: legacy state audit is missing or did not pass")
    if int(audit.get("qm_ligand_real_atoms", -1)) != 0:
        raise ValueError(f"{system_id}: legacy state audit contains QM ligand atoms")
    if float(audit.get("max_abs_mm_charge_within_ligand_exclusion_radius_e", float("inf"))) > 1.0e-8:
        raise ValueError(f"{system_id}: legacy state audit contains ligand-near MM charge")
    return audit


def _v2_metadata(metadata: dict[str, Any], profile: SurfaceESPProfile, *, legacy_sha256: str) -> dict[str, Any]:
    """Replace retired routing fields while retaining every scientific result field."""

    converted = dict(metadata)
    legacy_surface = dict(converted["surface"])
    legacy_surface.pop("variant", None)
    legacy_surface["receptor_selection"] = profile.surface.receptor_selection
    audit = dict(converted.pop("unbound_holo_reference_audit"))
    converted.pop("model_id", None)
    converted.pop("model_mode", None)
    converted.pop("method", None)
    converted.pop("model_mode_semantics", None)
    converted["schema"] = "plsurface-surface-esp-v2"
    converted["deployment"] = profile.deployment.as_metadata()
    converted["nuclear_treatment_semantics"] = (
        "For ECP-treated elements, both nuclear charge and electron density follow the effective-core Hamiltonian. "
        "For ordinary non-ECP atoms this is the usual all-electron potential."
    )
    converted["state"] = {"specification": profile.state.as_metadata(), "audit": audit}
    converted["surface"] = legacy_surface
    converted["migration"] = {
        "schema": "plsurface-surface-esp-layout-migration-v1",
        "legacy_metadata_sha256": legacy_sha256,
        "legacy_schema": "plsurface-surface-esp-v1",
        "legacy_directory_layout": "artifacts/<model>/<system>/<nuclear_treatment>/<surface>",
    }
    return converted


def _load_summary_module() -> Any:
    script = Path(__file__).resolve().parent / "summarize_surface_esp.py"
    spec = importlib.util.spec_from_file_location("surface_esp_summary", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_config(profile: SurfaceESPProfile, *, cpu_threads: int) -> dict[str, Any]:
    return {
        "runner_schema": BATCH_SCHEMA,
        "runner_version": 1,
        "profile": profile.as_metadata(),
        "normal_full_exact_mode": True,
        "cpu_threads_per_worker": int(cpu_threads),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--legacy-batch-summary", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--profile", default="configs/surface_esp/protein_only_holo_anchored_r2scan3c.yaml")
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.bootstrap_replicates <= 0:
        raise ValueError("--bootstrap-replicates must be positive")
    run_dir = Path(args.run_dir).expanduser().resolve()
    legacy_summary_path = Path(args.legacy_batch_summary).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()
    profile = load_surface_esp_profile(args.profile)
    legacy_summary = _load_json(legacy_summary_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = _sha256_bytes(manifest_bytes)
    if legacy_summary.get("manifest_sha256") != manifest_sha256:
        raise ValueError("legacy batch summary manifest SHA256 does not match --manifest")
    legacy_records = legacy_summary.get("results")
    if not isinstance(legacy_records, list):
        raise ValueError("legacy batch summary lacks results list")
    successful = [record for record in legacy_records if isinstance(record, dict) and record.get("technical_success")]
    target = int(legacy_summary.get("target_technical_successes", 0))
    if target <= 0 or len(successful) != target:
        raise ValueError(f"legacy batch summary has {len(successful)} successes, expected target {target}")
    systems: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in successful:
        system_id = str(record.get("system_id", ""))
        if not system_id or system_id in seen:
            raise ValueError(f"invalid or duplicate successful system_id {system_id!r}")
        seen.add(system_id)
        old_dir = _legacy_output_for(run_dir, record)
        metadata_path = old_dir / "metadata.json"
        for filename in ("metadata.json", *ARTIFACT_FILES):
            if not (old_dir / filename).is_file():
                raise FileNotFoundError(f"{system_id}: missing legacy artifact {old_dir / filename}")
        legacy_hash = _sha256(metadata_path)
        metadata = _load_json(metadata_path)
        _validate_legacy_metadata(metadata, profile, system_id)
        systems.append(
            {
                "system_id": system_id,
                "task_index": int(record["task_index"]),
                "legacy_dir": str(old_dir),
                "new_dir": str(run_dir / "systems" / system_id),
                "legacy_metadata_sha256": legacy_hash,
                "artifact_sha256": {filename: _sha256(old_dir / filename) for filename in ARTIFACT_FILES},
            }
        )
    systems.sort(key=lambda item: item["task_index"])
    destination_root = run_dir / "systems"
    collisions = [item["new_dir"] for item in systems if Path(item["new_dir"]).exists()]
    if collisions:
        raise FileExistsError(f"migration destination already exists; refusing mixed layouts: {collisions[:3]}")
    plan = {
        "schema": "plsurface-surface-esp-layout-migration-v1",
        "created_utc": _now(),
        "status": "planned" if args.dry_run else "in_progress",
        "source_run_dir": str(run_dir),
        "legacy_batch_summary": str(legacy_summary_path),
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "profile": profile.as_metadata(),
        "system_count": len(systems),
        "systems": systems,
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, "system_count": len(systems), "first": systems[0] if systems else None}, ensure_ascii=False, indent=2))
        return
    _atomic_json(run_dir / "migration.json", plan)
    destination_root.mkdir(parents=True, exist_ok=False)
    for item in systems:
        old_dir = Path(item["legacy_dir"])
        new_dir = Path(item["new_dir"])
        os.replace(old_dir, new_dir)
        metadata_path = new_dir / "metadata.json"
        legacy_metadata = _load_json(metadata_path)
        converted = _v2_metadata(legacy_metadata, profile, legacy_sha256=item["legacy_metadata_sha256"])
        _atomic_json(metadata_path, converted)
        for filename, old_hash in item["artifact_sha256"].items():
            observed = _sha256(new_dir / filename)
            if observed != old_hash:
                raise RuntimeError(f"{item['system_id']}: {filename} changed during rename ({observed} != {old_hash})")
    artifacts_root = run_dir / "artifacts"
    if artifacts_root.exists():
        shutil.rmtree(artifacts_root)

    run_manifest = run_dir / "manifest.json"
    _atomic_bytes(run_manifest, manifest_bytes)
    cpu_threads = int(legacy_summary.get("cpu_threads_per_worker", 6))
    run_config = _run_config(profile, cpu_threads=cpu_threads)
    run_config_sha256 = _sha256_bytes(json.dumps(run_config, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    _atomic_json(
        run_dir / "run.json",
        {
            "schema": RUN_SCHEMA,
            "created_utc": _now(),
            "migration": {"legacy_batch_summary": str(legacy_summary_path), "migration_record": str(run_dir / "migration.json")},
            "profile": profile.as_metadata(),
            "manifest_path": str(run_manifest),
            "manifest_sha256": manifest_sha256,
            "run_config": run_config,
            "run_config_sha256": run_config_sha256,
        },
    )
    records: list[dict[str, Any]] = []
    by_system = {item["system_id"]: item for item in systems}
    for old in successful:
        item = by_system[str(old["system_id"])]
        record = dict(old)
        record["schema"] = TASK_SCHEMA
        record["run_config_sha256"] = run_config_sha256
        record["output_dir"] = item["new_dir"]
        record["metadata_path"] = str(Path(item["new_dir"]) / "metadata.json")
        record["migrated_from_output_dir"] = item["legacy_dir"]
        records.append(record)
    batch_summary = dict(legacy_summary)
    batch_summary.update(
        {
            "schema": BATCH_SCHEMA,
            "runner_version": 1,
            "created_utc": _now(),
            "manifest": str(run_manifest),
            "manifest_sha256": manifest_sha256,
            "run_config": run_config,
            "run_config_sha256": run_config_sha256,
            "results": records,
            "migration": {"legacy_batch_summary": str(legacy_summary_path), "artifact_layout": "systems/<system_id>"},
        }
    )
    _atomic_json(run_dir / "batch_summary.json", batch_summary)

    summary_module = _load_summary_module()
    aggregate, successful_rows = summary_module.summarize(
        run_manifest,
        run_dir / "batch_summary.json",
        bootstrap_replicates=args.bootstrap_replicates,
        seed=20260730,
    )
    aggregate["output_json"] = str(run_dir / "surface_esp_summary.json")
    aggregate["output_csv"] = str(run_dir / "surface_esp_system_metrics.csv")
    summary_module._write_json(run_dir / "surface_esp_summary.json", aggregate)
    summary_module._write_system_csv(run_dir / "surface_esp_system_metrics.csv", successful_rows)
    plan["status"] = "complete"
    plan["completed_utc"] = _now()
    plan["batch_summary"] = str(run_dir / "batch_summary.json")
    plan["aggregate_summary"] = str(run_dir / "surface_esp_summary.json")
    _atomic_json(run_dir / "migration.json", plan)
    print(json.dumps({"migrated_systems": len(systems), "run_dir": str(run_dir), "aggregate_successes": aggregate["counts"]["aggregated_technical_successes"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
