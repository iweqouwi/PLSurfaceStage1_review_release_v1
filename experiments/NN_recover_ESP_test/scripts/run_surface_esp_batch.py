#!/usr/bin/env python3
"""Run one explicit surface-ESP profile across a strict GPU-isolated cohort.

The production profile defines a protein-only QM/MM state whose holo ligand is
a CIF geometry anchor only.  It receives an exact GPU4PySCF AO reference at
every regular SES sample.  Deployment, state, surface, and numerical details
come from one profile YAML; no model letter or bound/unbound route exists.
Neural error values remain benchmark measurements, never eligibility gates.

GPU4PySCF's VHFOpt initializes caches for every *visible* device.  Therefore
this module imports no CUDA package at module import time.  Each spawned worker
sets ``CUDA_VISIBLE_DEVICES`` to exactly one physical GPU *before* importing
Torch, CuPy, or GPU4PySCF, and uses logical ``cuda:0`` thereafter.

The expected manifest is ``plsurface-strict-unbound-manifest-v1`` with an
ordered top-level ``systems`` list.  ``selection_tier`` must be ``primary``
for the initial queue and ``reserve`` thereafter.  The runner accepts exactly
300 technical successes in production; it maintains the scheduler invariant
``accepted_successes + in_flight <= target`` so concurrent workers cannot
overshoot the requested target.
"""

from __future__ import annotations

import argparse
import datetime as _datetime
import hashlib
import json
import multiprocessing as mp
import os
import queue
import re
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any


# Do not import torch, cupy, gpu4pyscf, or any project module here.  With the
# spawn start method, this module is imported in every child before _worker()
# has installed its single-GPU CUDA_VISIBLE_DEVICES isolation.
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_RUNNER_SCHEMA = "plsurface-surface-esp-batch-summary-v2"
_TASK_RECORD_SCHEMA = "plsurface-surface-esp-task-record-v2"
_EXPECTED_MANIFEST_SCHEMA = "plsurface-strict-unbound-manifest-v1"
_RUNNER_VERSION = 1


def _resolve_data_path(value: str) -> Path:
    """Resolve a manifest path against the published release data root.

    The frozen cohort manifest stores release-relative paths.  Runners resolve
    them through ``PLSURFACE_ESP_DATA_ROOT`` so the cohort never embeds
    build-machine absolute paths.
    """

    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        root = os.environ.get("PLSURFACE_ESP_DATA_ROOT")
        if not root:
            raise RuntimeError(
                f"relative manifest path {str(value)!r} requires "
                "$PLSURFACE_ESP_DATA_ROOT"
            )
        path = Path(root).expanduser() / path
    return path.resolve()


def _utc_now() -> str:
    return _datetime.datetime.now(tz=_datetime.timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a ledger/summary atomically so interruption preserves prior work."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _parse_devices(text: str) -> list[str]:
    """Parse physical CUDA ordinals/UUIDs, never logical ``cuda:N`` names."""

    devices: list[str] = []
    for raw in str(text).split(","):
        value = raw.strip()
        if not value:
            continue
        if value.lower().startswith("cuda:"):
            value = value.split(":", 1)[1]
        if not value:
            raise ValueError("empty GPU identifier in --devices")
        devices.append(value)
    if not devices:
        raise ValueError("--devices must name at least one physical GPU")
    if len(set(devices)) != len(devices):
        raise ValueError("--devices contains a duplicate physical GPU")
    return devices


def _normalise_manifest(manifest_path: Path) -> tuple[dict[str, Any], bytes, list[dict[str, Any]]]:
    """Validate strict selection invariants before allocating any GPU work."""

    raw = manifest_path.read_bytes()
    payload = json.loads(raw)
    if payload.get("schema") != _EXPECTED_MANIFEST_SCHEMA:
        raise ValueError(
            f"{manifest_path}: expected schema {_EXPECTED_MANIFEST_SCHEMA!r}, "
            f"got {payload.get('schema')!r}"
        )
    entries = payload.get("systems")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{manifest_path}: nonempty top-level systems list is required")

    tasks: list[dict[str, Any]] = []
    seen_systems: set[str] = set()
    seen_pdbs: set[str] = set()
    last_tier = -1
    tier_rank = {"primary": 0, "reserve": 1}
    for index, raw_task in enumerate(entries):
        if not isinstance(raw_task, dict):
            raise ValueError(f"manifest systems[{index}] is not an object")
        task = dict(raw_task)
        required = ("system_id", "system_dir", "pdb_id", "qm_real_atoms", "preflight_status", "selection_tier")
        missing = [key for key in required if key not in task]
        if missing:
            raise ValueError(f"manifest systems[{index}] missing {missing}")
        system_id = str(task["system_id"])
        system_dir = _resolve_data_path(task["system_dir"])
        pdb_id = str(task["pdb_id"]).lower()
        tier = str(task["selection_tier"]).strip().lower()
        if not system_id.endswith("_protein"):
            raise ValueError(f"{system_id}: strict runner only accepts *_protein systems")
        if system_dir.name != system_id:
            raise ValueError(
                f"{system_id}: system_dir basename {system_dir.name!r} does not match system_id"
            )
        if not system_dir.is_dir():
            raise FileNotFoundError(f"{system_id}: missing system directory {system_dir}")
        if task["preflight_status"] != "pass":
            raise ValueError(f"{system_id}: manifest preflight_status must be 'pass'")
        if tier not in tier_rank:
            raise ValueError(f"{system_id}: selection_tier must be primary or reserve")
        if tier_rank[tier] < last_tier:
            raise ValueError(
                "manifest systems must be ordered: all primary entries before reserve entries"
            )
        last_tier = tier_rank[tier]
        try:
            qm_real_atoms = int(task["qm_real_atoms"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{system_id}: invalid qm_real_atoms") from exc
        if not 200 <= qm_real_atoms <= 500:
            raise ValueError(
                f"{system_id}: strict runner requires 200 <= qm_real_atoms <= 500, "
                f"got {qm_real_atoms}"
            )
        if system_id in seen_systems:
            raise ValueError(f"manifest repeats system_id {system_id!r}")
        if not pdb_id:
            raise ValueError(f"{system_id}: empty pdb_id")
        if pdb_id in seen_pdbs:
            raise ValueError(
                f"manifest violates one-system-per-PDB: duplicate pdb_id {pdb_id!r}"
            )
        seen_systems.add(system_id)
        seen_pdbs.add(pdb_id)
        task.update(
            {
                "system_id": system_id,
                "system_dir": str(system_dir),
                "pdb_id": pdb_id,
                "qm_real_atoms": qm_real_atoms,
                "selection_tier": tier,
                "_manifest_index": index,
            }
        )
        tasks.append(task)

    primary = sum(task["selection_tier"] == "primary" for task in tasks)
    reserve = len(tasks) - primary
    if "primary_count" in payload and int(payload["primary_count"]) != primary:
        raise ValueError("manifest primary_count disagrees with systems selection_tier values")
    if "reserve_count" in payload and int(payload["reserve_count"]) != reserve:
        raise ValueError("manifest reserve_count disagrees with systems selection_tier values")
    return payload, raw, tasks


def _validate_runtime_archive_disjointness(
    manifest: dict[str, Any],
    tasks: list[dict[str, Any]],
    *,
    allow_noncohort_manifest: bool,
) -> dict[str, Any]:
    """Rescan the declared A complex archive and prove PDB disjointness.

    The strict manifest builder records the archive's PDB-prefix extraction
    rule and a hash of its full lower-case ID set.  Recomputing that small set
    here prevents a stale/wrong manifest from silently reusing a PDB that was
    present in Model A's complex archive.  The integration-smoke override is
    intentionally explicit and is recorded in the final summary; production
    invocations never use it.
    """

    source = manifest.get("source")
    archive = manifest.get("archive_disjointness")
    if not isinstance(source, dict) or not isinstance(archive, dict):
        if allow_noncohort_manifest:
            return {
                "validated": False,
                "noncohort_override": True,
                "reason": "manifest has no strict archive_disjointness contract",
            }
        raise ValueError(
            "strict production manifest must provide source and archive_disjointness; "
            "use --allow-noncohort-manifest only for a labelled integration smoke"
        )
    complex_root = Path(str(source.get("complex_root", ""))).expanduser().resolve()
    archive_root = Path(str(archive.get("complex_root", ""))).expanduser().resolve()
    if not complex_root.is_dir():
        raise FileNotFoundError(f"declared source.complex_root does not exist: {complex_root}")
    if archive_root != complex_root:
        raise ValueError(
            "archive_disjointness.complex_root does not match source.complex_root: "
            f"{archive_root} != {complex_root}"
        )
    pattern_text = archive.get("directory_pdb_prefix_pattern")
    if not isinstance(pattern_text, str) or not pattern_text:
        raise ValueError("archive_disjointness.directory_pdb_prefix_pattern is required")
    try:
        pattern = re.compile(pattern_text)
    except re.error as exc:
        raise ValueError(f"invalid archive PDB-prefix regex {pattern_text!r}") from exc
    if not bool(archive.get("includes_noncanonical_pdb_prefixed_directories")):
        raise ValueError(
            "archive disjointness contract must explicitly include noncanonical "
            "PDB-prefixed complex directories"
        )

    archive_ids: set[str] = set()
    for child in complex_root.iterdir():
        if not child.is_dir():
            continue
        match = pattern.match(child.name)
        if match is None:
            continue
        group_dict = match.groupdict()
        pdb_id = group_dict.get("pdb_id")
        if pdb_id is None:
            if match.lastindex is None:
                raise ValueError(
                    "archive PDB-prefix regex must expose named group 'pdb_id' or a first capture group"
                )
            pdb_id = match.group(1)
        pdb_id = str(pdb_id).strip().lower()
        if pdb_id:
            archive_ids.add(pdb_id)

    canonical_ids = json.dumps(
        sorted(archive_ids), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    calculated_sha256 = _sha256_bytes(canonical_ids)
    declared_count = int(archive.get("archive_pdb_id_count", -1))
    declared_sha256 = str(archive.get("archive_pdb_ids_sha256", ""))
    if declared_count != len(archive_ids):
        raise ValueError(
            "archive PDB-ID count changed since manifest preflight: "
            f"declared={declared_count}, observed={len(archive_ids)}"
        )
    if declared_sha256 != calculated_sha256:
        raise ValueError(
            "archive PDB-ID hash changed since manifest preflight: "
            f"declared={declared_sha256}, observed={calculated_sha256}"
        )
    offenders = [
        task["pdb_id"]
        for task in tasks
        if task.get("pdb_disjoint_from_complex_archive") is not True
        or task["pdb_id"] in archive_ids
    ]
    if offenders:
        raise ValueError(
            "strict manifest contains PDB IDs that are not proven disjoint from "
            f"the A complex archive: {sorted(set(offenders))[:20]}"
        )
    return {
        "validated": True,
        "noncohort_override": False,
        "complex_root": str(complex_root),
        "directory_pdb_prefix_pattern": pattern_text,
        "includes_noncanonical_pdb_prefixed_directories": True,
        "archive_pdb_id_count": len(archive_ids),
        "archive_pdb_ids_sha256": calculated_sha256,
        "task_pdb_ids_checked": len(tasks),
        "task_pdb_overlap_count": 0,
    }


def _worker_environment(
    *,
    physical_device: str,
    cpu_ids: tuple[int, ...],
    cpu_threads: int,
) -> tuple[int, ...]:
    """Install per-worker GPU and CPU isolation before every CUDA import."""

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(physical_device)
    # All common numerical runtimes must see the same six-core budget.  SciPy
    # KDTree calls receive workers=cpu_threads explicitly in the strict path.
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[name] = str(cpu_threads)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cpu_ids))
    if hasattr(os, "sched_getaffinity"):
        return tuple(sorted(os.sched_getaffinity(0)))
    return tuple(cpu_ids)


def _failure_class(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(
        marker in text
        for marker in (
            "out of memory",
            "cudaerrormemoryallocation",
            "cuda error: out of memory",
            "cudnn_status_alloc_failed",
        )
    ):
        return "gpu_oom"
    if any(
        marker in text
        for marker in (
            "gpu4pyscf reference requested but",
            "requires exactly one cuda-visible",
            "cuda is not available",
            "no cuda",
            "cuda driver",
            "invalid device ordinal",
        )
    ):
        return "gpu_unavailable_or_isolation"
    return "execution_error"


def _audit_artifacts(
    *,
    metadata: dict[str, Any],
    output_dir: Path,
    require_full_surface: bool,
    expected_core_rate: float,
    expected_ctx_rate: float,
) -> dict[str, Any]:
    """Verify scientific-state provenance and exact-reference coverage.

    This audit intentionally does *not* inspect neural MAE/RMSE/correlation.
    Those metrics are outcomes of the benchmark, not technical eligibility
    criteria.  It does require a finite exact reference field and all strict
    unbound provenance controls.
    """

    # Import NumPy only in the isolated worker after CUDA setup.  NumPy itself
    # is CPU-only, but keeping task imports local makes the isolation ordering
    # mechanically obvious when this module is reviewed.
    import numpy as np

    failures: list[str] = []
    required_files = {
        "metadata": output_dir / "metadata.json",
        "samples": output_dir / "surface_esp_samples.npz",
        "mesh": output_dir / "receptor_ses_patch.npz",
    }
    for label, path in required_files.items():
        if not path.is_file():
            failures.append(f"missing {label} artifact: {path}")

    surface = metadata.get("surface") if isinstance(metadata.get("surface"), dict) else {}
    reference = metadata.get("reference") if isinstance(metadata.get("reference"), dict) else {}
    deployment = metadata.get("deployment") if isinstance(metadata.get("deployment"), dict) else {}
    state = metadata.get("state") if isinstance(metadata.get("state"), dict) else {}
    state_specification = state.get("specification") if isinstance(state.get("specification"), dict) else {}
    state_audit = state.get("audit") if isinstance(state.get("audit"), dict) else {}
    selection = (
        reference.get("surface_reference_selection")
        if isinstance(reference.get("surface_reference_selection"), dict)
        else {}
    )
    quadrature = (
        metadata.get("density_quadrature")
        if isinstance(metadata.get("density_quadrature"), dict)
        else {}
    )
    neural_coulomb = (
        metadata.get("neural_coulomb")
        if isinstance(metadata.get("neural_coulomb"), dict)
        else {}
    )
    embedding_sources = (
        metadata.get("embedding_sources")
        if isinstance(metadata.get("embedding_sources"), dict)
        else {}
    )
    far_field = (
        metadata.get("far_field_audit")
        if isinstance(metadata.get("far_field_audit"), dict)
        else {}
    )

    def _require_nonnegative_finite_timing(source: dict[str, Any], key: str, label: str) -> None:
        try:
            value = float(source[key])
        except (KeyError, TypeError, ValueError):
            failures.append(f"{label} lacks numeric {key}")
            return
        if not np.isfinite(value) or value < 0.0:
            failures.append(f"{label} has invalid {key}={value!r}")

    if deployment.get("nuclear_treatment") != "ecp_consistent":
        failures.append("strict exact AO reference requires ecp_consistent nuclear treatment")
    if state_specification.get("name") != "protein_only_holo_anchored":
        failures.append("output state specification is not the required protein-only holo-anchored state")
    if surface.get("receptor_selection") != "protein_only":
        failures.append("strict state must use protein_only receptor selection")
    if surface.get("ligand_reference_source") != "cif_holo_reference_ligand":
        failures.append("surface ligand anchor is not the geometry-only full-CIF ligand")
    if state_audit.get("result") != "pass":
        failures.append("state validation audit did not pass")
    if int(state_audit.get("qm_ligand_real_atoms", -1)) != 0:
        failures.append("state audit reports QM ligand atoms")
    if float(state_audit.get("max_abs_mm_charge_within_ligand_exclusion_radius_e", float("inf"))) > 1.0e-8:
        failures.append("state audit reports nonzero ligand-near MM/charge-shift source")

    declared_reference_points = int(reference.get("surface_reference_points", -1))
    declared_total_points = int(reference.get("surface_total_points", -1))
    declared_regular_samples = int(surface.get("regular_samples", -1))
    finite_reference_points = -1
    table_points = -1
    finite_predicted_points = -1
    sample_file = required_files["samples"]
    if sample_file.is_file():
        try:
            with np.load(sample_file, allow_pickle=False) as arrays:
                if "reference_esp_qm_polarized_au" not in arrays:
                    failures.append("samples NPZ lacks reference_esp_qm_polarized_au")
                else:
                    reference_values = np.asarray(
                        arrays["reference_esp_qm_polarized_au"], dtype=np.float64
                    )
                    finite_reference_points = int(np.isfinite(reference_values).sum())
                    table_points = int(len(reference_values))
                if "esp_qm_polarized_au" not in arrays:
                    failures.append("samples NPZ lacks esp_qm_polarized_au")
                else:
                    finite_predicted_points = int(
                        np.isfinite(np.asarray(arrays["esp_qm_polarized_au"], dtype=np.float64)).sum()
                    )
        except Exception as exc:  # noqa: BLE001 - ledger must retain exact diagnostic
            failures.append(f"cannot read samples NPZ: {type(exc).__name__}: {exc}")

    full_surface_coverage = bool(
        declared_reference_points >= 0
        and declared_reference_points == declared_total_points
        and declared_total_points == declared_regular_samples
        and declared_total_points == table_points
        and finite_reference_points == table_points
        and finite_predicted_points == table_points
    )
    if selection.get("mode") != "deterministic_core_context_rate":
        failures.append("exact reference must record deterministic core/context rate selection")
    if float(selection.get("core_rate", float("nan"))) != float(expected_core_rate):
        failures.append(
            f"exact core rate is {selection.get('core_rate')!r}, expected {expected_core_rate}"
        )
    if float(selection.get("context_rate", float("nan"))) != float(expected_ctx_rate):
        failures.append(
            f"exact context rate is {selection.get('context_rate')!r}, expected {expected_ctx_rate}"
        )
    # The only permitted fallback reduces AO *sample coverage*.  It never
    # changes the isolated GPU4PySCF grid/AO implementation or its provenance.
    if quadrature.get("grid_backend") != "gpu4pyscf":
        failures.append(
            "strict runner requires GPU4PySCF density-grid construction, "
            f"got {quadrature.get('grid_backend')!r}"
        )
    if quadrature.get("grid_device") != "cuda:0":
        failures.append("density grid did not use isolated logical cuda:0")
    if quadrature.get("grid_visible_device_count") != 1:
        failures.append("density grid was not constructed with exactly one CUDA-visible device")
    if quadrature.get("grid_alignment") != 1:
        failures.append("density grid did not record the required alignment=1 contract")
    if quadrature.get("grid_sort_grids") is not False:
        failures.append("density grid did not record the required sort_grids=False contract")
    if not isinstance(quadrature.get("grid_equivalence_rationale"), str):
        failures.append("density grid lacks the PySCF/GPU4PySCF equivalence rationale")
    for key in ("grid_build_seconds", "grid_total_points", "grid_kept_points"):
        if key not in quadrature:
            failures.append(f"density quadrature lacks required {key} provenance")
    if neural_coulomb.get("backend") != "torch_cuda":
        failures.append(
            "strict runner requires torch_cuda for neural QM Coulomb reconstruction, "
            f"got {neural_coulomb.get('backend')!r}"
        )
    if neural_coulomb.get("device") != "cuda:0":
        failures.append("neural QM Coulomb reconstruction did not use isolated logical cuda:0")
    if neural_coulomb.get("precision") != "float64":
        failures.append("neural QM Coulomb reconstruction did not record float64 precision")
    for key in ("nuclear_compute_seconds", "electron_compute_seconds"):
        _require_nonnegative_finite_timing(neural_coulomb, key, "neural_coulomb")
    if embedding_sources.get("potential_backend") != "torch_cuda":
        failures.append(
            "strict runner requires torch_cuda for embedding potential, "
            f"got {embedding_sources.get('potential_backend')!r}"
        )
    if embedding_sources.get("potential_device") != "cuda:0":
        failures.append("embedding potential did not use isolated logical cuda:0")
    _require_nonnegative_finite_timing(
        embedding_sources, "potential_compute_seconds", "embedding_sources"
    )
    if far_field.get("coulomb_backend") != "torch_cuda":
        failures.append(
            "strict runner requires torch_cuda for far-field Coulomb audit, "
            f"got {far_field.get('coulomb_backend')!r}"
        )
    if far_field.get("coulomb_device") != "cuda:0":
        failures.append("far-field Coulomb audit did not use isolated logical cuda:0")
    if reference.get("backend") != "gpu4pyscf_int1e_grids":
        failures.append(
            f"strict runner requires GPU4PySCF exact backend, got {reference.get('backend')!r}"
        )
    if reference.get("gpu_visible_device_count") != 1:
        failures.append("exact reference was not evaluated with exactly one CUDA-visible device")
    if reference.get("gpu_device") != "cuda:0":
        failures.append("exact reference did not use logical cuda:0")
    if require_full_surface:
        if not full_surface_coverage:
            failures.append(
                "full exact coverage failed: reference points/total points/regular samples/finite arrays disagree"
            )
    else:
        # Explicit fallback mode remains auditable: every declared reference
        # point must be finite, although the field may intentionally contain
        # NaNs outside the requested core/context fractions.
        if declared_reference_points <= 0 or declared_reference_points > declared_total_points:
            failures.append("fallback exact reference-point count is invalid")
        if finite_reference_points != declared_reference_points:
            failures.append("fallback exact reference array has missing/nonfinite selected points")

    validation = metadata.get("validation") if isinstance(metadata.get("validation"), dict) else {}
    validation_n = int(validation.get("n", -1))
    expected_validation_n = declared_total_points if require_full_surface else declared_reference_points
    if validation_n != expected_validation_n:
        failures.append(
            f"validation n={validation_n} does not match required exact count {expected_validation_n}"
        )

    return {
        "full_surface_coverage": full_surface_coverage,
        "declared_reference_points": declared_reference_points,
        "declared_total_points": declared_total_points,
        "declared_regular_samples": declared_regular_samples,
        "table_points": table_points,
        "finite_reference_points": finite_reference_points,
        "finite_predicted_points": finite_predicted_points,
        "validation_n": validation_n,
        "exact_backend": reference.get("backend"),
        "exact_gpu_visible_device_count": reference.get("gpu_visible_device_count"),
        "exact_gpu_device": reference.get("gpu_device"),
        "density_grid_backend": quadrature.get("grid_backend"),
        "density_grid_device": quadrature.get("grid_device"),
        "density_grid_visible_device_count": quadrature.get("grid_visible_device_count"),
        "density_grid_alignment": quadrature.get("grid_alignment"),
        "density_grid_sort_grids": quadrature.get("grid_sort_grids"),
        "density_grid_build_seconds": quadrature.get("grid_build_seconds"),
        "density_grid_total_points": quadrature.get("grid_total_points"),
        "density_grid_kept_points": quadrature.get("grid_kept_points"),
        "neural_coulomb_backend": neural_coulomb.get("backend"),
        "neural_coulomb_device": neural_coulomb.get("device"),
        "neural_coulomb_precision": neural_coulomb.get("precision"),
        "neural_nuclear_compute_seconds": neural_coulomb.get("nuclear_compute_seconds"),
        "neural_electron_compute_seconds": neural_coulomb.get("electron_compute_seconds"),
        "embedding_coulomb_backend": embedding_sources.get("potential_backend"),
        "embedding_coulomb_device": embedding_sources.get("potential_device"),
        "embedding_coulomb_compute_seconds": embedding_sources.get(
            "potential_compute_seconds"
        ),
        "far_field_coulomb_backend": far_field.get("coulomb_backend"),
        "far_field_coulomb_device": far_field.get("coulomb_device"),
        "reference_selection": selection,
        "technical_artifact_passed": not failures,
        "failures": failures,
    }


def _execute_task(
    *,
    rank: int,
    physical_device: str,
    cpu_affinity: tuple[int, ...],
    cpu_threads: int,
    task: dict[str, Any],
    options: dict[str, Any],
    profile: Any,
    model: Any,
    torch_module: Any,
) -> dict[str, Any]:
    """Execute the one public single-system API and return a summary record."""

    from src.surface_esp.pipeline import run_surface_esp

    started_wall = _utc_now()
    started = time.perf_counter()
    run_dir = Path(options["run_dir"])
    require_full = bool(options["require_full_surface"])
    result: dict[str, Any] = {
        "schema": _TASK_RECORD_SCHEMA,
        "runner_version": _RUNNER_VERSION,
        "manifest_sha256": options["manifest_sha256"],
        "run_config_sha256": options["run_config_sha256"],
        "task_index": int(task["_manifest_index"]),
        "system_id": task["system_id"],
        "system_dir": task["system_dir"],
        "pdb_id": task["pdb_id"],
        "selection_tier": task["selection_tier"],
        "manifest_qm_real_atoms": int(task["qm_real_atoms"]),
        "worker_rank": rank,
        "device_physical": str(physical_device),
        "device_logical": "cuda:0",
        "cpu_threads": int(cpu_threads),
        "cpu_affinity": list(cpu_affinity),
        "started_utc": started_wall,
        "normal_full_exact_mode": require_full,
        "coulomb_backend_requested": options["coulomb_backend"],
        "coulomb_device_requested": options["coulomb_device"],
    }
    try:
        print(
            f"[surface-esp worker {rank} gpu={physical_device}] "
            f"task {task['_manifest_index']} {task['system_id']} start (full_exact={require_full})",
            flush=True,
        )
        torch_module.cuda.reset_peak_memory_stats(0)
        output_dir = run_dir / "systems" / task["system_id"]
        request = profile.request_for(
            system_dir=task["system_dir"],
            output_dir=output_dir,
            device="cuda:0",
            cpu_workers=cpu_threads,
            msms_binary=options["msms_binary"],
        )
        output = run_surface_esp(request, density_model=model)
        print(
            f"[surface-esp worker {rank} gpu={physical_device}] "
            f"task {task['_manifest_index']} computation complete; auditing artifacts",
            flush=True,
        )
        coverage = _audit_artifacts(
            metadata=output.metadata,
            output_dir=output.output_dir,
            require_full_surface=require_full,
            expected_core_rate=float(options["exact_core_rate"]),
            expected_ctx_rate=float(options["exact_ctx_rate"]),
        )
        result.update(
            {
                "output_dir": str(output.output_dir),
                "metadata_path": str(output.output_dir / "metadata.json"),
                "coverage_audit": coverage,
                "technical_success": bool(coverage["technical_artifact_passed"]),
            }
        )
        if not result["technical_success"]:
            result.update(
                {
                    "failure_class": "technical_artifact_audit_failure",
                    "error": "; ".join(coverage["failures"]),
                }
            )
    except Exception as exc:  # noqa: BLE001 - failures are benchmark records
        result.update(
            {
                "technical_success": False,
                "failure_class": _failure_class(exc),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        try:
            torch_module.cuda.synchronize(0)
            result["cuda_peak_allocated_mb"] = float(torch_module.cuda.max_memory_allocated(0) / (1024.0**2))
            result["cuda_peak_reserved_mb"] = float(torch_module.cuda.max_memory_reserved(0) / (1024.0**2))
        except Exception as exc:  # pragma: no cover - CUDA runtime teardown
            result["cuda_cleanup_warning"] = f"{type(exc).__name__}: {exc}"
        try:
            torch_module.cuda.empty_cache()
        except Exception:  # pragma: no cover - CUDA runtime teardown
            pass
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_memory()
        except Exception:
            pass

    result["ok"] = bool(result.get("technical_success"))
    result["elapsed_seconds"] = float(time.perf_counter() - started)
    result["finished_utc"] = _utc_now()
    print(
        f"[surface-esp worker {rank} gpu={physical_device}] "
        f"task {task['_manifest_index']} finished technical_success={result['technical_success']} "
        f"elapsed={result['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return result

def _worker(
    rank: int,
    physical_device: str,
    cpu_ids: tuple[int, ...],
    cpu_threads: int,
    task_queue: Any,
    result_queue: Any,
    options: dict[str, Any],
) -> None:
    """One physically isolated CUDA worker; all imports follow env setup."""

    startup_started = time.perf_counter()

    def stage(label: str) -> None:
        # Worker stdout is retained in the batch log.  These short startup
        # milestones make a blocked import/model audit distinguishable from a
        # later SES/PySCF task without importing any CUDA package in parent.
        print(
            f"[surface-esp worker {rank} gpu={physical_device}] "
            f"startup {label} +{time.perf_counter() - startup_started:.1f}s",
            flush=True,
        )

    try:
        stage("configure_environment")
        affinity = _worker_environment(
            physical_device=physical_device,
            cpu_ids=cpu_ids,
            cpu_threads=cpu_threads,
        )
        # These imports must remain after _worker_environment().
        stage("import_cupy")
        import cupy as cp
        stage("import_torch")
        import torch

        stage("import_surface_esp_profile")
        from src.surface_esp.contracts import load_surface_esp_profile
        from src.surface_esp.density_source import StrictDensityModel

        stage("validate_single_gpu")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available after worker GPU isolation")
        if torch.cuda.device_count() != 1:
            raise RuntimeError(
                "worker isolation failed: torch sees "
                f"{torch.cuda.device_count()} CUDA devices, expected exactly one"
            )
        if int(cp.cuda.runtime.getDeviceCount()) != 1:
            raise RuntimeError(
                "worker isolation failed: CuPy sees "
                f"{cp.cuda.runtime.getDeviceCount()} CUDA devices, expected exactly one"
            )
        torch.cuda.set_device(0)
        cp.cuda.Device(0).use()
        torch.set_num_threads(cpu_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # It can only be configured once per process; a fresh spawned
            # worker normally reaches this branch without an exception.
            pass
        stage("load_profile")
        profile = load_surface_esp_profile(options["profile_path"])
        stage("construct_and_audit_model")
        model = StrictDensityModel(
            profile.deployment.model_config_path,
            profile.deployment.checkpoint_path,
            device=torch.device("cuda:0"),
            probe_batch_size=int(profile.numerics.probe_batch_size),
        )
        stage("model_ready")
        result_queue.put(
            {
                "event": "worker_ready",
                "rank": rank,
                "device_physical": str(physical_device),
                "device_logical": "cuda:0",
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "torch_cuda_device_count": int(torch.cuda.device_count()),
                "cupy_cuda_device_count": int(cp.cuda.runtime.getDeviceCount()),
                "device_name": torch.cuda.get_device_name(0),
                "cpu_threads": int(cpu_threads),
                "cpu_affinity": list(affinity),
                "checkpoint_path": str(model.checkpoint_path),
                "deployment_name": profile.deployment.name,
            }
        )
    except Exception as exc:  # noqa: BLE001 - report startup diagnostics to parent
        result_queue.put(
            {
                "event": "worker_start_failure",
                "rank": rank,
                "device_physical": str(physical_device),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
        return

    try:
        while True:
            task = task_queue.get()
            if task is None:
                break
            result = _execute_task(
                rank=rank,
                physical_device=physical_device,
                cpu_affinity=affinity,
                cpu_threads=cpu_threads,
                task=task,
                options=options,
                profile=profile,
                model=model,
                torch_module=torch,
            )
            result_queue.put({"event": "task_result", "rank": rank, "result": result})
    finally:
        try:
            del model
            torch.cuda.empty_cache()
        except Exception:
            pass


def _run_config(profile: Any, *, cpu_threads: int) -> dict[str, Any]:
    """Canonical configuration hash used to decide whether a run may resume."""

    return {
        "runner_schema": _RUNNER_SCHEMA,
        "runner_version": _RUNNER_VERSION,
        "profile": profile.as_metadata(),
        "normal_full_exact_mode": True,
        "cpu_threads_per_worker": int(cpu_threads),
    }


def _validate_production_profile(profile: Any) -> None:
    """Make strict production invariants properties of the profile, not CLI flags."""

    if profile.deployment.nuclear_treatment != "ecp_consistent":
        raise ValueError("production profile must use ecp_consistent nuclear treatment")
    if profile.state.name != "protein_only_holo_anchored":
        raise ValueError("production profile must use the protein_only_holo_anchored state")
    if profile.surface.receptor_selection != "protein_only":
        raise ValueError("production profile must use protein_only receptor selection")
    if profile.state.ligand_anchor_source != "cif_holo_reference_ligand":
        raise ValueError("production profile must require the CIF holo ligand anchor")
    if not profile.reference.enabled or profile.reference.core_rate != 1.0 or profile.reference.context_rate != 1.0:
        raise ValueError("production profile requires exact reference coverage at every surface sample")
    if profile.reference.backend != "gpu4pyscf" or str(profile.reference.device).lower() not in {"cuda", "cuda:0", "0"}:
        raise ValueError("production profile requires GPU4PySCF exact reference on cuda:0")
    numerical = profile.numerics
    if numerical.grid_backend != "gpu4pyscf" or str(numerical.grid_device).lower() not in {"cuda", "cuda:0", "0"}:
        raise ValueError("production profile requires GPU4PySCF quadrature on cuda:0")
    if numerical.coulomb_backend != "torch_cuda" or str(numerical.coulomb_device).lower() not in {"cuda", "cuda:0", "0"}:
        raise ValueError("production profile requires torch_cuda Coulomb reconstruction on cuda:0")


def _can_resume_success(
    prior: Any,
    *,
    manifest_sha256: str,
    run_config_sha256: str,
) -> bool:
    if not isinstance(prior, dict):
        return False
    if prior.get("schema") != _TASK_RECORD_SCHEMA:
        return False
    if prior.get("manifest_sha256") != manifest_sha256:
        return False
    if prior.get("run_config_sha256") != run_config_sha256:
        return False
    if not prior.get("technical_success"):
        return False
    coverage = prior.get("coverage_audit")
    return bool(isinstance(coverage, dict) and coverage.get("technical_artifact_passed") and coverage.get("full_surface_coverage"))


def _dead_inflight_ranks(processes: list[Any], inflight: dict[int, dict[str, Any]]) -> list[int]:
    """Return only workers that died while they still owned a dispatched task."""

    return [rank for rank, process in enumerate(processes) if rank in inflight and not process.is_alive()]


def _summary_payload(
    *,
    manifest_path: Path,
    manifest_sha256: str,
    devices: list[str],
    cpu_affinity_plan: list[list[int]],
    cpu_threads: int,
    target_successes: int,
    run_config: dict[str, Any],
    run_config_sha256: str,
    worker_ready: dict[int, dict[str, Any]],
    results: list[dict[str, Any]],
    all_tasks: list[dict[str, Any]],
    archive_disjointness_runtime_audit: dict[str, Any],
    startup_failures: list[dict[str, Any]],
    terminated_reason: str | None,
) -> dict[str, Any]:
    ordered = sorted(results, key=lambda item: int(item.get("task_index", 10**12)))
    success = [item for item in ordered if item.get("technical_success")]
    failure = [item for item in ordered if not item.get("technical_success")]
    attempted_indices = {int(item["task_index"]) for item in ordered if "task_index" in item}
    unattempted = [
        {
            "task_index": int(task["_manifest_index"]),
            "system_id": task["system_id"],
            "selection_tier": task["selection_tier"],
        }
        for task in all_tasks
        if int(task["_manifest_index"]) not in attempted_indices
    ]
    primary_success = sum(item.get("selection_tier") == "primary" for item in success)
    reserve_success = sum(item.get("selection_tier") == "reserve" for item in success)
    return {
        "schema": _RUNNER_SCHEMA,
        "runner_version": _RUNNER_VERSION,
        "created_utc": _utc_now(),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": manifest_sha256,
        "archive_disjointness_runtime_audit": archive_disjointness_runtime_audit,
        "devices_physical": devices,
        "devices_logical_per_worker": "cuda:0",
        "cpu_workers_total": int(cpu_threads * len(devices)),
        "cpu_threads_per_worker": int(cpu_threads),
        "cpu_affinity_plan": cpu_affinity_plan,
        "worker_ready": {str(key): value for key, value in sorted(worker_ready.items())},
        "run_config": run_config,
        "run_config_sha256": run_config_sha256,
        "target_technical_successes": int(target_successes),
        "technical_successes": len(success),
        "primary_technical_successes": primary_success,
        "reserve_technical_successes": reserve_success,
        "technical_failures": len(failure),
        "full_surface_coverage_failures_among_successes": sum(
            not bool((item.get("coverage_audit") or {}).get("full_surface_coverage")) for item in success
        ),
        "attempted_tasks": len(ordered),
        "unattempted_tasks": unattempted,
        "startup_failures": startup_failures,
        "terminated_reason": terminated_reason,
        "target_reached": len(success) == int(target_successes),
        "scheduler_invariant": "accepted_technical_successes + in_flight <= target_technical_successes",
        "results": ordered,
    }


def _write_progress_summary(summary_path: Path, **kwargs: Any) -> dict[str, Any]:
    payload = _summary_payload(**kwargs)
    _atomic_write_json(summary_path, payload)
    return payload


def _atomic_write_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(value)
    temporary.replace(path)


def _copy_run_manifest(source: Path, run_manifest: Path, raw: bytes) -> None:
    if run_manifest.exists() and run_manifest.read_bytes() != raw:
        raise ValueError(f"run directory already contains a different manifest: {run_manifest}")
    if not run_manifest.exists():
        _atomic_write_bytes(run_manifest, raw)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="explicit surface-ESP profile YAML")
    parser.add_argument("--manifest", required=True, help="strict ordered manifest JSON")
    parser.add_argument("--run-dir", required=True, help="self-contained run directory")
    parser.add_argument("--msms-bin", required=True)
    parser.add_argument("--devices", default="0,1,2,3", help="physical GPU ordinals/UUIDs; each worker uses cuda:0")
    parser.add_argument("--cpu-workers", type=int, default=24)
    parser.add_argument("--target-successes", type=int, default=300)
    parser.add_argument("--resume", action="store_true", help="reuse matching successes from run-dir/batch_summary.json")
    parser.add_argument("--allow-noncohort-manifest", action="store_true", help="integration smoke only")
    parser.add_argument("--worker-startup-timeout", type=float, default=900.0)
    parser.add_argument("--result-poll-seconds", type=float, default=15.0)
    parser.add_argument("--allow-nonproduction-resources", action="store_true", help="testing only")
    return parser.parse_args()


def _resource_plan(args: argparse.Namespace, devices: list[str]) -> tuple[int, list[list[int]]]:
    if args.cpu_workers <= 0:
        raise ValueError("--cpu-workers must be positive")
    if args.cpu_workers % len(devices):
        raise ValueError("--cpu-workers must divide evenly among --devices")
    if not args.allow_nonproduction_resources:
        if len(devices) != 4:
            raise ValueError("strict production requires exactly four GPUs")
        if args.cpu_workers != 24:
            raise ValueError("strict production requires exactly 24 CPU workers")
    threads = args.cpu_workers // len(devices)
    if threads <= 0:
        raise ValueError("zero CPU threads per worker")
    available = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or args.cpu_workers))
    if len(available) < args.cpu_workers:
        raise RuntimeError(f"only {len(available)} CPUs are available, cannot allocate {args.cpu_workers}")
    preferred = list(range(args.cpu_workers))
    selected = preferred if set(preferred).issubset(set(available)) else available[: args.cpu_workers]
    return threads, [selected[index * threads : (index + 1) * threads] for index in range(len(devices))]


def main() -> None:
    args = parse_args()
    # Contracts/YAML are CPU-only and must be validated before any GPU worker starts.
    from src.surface_esp.contracts import load_surface_esp_profile

    profile_path = Path(args.profile).expanduser().resolve()
    profile = load_surface_esp_profile(profile_path)
    _validate_production_profile(profile)
    devices = _parse_devices(args.devices)
    if args.target_successes <= 0:
        raise ValueError("--target-successes must be positive")
    msms_bin = Path(args.msms_bin).expanduser().resolve()
    if not msms_bin.is_file() or not os.access(msms_bin, os.X_OK):
        raise FileNotFoundError(f"--msms-bin is not an executable file: {msms_bin}")

    source_manifest_path = Path(args.manifest).expanduser().resolve()
    manifest, manifest_bytes, all_tasks = _normalise_manifest(source_manifest_path)
    archive_disjointness_runtime_audit = _validate_runtime_archive_disjointness(
        manifest, all_tasks, allow_noncohort_manifest=bool(args.allow_noncohort_manifest)
    )
    if args.target_successes > len(all_tasks):
        raise ValueError(f"target {args.target_successes} exceeds {len(all_tasks)} manifest tasks")
    cpu_threads, affinity_plan = _resource_plan(args, devices)
    manifest_sha256 = _sha256_bytes(manifest_bytes)
    run_config = _run_config(profile, cpu_threads=cpu_threads)
    run_config_bytes = json.dumps(run_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    run_config_sha256 = _sha256_bytes(run_config_bytes)

    run_dir = Path(args.run_dir).expanduser().resolve()
    summary_path = run_dir / "batch_summary.json"
    run_manifest_path = run_dir / "manifest.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    _copy_run_manifest(source_manifest_path, run_manifest_path, manifest_bytes)
    if not args.resume and (summary_path.exists() or (run_dir / "systems").exists()):
        raise FileExistsError(f"run directory already has results; use --resume or choose a new --run-dir: {run_dir}")
    run_json = {
        "schema": "plsurface-surface-esp-run-v2",
        "created_utc": _utc_now(),
        "profile": profile.as_metadata(),
        "manifest_path": str(run_manifest_path),
        "manifest_sha256": manifest_sha256,
        "run_config": run_config,
        "run_config_sha256": run_config_sha256,
    }
    _atomic_write_json(run_dir / "run.json", run_json)

    results: list[dict[str, Any]] = []
    succeeded_indices: set[int] = set()
    if args.resume and summary_path.is_file():
        try:
            prior_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"cannot resume invalid {summary_path}") from exc
        for prior in prior_summary.get("results", []) if isinstance(prior_summary, dict) else []:
            if _can_resume_success(prior, manifest_sha256=manifest_sha256, run_config_sha256=run_config_sha256):
                resumed = dict(prior)
                resumed["resumed"] = True
                results.append(resumed)
                succeeded_indices.add(int(resumed["task_index"]))
    if len(results) > args.target_successes:
        raise RuntimeError("resume summary has more matching successes than target; use a matching target")

    pending_tasks = [task for task in all_tasks if int(task["_manifest_index"]) not in succeeded_indices]
    worker_ready: dict[int, dict[str, Any]] = {}
    startup_failures: list[dict[str, Any]] = []
    terminated_reason: str | None = None
    if len(results) == args.target_successes:
        summary = _summary_payload(
            manifest_path=run_manifest_path, manifest_sha256=manifest_sha256, devices=devices,
            cpu_affinity_plan=affinity_plan, cpu_threads=cpu_threads, target_successes=args.target_successes,
            run_config=run_config, run_config_sha256=run_config_sha256, worker_ready=worker_ready,
            results=results, all_tasks=all_tasks,
            archive_disjointness_runtime_audit=archive_disjointness_runtime_audit,
            startup_failures=startup_failures, terminated_reason=None,
        )
        _atomic_write_json(summary_path, summary)
        print(json.dumps({"resumed_technical_successes": len(results), "target_reached": True}, indent=2))
        return
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    task_queues = [context.Queue() for _ in devices]
    options = {
        "run_dir": str(run_dir),
        "profile_path": str(profile_path),
        "msms_binary": str(msms_bin),
        "coulomb_backend": profile.numerics.coulomb_backend,
        "coulomb_device": profile.numerics.coulomb_device,
        "exact_core_rate": profile.reference.core_rate,
        "exact_ctx_rate": profile.reference.context_rate,
        "require_full_surface": True,
        "manifest_sha256": manifest_sha256,
        "run_config_sha256": run_config_sha256,
    }
    processes = [
        context.Process(
            target=_worker,
            args=(rank, device, tuple(affinity_plan[rank]), cpu_threads, task_queues[rank], result_queue, options),
            name=f"surface-esp-gpu-{device}",
        )
        for rank, device in enumerate(devices)
    ]
    inflight: dict[int, dict[str, Any]] = {}
    stopped: set[int] = set()
    received_signal: int | None = None

    def _signal_handler(signum: int, _frame: Any) -> None:
        nonlocal received_signal
        received_signal = int(signum)
        raise KeyboardInterrupt

    previous_signal_handlers = {signum: signal.signal(signum, _signal_handler) for signum in (signal.SIGINT, signal.SIGTERM)}

    def write_summary() -> dict[str, Any]:
        return _write_progress_summary(
            summary_path,
            manifest_path=run_manifest_path,
            manifest_sha256=manifest_sha256,
            devices=devices,
            cpu_affinity_plan=affinity_plan,
            cpu_threads=cpu_threads,
            target_successes=args.target_successes,
            run_config=run_config,
            run_config_sha256=run_config_sha256,
            worker_ready=worker_ready,
            results=results,
            all_tasks=all_tasks,
            archive_disjointness_runtime_audit=archive_disjointness_runtime_audit,
            startup_failures=startup_failures,
            terminated_reason=terminated_reason,
        )

    for process in processes:
        process.start()
    startup_deadline = time.monotonic() + float(args.worker_startup_timeout)
    try:
        while len(worker_ready) + len(startup_failures) < len(processes):
            remaining = startup_deadline - time.monotonic()
            if remaining <= 0:
                terminated_reason = "worker_startup_timeout"
                break
            try:
                event = result_queue.get(timeout=min(10.0, remaining))
            except queue.Empty:
                dead = [
                    {"event": "worker_start_failure", "rank": rank, "device_physical": devices[rank], "error": "worker exited during startup"}
                    for rank, process in enumerate(processes)
                    if not process.is_alive() and rank not in worker_ready
                ]
                if dead:
                    startup_failures.extend(dead)
                    break
                continue
            kind = event.get("event")
            if kind == "worker_ready":
                rank = int(event["rank"])
                expected = {"cuda_visible_devices": str(devices[rank]), "device_logical": "cuda:0", "torch_cuda_device_count": 1, "cupy_cuda_device_count": 1}
                mismatches = {key: {"expected": value, "actual": event.get(key)} for key, value in expected.items() if event.get(key) != value}
                if mismatches:
                    event["isolation_mismatches"] = mismatches
                    startup_failures.append(event)
                else:
                    worker_ready[rank] = event
            elif kind == "worker_start_failure":
                startup_failures.append(event)
            else:
                startup_failures.append({"event": "worker_start_failure", "rank": event.get("rank"), "error": f"unexpected startup event {kind!r}: {event}"})
        if len(worker_ready) != len(processes):
            terminated_reason = terminated_reason or "worker_start_failure"
            write_summary()
            raise RuntimeError("not all isolated GPU workers initialized; see batch_summary.json")

        successes = sum(bool(item.get("technical_success")) for item in results)
        pending_cursor = 0

        def dispatch_or_stop(rank: int) -> None:
            nonlocal pending_cursor
            if rank in stopped:
                return
            capacity = int(args.target_successes) - successes - len(inflight)
            if capacity > 0 and pending_cursor < len(pending_tasks):
                task = pending_tasks[pending_cursor]
                pending_cursor += 1
                task_queues[rank].put(task)
                inflight[rank] = task
            else:
                task_queues[rank].put(None)
                stopped.add(rank)

        for rank in range(len(processes)):
            dispatch_or_stop(rank)
        while inflight:
            try:
                event = result_queue.get(timeout=float(args.result_poll_seconds))
            except queue.Empty:
                dead = _dead_inflight_ranks(processes, inflight)
                if dead:
                    terminated_reason = "worker_exited_during_task"
                    for rank in dead:
                        task = inflight.pop(rank)
                        results.append({
                            "schema": _TASK_RECORD_SCHEMA, "runner_version": _RUNNER_VERSION,
                            "manifest_sha256": manifest_sha256, "run_config_sha256": run_config_sha256,
                            "task_index": int(task["_manifest_index"]), "system_id": task["system_id"],
                            "system_dir": task["system_dir"], "pdb_id": task["pdb_id"],
                            "selection_tier": task["selection_tier"], "worker_rank": rank,
                            "device_physical": devices[rank], "device_logical": "cuda:0",
                            "technical_success": False, "ok": False, "failure_class": "worker_exited",
                            "error": "worker exited before reporting task result", "finished_utc": _utc_now(),
                        })
                    write_summary()
                    raise RuntimeError("a worker exited during a task; aborting benchmark")
                continue
            kind = event.get("event")
            if kind == "task_result":
                rank = int(event["rank"])
                if rank not in inflight:
                    terminated_reason = "unexpected_task_result"
                    raise RuntimeError(f"received a task result from non-inflight worker {rank}")
                result = event["result"]
                task = inflight.pop(rank)
                if int(result.get("task_index", -1)) != int(task["_manifest_index"]):
                    terminated_reason = "task_identity_mismatch"
                    raise RuntimeError("worker task result does not match dispatched manifest task")
                results.append(result)
                if result.get("technical_success"):
                    successes += 1
                    if successes > args.target_successes:
                        terminated_reason = "scheduler_target_overshoot"
                        raise AssertionError("technical-success target overshot")
                write_summary()
                dispatch_or_stop(rank)
            elif kind == "worker_start_failure":
                terminated_reason = "worker_failed_after_startup"
                startup_failures.append(event)
                write_summary()
                raise RuntimeError(f"worker {event.get('rank')} failed after startup")
            else:
                terminated_reason = "unexpected_worker_event"
                write_summary()
                raise RuntimeError(f"unexpected worker event {event}")
        if successes != args.target_successes:
            terminated_reason = "manifest_exhausted_before_target"
        write_summary()
    except KeyboardInterrupt:
        signal_name = signal.Signals(received_signal).name if received_signal is not None else "KEYBOARD_INTERRUPT"
        terminated_reason = f"interrupted_{signal_name.lower()}"
        for rank, task in list(inflight.items()):
            results.append({
                "schema": _TASK_RECORD_SCHEMA, "runner_version": _RUNNER_VERSION,
                "manifest_sha256": manifest_sha256, "run_config_sha256": run_config_sha256,
                "task_index": int(task["_manifest_index"]), "system_id": task["system_id"],
                "system_dir": task["system_dir"], "pdb_id": task["pdb_id"],
                "selection_tier": task["selection_tier"], "worker_rank": rank,
                "device_physical": devices[rank], "device_logical": "cuda:0",
                "technical_success": False, "ok": False, "failure_class": "interrupted",
                "error": f"parent runner interrupted by {signal_name} before task result", "finished_utc": _utc_now(),
            })
        inflight.clear()
        try:
            write_summary()
        except Exception:
            pass
    finally:
        for rank, task_queue in enumerate(task_queues):
            if rank not in stopped:
                try:
                    task_queue.put_nowait(None)
                except Exception:
                    pass
        for process in processes:
            process.join(timeout=30.0)
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=10.0)
        for signum, previous in previous_signal_handlers.items():
            signal.signal(signum, previous)

    summary = _summary_payload(
        manifest_path=run_manifest_path, manifest_sha256=manifest_sha256, devices=devices,
        cpu_affinity_plan=affinity_plan, cpu_threads=cpu_threads, target_successes=args.target_successes,
        run_config=run_config, run_config_sha256=run_config_sha256, worker_ready=worker_ready,
        results=results, all_tasks=all_tasks, archive_disjointness_runtime_audit=archive_disjointness_runtime_audit,
        startup_failures=startup_failures, terminated_reason=terminated_reason,
    )
    _atomic_write_json(summary_path, summary)
    print(json.dumps({key: summary[key] for key in ("target_technical_successes", "technical_successes", "technical_failures", "target_reached", "terminated_reason")}, indent=2))
    if received_signal is not None:
        raise SystemExit(128 + int(received_signal))
    if not summary["target_reached"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
