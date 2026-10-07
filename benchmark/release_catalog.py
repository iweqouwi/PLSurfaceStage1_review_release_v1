"""Read the small, authoritative release catalog shared by public entry points.

The benchmark YAML files are generated derivatives because their paths must be
relative to three different experiment directories.  This module keeps the
actual release choices in one place: a model role always carries its matching
architecture, immutable checkpoint and method-level routing policy together.
"""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


PROJECT = Path(__file__).resolve().parents[1]
CATALOG_PATH = PROJECT / "configs" / "release" / "catalog.yaml"
CATALOG_SCHEMA = "plsurface-stage1-release-catalog-v1"
DENSITY_SUITE_IDS = ("r2scan3c", "wb97xd4", "tip3p_r2scan3c")
OPTIONAL_NCI_SUITE_IDS = ("r2scan3c", "wb97xd4", "tip3p_r2scan3c")


def project_relative_path(value: Any, *, label: str) -> Path:
    """Validate a catalog path before it is joined to the project root.

    Catalog-controlled files must never escape the checked-out release.  Data
    roots are intentionally handled separately because they are supplied by
    the reviewer's ``PLSURFACE_DATA_ROOT`` environment variable.
    """

    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty project-relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{label} must stay inside the project: {value!r}")
    return path


def resolve_project_path(value: Any, *, label: str) -> Path:
    """Return a checked catalog path resolved under the project root."""

    relative = project_relative_path(value, label=label)
    resolved = (PROJECT / relative).resolve()
    if PROJECT not in resolved.parents and resolved != PROJECT:
        raise ValueError(f"{label} resolves outside the project: {value!r}")
    return resolved


def expand_runtime_path(value: Any, *, label: str) -> Path:
    """Expand a reviewer-side environment path and reject missing variables."""

    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty path")
    expanded = os.path.expanduser(os.path.expandvars(value))
    if "$" in expanded:
        raise EnvironmentError(f"{label} contains an unset environment variable: {value!r}")
    return Path(expanded).resolve()


def _require_mapping(payload: dict[str, Any], key: str, *, label: str) -> dict[str, Any]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{label}.{key} must be a mapping")
    return value


def _require_keys(payload: dict[str, Any], keys: tuple[str, ...], *, label: str) -> None:
    missing = [key for key in keys if key not in payload]
    if missing:
        raise ValueError(f"{label} missing required fields: {missing}")


def _router_policy_path(config_path: Path, *, label: str) -> str:
    """Read the one local router pointer without constructing a Torch model."""

    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(config, dict) or "extends" in config:
        raise ValueError(f"{label} must be a self-contained YAML mapping")
    model = config.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("backbone"), str):
        raise ValueError(f"{label} does not declare a model backbone")
    backbone = model["backbone"]
    decoder = model.get(backbone, {}).get("probe_decoder", {})
    router = decoder.get("element_physics_trust_router") if isinstance(decoder, dict) else None
    if not isinstance(router, dict) or router.get("enabled") is not True:
        raise ValueError(f"{label} does not enable the element-routing policy")
    if set(router) - {"enabled", "config_path", "core_reconstruction"}:
        raise ValueError(f"{label} duplicates policy fields in its deployment YAML")
    path = router.get("config_path")
    if not isinstance(path, str):
        raise ValueError(f"{label} does not name a policy config_path")
    return path


def _validate_model(model: Any, *, label: str, policies: dict[str, Any]) -> None:
    if not isinstance(model, dict):
        raise ValueError(f"{label} must be a mapping")
    _require_keys(model, ("name", "config", "checkpoint", "checkpoint_sha256", "policy"), label=label)
    if not isinstance(model["name"], str) or not model["name"].strip():
        raise ValueError(f"{label}.name must be a nonempty string")
    config = project_relative_path(model["config"], label=f"{label}.config")
    if config.parts[:2] != ("configs", "release") or "archive" in config.name:
        raise ValueError(f"{label}.config is not a canonical release deployment: {config}")
    policy_id = model["policy"]
    if policy_id not in policies:
        raise ValueError(f"{label}.policy refers to an unknown policy: {policy_id!r}")
    config_path = resolve_project_path(model["config"], label=f"{label}.config")
    declared_policy_path = _router_policy_path(config_path, label=f"{label}.config")
    if declared_policy_path != policies[policy_id]["path"]:
        raise ValueError(
            f"{label} policy mismatch: config uses {declared_policy_path}, "
            f"catalog selects {policies[policy_id]['path']}"
        )
    checkpoint = resolve_project_path(model["checkpoint"], label=f"{label}.checkpoint")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"{label}.checkpoint not found: {checkpoint}")
    if len(str(model["checkpoint_sha256"])) != 64:
        raise ValueError(f"{label}.checkpoint_sha256 must be a SHA-256 digest")


def _validate_cache_reproduction_audit(suite: dict[str, Any], *, label: str) -> None:
    """Validate an optional audit binding without deciding whether it passes.

    The catalog describes what a reviewer must verify; the data-dependent
    result is checked by ``benchmark/verify_suite.py``.  Keeping that outcome
    out of catalog loading means the model/weight map remains inspectable even
    when an explicit reproduction gate has correctly blocked publication.
    """

    audit = suite.get("cache_reproduction_audit")
    if audit is None:
        return
    if not isinstance(audit, dict):
        raise ValueError(f"{label}.cache_reproduction_audit must be a mapping")
    _require_keys(audit, ("path", "required_roles"), label=f"{label}.cache_reproduction_audit")
    path = resolve_project_path(
        audit["path"], label=f"{label}.cache_reproduction_audit.path"
    )
    if not path.is_file():
        raise FileNotFoundError(f"cache reproduction audit not found: {path}")
    roles = audit["required_roles"]
    if not isinstance(roles, dict) or not roles:
        raise ValueError(
            f"{label}.cache_reproduction_audit.required_roles must be a nonempty mapping"
        )
    for role, expected_status in roles.items():
        if not isinstance(role, str) or not role or not isinstance(expected_status, str) or not expected_status:
            raise ValueError(
                f"{label}.cache_reproduction_audit.required_roles must map nonempty strings"
            )


def load_catalog(path: Path = CATALOG_PATH) -> dict[str, Any]:
    """Load and validate the public catalog without importing model code.

    Keeping this validation Torch-free lets a reviewer check the release map
    and regenerate experiment specs before installing a GPU environment.
    """

    catalog_path = path.expanduser().resolve()
    payload = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != CATALOG_SCHEMA:
        raise ValueError(f"Expected {CATALOG_SCHEMA} in {catalog_path}")

    release = _require_mapping(payload, "release", label="catalog")
    if tuple(release.get("density_suites", ())) != DENSITY_SUITE_IDS:
        raise ValueError(f"release.density_suites must be {list(DENSITY_SUITE_IDS)}")
    if tuple(release.get("optional_nci_suites", ())) != OPTIONAL_NCI_SUITE_IDS:
        raise ValueError(f"release.optional_nci_suites must be {list(OPTIONAL_NCI_SUITE_IDS)}")

    policies = _require_mapping(payload, "policies", label="catalog")
    density = _require_mapping(payload, "density_suites", label="catalog")
    nci = _require_mapping(payload, "optional_nci_suites", label="catalog")
    if tuple(density) != DENSITY_SUITE_IDS:
        raise ValueError(f"density_suites must contain only {list(DENSITY_SUITE_IDS)}")
    if tuple(nci) != OPTIONAL_NCI_SUITE_IDS:
        raise ValueError(f"optional_nci_suites must contain only {list(OPTIONAL_NCI_SUITE_IDS)}")

    for policy_id, policy in policies.items():
        if not isinstance(policy, dict):
            raise ValueError(f"policies.{policy_id} must be a mapping")
        _require_keys(policy, ("path", "method", "applies_to"), label=f"policies.{policy_id}")
        policy_path = resolve_project_path(policy["path"], label=f"policies.{policy_id}.path")
        if not policy_path.is_file():
            raise FileNotFoundError(f"policy file not found: {policy_path}")

    for suite_id, suite in density.items():
        if not isinstance(suite, dict):
            raise ValueError(f"density_suites.{suite_id} must be a mapping")
        _require_keys(
            suite,
            ("benchmark", "name", "data_dir", "audit_csv", "results_dir", "cache_dir", "batch_size", "truth_paths", "models", "scoring"),
            label=f"density_suites.{suite_id}",
        )
        benchmark = resolve_project_path(suite["benchmark"], label=f"density_suites.{suite_id}.benchmark")
        if benchmark.name != "benchmark.yaml":
            raise ValueError(f"density_suites.{suite_id}.benchmark must end in benchmark.yaml")
        resolve_project_path(suite["audit_csv"], label=f"density_suites.{suite_id}.audit_csv")
        models = suite["models"]
        if not isinstance(models, list) or not models:
            raise ValueError(f"density_suites.{suite_id}.models must be a nonempty list")
        for index, model in enumerate(models):
            _validate_model(model, label=f"density_suites.{suite_id}.models[{index}]", policies=policies)
        _validate_cache_reproduction_audit(suite, label=f"density_suites.{suite_id}")

    for suite_id, suite in nci.items():
        if not isinstance(suite, dict):
            raise ValueError(f"optional_nci_suites.{suite_id} must be a mapping")
        _require_keys(suite, ("config", "checkpoint", "checkpoint_sha256", "data_root", "partition", "policy"), label=f"optional_nci_suites.{suite_id}")
        _validate_model(
            {"name": suite_id, **suite}, label=f"optional_nci_suites.{suite_id}", policies=policies
        )
        if suite["policy"] not in policies:
            raise ValueError(f"optional_nci_suites.{suite_id} has an unknown policy")
        if suite["partition"] not in {"train", "validation", "test"}:
            raise ValueError(f"optional_nci_suites.{suite_id}.partition is invalid")

    return payload


def density_spec_payload(catalog: dict[str, Any], suite_id: str) -> tuple[Path, dict[str, Any]]:
    """Build one experiment-relative density spec from the catalog source."""

    try:
        suite = catalog["density_suites"][suite_id]
    except KeyError as error:
        raise KeyError(f"unknown density suite: {suite_id}") from error
    benchmark = resolve_project_path(suite["benchmark"], label=f"density_suites.{suite_id}.benchmark")
    root = benchmark.parent

    def relative(value: str, *, label: str) -> str:
        target = resolve_project_path(value, label=label)
        return os.path.relpath(target, root)

    payload: dict[str, Any] = {
        "name": suite["name"],
        "data_dir": suite["data_dir"],
        "audit_csv": relative(suite["audit_csv"], label=f"density_suites.{suite_id}.audit_csv"),
        "results_dir": suite["results_dir"],
        "cache_dir": suite["cache_dir"],
        "batch_size": suite["batch_size"],
        "truth_paths": deepcopy(suite["truth_paths"]),
        "models": [
            {
                "name": model["name"],
                "config": relative(model["config"], label=f"density_suites.{suite_id}.model.config"),
                "checkpoint": relative(model["checkpoint"], label=f"density_suites.{suite_id}.model.checkpoint"),
            }
            for model in suite["models"]
        ],
        "scoring": deepcopy(suite["scoring"]),
    }
    for key in ("audit_count", "system_id_mode", "cache_naming"):
        if key in suite:
            payload[key] = suite[key]
    return benchmark, payload


def catalog_summary(catalog: dict[str, Any]) -> dict[str, Any]:
    """Return a compact, reviewer-readable model-to-weight map."""

    density = {
        suite_id: [
            {
                "role": model["name"],
                "config": model["config"],
                "checkpoint": model["checkpoint"],
                "policy": model["policy"],
            }
            for model in suite["models"]
        ]
        for suite_id, suite in catalog["density_suites"].items()
    }
    nci = {
        suite_id: {
            "config": suite["config"],
            "checkpoint": suite["checkpoint"],
            "policy": suite["policy"],
        }
        for suite_id, suite in catalog["optional_nci_suites"].items()
    }
    return {"density": density, "optional_nci": nci}
