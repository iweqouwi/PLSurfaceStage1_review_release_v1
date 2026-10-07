"""Explicit, serialisable contracts for one surface-ESP calculation.

A calculation is defined by a density deployment, a physical-state policy, one
surface definition, numerical settings, and an optional AO reference.  These
objects deliberately replace model-letter and bound/unbound routing switches.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT_ENV = "PLSURFACE_ESP_DATA_ROOT"


def project_path(value: str | Path, *, relative_to: Path | None = None) -> Path:
    """Resolve an artifact path without depending on the caller's CWD."""

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (relative_to or _PROJECT_ROOT) / path
    return path.resolve()


def resolve_data_path(value: str | Path) -> Path:
    """Resolve a release-relative data path against ``PLSURFACE_ESP_DATA_ROOT``.

    The frozen cohort manifests store paths relative to the published release
    data root (``orca_raw/...``, ``esp/strict_unbound/systems/...``).  Absolute
    paths pass through unchanged so ad-hoc local runs keep working.
    """

    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    root = os.environ.get(DATA_ROOT_ENV)
    if not root:
        raise RuntimeError(
            f"relative data path {str(value)!r} requires ${DATA_ROOT_ENV}"
        )
    return (Path(root).expanduser() / path).resolve()


@dataclass(frozen=True)
class DensityDeployment:
    """All artifacts and physical interpretation of one density deployment."""

    name: str
    method: str
    checkpoint_path: Path
    model_config_path: Path
    nuclear_treatment: Literal["ecp_consistent", "all_electron_reconstructed"]
    default_grid_level: int
    source_path: Path

    def as_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "method": self.method,
            "checkpoint_path": str(self.checkpoint_path),
            "model_config_path": str(self.model_config_path),
            "nuclear_treatment": self.nuclear_treatment,
            "default_grid_level": self.default_grid_level,
            "source_path": str(self.source_path),
        }


@dataclass(frozen=True)
class StateSpecification:
    """Verifiable Hamiltonian and ligand-anchor constraints for one system."""

    name: str
    semantics: str
    require_protein_system: bool
    require_no_qm_ligand: bool
    ligand_anchor_source: str
    ligand_charge_exclusion_radius_angs: float
    qm_real_atoms_min: int | None = None
    qm_real_atoms_max: int | None = None

    def as_metadata(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SurfaceSpecification:
    """One receptor SES and ligand-facing patch definition."""

    receptor_selection: Literal["protein_only"]
    probe_radius_angs: float
    msms_density: float
    core_cutoff_angs: float
    context_cutoff_angs: float
    sample_spacing_angs: float

    def as_metadata(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NumericalSpecification:
    """Numerical backends and batching controls."""

    device: str = "cuda:0"
    grid_level: int | None = None
    grid_backend: str = "gpu4pyscf"
    grid_device: str | None = "cuda:0"
    coulomb_backend: str = "torch_cuda"
    coulomb_device: str | None = "cuda:0"
    taper_width_angs: float = 0.25
    cpu_workers: int = 24
    probe_batch_size: int = 2048
    msms_binary: str | None = None

    def as_metadata(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReferenceSpecification:
    """Definition of an optional exact AO reference on regular SES samples."""

    enabled: bool = True
    core_rate: float = 1.0
    context_rate: float = 1.0
    backend: str = "gpu4pyscf"
    device: str | None = "cuda:0"
    point_batch_size: int | None = 2048

    def as_metadata(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SurfaceESPRequest:
    """Complete request for exactly one system and one surface artifact directory."""

    system_dir: Path
    output_dir: Path
    deployment: DensityDeployment
    state: StateSpecification
    surface: SurfaceSpecification
    numerics: NumericalSpecification
    reference: ReferenceSpecification


@dataclass(frozen=True)
class SurfaceESPProfile:
    """Reusable profile used by the production CLI and batch scheduler."""

    name: str
    source_path: Path
    deployment: DensityDeployment
    state: StateSpecification
    surface: SurfaceSpecification
    numerics: NumericalSpecification
    reference: ReferenceSpecification

    def request_for(
        self,
        *,
        system_dir: str | Path,
        output_dir: str | Path,
        device: str | None = None,
        cpu_workers: int | None = None,
        msms_binary: str | Path | None = None,
    ) -> SurfaceESPRequest:
        numerical = self.numerics
        if device is not None or cpu_workers is not None:
            numerical = NumericalSpecification(
                **{
                    **asdict(self.numerics),
                    **({"device": str(device)} if device is not None else {}),
                    **({"cpu_workers": int(cpu_workers)} if cpu_workers is not None else {}),
                    **({"msms_binary": str(Path(msms_binary).expanduser())} if msms_binary is not None else {}),
                }
            )
        return SurfaceESPRequest(
            system_dir=Path(system_dir).expanduser().resolve(),
            output_dir=Path(output_dir).expanduser().resolve(),
            deployment=self.deployment,
            state=self.state,
            surface=self.surface,
            numerics=numerical,
            reference=self.reference,
        )

    def as_metadata(self) -> dict[str, Any]:
        return {
            "schema": "plsurface-surface-esp-profile-v1",
            "name": self.name,
            "source_path": str(self.source_path),
            "deployment": self.deployment.as_metadata(),
            "state": self.state.as_metadata(),
            "surface": self.surface.as_metadata(),
            "numerics": self.numerics.as_metadata(),
            "reference": self.reference.as_metadata(),
        }


def _mapping(payload: Any, label: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a mapping")
    return dict(payload)


def _load_yaml_mapping(source_path: Path) -> dict[str, Any]:
    """Read YAML when PyYAML is available; JSON is accepted as YAML-1.2 subset."""

    text = source_path.read_text(encoding="utf-8")
    try:
        import yaml
    except ModuleNotFoundError:
        import json
        payload = json.loads(text)
    else:
        payload = yaml.safe_load(text)
    return _mapping(payload or {}, str(source_path))


def load_density_deployment(path: str | Path) -> DensityDeployment:
    """Load a semantic density deployment instead of a model-letter registry."""

    source_path = project_path(path)
    payload = _load_yaml_mapping(source_path)
    if payload.get("schema") != "plsurface-density-deployment-v1":
        raise ValueError(f"{source_path}: unsupported deployment schema {payload.get('schema')!r}")
    treatment = str(payload.get("nuclear_treatment", "")).strip()
    if treatment not in {"ecp_consistent", "all_electron_reconstructed"}:
        raise ValueError(f"{source_path}: invalid nuclear_treatment {treatment!r}")
    name = str(payload.get("name", "")).strip()
    method = str(payload.get("method", "")).strip()
    if not name or not method:
        raise ValueError(f"{source_path}: name and method are required")
    grid_level = int(payload.get("default_grid_level", -1))
    if grid_level < 0:
        raise ValueError(f"{source_path}: default_grid_level must be nonnegative")
    return DensityDeployment(
        name=name,
        method=method,
        checkpoint_path=project_path(payload["checkpoint"]),
        model_config_path=project_path(payload["model_config"]),
        nuclear_treatment=treatment,  # type: ignore[arg-type]
        default_grid_level=grid_level,
        source_path=source_path,
    )


def _state(payload: dict[str, Any]) -> StateSpecification:
    lower = payload.get("qm_real_atoms_min")
    upper = payload.get("qm_real_atoms_max")
    if (lower is None) != (upper is None):
        raise ValueError("state qm_real_atoms_min and qm_real_atoms_max must be provided together")
    if lower is not None and int(lower) > int(upper):
        raise ValueError("state QM real atom range is invalid")
    radius = float(payload["ligand_charge_exclusion_radius_angs"])
    if radius <= 0.0:
        raise ValueError("state ligand_charge_exclusion_radius_angs must be positive")
    return StateSpecification(
        name=str(payload["name"]),
        semantics=str(payload["semantics"]),
        require_protein_system=bool(payload["require_protein_system"]),
        require_no_qm_ligand=bool(payload["require_no_qm_ligand"]),
        ligand_anchor_source=str(payload["ligand_anchor_source"]),
        ligand_charge_exclusion_radius_angs=radius,
        qm_real_atoms_min=None if lower is None else int(lower),
        qm_real_atoms_max=None if upper is None else int(upper),
    )


def _surface(payload: dict[str, Any]) -> SurfaceSpecification:
    selection = str(payload["receptor_selection"])
    if selection != "protein_only":
        raise ValueError("only receptor_selection='protein_only' is supported by this production workflow")
    values = {
        key: float(payload[key])
        for key in (
            "probe_radius_angs",
            "msms_density",
            "core_cutoff_angs",
            "context_cutoff_angs",
            "sample_spacing_angs",
        )
    }
    if any(value <= 0.0 for value in values.values()):
        raise ValueError("all surface numeric parameters must be positive")
    if values["core_cutoff_angs"] > values["context_cutoff_angs"]:
        raise ValueError("surface core_cutoff_angs must not exceed context_cutoff_angs")
    return SurfaceSpecification(receptor_selection=selection, **values)  # type: ignore[arg-type]


def _numerics(payload: dict[str, Any]) -> NumericalSpecification:
    item = NumericalSpecification(**payload)
    if item.cpu_workers <= 0 or item.probe_batch_size <= 0:
        raise ValueError("numerics cpu_workers and probe_batch_size must be positive")
    return item


def _reference(payload: dict[str, Any]) -> ReferenceSpecification:
    item = ReferenceSpecification(**payload)
    if not 0.0 < item.core_rate <= 1.0 or not 0.0 < item.context_rate <= 1.0:
        raise ValueError("reference core_rate and context_rate must lie in (0, 1]")
    if item.point_batch_size is not None and item.point_batch_size <= 0:
        raise ValueError("reference point_batch_size must be positive")
    return item


def load_surface_esp_profile(path: str | Path) -> SurfaceESPProfile:
    """Load the one production workflow profile used by CLI and batch scheduling."""

    source_path = project_path(path)
    payload = _load_yaml_mapping(source_path)
    if payload.get("schema") != "plsurface-surface-esp-profile-v1":
        raise ValueError(f"{source_path}: unsupported profile schema {payload.get('schema')!r}")
    deployment_ref = payload.get("deployment")
    if not isinstance(deployment_ref, str) or not deployment_ref.strip():
        raise ValueError(f"{source_path}: deployment must name a deployment YAML")
    return SurfaceESPProfile(
        name=str(payload["name"]),
        source_path=source_path,
        deployment=load_density_deployment(project_path(deployment_ref, relative_to=source_path.parent)),
        state=_state(_mapping(payload.get("state"), f"{source_path}: state")),
        surface=_surface(_mapping(payload.get("surface"), f"{source_path}: surface")),
        numerics=_numerics(_mapping(payload.get("numerics", {}), f"{source_path}: numerics")),
        reference=_reference(_mapping(payload.get("reference", {}), f"{source_path}: reference")),
    )
