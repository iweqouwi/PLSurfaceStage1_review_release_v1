"""Explicit single-system SES electrostatic-potential package.

Imports are lazy so the batch scheduler can read profile contracts before it
isolates CUDA devices.  Import a concrete submodule for implementation code.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "DensityDeployment", "NumericalSpecification", "QMMMSystem", "ReferenceSpecification",
    "StateSpecification", "SurfaceAtomSet", "SurfaceESPProfile", "SurfaceESPRequest",
    "SurfaceESPResult", "SurfaceMesh", "SurfacePatch", "SurfaceSpecification",
    "build_binding_surface", "load_density_deployment", "load_qmmm_system",
    "load_surface_esp_profile", "run_surface_esp",
]


def __getattr__(name: str) -> Any:
    if name in {
        "DensityDeployment", "NumericalSpecification", "ReferenceSpecification", "StateSpecification",
        "SurfaceESPProfile", "SurfaceESPRequest", "SurfaceSpecification", "load_density_deployment",
        "load_surface_esp_profile",
    }:
        from . import contracts
        return getattr(contracts, name)
    if name in {"QMMMSystem", "SurfaceAtomSet", "load_qmmm_system"}:
        from . import system_loader
        return getattr(system_loader, name)
    if name in {"SurfaceMesh", "SurfacePatch", "build_binding_surface"}:
        from . import ses
        return getattr(ses, name)
    if name in {"SurfaceESPResult", "run_surface_esp"}:
        from . import pipeline
        return getattr(pipeline, name)
    raise AttributeError(name)
