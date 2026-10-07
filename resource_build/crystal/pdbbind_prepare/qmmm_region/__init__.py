"""Shared QM/MM region construction utilities."""

from .core import (
    ELEMENT_TO_Z,
    ORCA_CHARGE_SHIFT_ALGORITHM,
    ORCA_CHARGE_SHIFT_DIPOLE_FACTOR,
    Z_TO_ELEMENT,
    build_region_from_arrays,
    validate_manifest_counts,
)
from .io import load_qmmm_manifest, write_qmmm_manifest
from .migration import regenerate_orca_charge_shift, validate_orca_charge_shift
from .validation import (
    attach_orca_reference_validation,
    nuclear_point_charge_potential,
    parse_orca_qmmm_reference,
    reconstructed_orca_enn,
    validate_orca_enn,
)

__all__ = [
    "ELEMENT_TO_Z",
    "ORCA_CHARGE_SHIFT_ALGORITHM",
    "ORCA_CHARGE_SHIFT_DIPOLE_FACTOR",
    "Z_TO_ELEMENT",
    "build_region_from_arrays",
    "attach_orca_reference_validation",
    "load_qmmm_manifest",
    "nuclear_point_charge_potential",
    "parse_orca_qmmm_reference",
    "reconstructed_orca_enn",
    "regenerate_orca_charge_shift",
    "validate_orca_charge_shift",
    "validate_orca_enn",
    "validate_manifest_counts",
    "write_qmmm_manifest",
]
