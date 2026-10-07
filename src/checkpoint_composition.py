"""Strictly combine a PaiNN density checkpoint with its trained color head.

The wB97X-D4 density and NCI experiments share every PaiNN tensor except the
eight ``probe_readout.head_color`` tensors.  This module makes that relationship
explicit: it rejects a mismatched density backbone, unexpected head keys, or a
shape change instead of relying on ``strict=False`` checkpoint loading.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch


PAINN_COLOR_HEAD_SCHEMA = "plsurface-painn-color-head-v1"
PAINN_COLOR_HEAD_PREFIX = "probe_readout.head_color."
PAINN_COLOR_HEAD_KEYS = (
    f"{PAINN_COLOR_HEAD_PREFIX}0.weight",
    f"{PAINN_COLOR_HEAD_PREFIX}0.bias",
    f"{PAINN_COLOR_HEAD_PREFIX}1.weight",
    f"{PAINN_COLOR_HEAD_PREFIX}1.bias",
    f"{PAINN_COLOR_HEAD_PREFIX}3.weight",
    f"{PAINN_COLOR_HEAD_PREFIX}3.bias",
    f"{PAINN_COLOR_HEAD_PREFIX}5.weight",
    f"{PAINN_COLOR_HEAD_PREFIX}5.bias",
)


class CheckpointCompositionError(RuntimeError):
    """Raised when two checkpoints cannot represent one audited PaiNN model."""


@dataclass(frozen=True)
class CheckpointCompositionAudit:
    """Hashes and tensor keys that identify one successful composition."""

    base_checkpoint_sha256: str
    base_state_dict_sha256: str
    color_head_checkpoint_sha256: str
    color_head_kind: str
    color_head_state_dict_sha256: str
    composed_state_dict_sha256: str
    head_keys: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable audit record."""

        payload = asdict(self)
        payload["head_keys"] = list(self.head_keys)
        return payload


def file_sha256(path: str | os.PathLike[str]) -> str:
    """Hash a checkpoint file without loading its pickle payload."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Hash tensor names, dtypes, shapes, and bytes in a stable order.

    This is the same state-dict contract used by ``src.train_qmmm``.  A file
    hash identifies the serialized artifact, while this hash proves that a
    repackaged checkpoint still contains exactly the same model tensors.
    """

    digest = hashlib.sha256()
    for key in sorted(state_dict):
        value = state_dict[key]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"state_dict entry {key!r} is not a tensor")
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _load_payload(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointCompositionError(
            f"cannot read checkpoint {path}: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise CheckpointCompositionError(
            f"checkpoint must contain a mapping: {path}"
        )
    return payload


def _extract_state_dict(
    payload: Mapping[str, Any],
    *,
    source: Path,
) -> dict[str, torch.Tensor]:
    candidate = payload.get("model", payload.get("state_dict", payload))
    if not isinstance(candidate, Mapping) or not candidate:
        raise CheckpointCompositionError(
            f"checkpoint has no non-empty model state_dict: {source}"
        )

    cleaned: dict[str, torch.Tensor] = {}
    for raw_key, value in candidate.items():
        if not isinstance(raw_key, str) or not isinstance(value, torch.Tensor):
            raise CheckpointCompositionError(
                f"checkpoint state_dict must map string keys to tensors: {source}"
            )
        key = raw_key.removeprefix("module.")
        if key in cleaned:
            raise CheckpointCompositionError(
                f"duplicate state_dict key after removing module. prefix: {key}"
            )
        cleaned[key] = value.detach().cpu()
    return cleaned


def load_checkpoint_state(
    checkpoint_path: str | os.PathLike[str],
) -> tuple[dict[str, torch.Tensor], Mapping[str, Any]]:
    """Load a model state and normalize a single leading DDP prefix."""

    path = Path(checkpoint_path).expanduser().resolve()
    payload = _load_payload(path)
    return _extract_state_dict(payload, source=path), payload


def _require_exact_head_keys(state_dict: Mapping[str, torch.Tensor], source: Path) -> None:
    observed = {key for key in state_dict if key.startswith(PAINN_COLOR_HEAD_PREFIX)}
    expected = set(PAINN_COLOR_HEAD_KEYS)
    if observed != expected:
        missing = sorted(expected - observed)
        unexpected = sorted(observed - expected)
        raise CheckpointCompositionError(
            f"{source} does not contain the exact PaiNN color head; "
            f"missing={missing}, unexpected={unexpected}"
        )


def _require_compatible_head(
    base_state: Mapping[str, torch.Tensor],
    head_state: Mapping[str, torch.Tensor],
    source: Path,
) -> None:
    _require_exact_head_keys(head_state, source)
    if set(head_state) != set(PAINN_COLOR_HEAD_KEYS):
        extras = sorted(set(head_state) - set(PAINN_COLOR_HEAD_KEYS))
        raise CheckpointCompositionError(
            f"head-only artifact contains non-head tensors: {extras}"
        )
    for key in PAINN_COLOR_HEAD_KEYS:
        if key not in base_state:
            raise CheckpointCompositionError(
                f"density checkpoint has no matching PaiNN color tensor: {key}"
            )
        base_value = base_state[key]
        head_value = head_state[key]
        if base_value.dtype != head_value.dtype or base_value.shape != head_value.shape:
            raise CheckpointCompositionError(
                f"color tensor {key} is incompatible with the density model: "
                f"base={base_value.dtype}{tuple(base_value.shape)}, "
                f"head={head_value.dtype}{tuple(head_value.shape)}"
            )


def _compose_from_full_checkpoint(
    base_state: Mapping[str, torch.Tensor],
    color_state: Mapping[str, torch.Tensor],
    color_path: Path,
) -> dict[str, torch.Tensor]:
    _require_exact_head_keys(color_state, color_path)
    if set(color_state) != set(base_state):
        missing = sorted(set(base_state) - set(color_state))
        unexpected = sorted(set(color_state) - set(base_state))
        raise CheckpointCompositionError(
            "full color checkpoint and density checkpoint have different schemas; "
            f"missing={missing}, unexpected={unexpected}"
        )

    changed_non_head = []
    for key, base_value in base_state.items():
        if key in PAINN_COLOR_HEAD_KEYS:
            continue
        if not torch.equal(base_value, color_state[key]):
            changed_non_head.append(key)
    if changed_non_head:
        raise CheckpointCompositionError(
            "full color checkpoint changes tensors outside the color head: "
            f"{changed_non_head}"
        )
    return {key: color_state[key] for key in PAINN_COLOR_HEAD_KEYS}


def _compose_from_head_artifact(
    base_state: Mapping[str, torch.Tensor],
    base_path: Path,
    payload: Mapping[str, Any],
    artifact_path: Path,
) -> dict[str, torch.Tensor]:
    head_state = _extract_state_dict(payload, source=artifact_path)
    _require_compatible_head(base_state, head_state, artifact_path)

    expected_base_file = str(payload.get("base_checkpoint_sha256", ""))
    expected_base_state = str(payload.get("base_state_dict_sha256", ""))
    actual_base_file = file_sha256(base_path)
    actual_base_state = state_dict_sha256(base_state)
    if expected_base_file != actual_base_file:
        raise CheckpointCompositionError(
            "head-only artifact was packaged for a different density checkpoint file: "
            f"expected {expected_base_file}, got {actual_base_file}"
        )
    if expected_base_state != actual_base_state:
        raise CheckpointCompositionError(
            "head-only artifact was packaged for a different density model state: "
            f"expected {expected_base_state}, got {actual_base_state}"
        )

    expected_head_state = str(payload.get("color_head_state_dict_sha256", ""))
    actual_head_state = state_dict_sha256(head_state)
    if expected_head_state != actual_head_state:
        raise CheckpointCompositionError(
            "head-only artifact tensor hash mismatch: "
            f"expected {expected_head_state}, got {actual_head_state}"
        )

    tensor_specs = payload.get("tensor_specs")
    if not isinstance(tensor_specs, Mapping):
        raise CheckpointCompositionError("head-only artifact has no tensor_specs mapping")
    for key in PAINN_COLOR_HEAD_KEYS:
        specification = tensor_specs.get(key)
        if not isinstance(specification, Mapping):
            raise CheckpointCompositionError(f"head-only artifact has no spec for {key}")
        value = head_state[key]
        if list(value.shape) != specification.get("shape"):
            raise CheckpointCompositionError(f"head-only artifact shape metadata differs for {key}")
        if str(value.dtype) != specification.get("dtype"):
            raise CheckpointCompositionError(f"head-only artifact dtype metadata differs for {key}")
    return head_state


def compose_painn_checkpoint_state(
    density_checkpoint_path: str | os.PathLike[str],
    color_head_checkpoint_path: str | os.PathLike[str],
) -> tuple[dict[str, torch.Tensor], CheckpointCompositionAudit]:
    """Return the exact PaiNN NCI state formed by density plus color tensors.

    ``color_head_checkpoint_path`` may be either the original complete color
    checkpoint or a compact artifact created by
    :func:`write_painn_color_head_artifact`.  Complete checkpoints are accepted
    only when all 115 non-color tensors equal the density checkpoint bit for
    bit.  Compact artifacts additionally lock both hashes of the density base.
    """

    base_path = Path(density_checkpoint_path).expanduser().resolve()
    color_path = Path(color_head_checkpoint_path).expanduser().resolve()
    base_payload = _load_payload(base_path)
    color_payload = _load_payload(color_path)
    base_state = _extract_state_dict(base_payload, source=base_path)
    _require_exact_head_keys(base_state, base_path)

    if color_payload.get("schema") == PAINN_COLOR_HEAD_SCHEMA:
        head_state = _compose_from_head_artifact(
            base_state,
            base_path,
            color_payload,
            color_path,
        )
        color_kind = "head_only"
        color_state_hash = state_dict_sha256(head_state)
    else:
        color_state = _extract_state_dict(color_payload, source=color_path)
        head_state = _compose_from_full_checkpoint(base_state, color_state, color_path)
        _require_compatible_head(base_state, head_state, color_path)
        color_kind = "full_checkpoint"
        color_state_hash = state_dict_sha256(color_state)

    composed = dict(base_state)
    composed.update(head_state)
    composed_hash = state_dict_sha256(composed)
    if color_kind == "head_only":
        expected_composed = str(color_payload.get("composed_state_dict_sha256", ""))
        if expected_composed != composed_hash:
            raise CheckpointCompositionError(
                "composed state hash mismatch: "
                f"expected {expected_composed}, got {composed_hash}"
            )

    audit = CheckpointCompositionAudit(
        base_checkpoint_sha256=file_sha256(base_path),
        base_state_dict_sha256=state_dict_sha256(base_state),
        color_head_checkpoint_sha256=file_sha256(color_path),
        color_head_kind=color_kind,
        color_head_state_dict_sha256=color_state_hash,
        composed_state_dict_sha256=composed_hash,
        head_keys=PAINN_COLOR_HEAD_KEYS,
    )
    return composed, audit


def write_painn_color_head_artifact(
    density_checkpoint_path: str | os.PathLike[str],
    full_color_checkpoint_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    overwrite: bool = False,
) -> CheckpointCompositionAudit:
    """Extract the eight trained color tensors after proving backbone identity."""

    base_path = Path(density_checkpoint_path).expanduser().resolve()
    color_path = Path(full_color_checkpoint_path).expanduser().resolve()
    target = Path(output_path).expanduser().resolve()
    if target.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing artifact: {target}")

    composed, audit = compose_painn_checkpoint_state(base_path, color_path)
    full_state, _ = load_checkpoint_state(color_path)
    head_state = {
        key: full_state[key].detach().cpu().clone()
        for key in PAINN_COLOR_HEAD_KEYS
    }
    payload = {
        "schema": PAINN_COLOR_HEAD_SCHEMA,
        "backbone": "painn",
        "base_checkpoint_sha256": audit.base_checkpoint_sha256,
        "base_state_dict_sha256": audit.base_state_dict_sha256,
        "source_full_checkpoint_sha256": audit.color_head_checkpoint_sha256,
        "source_full_state_dict_sha256": audit.color_head_state_dict_sha256,
        "color_head_state_dict_sha256": state_dict_sha256(head_state),
        "composed_state_dict_sha256": state_dict_sha256(composed),
        "head_keys": list(PAINN_COLOR_HEAD_KEYS),
        "tensor_specs": {
            key: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for key, value in head_state.items()
        },
        "model": head_state,
    }

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".pt", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return audit
