"""Configuration helpers for batch PDBbind preparation and ORCA inputs."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "batch_qmmm_orca.default.json"


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return ``base`` recursively updated with ``override`` values."""

    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_json_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration must be a JSON object: {path}")
    return data


def load_batch_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load default config and optionally merge a user JSON config over it."""

    default = load_json_config(DEFAULT_CONFIG_PATH)
    if path is None:
        return default
    return deep_update(default, load_json_config(path))

