import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_DIR / "config" / "orca_gas_md_complex.json"


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """Return a recursively merged copy of two dictionaries."""
    merged = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_project_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    path = Path(config_path).expanduser().resolve() if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    # Paths are resolved by CLI entry points.  Keeping relative values intact
    # lets a user copy the template and define paths relative to that config,
    # rather than unexpectedly relative to the installed source directory.
    config["_config_path"] = str(path)
    return config


def single_file_options(project_config: Dict[str, Any]) -> Dict[str, Any]:
    """Translate the project config into the options used by get_single_file.py."""
    paths = project_config.get("paths", {})
    orca = project_config.get("orca", {})
    qm = project_config.get("qm_region", {})
    workflow = project_config.get("workflow", {})
    runtime = project_config.get("runtime", {})

    return {
        # A null/omitted mapdir means "use the Maps directory shipped beside
        # this script".  This keeps copied JSON templates independent of the
        # caller's current working directory.
        "mapdir": paths.get("mapdir") or str(PROJECT_DIR / "Maps"),
        "datasetMD": paths.get("dataset_md"),
        "method": orca.get("method", "r2scan-3c"),
        "mem": orca.get("mem", "2GB"),
        "nthreads": str(orca.get("nthreads", 16)),
        "tmpPath": os.environ.get("SLURM_TMPDIR", runtime.get("tmp_root", "/tmp")),
        "resource_policy": orca.get("resource_policy", "experimental"),
        "QM_mode": int(qm.get("mode", 0)),
        "qm_cutoff": float(qm.get("cutoff_angstrom", 5.0)),
        "endpoint_suffix": workflow.get("endpoint", "complex"),
        "output_layout": workflow.get("output_layout", "job"),
        "orca_input_blocks": orca.get("input_blocks", {}),
    }


def get_config_value(project_config: Dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    current: Any = project_config
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current
