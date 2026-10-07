#!/usr/bin/env python3
"""Refresh dynamic ORCA resource settings for already generated MD inputs.

The submit-precheck imports :func:`refresh_one`; keeping this small helper in
the release prevents job-list generation from depending on an unbundled
workflow directory.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Optional, Tuple

from config_loader import DEFAULT_CONFIG_PATH, load_project_config
from get_single_file import make_job_id, normalize_endpoint
from orca_resource_policy import experimental_orca_resource_plan


INPUT_RE = re.compile(r"^([A-Za-z0-9]+)_(\d+)_(\d+)(?:_([A-Za-z0-9]+))?\.inp$")
PAL_RE = re.compile(r"^%pal\s+nprocs\s+\d+\s+end\s*$", flags=re.IGNORECASE | re.MULTILINE)
MAXCORE_RE = re.compile(r"^%maxcore\s+\S+\s*$", flags=re.IGNORECASE | re.MULTILINE)
RESOURCE_RE = re.compile(r"^# resource_policy .*$", flags=re.MULTILINE)


def parse_input_name(path: Path, endpoint: str) -> Optional[Tuple[str, int, int]]:
    match = INPUT_RE.match(path.name)
    if not match:
        return None
    pdb_id, frame, atoms, found_endpoint = match.groups()
    if endpoint and normalize_endpoint(found_endpoint) != endpoint:
        return None
    return make_job_id(pdb_id, int(frame), int(atoms), endpoint), int(frame), int(atoms)


def resource_comment(resource: dict) -> str:
    fields = ("qm_atoms", "bin_label", "recommended_mem_gb", "maxcore_mb", "nprocs", "source")
    return "# resource_policy " + " ".join(f"{key}={resource[key]}" for key in fields if key in resource)


def refresh_one(inp_path: Path, endpoint: str, dry_run: bool = False) -> Optional[dict]:
    """Synchronize one generated input and its resource sidecar with the policy."""

    parsed = parse_input_name(inp_path, endpoint)
    if not parsed:
        return None
    job_id, _, qm_atoms = parsed
    text = inp_path.read_text(encoding="utf-8", errors="replace")
    plan = experimental_orca_resource_plan(qm_atoms)
    resource = plan.as_dict()
    comment = resource_comment(resource)
    new_text = PAL_RE.sub(f"%pal nprocs {plan.nprocs} end", text, count=1)
    if not PAL_RE.search(text):
        new_text = new_text.replace("%maxcore", f"%pal nprocs {plan.nprocs} end\n%maxcore", 1)
    new_text = MAXCORE_RE.sub(f"%maxcore {plan.maxcore_mb}", new_text, count=1)
    new_text = RESOURCE_RE.sub(comment, new_text, count=1) if RESOURCE_RE.search(new_text) else new_text.replace("%pal", f"{comment}\n\n%pal", 1)
    resource_path = inp_path.with_suffix(".resource.json")
    try:
        resource_changed = json.loads(resource_path.read_text(encoding="utf-8")) != resource
    except (FileNotFoundError, json.JSONDecodeError):
        resource_changed = True
    changed = new_text != text
    if not dry_run:
        if changed:
            inp_path.write_text(new_text, encoding="utf-8")
        if resource_changed:
            resource_path.write_text(json.dumps(resource, indent=2) + "\n", encoding="utf-8")
    return {"job_id": job_id, "qm_atoms": qm_atoms, "bin_label": plan.bin_label, "nprocs": plan.nprocs, "maxcore_mb": plan.maxcore_mb, "recommended_mem_gb": plan.recommended_mem_gb, "changed": int(changed or resource_changed)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--input-root", default=None)
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_project_config(args.config)
    paths = config.get("paths", {})
    workflow = config.get("workflow", {})
    input_root = Path(args.input_root or paths.get("output_dir")).resolve()
    endpoint = normalize_endpoint(args.endpoint or workflow.get("endpoint", "complex")) or "complex"
    if not input_root.exists():
        raise FileNotFoundError(f"input root does not exist: {input_root}")
    scanned = changed = 0
    by_bin: Counter[str] = Counter()
    for inp_path in sorted(input_root.rglob("*.inp")):
        record = refresh_one(inp_path, endpoint=endpoint, dry_run=args.dry_run)
        if record is None:
            continue
        scanned += 1
        changed += int(record["changed"])
        by_bin[str(record["bin_label"])] += 1
    print(f"scanned inputs: {scanned}")
    print(f"updated resource files: {changed}")
    for label, count in sorted(by_bin.items()):
        print(f"{label}\t{count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
