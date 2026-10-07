#!/usr/bin/env python3
"""Run one explicit surface-ESP request.

The profile YAML declares the density deployment, physical-state validation,
SES definition, numerical methods, and AO-reference policy.  The output is one
system directory and is never nested by model letter, state label, or surface
variant.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.surface_esp.contracts import (
    load_density_deployment,
    load_surface_esp_profile,
    resolve_data_path,
)
from src.surface_esp.density_source import StrictDensityModel
from src.surface_esp.pipeline import run_surface_esp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="calculate one system into one explicit output directory")
    run.add_argument("--profile", required=True)
    run.add_argument("--system-dir", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--msms-bin", required=True)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--cpu-workers", type=int, default=None)
    audit = sub.add_parser("audit-deployment", help="strictly load and audit one semantic deployment")
    audit.add_argument("--deployment", required=True)
    audit.add_argument("--device", default="cpu")
    audit.add_argument("--probe-batch-size", type=int, default=2048)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "audit-deployment":
        deployment = load_density_deployment(args.deployment)
        model = StrictDensityModel(
            deployment.model_config_path,
            deployment.checkpoint_path,
            device=torch.device(args.device),
            probe_batch_size=args.probe_batch_size,
        )
        print(json.dumps({"deployment": deployment.as_metadata(), "checkpoint_audit": model.audit.__dict__}, ensure_ascii=False, indent=2))
        return
    if args.cpu_workers is not None and args.cpu_workers <= 0:
        raise ValueError("--cpu-workers must be positive")
    profile = load_surface_esp_profile(args.profile)
    request = profile.request_for(
        system_dir=resolve_data_path(args.system_dir),
        output_dir=args.output_dir,
        device=args.device,
        cpu_workers=args.cpu_workers,
        msms_binary=args.msms_bin,
    )
    result = run_surface_esp(request)
    print(json.dumps({"system_id": result.system_id, "output_dir": str(result.output_dir), "state_audit": result.state_audit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
