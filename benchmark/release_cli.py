#!/usr/bin/env python3
"""Run only the reviewer-facing density and optional NCI release suites.

The catalog owns model identity.  This wrapper deliberately refuses an
alternate config, checkpoint, data root or partition on the command line, so
an accidental mix of a valid model with the wrong method-level safety policy
cannot look like an official reproduction.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from benchmark.release_catalog import (
    DENSITY_SUITE_IDS,
    OPTIONAL_NCI_SUITE_IDS,
    catalog_summary,
    expand_runtime_path,
    load_catalog,
    resolve_project_path,
)


FORBIDDEN_DENSITY_ARGUMENTS = {"--spec"}
FORBIDDEN_NCI_ARGUMENTS = {"--config", "--checkpoint", "--data-root", "--partition"}


def _reject_overrides(arguments: list[str], forbidden: set[str]) -> None:
    """Reject aliases that would bypass the catalog's immutable bindings."""

    for argument in arguments:
        option = argument.split("=", 1)[0]
        if option in forbidden:
            raise ValueError(f"{option} is catalog-controlled and cannot be overridden")


def _run(command: list[str]) -> int:
    print("+", " ".join(command), flush=True)
    return subprocess.run(command, cwd=PROJECT, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("list", help="print every active config, weight and policy")
    density = subcommands.add_parser("density", help="run one generated density benchmark")
    density.add_argument("suite", choices=DENSITY_SUITE_IDS)
    density.add_argument("arguments", nargs=argparse.REMAINDER, help="arguments forwarded after --")
    nci = subcommands.add_parser("nci", help="run one optional gradient/NCI benchmark")
    nci.add_argument("suite", choices=OPTIONAL_NCI_SUITE_IDS)
    nci.add_argument("arguments", nargs=argparse.REMAINDER, help="arguments forwarded after --")
    subcommands.add_parser("check", help="check that generated benchmark specs match the catalog")
    args = parser.parse_args()
    catalog = load_catalog()

    if args.command == "list":
        print(json.dumps(catalog_summary(catalog), indent=2, ensure_ascii=False))
        return 0
    if args.command == "check":
        return _run([sys.executable, str(PROJECT / "tools" / "generate_release_specs.py"), "--check"])
    if args.command == "density":
        forwarded = list(args.arguments)
        _reject_overrides(forwarded, FORBIDDEN_DENSITY_ARGUMENTS)
        spec = resolve_project_path(
            catalog["density_suites"][args.suite]["benchmark"],
            label=f"density_suites.{args.suite}.benchmark",
        )
        return _run(
            [sys.executable, str(PROJECT / "benchmark" / "evaluate_density.py"), "--spec", str(spec), *forwarded]
        )

    forwarded = list(args.arguments)
    _reject_overrides(forwarded, FORBIDDEN_NCI_ARGUMENTS)
    suite = catalog["optional_nci_suites"][args.suite]
    config = resolve_project_path(suite["config"], label=f"optional_nci_suites.{args.suite}.config")
    checkpoint = resolve_project_path(suite["checkpoint"], label=f"optional_nci_suites.{args.suite}.checkpoint")
    data_root = expand_runtime_path(suite["data_root"], label=f"optional_nci_suites.{args.suite}.data_root")
    return _run(
        [
            sys.executable,
            str(PROJECT / "benchmark" / "evaluate_grad_nci.py"),
            "--config",
            str(config),
            "--checkpoint",
            str(checkpoint),
            "--data-root",
            str(data_root),
            "--partition",
            str(suite["partition"]),
            *forwarded,
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
