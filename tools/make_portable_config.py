#!/usr/bin/env python3
"""Rewrite a YAML or JSON configuration for the portable release layout.

The research configuration files retain paths that were meaningful on the
author's workstation.  A release configuration must instead resolve files
from ``PLSURFACE_*`` environment variables and from paths relative to the
repository.  This tool changes only values specified explicitly by ``--set``;
it never tries to infer path semantics from arbitrary text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="Replace one dotted mapping path; VALUE is parsed as JSON when possible.",
    )
    return parser.parse_args()


def parse_value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def set_value(payload: dict[str, Any], dotted_path: str, value: Any) -> None:
    parts = [item for item in dotted_path.split(".") if item]
    if not parts:
        raise ValueError("--set requires a nonempty dotted path")
    node: dict[str, Any] = payload
    for part in parts[:-1]:
        child = node.get(part)
        if child is None:
            child = {}
            node[part] = child
        if not isinstance(child, dict):
            raise ValueError(f"Cannot descend through non-mapping key {part!r}")
        node = child
    node[parts[-1]] = value


def main() -> None:
    args = parse_args()
    source = args.input.expanduser().resolve()
    if source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
    else:
        payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Portable config input must be a mapping")
    for expression in args.set:
        if "=" not in expression:
            raise ValueError(f"Invalid --set expression: {expression!r}")
        path, value = expression.split("=", 1)
        set_value(payload, path, parse_value(value))
    target = args.output.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".json":
        target.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    else:
        target.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=False), encoding="utf-8")


if __name__ == "__main__":
    main()
