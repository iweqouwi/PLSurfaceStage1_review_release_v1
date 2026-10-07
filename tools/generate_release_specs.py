#!/usr/bin/env python3
"""Generate the three experiment benchmark specs from the release catalog.

The generated files intentionally remain next to their experiments because
their audit CSVs and result directories are experiment-local.  Their model,
checkpoint and cache bindings come only from ``configs/release/catalog.yaml``;
``--check`` makes a hand edit fail before it can change a reported result.
"""

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

import yaml


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from benchmark.release_catalog import DENSITY_SUITE_IDS, density_spec_payload, load_catalog


HEADER = (
    "# Generated from configs/release/catalog.yaml by "
    "tools/generate_release_specs.py; do not edit by hand.\n"
)


def rendered_spec(suite_id: str, catalog: dict) -> tuple[Path, str]:
    """Render one benchmark spec deterministically for write/check modes."""

    target, payload = density_spec_payload(catalog, suite_id)
    body = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=120)
    return target, HEADER + body


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if a generated benchmark.yaml differs from the catalog",
    )
    args = parser.parse_args()
    catalog = load_catalog()
    failures = 0
    for suite_id in DENSITY_SUITE_IDS:
        target, expected = rendered_spec(suite_id, catalog)
        actual = target.read_text(encoding="utf-8") if target.is_file() else ""
        if args.check:
            if actual != expected:
                failures += 1
                print(f"FAIL generated spec drift: {target.relative_to(PROJECT)}")
                print(
                    "".join(
                        difflib.unified_diff(
                            actual.splitlines(keepends=True),
                            expected.splitlines(keepends=True),
                            fromfile=str(target),
                            tofile=f"generated:{target.name}",
                        )
                    ),
                    end="",
                )
            continue
        target.write_text(expected, encoding="utf-8")
        print(f"WROTE {target.relative_to(PROJECT)}")
    if args.check and failures == 0:
        print("PASS generated release specs match catalog")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
