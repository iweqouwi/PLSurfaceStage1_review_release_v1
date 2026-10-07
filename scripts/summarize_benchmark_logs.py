#!/usr/bin/env python
"""Summarize Stage-1 benchmark training logs.

Example:
  python scripts/summarize_benchmark_logs.py train_bench_*qmmm*.log
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


MODEL_RE = re.compile(r"模型后端：(?P<backend>\S+)\s+\|\s+参数量：.*\((?P<params>[0-9.]+)M\)")
TRAIN_RE = re.compile(
    r"step:\s*(?P<step>\d+)\s+\[Phase\s+(?P<phase>\d+)/3\]\s+"
    r"loss:\s*(?P<loss>[-+0-9.eE]+).*?L_rho=(?P<rho>[-+0-9.eE]+)"
)
VAL_RE = re.compile(r"step:\s*(?P<step>\d+)\s+(?P<metrics>.*val/.*)")
METRIC_RE = re.compile(r"(?P<key>[A-Za-z0-9_./-]+):\s*(?P<value>[-+0-9.eE]+)")


def parse_log(path: Path) -> dict[str, object]:
    result: dict[str, object] = {
        "path": str(path),
        "backend": "",
        "params_m": "",
        "step": "",
        "phase": "",
        "loss": "",
        "rho_loss": "",
        "val_step": "",
        "val_nmape_rho": "",
        "val_mae_color": "",
    }
    if not path.exists():
        result["backend"] = "missing"
        return result

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = MODEL_RE.search(line)
        if m:
            result["backend"] = m.group("backend")
            result["params_m"] = m.group("params")
            continue

        m = TRAIN_RE.search(line)
        if m:
            result["step"] = m.group("step")
            result["phase"] = m.group("phase")
            result["loss"] = m.group("loss")
            result["rho_loss"] = m.group("rho")
            continue

        m = VAL_RE.search(line)
        if m:
            result["val_step"] = m.group("step")
            metrics = {mm.group("key"): mm.group("value") for mm in METRIC_RE.finditer(m.group("metrics"))}
            result["val_nmape_rho"] = metrics.get("val/NMAPE_rho", "")
            result["val_mae_color"] = metrics.get("val/MAE_color", "")

    if not result["backend"]:
        result["backend"] = "unknown"
    return result


def print_markdown(rows: list[dict[str, object]]) -> None:
    headers = [
        "Log",
        "Backend",
        "Params(M)",
        "Step",
        "Phase",
        "Loss",
        "L_rho",
        "Val step",
        "Val NMAPE rho",
        "Val MAE color",
    ]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        values = [
            Path(str(row["path"])).name,
            str(row["backend"]),
            str(row["params_m"]),
            str(row["step"]),
            str(row["phase"]),
            str(row["loss"]),
            str(row["rho_loss"]),
            str(row["val_step"]),
            str(row["val_nmape_rho"]),
            str(row["val_mae_color"]),
        ]
        print("| " + " | ".join(values) + " |")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", help="Log files to summarize")
    args = parser.parse_args()
    rows = [parse_log(Path(log)) for log in args.logs]
    print_markdown(rows)


if __name__ == "__main__":
    main()
