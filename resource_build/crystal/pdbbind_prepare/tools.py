"""Small subprocess helpers for reproducible structure preparation."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


@dataclass
class CommandResult:
    """Captured command execution result."""

    argv: list[str]
    cwd: str
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def require_tools(names: Sequence[str]) -> dict[str, str]:
    """Return executable paths, raising a clear error for missing tools."""

    resolved: dict[str, str] = {}
    missing: list[str] = []
    for name in names:
        path = shutil.which(name)
        if path:
            resolved[name] = path
        else:
            missing.append(name)
    if missing:
        raise RuntimeError(
            "Missing required tools in the active environment: " + ", ".join(missing)
        )
    return resolved


def run_command(
    argv: Sequence[str],
    cwd: str | Path,
    *,
    env: Mapping[str, str] | None = None,
    check: bool = True,
) -> CommandResult:
    """Run a command and capture stdout/stderr as text."""

    cwd_path = Path(cwd)
    proc = subprocess.run(
        list(argv),
        cwd=str(cwd_path),
        env=dict(env) if env is not None else None,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    result = CommandResult(
        argv=list(argv),
        cwd=str(cwd_path),
        returncode=int(proc.returncode),
        stdout=proc.stdout,
        stderr=proc.stderr,
    )
    if check and not result.ok:
        cmd = " ".join(result.argv)
        raise RuntimeError(
            f"Command failed with exit code {result.returncode}: {cmd}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    return result


def write_command_log(result: CommandResult, path: str | Path) -> None:
    """Write a command log in a stable, grep-friendly format."""

    out = Path(path)
    out.write_text(
        "\n".join(
            [
                "$ " + " ".join(result.argv),
                f"cwd: {result.cwd}",
                f"returncode: {result.returncode}",
                "",
                "[stdout]",
                result.stdout,
                "",
                "[stderr]",
                result.stderr,
                "",
            ]
        ),
        encoding="utf-8",
    )

