"""Policy for detecting author-machine paths in runnable release assets."""

from __future__ import annotations

from pathlib import Path


# Build the markers from non-sensitive path components so this policy module
# does not report its own constants as author-machine paths.
PRIVATE_PATH_MARKERS = (
    "/home/" + "hk/",
    "/home/" + "data/hk/",
    "/home/" + "houkun/",
    "/mnt/" + "nas/hk/",
)

_CODE_SUFFIXES = {".py", ".sh"}
_CONFIG_SUFFIXES = {".cfg", ".json", ".toml", ".yaml", ".yml"}
_IGNORED_PARTS = {".pytest_cache", "__pycache__"}


def is_runtime_release_text(relative_path: Path) -> bool:
    """Return whether a release file can control a reviewer-side execution.

    Historical manifests, frozen result payloads, and prose retain their
    original provenance paths.  Executable Python/shell and active files under
    a ``config`` or ``configs`` directory must be portable.  ``resource_build``
    is audited separately because it is an independent environment bundle.
    """

    parts = relative_path.parts
    if not parts or parts[0] == "resource_build" or _IGNORED_PARTS.intersection(parts):
        return False
    suffix = relative_path.suffix.lower()
    if suffix in _CODE_SUFFIXES:
        return True
    if suffix in _CONFIG_SUFFIXES and {"config", "configs"}.intersection(parts[:-1]):
        return True
    return relative_path.as_posix() == "metadata/source_release_manifest.yaml"


def private_path_hits(release_root: Path) -> list[str]:
    """List private absolute paths in runtime-controlled release text."""

    hits: list[str] = []
    for path in sorted(item for item in release_root.rglob("*") if item.is_file()):
        relative = path.relative_to(release_root)
        if not is_runtime_release_text(relative):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for marker in PRIVATE_PATH_MARKERS:
            if marker in text:
                hits.append(f"{relative.as_posix()}: {marker}")
    return hits
