"""Workspace paths shared by file tools, the guard and shadow Git."""

import os
import stat
from pathlib import Path

PRIVATE = {".git", ".env", ".envrc", ".netrc", ".npmrc", ".venv", "__pycache__", ".pytest_cache", "node_modules", ".local-coder"}
DRIVE = Path("/content/drive")
# Build outputs and tool caches: still readable by the agent, but not walked for the file tree, checkpoints or the
# project download, where they would add thousands of generated files.
BUILD_OUTPUTS = {"target", "build", "dist", ".gradle", ".mypy_cache", ".ruff_cache", ".tox", "cmake-build-debug",
                 "cmake-build-release"}


def hidden(parts):
    return any(
        p.casefold() in PRIVATE or p.casefold().startswith((".env.", ".local-coder-stage-")) for p in parts
    )


def root_path(path):
    root = Path(path).resolve(strict=True)
    if not root.is_dir() or root.is_relative_to(DRIVE):
        raise ValueError("Choose a workspace directory outside /content/drive.")
    return root


def checked_path(root, name, *, output_ok=False):
    if not name or "\0" in name or Path(name).is_absolute():
        raise ValueError("Use a workspace-relative path.")
    path = root / name
    resolved = path.resolve()
    for candidate in (path, resolved):
        if not candidate.is_relative_to(root) or candidate.is_relative_to(DRIVE):
            raise ValueError("Path points outside the workspace.")
        parts = candidate.relative_to(root).parts
        if output_ok and parts[:2] == (".local-coder", "outputs"):
            parts = parts[2:]
        if hidden(parts) or ".." in parts:
            raise ValueError("Path points to a protected location.")
    return resolved


def workspace_files(root):
    """Yield regular files and links without following linked directories."""

    def raise_error(error):
        raise error

    for directory, dirs, files in os.walk(root, onerror=raise_error):
        here = Path(directory)
        dirs[:] = sorted(d for d in dirs if not hidden((d,)) and d not in BUILD_OUTPUTS and here / d != DRIVE)
        links = [d for d in dirs if (here / d).is_symlink()]
        dirs[:] = [d for d in dirs if d not in links]
        for name in sorted(files + links):
            path = here / name
            if not hidden((name,)) and (path.is_symlink() or stat.S_ISREG(path.lstat().st_mode)):
                yield path
