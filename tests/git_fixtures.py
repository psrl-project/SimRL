"""Throwaway git repositories for tests that classify or pin a working tree."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def run_git(repo: Path, *args: str) -> str:
    """Run git in `repo` and return its stdout, raising on a non-zero exit."""
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout


def write(repo: Path, rel: str, text: str) -> None:
    """Write `text` to `rel` under `repo`, creating parent directories."""
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def init_repo(root: Path) -> Path:
    """Create an empty repository with a committer identity at `root` and return it."""
    root.mkdir(parents=True, exist_ok=True)
    run_git(root, "init", "-q")
    run_git(root, "config", "user.email", "t@example.com")
    run_git(root, "config", "user.name", "t")
    return root


def stale_stat(path: Path) -> None:
    """Move the mtime of `path` and keep its bytes, so the stat data git cached for it no longer matches."""
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))


def index_state(tree: Path) -> tuple[bytes, int]:
    """Return the bytes and the mtime in nanoseconds of the git index of the working tree `tree`."""
    index = Path(run_git(tree, "rev-parse", "--path-format=absolute", "--git-path", "index").strip())
    return index.read_bytes(), index.stat().st_mtime_ns
