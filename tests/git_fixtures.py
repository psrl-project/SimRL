"""Throwaway git repositories for tests that classify or pin a working tree."""

from __future__ import annotations

import subprocess
from pathlib import Path


def git(repo: Path, *args: str) -> str:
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
    git(root, "init", "-q")
    git(root, "config", "user.email", "t@example.com")
    git(root, "config", "user.name", "t")
    return root
