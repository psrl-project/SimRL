"""Shared fixtures and helpers for the workspace test modules."""

from __future__ import annotations

import errno
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from git_fixtures import git, init_repo, write

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gitwt  # noqa: E402
import pin  # noqa: E402
import registry  # noqa: E402
import workspace_dev  # noqa: E402
import workspace_replay  # noqa: E402
import workspace_store  # noqa: E402

GITIGNORE = """\
__pycache__/
**/outputs
third_party/*
!third_party/pins.json
**/*.jsonl
workflow/_shared/workspaces/
workflow/_shared/WORKSPACES.md*
workflow/_shared/.workspaces.lock
workflow/validate/experiments/*.py
!workflow/validate/experiments/smoke.py
workflow/analysis/experiments/*.py
workflow/analysis/experiments/probes/*.py
workflow/analysis/experiments/readers/*.py
workflow/analysis/experiments/figures/*.py
"""
SCRIPTS_IGNORED = {
    "workflow/validate/experiments/driver.py": "print('driver')\n",
    "workflow/analysis/experiments/run_row.py": "x = 1\n",
    "workflow/analysis/experiments/probes/p.py": "p = 1\n",
    "workflow/analysis/experiments/readers/r.py": "r = 1\n",
    "workflow/analysis/experiments/figures/f.py": "f = 1\n",
}


@pytest.fixture
def repo(tmp_path):
    root = init_repo(tmp_path / "repo")
    write(root, ".gitignore", GITIGNORE)
    write(root, "srl/__init__.py", 'WHO = "head"\n')
    write(root, "workflow/validate/experiments/smoke.py", "x = 1\n")
    write(root, "third_party/pins.json", "{}\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    return root


OLD_GITIGNORE = """\
__pycache__/
workflow/_shared/workspaces/
workflow/validate/experiments/*.py
!workflow/validate/experiments/smoke.py
workflow/analysis/experiments/*.py
"""


BARE_GITIGNORE = """\
__pycache__/
workflow/_shared/workspaces/
"""


def _old_commit(root: Path, old_rules: str) -> tuple[Path, str]:
    """Build `root` with a first commit under the ignore rules `old_rules` and a second under the full rules."""
    write(root, ".gitignore", old_rules)
    write(root, "srl/__init__.py", 'WHO = "old"\n')
    write(root, "workflow/validate/experiments/smoke.py", "x = 1\n")
    write(root, "third_party/pins.json", "{}\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "old")
    old = git(root, "rev-parse", "HEAD").strip()
    write(root, ".gitignore", GITIGNORE)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "ignore rules")
    plant(root)
    write(root, "outputs/keep.txt", "shared\n")
    write(root, "third_party/vllm/setup.py", "an ignored checkout\n")
    write(root, "examples/workload/trace.jsonl", "{}\n")
    return root, old


@pytest.fixture
def old_commit(tmp_path):
    """
    A repository and a commit of it that predates the ignore rules for what `carry` and `link_shared` place.

    The main checkout has the full rules and holds the scripts and the data, as the real one does.
    """
    return _old_commit(init_repo(tmp_path / "repo"), OLD_GITIGNORE)


@pytest.fixture
def bare_old_commit(tmp_path):
    """
    Like `old_commit`, but the commit predates every ignore rule, the ones for the experiment drivers included.

    A driver written into a workspace of that commit therefore shows in `git status` as untracked.
    """
    return _old_commit(init_repo(tmp_path / "repo"), BARE_GITIGNORE)


def linked(repo: Path, name: str, commit: str = "HEAD") -> Path:
    """Return a new linked worktree of `repo` beside it, checked out at `commit`."""
    tree = repo.parent / name
    git(repo, "worktree", "add", "-q", "--detach", str(tree), commit)
    return tree


def plant(checkout: Path) -> None:
    for rel, text in SCRIPTS_IGNORED.items():
        write(checkout, rel, text)


def _entry(name: str) -> registry.Entry:
    return registry.Entry(
        name=name,
        parent="root",
        branch=f"ws/{name}",
        path=f"{registry.WORKSPACES_REL}/{name}",
        status="active",
        created="2026-11-18T10:00:00+00:00",
        last_used="2026-11-18T10:00:00+00:00",
        forked_at="a" * 40,
        why="try it",
    )


def at(hour: int) -> datetime:
    return datetime(2026, 11, 18, hour, 0, tzinfo=timezone.utc)


def head(path: Path) -> str:
    return git(path, "rev-parse", "HEAD").strip()


def new(repo: Path, name: str, source: str = "root", hour: int = 10) -> workspace_dev.Created:
    return workspace_dev.new_dev(name, source=source, why=f"why {name}", root=repo, now=at(hour))


def where(repo: Path, name: str) -> Path:
    return workspace_store.workspaces_dir(repo) / name


def _quota(*args, **kwargs):
    raise OSError(errno.EDQUOT, "Disk quota exceeded")


def _save_fails(monkeypatch) -> str:
    monkeypatch.setattr(workspace_store, "save", _quota)
    return "Disk quota exceeded"


def _registry_fails(monkeypatch) -> str:
    def touched(*args):
        raise registry.RegistryError("The registry is broken.")

    monkeypatch.setattr(registry, "touched", touched)
    return "The registry is broken."


def _second_snapshot_fails(monkeypatch) -> str:
    real, calls = pin.snap, []

    def snap(*args, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise gitwt.GitError("git exploded")
        return real(*args, **kwargs)

    monkeypatch.setattr(pin, "snap", snap)
    return "git exploded"


def _aged(repo: Path, commit: str) -> None:
    """Make the replay workspace of `commit` look as if it was last run ten days ago."""
    old = time.time() - 10 * 86400
    os.utime(workspace_replay.replays_dir(repo) / f".used-{commit[:12]}", (old, old))
