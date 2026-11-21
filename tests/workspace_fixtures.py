"""Shared helpers for the workspace test modules. Their fixtures are in conftest.py."""

from __future__ import annotations

import errno
import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from git_fixtures import git, write

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from workspace import dev as workspace_dev  # noqa: E402
from workspace import git as gitwt  # noqa: E402
from workspace import identity as pin  # noqa: E402
from workspace import registry  # noqa: E402
from workspace import run as workspace_run  # noqa: E402
from workspace import store as workspace_store  # noqa: E402

GITIGNORE = """\
__pycache__/
**/outputs
third_party/*
!third_party/pins.json
**/*.jsonl
workflow/_shared/workspaces/
workflow/_shared/WORKSPACES.md*
workflow/_shared/.workspaces.lock
workflow/validate/experiments/**/*.py
!workflow/validate/experiments/smoke.py
workflow/analysis/experiments/**/*.py
"""
SCRIPTS_IGNORED = {
    "workflow/validate/experiments/driver.py": "print('driver')\n",
    "workflow/analysis/experiments/run_row.py": "x = 1\n",
    "workflow/analysis/experiments/probes/p.py": "p = 1\n",
    "workflow/analysis/experiments/readers/r.py": "r = 1\n",
    "workflow/analysis/experiments/figures/f.py": "f = 1\n",
    "workflow/analysis/experiments/standalone/s.py": "s = 1\n",
}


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
    real, calls = pin.fingerprint, []

    def fingerprint(*args, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise gitwt.GitError("git exploded")
        return real(*args, **kwargs)

    monkeypatch.setattr(pin, "fingerprint", fingerprint)
    return "git exploded"


def dead_marker(repo: Path, name: str) -> Path:
    """Write a run marker of the dev workspace `name` whose process is already gone on this host."""
    directory = workspace_run.runs_dir(repo)
    directory.mkdir(parents=True, exist_ok=True)
    gone = subprocess.Popen(["true"])
    gone.wait()
    stamp = {"pid": gone.pid, "host": socket.gethostname(), "fingerprint": "c", "started": "2026-11-19T00:00:00+00:00"}
    marker = directory / f"{name}.{gone.pid}.dead.json"
    marker.write_text(json.dumps(stamp))
    return marker


def this_code() -> dict:
    """Return the identity a hand-built row or bundle carries, the code this test process is pinned to."""
    return {"fingerprint": os.environ[pin.ENV_FINGERPRINT]}
