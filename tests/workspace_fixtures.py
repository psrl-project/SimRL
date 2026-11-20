"""Shared helpers for the workspace test modules. Their fixtures are in conftest.py."""

from __future__ import annotations

import errno
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from git_fixtures import git, write

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gitwt  # noqa: E402
import pin  # noqa: E402
import registry  # noqa: E402
import workspace_dev  # noqa: E402
import workspace_replay  # noqa: E402
import workspace_run  # noqa: E402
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
workflow/analysis/experiments/standalone/*.py
"""
SCRIPTS_IGNORED = {
    "workflow/validate/experiments/driver.py": "print('driver')\n",
    "workflow/analysis/experiments/run_row.py": "x = 1\n",
    "workflow/analysis/experiments/probes/p.py": "p = 1\n",
    "workflow/analysis/experiments/readers/r.py": "r = 1\n",
    "workflow/analysis/experiments/figures/f.py": "f = 1\n",
    "workflow/analysis/experiments/standalone/s.py": "s = 1\n",
}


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


def dead_marker(repo: Path, name: str) -> Path:
    """Write a run marker of the dev workspace `name` whose process is already gone on this host."""
    directory = workspace_run.runs_dir(repo)
    directory.mkdir(parents=True, exist_ok=True)
    gone = subprocess.Popen(["true"])
    gone.wait()
    stamp = {"pid": gone.pid, "host": socket.gethostname(), "commit": "c", "started": "2026-11-19T00:00:00+00:00"}
    marker = directory / f"{name}.{gone.pid}.dead.json"
    marker.write_text(json.dumps(stamp))
    return marker


def _aged(repo: Path, commit: str) -> None:
    """Make the replay workspace of `commit` look as if it was last run ten days ago."""
    old = time.time() - 10 * 86400
    os.utime(workspace_replay.replays_dir(repo) / f".used-{commit[:12]}", (old, old))
