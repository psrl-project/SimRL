"""Shared helpers for the proposal test modules."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workflow" / "proposal" / "scripts"))


def given_record(workspace: str = "ws-a", **changes) -> dict:
    """Return a record a person could hand to `open`, with `changes` laid over it."""
    record = {
        "mode": "interactive",
        "kind": "performance",
        "workspace": workspace,
        "source": {"user": "Route long requests away from a full instance."},
        "motivation": "Long requests queue behind a full instance.",
        "mechanism": "Admission no longer waits on the fullest instance.",
        "change": "Add a router strategy that skips the fullest instance.",
        "scope": ["srl/policy/**"],
        "flag": {"key": "rollout.router.strategy", "off": "base", "on": "skip_full"},
        "default_path": {"claim": "identical", "reason": "The default strategy is untouched."},
        "prediction": {
            "metric": "span",
            "direction": "decrease",
            "min_relative_change": 0.02,
            "control": "base",
            "treatment": "head_on",
            "points": ["p1"],
            "unchanged": ["p2"],
            "unchanged_tolerance": 0.01,
        },
        "refutes_if": "Span does not fall at p1, or it moves at p2.",
        "points": ["p1", "p2"],
        "mechanism_signature": {"text": "Fewer admissions wait on the fullest instance."},
        "risks": ["A cold instance takes too much work."],
        "complexity": "One comparison per admission.",
        "prior": None,
        "tests": ["tests"],
    }
    record.update(changes)
    return record


import subprocess  # noqa: E402

from git_fixtures import init_repo, run_git, write  # noqa: E402

WORKSPACE_CLI = ROOT / "workflow" / "_shared" / "scripts" / "workspace"


def make_repo(tmp_path: Path) -> Path:
    """Return a throwaway repository with one passing test, committed, ready for workspaces."""
    from workspace_fixtures import GITIGNORE

    root = init_repo(tmp_path / "repo")
    write(root, ".gitignore", GITIGNORE + "docs/superpowers/\n")
    write(root, "srl/__init__.py", 'WHO = "head"\n')
    write(root, "srl/policy/router.py", "STRATEGY = 'base'\n")
    write(root, "tests/test_ok.py", "def test_ok():\n    assert True\n")
    write(root, "workflow/validate/experiments/smoke.py", "x = 1\n")
    write(root, "third_party/pins.json", "{}\n")
    run_git(root, "add", "-A")
    run_git(root, "commit", "-q", "-m", "init")
    return root


def workspace_cli(root: Path, *args: str) -> subprocess.CompletedProcess:
    """Run this checkout's workspace command against the throwaway repository `root`."""
    return subprocess.run([sys.executable, str(WORKSPACE_CLI), "--root", str(root), *args],
                          capture_output=True, text=True)


def new_workspace(root: Path, name: str) -> Path:
    """Make the dev workspace `name` from root in `root` and return its directory."""
    done = workspace_cli(root, "new", name, "--from", "root", "--why", f"why {name}")
    assert done.returncode == 0, done.stderr
    return Path(done.stdout.strip().splitlines()[-1])


def commit_file(tree: Path, rel: str, text: str, message: str = "change") -> None:
    """Write `rel` in the worktree `tree` and commit only it."""
    write(tree, rel, text)
    run_git(tree, "add", "--", rel)
    run_git(tree, "commit", "-q", "-m", message, "--", rel)
