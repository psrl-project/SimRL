"""Shared helpers for the proposal test modules."""

from __future__ import annotations

import json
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


def review_files(tmp_path: Path, verdict: str = "pass") -> Path:
    """Write a reviewer's `review.json` and `contracts.json` for ws-a under `tmp_path` and return their directory."""
    items = {item: {"verdict": "pass", "where": "", "note": "ok"} for item in ("R1", "R2", "R3", "R4", "R5", "R6",
                                                                                "R7", "R8")}
    if verdict == "revise":
        items["R7"] = {"verdict": "fail", "where": "srl/policy/router.py:1", "note": "a fallback"}
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    (scratch / "review.json").write_text(json.dumps({"items": items, "verdict": verdict}))
    contracts = [
        {"id": "c0", "kind": "default_path", "surface": "flag off", "reason": "untouched", "rule": "identical",
         "fields": ["span"], "points": ["p1"],
         "sides": [{"arm": "base", "workspace": "root"}, {"arm": "head_off", "workspace": "ws-a"}]},
        {"id": "c1", "kind": "wired", "surface": "flag on", "reason": "alters the run", "rule": "differs",
         "fields": ["span"], "points": ["p1"],
         "sides": [{"arm": "head_off", "workspace": "ws-a"}, {"arm": "head_on", "workspace": "ws-a"}]},
    ]
    (scratch / "contracts.json").write_text(json.dumps({"contracts": contracts}))
    return scratch


def recorded_fingerprint(tmp_path: Path, workspace: str = "ws-a") -> str:
    """Return the fingerprint the latest passing check of `workspace` recorded in the throwaway repository."""
    from proposal import ledger

    main = tmp_path / "repo"
    for n in sorted(ledger.rounds(main, workspace), reverse=True):
        found = ledger.last(ledger.read(ledger.round_dir(main, workspace, n)), "implemented")
        if found is not None:
            return found["data"]["fingerprint"]
    return "f" * 40


def summary_file(tmp_path: Path, head_on_p1: float = 150.0, *, fingerprint: str | None = None) -> Path:
    """
    Write a validate summary in which head_on beats base on p1 and return its path.

    The rows of the arms that ran in ws-a carry the fingerprint the latest check recorded, unless `fingerprint` says
    another one.
    """
    own = fingerprint or recorded_fingerprint(tmp_path)

    def row(point, arm, span):
        code = {"fingerprint": own if arm.startswith("head") else "r" * 40, "root": "/w"}
        rerun = {"script": "driver.py", "script_sha256": "d" * 64, "spec": {"arm": arm, "point": point}}
        return {"row_id": f"{point}/{arm}", "point": point, "arm": arm, "span": span, "code": code, "rerun": rerun}

    rows = [row("p1", "base", 200.0), row("p1", "head_off", 200.0), row("p1", "head_on", head_on_p1),
            row("p2", "base", 200.0), row("p2", "head_on", 200.0)]
    sides = {"base": {"name": "root", "path": "/r"}, "head_off": {"name": "ws-a", "path": "/w"},
             "head_on": {"name": "ws-a", "path": "/w"}}
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"rows": rows, "summary": {}, "workspaces": sides, "ok": True, "control_failures": {},
                                "gates": {"same_code": {"ok": True}, "same_driver": {"ok": True}}}))
    return path
