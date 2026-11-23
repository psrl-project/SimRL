"""How a round ends: merged into its parent, discarded with a patch kept, or kept as a node to continue from."""

from __future__ import annotations

import json
import os
import subprocess

import pytest
from proposal_fixtures import commit_file, given_record, make_repo, new_workspace, workspace_cli

from proposal import commands, ledger


@pytest.fixture
def repo(tmp_path):
    return make_repo(tmp_path)


def _cli(repo, *args):
    return commands.main(["--root", str(repo), *args])


def _open(repo, tmp_path, n=1, **changes):
    path = tmp_path / f"record{n}.json"
    path.write_text(json.dumps(given_record(**changes)))
    assert _cli(repo, "open", "--record", str(path)) == 0


def _state(repo, n=1):
    return ledger.state(ledger.read(ledger.round_dir(repo, "ws-a", n)))


def test_close_without_yes_only_prints_the_plan(repo, tmp_path, capsys):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "close", "ws-a/1", "--as", "discarded") == 0
    assert "change.patch" in capsys.readouterr().out
    assert _state(repo) == "opened" and tree.is_dir()
    assert not (ledger.round_dir(repo, "ws-a", 1) / "change.patch").exists()


def test_kept_closes_the_round_and_leaves_the_workspace_for_the_next_round(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "close", "ws-a/1", "--as", "kept", "--yes") == 0
    assert _state(repo) == "closed" and tree.is_dir()
    patch = (ledger.round_dir(repo, "ws-a", 1) / "change.patch").read_text()
    assert "skip_full" in patch
    _open(repo, tmp_path, n=2, change="Tune the skip threshold.")
    saved = json.loads((ledger.round_dir(repo, "ws-a", 2) / "record.json").read_text())
    assert saved["id"] == "ws-a/2" and saved["head_at_open"] == commands.runner.git(tree, "rev-parse", "HEAD")


def test_discarded_keeps_a_patch_that_applies_and_removes_the_workspace(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    (tree / "srl" / "policy" / "router.py").write_text("STRATEGY = 'skip_full_uncommitted'\n")
    assert _cli(repo, "close", "ws-a/1", "--as", "discarded", "--yes") == 0
    assert _state(repo) == "closed" and not tree.exists()
    patch = ledger.round_dir(repo, "ws-a", 1) / "change.patch"
    assert "skip_full_uncommitted" in patch.read_text()
    applied = subprocess.run(["git", "-C", str(repo), "apply", "--check", str(patch)], capture_output=True)
    assert applied.returncode == 0, applied.stderr


def test_merged_needs_a_judged_round(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "close", "ws-a/1", "--as", "merged", "--yes") == 2
    assert _state(repo) == "opened" and tree.is_dir()


def test_a_refused_workspace_command_appends_nothing(repo, tmp_path, monkeypatch):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    real = commands.runner.workspace

    def refuse(root, *args, check=True):
        if args[0] == "discard" and "--yes" in args:
            return subprocess.CompletedProcess(args, 1, "", "refused for the test")
        return real(root, *args, check=check)

    monkeypatch.setattr(commands.runner, "workspace", refuse)
    assert _cli(repo, "close", "ws-a/1", "--as", "discarded", "--yes") == 1
    assert _state(repo) == "opened"


def test_a_refused_plan_changes_nothing_and_exits_one(repo, tmp_path, monkeypatch, capsys):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    real = commands.runner.workspace

    def refuse(root, *args, check=True):
        if args[0] == "discard":
            return subprocess.CompletedProcess(args, 1, "", "plan refused for the test")
        return real(root, *args, check=check)

    monkeypatch.setattr(commands.runner, "workspace", refuse)
    assert _cli(repo, "close", "ws-a/1", "--as", "discarded", "--yes") == 1
    assert "plan refused for the test" in capsys.readouterr().err
    assert _state(repo) == "opened" and tree.is_dir()
    assert not (ledger.round_dir(repo, "ws-a", 1) / "change.patch").exists()


def test_close_copies_the_spec_and_the_plans_written_since_open(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    spec = tree / "docs" / "superpowers" / "specs" / "x-design.md"
    spec.parent.mkdir(parents=True)
    spec.write_text("the spec\n")
    os.utime(spec, (1_000_000_000, 1_000_000_000))
    old_plan = tree / "docs" / "superpowers" / "plans" / "old.md"
    old_plan.parent.mkdir(parents=True)
    old_plan.write_text("an older plan\n")
    os.utime(old_plan, (1_000_000_000, 1_000_000_000))
    _open(repo, tmp_path, source={"user": "words", "spec": "docs/superpowers/specs/x-design.md"})
    (tree / "docs" / "superpowers" / "plans" / "x.md").write_text("the plan\n")
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "close", "ws-a/1", "--as", "kept", "--yes") == 0
    docs = ledger.round_dir(repo, "ws-a", 1) / "docs"
    assert (docs / "specs" / "x-design.md").read_text() == "the spec\n"
    assert (docs / "plans" / "x.md").read_text() == "the plan\n"
    assert not (docs / "plans" / "old.md").exists()


def test_a_closed_round_accepts_nothing_more(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "close", "ws-a/1", "--as", "kept", "--yes") == 0
    assert _cli(repo, "note", "ws-a/1", "late") == 2
    assert _cli(repo, "close", "ws-a/1", "--as", "discarded", "--yes") == 2
    assert workspace_cli(repo, "ls", "--json").returncode == 0
