"""How a round ends: merged into its parent, discarded with a patch kept, or kept as a node to continue from."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from proposal_fixtures import (
    commit_file,
    given_record,
    make_repo,
    new_workspace,
    review_files,
    summary_file,
    workspace_cli,
)

from proposal import closing, commands, ledger


@pytest.fixture
def repo(tmp_path, monkeypatch):
    path = make_repo(tmp_path)
    monkeypatch.setattr(commands.runner, "ROOT", path)
    return path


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


def _judged(repo, tmp_path, tree):
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 0
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path))) == 0
    assert _cli(repo, "judge", "ws-a/1") == 0
    assert _state(repo) == "judged"


def _closed_event(repo):
    return ledger.last(ledger.read(ledger.round_dir(repo, "ws-a", 1)), "closed")


def test_merged_merges_the_branch_into_root_and_removes_the_workspace(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    _judged(repo, tmp_path, tree)
    assert _cli(repo, "close", "ws-a/1", "--as", "merged", "--yes") == 0
    assert _state(repo) == "closed" and not tree.exists()
    assert "skip_full" in commands.runner.git(repo, "show", "HEAD:srl/policy/router.py")
    assert "skip_full" in (ledger.round_dir(repo, "ws-a", 1) / "change.patch").read_text()


def test_a_workspace_removed_by_hand_still_lets_the_round_close(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    shutil.rmtree(tree)
    assert _cli(repo, "close", "ws-a/1", "--as", "kept", "--yes") == 0
    assert _state(repo) == "closed"
    assert _closed_event(repo)["data"] == {
        "result": "kept", "workspace": "gone", "patch_sha256": None, "docs": {"copied": [], "skipped": []}
    }
    assert not (ledger.round_dir(repo, "ws-a", 1) / "change.patch").exists()


def test_a_workspace_discarded_with_the_workspace_command_still_lets_the_round_close(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    assert workspace_cli(repo, "discard", "ws-a", "--yes").returncode == 0
    assert _cli(repo, "close", "ws-a/1", "--as", "discarded", "--yes") == 0
    assert _state(repo) == "closed" and _closed_event(repo)["data"]["workspace"] == "gone"


def test_the_plan_for_a_gone_workspace_says_it_closes_on_the_record_alone(repo, tmp_path, capsys):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    shutil.rmtree(tree)
    assert _cli(repo, "close", "ws-a/1", "--as", "kept") == 0
    assert "record alone" in capsys.readouterr().out
    assert _state(repo) == "opened"


def test_nothing_is_merged_from_a_gone_workspace(repo, tmp_path, capsys):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    _judged(repo, tmp_path, tree)
    shutil.rmtree(tree)
    capsys.readouterr()
    assert _cli(repo, "close", "ws-a/1", "--as", "merged", "--yes") == 2
    assert "Nothing can be merged" in capsys.readouterr().err
    assert _state(repo) == "judged"


def test_after_a_gone_close_another_workspace_can_open_a_round(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    shutil.rmtree(tree)
    assert _cli(repo, "close", "ws-a/1", "--as", "discarded", "--yes") == 0
    assert ledger.open_round(repo, "ws-a") is None
    new_workspace(repo, "ws-b")
    path = tmp_path / "record-b.json"
    path.write_text(json.dumps(given_record("ws-b")))
    assert _cli(repo, "open", "--record", str(path)) == 0
    assert _state_of(repo, "ws-b") == "opened"


def _state_of(repo, workspace):
    return ledger.state(ledger.read(ledger.round_dir(repo, workspace, 1)))


def _doc(tree, rel, text="x\n"):
    path = tree / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_copy_docs_skips_a_spec_that_points_out_of_the_workspace(tmp_path):
    tree = tmp_path / "tree"
    _doc(tree, "docs/superpowers/specs/ok-design.md", "fine\n")
    outside = _doc(tmp_path, "outside.md", "secret\n")
    target = tmp_path / "ledger-docs"
    copied = closing.copy_docs(
        tree, target, since=0.0, extra=["docs/superpowers/specs/ok-design.md", "../outside.md", str(outside)]
    )
    assert copied == {"copied": ["specs/ok-design.md"], "skipped": []}
    assert not (target / "specs" / "outside.md").exists()
    assert (target / "specs" / "ok-design.md").read_text() == "fine\n"


def test_copy_docs_skips_a_symlink_that_leaves_the_workspace(tmp_path):
    tree = tmp_path / "tree"
    outside = _doc(tmp_path, "outside.md", "secret\n")
    folder = tree / "docs" / "superpowers" / "plans"
    folder.mkdir(parents=True)
    (folder / "link.md").symlink_to(outside)
    assert closing.copy_docs(tree, tmp_path / "docs", since=0.0) == {"copied": [], "skipped": []}
    assert not (tmp_path / "docs").exists()


def test_a_loose_spec_does_not_replace_a_file_written_since_open(tmp_path):
    tree = tmp_path / "tree"
    _doc(tree, "docs/superpowers/specs/same.md", "from since open\n")
    _doc(tree, "notes/same.md", "a loose spec\n")
    target = tmp_path / "docs"
    copied = closing.copy_docs(tree, target, since=0.0, extra=["notes/same.md"])
    assert copied == {"copied": ["specs/same.md"], "skipped": ["specs/same.md"]}
    assert (target / "specs" / "same.md").read_text() == "from since open\n"


def test_a_workspace_whose_parent_is_gone_is_not_gone_itself(repo, tmp_path):
    parent = new_workspace(repo, "ws-p")
    made = workspace_cli(repo, "new", "ws-a", "--from", "ws-p", "--why", "a child")
    assert made.returncode == 0, made.stderr
    tree = Path(made.stdout.strip().splitlines()[-1])
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    shutil.rmtree(parent)
    assert commands.runner.dev_row(repo, "ws-a")["problem"]
    assert _cli(repo, "close", "ws-a/1", "--as", "discarded", "--yes") == 0
    assert not tree.exists()
    data = _closed_event(repo)["data"]
    assert "workspace" not in data and data["patch_sha256"]
    assert "skip_full" in (ledger.round_dir(repo, "ws-a", 1) / "change.patch").read_text()


def test_a_failing_ls_makes_close_refuse_instead_of_closing_as_gone(repo, tmp_path, monkeypatch, capsys):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    real = commands.runner.workspace
    listings = []

    def ls_fails_after_the_first(root, *args, check=True):
        if args[:1] == ("ls",):
            listings.append(args)
            if len(listings) > 1:
                raise commands.runner.WorkspaceProblem("workspace ls exited 1: ls failed for the test")
        return real(root, *args, check=check)

    monkeypatch.setattr(commands.runner, "workspace", ls_fails_after_the_first)
    assert _cli(repo, "close", "ws-a/1", "--as", "kept", "--yes") == 2
    assert "ls failed for the test" in capsys.readouterr().err
    assert _state(repo) == "opened"


def test_an_active_workspace_with_a_broken_worktree_link_is_refused(repo, tmp_path, capsys):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    (tree / ".git").unlink()
    assert _cli(repo, "close", "ws-a/1", "--as", "kept", "--yes") == 2
    assert "not the top of a worktree" in capsys.readouterr().err
    assert _state(repo) == "opened"
    assert not (ledger.round_dir(repo, "ws-a", 1) / "change.patch").exists()


def test_a_workspace_not_active_keeps_a_patch_when_its_directory_still_reads(repo, tmp_path, monkeypatch):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    real = commands.runner.dev_row

    def inactive(root, name):
        return {**real(root, name), "status": "discarded"}

    monkeypatch.setattr(commands.runner, "dev_row", inactive)
    assert _cli(repo, "close", "ws-a/1", "--as", "kept", "--yes") == 0
    data = _closed_event(repo)["data"]
    assert data["workspace"] == "gone" and data["patch_sha256"]
    assert "skip_full" in (ledger.round_dir(repo, "ws-a", 1) / "change.patch").read_text()


def test_a_directory_that_is_no_longer_a_worktree_leaves_no_patch(repo, tmp_path, monkeypatch):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    shutil.rmtree(tree)
    tree.mkdir()
    real = commands.runner.dev_row
    monkeypatch.setattr(commands.runner, "dev_row", lambda root, name: {**real(root, name), "status": "discarded"})
    assert _cli(repo, "close", "ws-a/1", "--as", "kept", "--yes") == 0
    assert _closed_event(repo)["data"]["patch_sha256"] is None
    assert not (ledger.round_dir(repo, "ws-a", 1) / "change.patch").exists()


def test_the_closed_event_names_the_docs_it_copied_and_skipped(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _doc(tree, "docs/superpowers/specs/x-design.md", "the spec\n")
    _open(repo, tmp_path, source={"user": "words", "spec": "docs/superpowers/specs/x-design.md"})
    _doc(tree, "docs/superpowers/plans/x.md", "the plan\n")
    assert _cli(repo, "close", "ws-a/1", "--as", "kept", "--yes") == 0
    docs = _closed_event(repo)["data"]["docs"]
    assert docs == {"copied": ["plans/x.md", "specs/x-design.md"], "skipped": []}
