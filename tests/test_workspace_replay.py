"""Replay workspaces: detached checkouts of past commits, built on demand and removed by age."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from git_fixtures import git, init_repo, write
from workspace_fixtures import GITIGNORE, SCRIPTS_IGNORED, linked, plant

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gitwt  # noqa: E402
import pin  # noqa: E402
import workspace_replay  # noqa: E402
import workspace_store  # noqa: E402


@pytest.fixture(autouse=True)
def scratch_base(monkeypatch, tmp_path):
    """Keep every test away from the real /tmp/simrl_analysis."""
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")


LATE = "workflow/validate/experiments/late.py"
EVIL = "workflow/validate/experiments/evil.py"
DRIVERS = ["workflow/validate/experiments/driver.py", "workflow/analysis/experiments/run_row.py"]
PLUGINS = [
    "workflow/analysis/experiments/probes/p.py",
    "workflow/analysis/experiments/readers/r.py",
    "workflow/analysis/experiments/figures/f.py",
]


def test_replay_builds_a_clean_tree_at_the_commit(repo):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    write(repo, "outputs/keep.txt", "shared\n")
    write(repo, "third_party/vllm/setup.py", "an ignored checkout\n")
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    assert (tree / "srl" / "__init__.py").read_text() == 'WHO = "dirty"\n'
    assert git(tree, "rev-parse", "HEAD").strip() == commit
    assert git(tree, "status", "--porcelain") == "", "The replay workspace is not clean."
    assert (tree / "outputs").is_symlink() and (tree / "outputs" / "keep.txt").read_text() == "shared\n"
    assert (tree / "third_party" / "vllm").is_symlink(), "An ignored third_party checkout was not linked."
    assert not (tree / "third_party" / "pins.json").is_symlink(), "A tracked file was replaced by a link."


def test_replay_survives_its_directory_being_deleted(repo):
    commit = pin.snap(repo)
    first = workspace_replay.ensure_replay(commit, repo)
    shutil.rmtree(first)
    assert workspace_replay.ensure_replay(commit, repo) == first
    assert (first / "srl" / "__init__.py").is_file()


def test_a_replay_a_run_wrote_into_is_reported_and_kept(repo):
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    write(tree, "session1/bundle.txt", "result\n")
    with pytest.raises(workspace_store.WorkspaceError, match="session1") as refused:
        workspace_replay.ensure_replay(commit, repo)
    assert f"git worktree remove --force {tree}" in str(refused.value), "The message does not name the way out."
    assert (tree / "session1" / "bundle.txt").read_text() == "result\n", "A result a run wrote was deleted."


def test_a_modified_tracked_file_is_reported(repo):
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    write(tree, "srl/__init__.py", 'WHO = "edited in the tree"\n')
    with pytest.raises(workspace_store.WorkspaceError, match="srl/__init__.py"):
        workspace_replay.ensure_replay(commit, repo)


def test_a_tree_at_the_wrong_commit_is_rebuilt(repo):
    first = pin.snap(repo)
    tree = workspace_replay.ensure_replay(first, repo)
    write(repo, "srl/__init__.py", 'WHO = "second"\n')
    git(repo, "commit", "-q", "-am", "second")
    git(tree, "checkout", "-q", "--detach", git(repo, "rev-parse", "HEAD").strip())
    assert git(tree, "rev-parse", "HEAD").strip() != first
    assert workspace_replay.ensure_replay(first, repo) == tree
    assert git(tree, "rev-parse", "HEAD").strip() == first, "A tree at another commit was reused."


def _killed_add(repo: Path, commit: str) -> Path:
    """Leave what a killed `ensure_replay` leaves: its lock file and a locked tree with nothing checked out."""
    replays = workspace_replay.replays_dir(repo)
    replays.mkdir(parents=True, exist_ok=True)
    (replays / f".lock-{commit[:12]}").touch()
    tree = replays / commit[:12]
    git(repo, "worktree", "add", "--no-checkout", "--lock", "--detach", "-q", str(tree), commit)
    return tree


def test_a_tree_whose_add_was_killed_is_rebuilt(repo):
    commit = pin.snap(repo)
    tree = _killed_add(repo, commit)
    assert workspace_replay.ensure_replay(commit, repo) == tree
    assert (tree / "srl" / "__init__.py").is_file() and git(tree, "status", "--porcelain") == ""
    assert git(tree, "rev-parse", "HEAD").strip() == commit


def test_a_locked_tree_whose_directory_is_gone_is_rebuilt(repo):
    commit = pin.snap(repo)
    shutil.rmtree(_killed_add(repo, commit))
    tree = workspace_replay.ensure_replay(commit, repo)
    assert (tree / "srl" / "__init__.py").is_file() and git(tree, "status", "--porcelain") == ""


def _registered(repo: Path) -> str:
    return git(repo, "worktree", "list", "--porcelain")


def test_gc_removes_the_registration_of_a_locked_tree(repo):
    commit = pin.snap(repo)
    tree = _killed_add(repo, commit)
    old = time.time() - 10 * 86400
    os.utime(tree, (old, old))
    assert workspace_replay.gc_replays(1.0, repo) == [tree]
    assert not tree.exists() and str(tree) not in _registered(repo), "gc left a locked registration behind."


def test_a_plain_directory_under_a_tree_path_is_replaced_by_the_tree(tmp_path):
    repo = init_repo(tmp_path / "inside")
    write(repo, ".gitignore", GITIGNORE)
    write(repo, "srl/__init__.py", 'WHO = "head"\n')
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "init")
    commit = git(repo, "rev-parse", "HEAD").strip()
    replays = workspace_replay.replays_dir(repo)
    (replays / commit[:12]).mkdir(parents=True)
    tree = workspace_replay.ensure_replay(commit, repo)
    assert (tree / ".git").is_file(), "A plain directory was taken for the replay workspace."
    assert git(tree, "rev-parse", "HEAD").strip() == commit and (tree / "srl" / "__init__.py").is_file()


def test_replay_refuses_to_return_a_tree_it_could_not_discard(repo, monkeypatch):
    first = pin.snap(repo)
    tree = workspace_replay.ensure_replay(first, repo)
    write(repo, "srl/__init__.py", 'WHO = "second"\n')
    git(repo, "commit", "-q", "-am", "second")
    git(tree, "checkout", "-q", "--detach", git(repo, "rev-parse", "HEAD").strip())
    real_git = gitwt.run_git

    def refuse_removal(root, args, env=None, stdin=None):
        if list(args[:2]) == ["worktree", "remove"]:
            raise gitwt.GitError("refused")
        return real_git(root, args, env, stdin)

    monkeypatch.setattr(gitwt, "run_git", refuse_removal)
    monkeypatch.setattr(gitwt, "shutil", types.SimpleNamespace(rmtree=lambda *args, **kwargs: None))
    with pytest.raises(gitwt.GitError, match="could not be removed"):
        workspace_replay.ensure_replay(first, repo)


def test_replay_records_the_use(repo):
    commit = pin.snap(repo)
    workspace_replay.ensure_replay(commit, repo)
    replays = workspace_replay.replays_dir(repo)
    assert (replays / f".used-{commit[:12]}").exists(), "A replay workspace has no use marker for gc."


def test_replay_and_gc_leave_the_registration_of_a_worktree_whose_directory_is_missing(repo, tmp_path):
    ghost = tmp_path / "ghost"
    git(repo, "worktree", "add", "--detach", "-q", str(ghost))
    shutil.rmtree(ghost)
    commit = pin.snap(repo)
    workspace_replay.ensure_replay(commit, repo)
    assert str(ghost) in _registered(repo), "ensure_replay dropped a registration it does not own."
    replays = workspace_replay.replays_dir(repo)
    old = time.time() - 10 * 86400
    os.utime(replays / f".used-{commit[:12]}", (old, old))
    assert [path.name for path in workspace_replay.gc_replays(1.0, repo)] == [commit[:12]]
    assert str(ghost) in _registered(repo), "gc dropped a registration it does not own."


def _link_tree_to_a_worktree_at_an_older_commit(repo: Path, tmp_path: Path) -> tuple[str, Path, Path]:
    """Link the tree path of a new commit to a registered worktree of the first commit, which holds a result."""
    older = git(repo, "rev-parse", "HEAD").strip()
    borrowed = tmp_path / "borrowed"
    git(repo, "worktree", "add", "-q", "--detach", str(borrowed), older)
    write(borrowed, "outputs/result.jsonl", "kept\n")
    write(repo, "srl/__init__.py", 'WHO = "second"\n')
    git(repo, "commit", "-q", "-am", "second")
    commit = git(repo, "rev-parse", "HEAD").strip()
    replays = workspace_replay.replays_dir(repo)
    replays.mkdir(parents=True)
    link = replays / commit[:12]
    link.symlink_to(borrowed)
    return commit, link, borrowed


def test_replay_refuses_a_tree_that_is_a_symlink_to_another_worktree_and_leaves_that_worktree(repo, tmp_path):
    commit, link, borrowed = _link_tree_to_a_worktree_at_an_older_commit(repo, tmp_path)
    with pytest.raises(gitwt.GitError, match="symlink"):
        workspace_replay.ensure_replay(commit, repo)
    assert link.is_symlink(), "The link was deleted."
    result = borrowed / "outputs" / "result.jsonl"
    assert result.read_text() == "kept\n", "A worktree the tree linked to lost a file."
    assert str(borrowed) in _registered(repo), "A worktree the tree linked to lost its registration."


def test_replay_names_a_broken_symlink_instead_of_failing_in_git(repo):
    commit = git(repo, "rev-parse", "HEAD").strip()
    replays = workspace_replay.replays_dir(repo)
    replays.mkdir(parents=True)
    link = replays / commit[:12]
    link.symlink_to(replays / "nowhere")
    with pytest.raises(gitwt.GitError, match="symlink") as refused:
        workspace_replay.ensure_replay(commit, repo)
    assert "already exists" not in str(refused.value), f"Git failed in place of the symlink check: {refused.value}."
    assert link.is_symlink() and not link.exists(), "The link was changed."


def test_gc_skips_a_tree_whose_lock_is_held(repo):
    commit = pin.snap(repo)
    workspace_replay.ensure_replay(commit, repo)
    replays = workspace_replay.replays_dir(repo)
    old = time.time() - 10 * 86400
    os.utime(replays / f".used-{commit[:12]}", (old, old))
    with gitwt.file_lock(replays / f".lock-{commit[:12]}"):
        removed = workspace_replay.gc_replays(1.0, repo)
    assert removed == [] and (replays / commit[:12]).is_dir(), "gc removed a tree another process holds."


def test_gc_keeps_a_tree_that_holds_changes(repo):
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    write(tree, "session1/bundle.txt", "result\n")
    replays = workspace_replay.replays_dir(repo)
    old = time.time() - 10 * 86400
    os.utime(replays / f".used-{commit[:12]}", (old, old))
    assert workspace_replay.gc_replays(1.0, repo) == []
    assert (tree / "session1" / "bundle.txt").read_text() == "result\n", "gc deleted a result a run wrote."


def test_a_tree_whose_git_file_points_nowhere_holds_no_changes(repo, tmp_path):
    tree = tmp_path / "dangling"
    write(tree, ".git", "gitdir: /nonexistent/worktrees/dangling\n")
    held = workspace_replay._holds_changes(repo, tree)
    assert held is False, "A tree git cannot read was taken for one that holds changes."


def test_a_locked_tree_holds_no_changes(repo):
    commit = pin.snap(repo)
    tree = _killed_add(repo, commit)
    assert (tree / "srl").exists() is False, "The killed build is expected to have nothing checked out."
    assert workspace_replay._holds_changes(repo, tree) is False, (
        "A killed build was taken for a tree that holds changes."
    )


def test_a_plain_directory_inside_the_repository_holds_no_changes(repo):
    write(repo, "plain/result.txt", "x\n")
    held = workspace_replay._holds_changes(repo, repo / "plain")
    assert held is False, "git answered with the state of the outer repository."


def test_gc_checks_the_age_again_once_it_holds_the_lock(repo, monkeypatch):
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    ages = iter([0.0, time.time()])
    monkeypatch.setattr(workspace_replay, "_last_use", lambda replays_dir, tree_dir: next(ages))
    assert workspace_replay.gc_replays(1.0, repo) == []
    assert tree.is_dir(), "gc removed a tree that was run again while it waited for the lock."


def test_gc_only_touches_the_replays_ensure_replay_built(repo, tmp_path):
    commit = pin.snap(repo)
    own = workspace_replay.ensure_replay(commit, repo)
    replays = workspace_replay.replays_dir(repo)
    foreign = replays / "someone-else"
    git(repo, "worktree", "add", "--detach", "-q", str(foreign))
    git(repo, "worktree", "lock", str(foreign))
    (replays / ".lock-someone-else").touch()
    results = replays / "results"
    write(results, "table.csv", "keep\n")
    elsewhere = tmp_path / "elsewhere"
    write(elsewhere, "data.txt", "keep\n")
    link = replays / "0123456789ab"
    link.symlink_to(elsewhere)
    (replays / f".lock-{link.name}").touch()
    unowned = replays / "ba9876543210"
    write(unowned, "data.txt", "keep\n")
    old = time.time() - 10 * 86400
    for path in (own, foreign, results, elsewhere, unowned):
        os.utime(path, (old, old))
    os.utime(replays / f".used-{commit[:12]}", (old, old))

    assert workspace_replay.gc_replays(0.0, repo) == [own]

    assert not own.exists()
    assert foreign.is_dir() and str(foreign) in _registered(repo), "gc removed a worktree it did not build."
    assert (results / "table.csv").read_text() == "keep\n", "gc deleted a plain directory."
    assert link.is_symlink() and (elsewhere / "data.txt").read_text() == "keep\n", "gc followed a symlink."
    assert (unowned / "data.txt").read_text() == "keep\n", "gc deleted a directory with no lock."


def test_gc_also_removes_the_registration(repo):
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    assert str(tree) in _registered(repo)
    replays = workspace_replay.replays_dir(repo)
    old = time.time() - 10 * 86400
    os.utime(replays / f".used-{commit[:12]}", (old, old))
    assert workspace_replay.gc_replays(1.0, repo) == [tree]
    assert str(tree) not in _registered(repo), "gc left the registration of a tree it removed."


def test_gc_removes_the_scratch_directory_of_a_removed_replay_workspace(repo):
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    write(pin.SCRATCH_BASE, f"{commit[:12]}/trace.bin", "0123456789")
    old = time.time() - 10 * 86400
    os.utime(workspace_replay.replays_dir(repo) / f".used-{commit[:12]}", (old, old))
    assert workspace_replay.gc_replays(1.0, repo) == [tree]
    assert not (pin.SCRATCH_BASE / commit[:12]).exists()


def test_gc_keeps_the_scratch_directory_of_a_replay_it_keeps(repo):
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    write(tree, "session1/bundle.txt", "result\n")
    write(pin.SCRATCH_BASE, f"{commit[:12]}/trace.bin", "0123456789")
    old = time.time() - 10 * 86400
    os.utime(workspace_replay.replays_dir(repo) / f".used-{commit[:12]}", (old, old))
    assert workspace_replay.gc_replays(1.0, repo) == []
    assert (pin.SCRATCH_BASE / commit[:12] / "trace.bin").exists()


def test_gc_does_not_touch_the_scratch_of_a_commit_with_no_replay_workspace(repo):
    write(pin.SCRATCH_BASE, "deadbeefcafe/trace.bin", "x")
    assert workspace_replay.gc_replays(0.0, repo) == []
    assert (pin.SCRATCH_BASE / "deadbeefcafe" / "trace.bin").exists()


def test_gc_removes_an_old_replay_and_never_what_outputs_links_to(repo):
    write(repo, "outputs/keep.txt", "shared\n")
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    pin.launch(tree, commit, ["true"])
    replays = workspace_replay.replays_dir(repo)
    marker = replays / f".used-{commit[:12]}"
    old = time.time() - 10 * 86400
    os.utime(marker, (old, old))
    removed = workspace_replay.gc_replays(1.0, repo)
    assert [path.name for path in removed] == [commit[:12]]
    assert not (replays / commit[:12]).exists()
    assert (repo / "outputs" / "keep.txt").read_text() == "shared\n", "gc followed the outputs link."
    assert git(repo, "rev-parse", f"{pin.REF_PREFIX}{commit}").strip() == commit, "gc dropped the commit's ref."


def test_gc_keeps_a_recently_used_replay(repo):
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    pin.launch(tree, commit, ["true"])
    assert workspace_replay.gc_replays(1.0, repo) == []
    replays = workspace_replay.replays_dir(repo)
    assert (replays / commit[:12]).is_dir()


# --- a replay of an old commit: what carry and link_shared place is not a change ---


def _aged(repo: Path, commit: str) -> None:
    """Make the replay workspace of `commit` look as if it was last run ten days ago."""
    old = time.time() - 10 * 86400
    os.utime(workspace_replay.replays_dir(repo) / f".used-{commit[:12]}", (old, old))


def test_a_replay_of_a_commit_that_predates_the_ignore_rules_is_not_dirty_for_what_carry_placed(old_commit):
    repo, old = old_commit
    tree = workspace_replay.ensure_replay(old, repo)
    for rel in PLUGINS:
        assert (tree / rel).read_text() == SCRIPTS_IGNORED[rel], f"carry placed no {rel}."
    assert (tree / "outputs").is_symlink() and (tree / "examples/workload/trace.jsonl").is_symlink()
    assert git(tree, "status", "--porcelain") != "", (
        "The commit must predate the rules for this test to mean anything."
    )
    assert workspace_replay.ensure_replay(old, repo) == tree, "A second call did not accept the workspace it built."


def test_a_replay_of_an_old_commit_holds_the_drivers_of_that_commit_and_none_of_the_main_checkout(old_commit):
    repo, old = old_commit
    tree = workspace_replay.ensure_replay(old, repo)
    assert (tree / "workflow/validate/experiments/smoke.py").read_text() == "x = 1\n"
    for rel in DRIVERS:
        assert not (tree / rel).exists(), f"{rel} is a driver of the main checkout and is not in the old commit."
    assert pin.overlay_deviations(tree, old) == []


def test_gc_removes_a_replay_of_an_old_commit_whose_only_changes_are_what_carry_placed(old_commit):
    repo, old = old_commit
    tree = workspace_replay.ensure_replay(old, repo)
    _aged(repo, old)
    assert workspace_replay.gc_replays(0.0, repo) == [tree]
    assert not tree.exists()


def test_a_tracked_file_edited_in_a_replay_of_an_old_commit_is_still_reported(old_commit):
    repo, old = old_commit
    tree = workspace_replay.ensure_replay(old, repo)
    write(tree, "srl/__init__.py", 'WHO = "edited"\n')
    with pytest.raises(workspace_store.WorkspaceError) as refused:
        workspace_replay.ensure_replay(old, repo)
    assert "srl/__init__.py" in str(refused.value)


def test_a_tracked_script_edited_in_a_replay_is_still_reported_though_it_matches_the_carry_globs(old_commit):
    repo, old = old_commit
    tree = workspace_replay.ensure_replay(old, repo)
    write(tree, "workflow/validate/experiments/smoke.py", "x = 2\n")
    with pytest.raises(workspace_store.WorkspaceError) as refused:
        workspace_replay.ensure_replay(old, repo)
    assert "smoke.py" in str(refused.value)


def test_a_new_untracked_file_in_a_replay_of_an_old_commit_is_still_reported(old_commit):
    repo, old = old_commit
    tree = workspace_replay.ensure_replay(old, repo)
    write(tree, "result.json", "{}\n")
    with pytest.raises(workspace_store.WorkspaceError) as refused:
        workspace_replay.ensure_replay(old, repo)
    assert "result.json" in str(refused.value)


def test_a_file_under_a_carried_directory_that_carry_does_not_place_is_still_reported(old_commit):
    repo, old = old_commit
    tree = workspace_replay.ensure_replay(old, repo)
    write(tree, "workflow/validate/experiments/sub/result.py", "x = 1\n")
    write(tree, "vendor/workflow/validate/experiments/copy.py", "x = 1\n")
    with pytest.raises(workspace_store.WorkspaceError) as refused:
        workspace_replay.ensure_replay(old, repo)
    assert "sub/result.py" in str(refused.value), "A glob crossed a directory separator."
    assert "vendor/workflow/validate/experiments/copy.py" in str(refused.value), "A glob matched from the right."


def test_gc_keeps_a_replay_of_an_old_commit_that_holds_a_result(old_commit):
    repo, old = old_commit
    tree = workspace_replay.ensure_replay(old, repo)
    write(tree, "result.json", "{}\n")
    _aged(repo, old)
    assert workspace_replay.gc_replays(0.0, repo) == []
    assert (tree / "result.json").is_file(), "gc deleted a result a run wrote."


def test_a_replay_of_a_commit_with_no_ignore_rule_at_all_is_not_dirty_for_what_was_placed(bare_old_commit):
    repo, old = bare_old_commit
    tree = workspace_replay.ensure_replay(old, repo)
    assert git(tree, "status", "--porcelain", "--untracked-files=all") != ""
    assert workspace_replay.ensure_replay(old, repo) == tree, "A second call did not accept the workspace it built."
    _aged(repo, old)
    assert workspace_replay.gc_replays(0.0, repo) == [tree]


def test_a_driver_left_in_a_replay_of_a_commit_with_no_ignore_rule_is_refused_and_kept(bare_old_commit):
    repo, old = bare_old_commit
    tree = workspace_replay.ensure_replay(old, repo)
    write(tree, EVIL, "x = 1\n")
    with pytest.raises(workspace_store.WorkspaceError, match="experiment drivers"):
        workspace_replay.ensure_replay(old, repo)
    _aged(repo, old)
    assert workspace_replay.gc_replays(0.0, repo) == []
    assert (tree / EVIL).is_file()


def test_a_regular_file_at_outputs_is_a_change_and_keeps_the_replay_from_gc_without_an_outputs_rule(
    old_commit,
):
    """On a commit whose `.gitignore` ignores `outputs`, git never shows the path and the change is not seen."""
    repo, old = old_commit
    tree = workspace_replay.ensure_replay(old, repo)
    (tree / "outputs").unlink()
    write(tree, "outputs", "a result\n")
    with pytest.raises(workspace_store.WorkspaceError, match=r"\?\? outputs"):
        workspace_replay.ensure_replay(old, repo)
    _aged(repo, old)
    assert workspace_replay.gc_replays(0.0, repo) == []
    assert (tree / "outputs").read_text() == "a result\n", "gc deleted a result a run wrote."


# --- a replay workspace is the commit it is named after: it gets its drivers only from that commit ---


def test_a_driver_that_is_not_in_the_commit_is_not_in_its_replay_workspace(repo):
    commit = git(repo, "rev-parse", "HEAD").strip()
    write(repo, LATE, "print('late')\n")
    tree = workspace_replay.ensure_replay(commit, repo)
    assert not (tree / LATE).exists(), "A driver of the main checkout that the commit lacks reached the replay."
    assert pin.overlay_deviations(tree, commit) == []
    assert workspace_replay.ensure_replay(commit, repo) == tree


def test_a_driver_written_to_main_after_a_snapshot_is_not_injected_into_the_replay_of_that_snapshot(repo):
    plant(repo)
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    write(repo, LATE, "print('late')\n")
    write(repo, DRIVERS[0], "print('edited')\n")
    assert workspace_replay.ensure_replay(commit, repo) == tree
    assert not (tree / LATE).exists(), "A driver written after the snapshot was injected into its replay."
    assert (tree / DRIVERS[0]).read_text() == SCRIPTS_IGNORED[DRIVERS[0]], "A driver of the snapshot was replaced."
    assert pin.overlay_deviations(tree, commit) == []


def test_a_replay_of_a_snapshot_holds_the_drivers_of_the_snapshot(repo):
    plant(repo)
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    for rel in DRIVERS:
        assert (tree / rel).read_text() == SCRIPTS_IGNORED[rel]
    assert pin.overlay_deviations(tree, commit) == []
    assert workspace_replay.ensure_replay(commit, repo) == tree


def test_plugins_are_refreshed_into_a_replay_workspace_new_and_changed_ones_and_never_deleted(repo):
    plant(repo)
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    assert (tree / PLUGINS[0]).read_text() == SCRIPTS_IGNORED[PLUGINS[0]]
    fresh = "workflow/analysis/experiments/probes/q.py"
    write(repo, PLUGINS[0], "p = 2\n")
    write(repo, fresh, "q = 1\n")
    (repo / PLUGINS[1]).unlink()
    assert workspace_replay.ensure_replay(commit, repo) == tree
    assert (tree / PLUGINS[0]).read_text() == "p = 2\n", "A changed plugin was not refreshed."
    assert (tree / fresh).read_text() == "q = 1\n", "A new plugin was not carried."
    assert (tree / PLUGINS[1]).read_text() == SCRIPTS_IGNORED[PLUGINS[1]], "A plugin was deleted from the replay."


def test_a_replay_workspace_that_holds_a_driver_the_commit_lacks_is_refused_with_the_way_out(repo):
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    write(tree, EVIL, "x = 1\n")
    with pytest.raises(workspace_store.WorkspaceError) as refused:
        workspace_replay.ensure_replay(commit, repo)
    text = str(refused.value)
    assert EVIL in text and "experiment drivers" in text and f"not {commit[:12]}" in text, text
    assert f"git worktree remove --force {shlex.quote(str(tree))}" in text and "never git worktree prune" in text, text
    assert (tree / EVIL).is_file(), "The workspace was changed instead of being left for the caller."
    git(repo, "worktree", "remove", "--force", str(tree))
    rebuilt = workspace_replay.ensure_replay(commit, repo)
    assert rebuilt == tree and not (tree / EVIL).exists() and pin.overlay_deviations(tree, commit) == []


def test_the_way_out_quotes_a_workspace_path_that_has_a_space(tmp_path):
    root = init_repo(tmp_path / "a repo")
    write(root, ".gitignore", GITIGNORE)
    write(root, "srl/__init__.py", 'WHO = "head"\n')
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    commit = git(root, "rev-parse", "HEAD").strip()
    tree = workspace_replay.ensure_replay(commit, root)
    write(tree, EVIL, "x = 1\n")
    with pytest.raises(workspace_store.WorkspaceError) as refused:
        workspace_replay.ensure_replay(commit, root)
    assert shlex.quote(str(tree)) != str(tree) and f"--force {shlex.quote(str(tree))}" in str(refused.value)


def test_the_refusal_names_five_drivers_at_most(repo):
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    names = [f"workflow/validate/experiments/evil{n}.py" for n in range(7)]
    for rel in names:
        write(tree, rel, "x = 1\n")
    with pytest.raises(workspace_store.WorkspaceError) as refused:
        workspace_replay.ensure_replay(commit, repo)
    assert all(rel in str(refused.value) for rel in names[:5]) and names[5] not in str(refused.value)


def test_a_driver_edited_in_a_replay_workspace_is_refused(repo):
    plant(repo)
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    write(tree, DRIVERS[0], "print('edited in the tree')\n")
    with pytest.raises(workspace_store.WorkspaceError, match="driver.py"):
        workspace_replay.ensure_replay(commit, repo)


def test_gc_keeps_a_replay_workspace_that_holds_a_driver_the_commit_lacks(repo):
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    write(tree, EVIL, "x = 1\n")
    _aged(repo, commit)
    assert workspace_replay.gc_replays(0.0, repo) == []
    assert (tree / EVIL).read_text() == "x = 1\n", "gc deleted a driver a run wrote."


def test_a_tree_gc_cannot_read_holds_no_driver_deviation(repo, tmp_path):
    tree = tmp_path / "dangling"
    write(tree, ".git", "gitdir: /nonexistent/worktrees/dangling\n")
    write(tree, EVIL, "x = 1\n")
    assert workspace_replay._holds_changes(repo, tree) is False


# --- concurrency, and a linked worktree as the checkout the caller names ---


def test_concurrent_replay_calls_agree(repo):
    commit = pin.snap(repo)
    workers = 6
    start = threading.Barrier(workers)

    def build(_):
        start.wait()
        return workspace_replay.ensure_replay(commit, repo)

    with ThreadPoolExecutor(workers) as pool:
        paths = list(pool.map(build, range(workers)))
    assert len(set(paths)) == 1, f"Callers disagreed on the replay workspace: {paths!r}."
    assert git(paths[0], "status", "--porcelain") == ""


def test_ensure_replay_from_a_linked_worktree_builds_in_the_main_checkout_from_its_data_and_plugins(repo):
    plant(repo)
    write(repo, "outputs/keep.txt", "shared\n")
    other = linked(repo, "other")
    assert not (other / "outputs").exists() and not (other / PLUGINS[0]).exists()
    commit = git(repo, "rev-parse", "HEAD").strip()
    tree = workspace_replay.ensure_replay(commit, other)
    assert tree.resolve() == repo.resolve() / "workflow" / "_shared" / "workspaces" / "replay" / commit[:12]
    assert os.readlink(tree / "outputs") == str((repo / "outputs").resolve()), "outputs was not linked from the main."
    assert (tree / PLUGINS[0]).read_text() == SCRIPTS_IGNORED[PLUGINS[0]], "A plugin of the main was not carried."
    assert not (tree / DRIVERS[0]).exists(), "A driver of the main checkout reached the replay of a commit lacking it."


def test_gc_from_a_linked_worktree_removes_the_replay_in_the_main_checkout(repo):
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    _aged(repo, commit)
    removed = workspace_replay.gc_replays(0.0, linked(repo, "other"))
    assert [path.resolve() for path in removed] == [tree.resolve()]
    assert not tree.exists()


# --- the identity of code pinned through a real clone of this repository ---


@pytest.fixture
def real_clone(tmp_path):
    """
    A throwaway clone of this repository at its HEAD, so a test pins the real srl without writing to the shared .git.

    The clone reads the source object store through alternates and checks nothing out, so a replay workspace built
    from it registers its worktree only in the clone's own .git.
    """
    clone = tmp_path / "clone"
    git(ROOT, "clone", "-q", "--shared", "--no-checkout", str(ROOT), str(clone))
    return clone


def test_a_pinned_process_reports_the_identity_of_the_tree_it_imported(real_clone):
    head = git(real_clone, "rev-parse", "HEAD").strip()
    tree = workspace_replay.ensure_replay(head, real_clone)
    done = pin.launch(
        tree,
        head,
        [sys.executable, str(tree / "workflow" / "_shared" / "scripts" / "pin.py"), "identity"],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    found = json.loads(done.stdout)
    assert found["commit"] == head and Path(found["srl_file"]).is_relative_to(tree.resolve()), found
