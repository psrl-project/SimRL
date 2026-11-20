"""merge closes a clean leaf into its direct parent."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from git_fixtures import git, write
from workspace_fixtures import head, new, where

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gitwt  # noqa: E402
import pin  # noqa: E402
import registry  # noqa: E402
import workspace  # noqa: E402
import workspace_close  # noqa: E402
import workspace_dev  # noqa: E402
import workspace_guard  # noqa: E402
import workspace_run  # noqa: E402
import workspace_store  # noqa: E402


@pytest.fixture(autouse=True)
def scratch_base(monkeypatch, tmp_path):
    """Keep every test away from the real /tmp/simrl_analysis."""
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")


def _state(repo: Path) -> tuple:
    """Return the git and registry state that a refused merge must leave byte for byte unchanged."""
    path = workspace_store.registry_path(repo)
    return (
        path.read_text() if path.exists() else None,
        git(repo, "for-each-ref", "--format=%(refname) %(objectname)", "refs/heads"),
        git(repo, "status", "--porcelain"),
    )


def _close(repo: Path, name: str, status: str = "discarded") -> None:
    """Close the entry `name` in the registry and leave its directory where it is."""
    reg = registry.closed(workspace_store.load(repo), name, status, "2026-11-19T12:00:00+00:00", head(repo))
    workspace_store.save(reg, repo)


def _commit(tree: Path, rel: str = "srl/more.py", message: str = "add more") -> str:
    write(tree, rel, "x = 1\n")
    git(tree, "add", "-A")
    git(tree, "commit", "-q", "-m", message)
    return head(tree)


def _running(repo: Path, name: str):
    return workspace_run._place_marker(repo, name, head(where(repo, name)))


# --- refusals: the git state and the registry are byte for byte unchanged ---


def test_an_unknown_name_is_refused_and_changes_nothing(repo):
    new(repo, "alpha")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="ghost"):
        workspace_close.merge("ghost", root=repo)
    assert _state(repo) == before


def test_a_closed_workspace_is_refused_and_changes_nothing(repo):
    new(repo, "alpha")
    _close(repo, "alpha")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="alpha"):
        workspace_close.merge("alpha", root=repo)
    assert _state(repo) == before


def test_a_workspace_with_a_live_child_is_refused_and_changes_nothing(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="leaf"):
        workspace_close.merge("alpha", root=repo)
    assert _state(repo) == before


def test_a_missing_directory_is_refused_and_changes_nothing(repo):
    new(repo, "alpha")
    shutil.rmtree(where(repo, "alpha"))
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="is gone"):
        workspace_close.merge("alpha", root=repo)
    assert _state(repo) == before


def test_the_wrong_branch_checked_out_is_refused_and_changes_nothing(repo):
    new(repo, "alpha")
    git(where(repo, "alpha"), "switch", "-q", "-c", "elsewhere")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="wrong commits"):
        workspace_close.merge("alpha", root=repo)
    assert _state(repo) == before


def test_an_uncommitted_change_in_the_child_is_refused_and_changes_nothing(repo):
    new(repo, "alpha")
    write(where(repo, "alpha"), "srl/__init__.py", "changed = 1\n")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="uncommitted"):
        workspace_close.merge("alpha", root=repo)
    assert _state(repo) == before


def test_an_untracked_file_in_the_child_is_refused_and_changes_nothing(repo):
    new(repo, "alpha")
    write(where(repo, "alpha"), "srl/untracked.py", "x = 1\n")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="srl/untracked.py"):
        workspace_close.merge("alpha", root=repo)
    assert _state(repo) == before


def test_a_live_run_marker_is_refused_and_changes_nothing(repo):
    new(repo, "alpha")
    marker = _running(repo, "alpha")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="running"):
        workspace_close.merge("alpha", root=repo)
    assert _state(repo) == before
    marker.unlink()


def test_a_dirty_root_blocks_a_merge_into_it_and_names_the_file(repo):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    write(repo, "srl/unsaved.py", "x = 1\n")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="srl/unsaved.py"):
        workspace_close.merge("alpha", root=repo)
    assert _state(repo) == before


def test_a_detached_root_is_refused_and_changes_nothing(repo):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    git(repo, "switch", "-q", "--detach")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="no branch"):
        workspace_close.merge("alpha", root=repo)
    assert _state(repo) == before


def test_a_dirty_dev_parent_blocks_the_merge_and_changes_nothing(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    _commit(where(repo, "beta"))
    write(where(repo, "alpha"), "srl/dirty.py", "x = 1\n")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError):
        workspace_close.merge("beta", root=repo)
    assert _state(repo) == before


def test_a_dev_parent_on_the_wrong_branch_blocks_the_merge_and_changes_nothing(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    _commit(where(repo, "beta"))
    git(where(repo, "alpha"), "switch", "-q", "-c", "elsewhere")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError):
        workspace_close.merge("beta", root=repo)
    assert _state(repo) == before


def test_a_dev_parent_moved_from_its_frozen_head_blocks_the_merge_and_changes_nothing(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    _commit(where(repo, "beta"), "srl/beta-only.py", "beta work")
    _commit(where(repo, "alpha"), "srl/alpha-only.py", "alpha work")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError):
        workspace_close.merge("beta", root=repo)
    assert _state(repo) == before


def test_a_dev_parent_running_a_command_blocks_the_merge_and_changes_nothing(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    _commit(where(repo, "beta"))
    marker = _running(repo, "alpha")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError):
        workspace_close.merge("beta", root=repo)
    assert _state(repo) == before
    marker.unlink()


# --- plan only: nothing changes, and the plan says what would happen ---


def test_without_yes_nothing_changes(repo):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    before = _state(repo)
    result = workspace_close.merge("alpha", root=repo)
    assert result.merged is False and result.commit == ""
    assert _state(repo) == before


def test_the_plan_names_the_parent_and_its_branch(repo):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    result = workspace_close.merge("alpha", root=repo)
    assert "'alpha'" in result.plan
    assert "root" in result.plan
    assert git(repo, "branch", "--show-current").strip() in result.plan


def test_the_plan_names_a_dev_parent_and_its_branch(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    _commit(where(repo, "beta"))
    result = workspace_close.merge("beta", root=repo)
    assert "'alpha'" in result.plan and "'ws/alpha'" in result.plan


def test_the_plan_states_how_far_the_parent_moved_since_the_fork(repo):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    _commit(repo, "root-only.py", "root moved once")
    result = workspace_close.merge("alpha", root=repo)
    assert "1 commit" in result.plan


def test_the_plan_lists_the_commits_to_merge_newest_first_and_the_files(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha, "srl/first.py", "first change")
    _commit(alpha, "srl/second.py", "second change")
    result = workspace_close.merge("alpha", root=repo)
    assert "srl/first.py" in result.plan and "srl/second.py" in result.plan
    assert result.plan.index("second change") < result.plan.index("first change"), result.plan


def test_the_plan_lists_the_siblings_that_stay_frozen(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    new(repo, "gamma", source="alpha")
    _commit(where(repo, "beta"))
    result = workspace_close.merge("beta", root=repo)
    assert "gamma" in result.plan


def test_the_plan_says_none_when_there_are_no_siblings(repo):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    result = workspace_close.merge("alpha", root=repo)
    assert "none" in result.plan


def test_the_plan_states_the_size_of_the_local_trace_directory(repo):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    write(pin.SCRATCH_BASE, "alpha/trace.bin", "0123456789")
    result = workspace_close.merge("alpha", root=repo)
    assert "10 bytes" in result.plan
    assert str(pin.SCRATCH_BASE / "alpha") in result.plan


# --- conflict: the probe finds it before touching the parent ---


def test_a_conflict_is_found_by_the_probe_and_touches_nothing(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/__init__.py", 'WHO = "alpha"\n')
    git(alpha, "add", "-A")
    git(alpha, "commit", "-q", "-m", "alpha edit")
    write(repo, "srl/__init__.py", 'WHO = "rootedit"\n')
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "root edit")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError) as failed:
        workspace_close.merge("alpha", root=repo, yes=True)
    message = str(failed.value)
    assert "srl/__init__.py" in message
    assert "git merge ws/alpha" in message and "merge alpha again" in message
    assert _state(repo) == before
    assert not (repo / ".git" / "MERGE_HEAD").exists()


# --- merge into root ---


def test_merge_into_root_makes_a_two_parent_commit_that_git_revert_undoes(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha)
    write(pin.SCRATCH_BASE, "alpha/trace.bin", "0123456789")
    before_tree = git(repo, "rev-parse", "HEAD^{tree}").strip()

    result = workspace_close.merge("alpha", root=repo, yes=True)

    assert result.merged is True
    head_sha = head(repo)
    assert result.commit == head_sha
    parents = git(repo, "rev-list", "--parents", "-n", "1", "HEAD").split()
    assert len(parents) == 3, f"The merge commit must have exactly two parents, got {parents!r}."
    assert git(repo, "log", "-1", "--format=%s", "HEAD").strip() == "Merge ws/alpha: why alpha"

    git(repo, "revert", "-m", "1", "--no-edit", "HEAD")
    assert git(repo, "rev-parse", "HEAD^{tree}").strip() == before_tree

    assert not alpha.exists()
    assert git(repo, "branch", "--list", "ws/alpha").strip() == ""
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "merged" and entry.closed_at and entry.result == head_sha
    assert not (pin.SCRATCH_BASE / "alpha").exists()
    assert workspace.main(["--root", str(repo), "check"]) == 0
    rows = {row["name"]: row for row in workspace_dev.describe(repo)}
    assert rows["alpha"]["status"] == "merged"


# --- merge into a dev parent ---


def test_merge_into_a_dev_parent_updates_frozen_head_notes_and_auto_block_and_keeps_a_sibling_forkable(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    new(repo, "gamma", source="alpha")
    _commit(where(repo, "beta"))

    result = workspace_close.merge("beta", root=repo, yes=True)
    assert result.merged is True

    reg = workspace_store.load(repo)
    alpha_entry = registry.get(reg, "alpha")
    assert alpha_entry.frozen_head == head(where(repo, "alpha"))
    assert alpha_entry.notes[-1].endswith("merged beta: why beta")
    assert "srl/more.py" in alpha_entry.auto

    assert workspace_guard.fork_blockers(repo, reg, alpha_entry) == []
    new(repo, "delta", source="alpha")
    assert where(repo, "delta").exists()


def test_merging_the_last_live_child_unfreezes_the_dev_parent(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    _commit(where(repo, "beta"))

    workspace_close.merge("beta", root=repo, yes=True)

    reg = workspace_store.load(repo)
    alpha_entry = registry.get(reg, "alpha")
    assert alpha_entry.frozen_head == ""
    assert registry.is_frozen(reg, "alpha") is False


def test_the_merged_branch_is_deleted_from_the_parents_directory_which_the_main_checkout_could_not_do(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    _commit(where(repo, "beta"))

    with pytest.raises(subprocess.CalledProcessError):
        git(repo, "branch", "-d", "ws/beta")

    workspace_close.merge("beta", root=repo, yes=True)
    assert git(repo, "branch", "--list", "ws/beta").strip() == ""


# --- already merged by hand ---


def test_a_child_already_merged_by_hand_closes_without_a_second_merge_commit_and_ignores_a_dirty_root(repo):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    git(repo, "merge", "-q", "--ff-only", "ws/alpha")
    write(repo, "srl/dirty.py", "x = 1\n")
    head_before = head(repo)

    result = workspace_close.merge("alpha", root=repo, yes=True)

    assert result.merged is True and result.commit == head_before
    assert head(repo) == head_before, "A second merge commit was made though the child was already merged by hand."
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "merged" and entry.result == head_before
    assert not where(repo, "alpha").exists()
    assert git(repo, "branch", "--list", "ws/alpha").strip() == ""


def test_a_fresh_child_with_no_commit_takes_the_already_merged_path_and_the_plan_says_nothing_to_merge(repo):
    new(repo, "alpha")
    write(repo, "srl/dirty.py", "x = 1\n")

    plan_only = workspace_close.merge("alpha", root=repo)
    assert "nothing to merge" in plan_only.plan

    result = workspace_close.merge("alpha", root=repo, yes=True)
    assert result.merged is True
    assert not where(repo, "alpha").exists()


def test_merge_never_half_closes_when_forked_at_left_the_parents_history(repo):
    base = head(repo)
    _commit(repo, "srl/r1.py", "root one")
    new(repo, "alpha")  # zero commits of its own, forked at "root one"
    git(repo, "reset", "-q", "--hard", base)  # the user drops "root one" from root's history
    _commit(repo, "srl/r2.py", "root two, replacing root one")
    forked = registry.get(workspace_store.load(repo), "alpha").forked_at
    assert not gitwt.is_ancestor(repo, forked, head(repo)), "The setup must really drop forked_at from history."

    before = _state(repo)
    try:
        result = workspace_close.merge("alpha", root=repo, yes=True)
    except workspace_store.WorkspaceError:
        assert _state(repo) == before, "A clean refusal must change nothing."
    else:
        assert result.merged is True
        assert git(repo, "branch", "--list", "ws/alpha").strip() == ""
        assert registry.problems(workspace_store.load(repo)) == []
        problems, _ = workspace_dev.check(repo)
        assert problems == [], problems


# --- crash windows: no step leaves the registry inconsistent, and check names the strays ---


def test_a_crash_after_the_merge_but_before_the_registry_write_is_recovered_by_a_rerun(repo, monkeypatch):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    real_save = workspace_store.save

    def boom(*args, **kwargs):
        raise OSError("disk exploded")

    monkeypatch.setattr(workspace_store, "save", boom)
    with pytest.raises(OSError, match="disk exploded"):
        workspace_close.merge("alpha", root=repo, yes=True)
    monkeypatch.setattr(workspace_store, "save", real_save)

    assert registry.problems(workspace_store.load(repo)) == []
    problems, _ = workspace_dev.check(repo)
    assert any("The head of 'alpha' is already in 'root'" in p and "merge alpha --yes" in p for p in problems), (
        problems
    )

    result = workspace_close.merge("alpha", root=repo, yes=True)
    assert result.merged is True
    assert not where(repo, "alpha").exists()


def test_a_crash_after_the_registry_write_but_before_worktree_removal_leaves_a_stray_check_names(repo, monkeypatch):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha)
    real_remove = gitwt.remove_worktree

    def boom(*args, **kwargs):
        raise gitwt.GitError("could not remove")

    monkeypatch.setattr(gitwt, "remove_worktree", boom)
    with pytest.raises(gitwt.GitError, match="could not remove"):
        workspace_close.merge("alpha", root=repo, yes=True)
    monkeypatch.setattr(gitwt, "remove_worktree", real_remove)

    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "merged"
    assert registry.problems(workspace_store.load(repo)) == []
    problems, _ = workspace_dev.check(repo)
    assert any("not registered" in p and str(alpha) in p for p in problems), problems

    real_remove(repo, alpha)
    git(repo, "branch", "-D", "ws/alpha")


def test_a_crash_after_worktree_removal_but_before_branch_deletion_leaves_a_stray_branch_check_names(
    repo, monkeypatch
):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha)
    real_delete = gitwt.delete_branch

    def boom(*args, **kwargs):
        raise gitwt.GitError("could not delete")

    monkeypatch.setattr(gitwt, "delete_branch", boom)
    with pytest.raises(gitwt.GitError, match="could not delete"):
        workspace_close.merge("alpha", root=repo, yes=True)
    monkeypatch.setattr(gitwt, "delete_branch", real_delete)

    assert not alpha.exists()
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "merged"
    assert registry.problems(workspace_store.load(repo)) == []
    problems, _ = workspace_dev.check(repo)
    assert any("ws/alpha" in p and "belongs to no registered workspace" in p for p in problems), problems

    real_delete(repo, "ws/alpha", force=True)


def test_a_crash_during_the_merge_itself_aborts_and_leaves_everything_as_it_was(repo, monkeypatch):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    before = _state(repo)

    def boom(*args, **kwargs):
        raise gitwt.GitError("boom")

    monkeypatch.setattr(gitwt, "merge_no_ff", boom)
    with pytest.raises(workspace_store.WorkspaceError, match="boom"):
        workspace_close.merge("alpha", root=repo, yes=True)

    assert _state(repo) == before
    assert not (repo / ".git" / "MERGE_HEAD").exists()
    assert registry.problems(workspace_store.load(repo)) == []


# ============================================================================
# discard: throw a leaf away
# ============================================================================

# --- refusals: the git state and the registry are byte for byte unchanged ---


def test_discard_of_an_unknown_name_is_refused_and_changes_nothing(repo):
    new(repo, "alpha")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="ghost"):
        workspace_close.discard("ghost", root=repo)
    assert _state(repo) == before


def test_discard_of_a_closed_workspace_is_refused_and_changes_nothing(repo):
    new(repo, "alpha")
    _close(repo, "alpha")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="alpha"):
        workspace_close.discard("alpha", root=repo)
    assert _state(repo) == before


def test_discard_of_a_workspace_with_a_live_child_is_refused_and_changes_nothing(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="leaf"):
        workspace_close.discard("alpha", root=repo)
    assert _state(repo) == before


def test_discard_of_a_directory_removed_outside_discard_is_refused_and_changes_nothing(repo):
    new(repo, "alpha")
    shutil.rmtree(where(repo, "alpha"))
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="is gone"):
        workspace_close.discard("alpha", root=repo)
    assert _state(repo) == before


def _symlinked(repo: Path, name: str) -> tuple[Path, Path]:
    """Move the workspace directory of `name` aside, outside the repository, and leave a symlink at its old path."""
    real = where(repo, name)
    moved = repo.parent / f"moved-{name}"
    os.rename(real, moved)
    os.symlink(moved, real)
    return real, moved


def test_discard_of_a_symlinked_workspace_directory_refuses_cleanly(repo):
    new(repo, "alpha")
    real, moved = _symlinked(repo, "alpha")
    before = _state(repo)

    with pytest.raises(workspace_store.WorkspaceError, match="symlink") as refused:
        workspace_close.discard("alpha", root=repo)
    assert "symlink" in str(refused.value) and str(real) in str(refused.value)
    assert _state(repo) == before

    with pytest.raises(workspace_store.WorkspaceError, match="symlink"):
        workspace_close.discard("alpha", root=repo, yes=True)
    assert _state(repo) == before
    assert real.is_symlink() and Path(os.readlink(real)) == moved, "The symlink itself must stay untouched."


def test_discard_with_a_live_run_marker_is_refused_and_changes_nothing(repo):
    new(repo, "alpha")
    marker = _running(repo, "alpha")
    before = _state(repo)
    with pytest.raises(workspace_store.WorkspaceError, match="running"):
        workspace_close.discard("alpha", root=repo)
    assert _state(repo) == before
    marker.unlink()


def test_a_dirty_workspace_is_not_refused_by_discard(repo):
    new(repo, "alpha")
    write(where(repo, "alpha"), "srl/untracked.py", "x = 1\n")
    before = _state(repo)
    result = workspace_close.discard("alpha", root=repo)
    assert result.discarded is False
    assert "srl/untracked.py" in result.plan
    assert _state(repo) == before
    assert where(repo, "alpha").exists(), "discard without --yes must not touch the workspace."


# --- plan only: nothing changes, and the plan says what would happen ---


def test_discard_without_yes_nothing_changes(repo):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    before = _state(repo)
    result = workspace_close.discard("alpha", root=repo)
    assert result.discarded is False and result.last == ""
    assert _state(repo) == before


def test_the_discard_plan_lists_every_uncommitted_path_uncapped(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    for n in range(12):
        write(alpha, f"srl/u{n}.py", "x = 1\n")
    result = workspace_close.discard("alpha", root=repo)
    assert all(f"srl/u{n}.py" in result.plan for n in range(12)), result.plan


def test_the_discard_plan_lists_the_commits_that_exist_only_on_this_branch(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha, "srl/first.py", "first change")
    _commit(alpha, "srl/second.py", "second change")
    result = workspace_close.discard("alpha", root=repo)
    assert "first change" in result.plan and "second change" in result.plan
    assert result.plan.index("second change") < result.plan.index("first change"), result.plan
    assert "2 commits exist only on 'ws/alpha':" in result.plan, result.plan


def test_the_discard_plan_uses_the_singular_verb_for_a_single_commit(repo):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    result = workspace_close.discard("alpha", root=repo)
    assert "1 commit exists only on 'ws/alpha':" in result.plan, result.plan


def test_the_discard_plan_says_every_commit_is_reachable_when_a_snapshot_covers_the_only_one(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha)
    pin.snap(alpha)
    result = workspace_close.discard("alpha", root=repo)
    assert "Every one of the commits above is kept reachable" in result.plan, result.plan


def test_the_discard_plan_names_which_commit_a_snapshot_covers_when_only_one_of_two_is_snapshotted(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    older = _commit(alpha, "srl/first.py", "alpha one")
    pin.snap(alpha)
    newer = _commit(alpha, "srl/second.py", "alpha two")
    result = workspace_close.discard("alpha", root=repo)
    kept = result.plan.index("kept reachable by a code snapshot")
    lost = result.plan.index("Not reachable once the branch is removed")
    assert kept < lost, result.plan
    assert f"{older[:7]} alpha one" in result.plan[kept:lost], result.plan
    assert f"{newer[:7]} alpha two" in result.plan[lost:], result.plan


def test_the_discard_plan_says_every_commit_is_reachable_when_a_later_snapshot_covers_both(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha, "srl/first.py", "alpha one")
    _commit(alpha, "srl/second.py", "alpha two")
    pin.snap(alpha)
    result = workspace_close.discard("alpha", root=repo)
    assert "Every one of the commits above is kept reachable" in result.plan, result.plan


def test_the_discard_plan_says_none_are_reachable_when_nothing_was_snapshotted(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha, "srl/first.py", "alpha one")
    _commit(alpha, "srl/second.py", "alpha two")
    result = workspace_close.discard("alpha", root=repo)
    assert "None of the commits above are kept reachable" in result.plan, result.plan


def test_the_discard_plan_names_the_cap_when_the_commit_list_is_truncated(repo, monkeypatch):
    monkeypatch.setattr(workspace_close, "_SNAPSHOT_CAP", 1)
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha, "srl/first.py", "first change")
    _commit(alpha, "srl/second.py", "second change")
    result = workspace_close.discard("alpha", root=repo)
    assert "the first 1 of 2 commits above" in result.plan, result.plan


def test_the_discard_plan_states_the_size_of_the_local_trace_directory(repo):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    write(pin.SCRATCH_BASE, "alpha/trace.bin", "0123456789")
    result = workspace_close.discard("alpha", root=repo)
    assert "10 bytes" in result.plan
    assert str(pin.SCRATCH_BASE / "alpha") in result.plan


# --- with --yes: the worktree and the branch are gone, the record closes last ---


def test_discard_removes_the_worktree_and_the_branch_and_closes_the_registry_entry(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha)
    write(pin.SCRATCH_BASE, "alpha/trace.bin", "0123456789")
    head_before = head(alpha)

    result = workspace_close.discard("alpha", root=repo, yes=True)

    assert result.discarded is True and result.last == head_before
    assert not alpha.exists()
    assert git(repo, "branch", "--list", "ws/alpha").strip() == ""
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "discarded" and entry.closed_at and entry.result == head_before
    assert not (pin.SCRATCH_BASE / "alpha").exists()
    assert workspace.main(["--root", str(repo), "check"]) == 0


def test_a_dirty_workspace_is_discarded_with_its_uncommitted_files_lost(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/untracked.py", "x = 1\n")

    plan_only = workspace_close.discard("alpha", root=repo)
    assert "srl/untracked.py" in plan_only.plan

    result = workspace_close.discard("alpha", root=repo, yes=True)
    assert result.discarded is True
    assert not alpha.exists()
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "discarded"


def test_discard_keeps_the_unmerged_commit_reachable_through_a_code_snapshot(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    commit = _commit(alpha)
    snapshot = pin.snap(alpha)
    assert snapshot == commit, "A clean working tree equal to HEAD must snapshot to HEAD itself."

    workspace_close.discard("alpha", root=repo, yes=True)

    assert git(repo, "branch", "--list", "ws/alpha").strip() == "", "The branch must be gone."
    assert git(repo, "rev-parse", f"refs/simrl/code/{snapshot}").strip() == commit
    assert git(repo, "for-each-ref", "--format=%(refname)", "refs/simrl/").strip() != ""


def test_discarding_the_last_live_child_unfreezes_the_dev_parent(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    _commit(where(repo, "beta"))

    workspace_close.discard("beta", root=repo, yes=True)

    reg = workspace_store.load(repo)
    alpha_entry = registry.get(reg, "alpha")
    assert alpha_entry.frozen_head == ""
    assert registry.is_frozen(reg, "alpha") is False


def test_discarding_one_of_several_children_keeps_the_parent_frozen_at_the_same_head(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    new(repo, "gamma", source="alpha")
    _commit(where(repo, "beta"))
    frozen_before = registry.get(workspace_store.load(repo), "alpha").frozen_head

    workspace_close.discard("beta", root=repo, yes=True)

    reg = workspace_store.load(repo)
    alpha_entry = registry.get(reg, "alpha")
    assert alpha_entry.frozen_head == frozen_before
    assert registry.is_frozen(reg, "alpha") is True


# --- discard names the branch's own tip, not whatever happens to be checked out ---


@pytest.mark.parametrize("mode", ["other-branch", "detached"])
def test_discard_names_the_branchs_own_tip_when_something_else_is_checked_out(repo, mode):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    forked = registry.get(workspace_store.load(repo), "alpha").forked_at
    own1 = _commit(alpha, "srl/own1.py", "own work one")
    own2 = _commit(alpha, "srl/own2.py", "own work two")
    if mode == "other-branch":
        git(alpha, "checkout", "-q", "-b", "side", forked)
    else:
        git(alpha, "checkout", "-q", "--detach", forked)
    _commit(alpha, "srl/side.py", "side work")

    plan_only = workspace_close.discard("alpha", root=repo)
    assert own1[:7] in plan_only.plan and own2[:7] in plan_only.plan, plan_only.plan
    assert "side work" not in plan_only.plan, plan_only.plan

    result = workspace_close.discard("alpha", root=repo, yes=True)

    assert result.discarded is True and result.last == own2
    reachable = git(repo, "log", "--all", "--format=%H").split()
    assert own1 not in reachable and own2 not in reachable, "ws/alpha's own commits must really be gone."
    if mode == "other-branch":
        side = git(repo, "rev-parse", "side").strip()
        assert side in reachable, "git must never destroy a ref discard does not own."


# --- crash windows: the registry is written last, so a crash leaves strays check names ---


def test_a_discard_crash_on_remove_worktree_leaves_the_entry_active_and_a_rerun_finishes(repo, monkeypatch):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha)
    real_remove = gitwt.remove_worktree

    def boom(*args, **kwargs):
        raise gitwt.GitError("could not remove")

    monkeypatch.setattr(gitwt, "remove_worktree", boom)
    with pytest.raises(gitwt.GitError, match="could not remove"):
        workspace_close.discard("alpha", root=repo, yes=True)
    monkeypatch.setattr(gitwt, "remove_worktree", real_remove)

    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "active"
    assert alpha.exists()

    result = workspace_close.discard("alpha", root=repo, yes=True)
    assert result.discarded is True
    assert not alpha.exists()


def test_a_discard_crash_after_worktree_removal_but_before_branch_deletion_lets_a_rerun_finish(repo, monkeypatch):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha)
    head_before = head(alpha)
    real_delete = gitwt.delete_branch

    def boom(*args, **kwargs):
        raise gitwt.GitError("could not delete")

    monkeypatch.setattr(gitwt, "delete_branch", boom)
    with pytest.raises(gitwt.GitError, match="could not delete"):
        workspace_close.discard("alpha", root=repo, yes=True)
    monkeypatch.setattr(gitwt, "delete_branch", real_delete)

    assert not alpha.exists()
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "active"
    assert registry.problems(workspace_store.load(repo)) == []
    problems, _ = workspace_dev.check(repo)
    assert any("directory of 'alpha' is missing" in p for p in problems), problems

    result = workspace_close.discard("alpha", root=repo, yes=True)
    assert result.discarded is True and result.last == head_before
    assert git(repo, "branch", "--list", "ws/alpha").strip() == ""
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "discarded" and entry.result == head_before


def test_a_discard_crash_after_both_removals_but_before_the_registry_write_lets_a_rerun_finish(repo, monkeypatch):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha)
    head_before = head(alpha)
    real_save = workspace_store.save

    def boom(*args, **kwargs):
        raise OSError("disk exploded")

    monkeypatch.setattr(workspace_store, "save", boom)
    with pytest.raises(OSError, match="disk exploded"):
        workspace_close.discard("alpha", root=repo, yes=True)
    monkeypatch.setattr(workspace_store, "save", real_save)

    assert not alpha.exists()
    assert git(repo, "branch", "--list", "ws/alpha").strip() == ""
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "active"
    assert registry.problems(workspace_store.load(repo)) == []
    problems, _ = workspace_dev.check(repo)
    assert any("directory of 'alpha' is missing" in p for p in problems), problems

    marker = workspace_close._discard_marker_path(repo, "alpha")
    assert marker.exists(), "A marker with the true last sha must survive this crash."
    assert json.loads(marker.read_text())["last"] == head_before

    result = workspace_close.discard("alpha", root=repo, yes=True)
    assert result.discarded is True and result.last == head_before
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "discarded" and entry.closed_at and entry.result == head_before, (
        "A rerun must record the true last sha from the marker, not fall back to forked_at."
    )
    assert not marker.exists(), "The marker must be cleared once the rerun closes the entry."


def test_a_successful_discard_with_no_crash_leaves_no_marker_behind(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha)

    result = workspace_close.discard("alpha", root=repo, yes=True)

    assert result.discarded is True
    assert not workspace_close._discard_marker_path(repo, "alpha").exists()


def test_a_discard_crash_before_the_marker_is_written_falls_back_to_the_existing_chain_on_rerun(repo, monkeypatch):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha)
    head_before = head(alpha)
    real_write = workspace_close._write_discard_marker

    def boom(*args, **kwargs):
        raise OSError("disk exploded")

    monkeypatch.setattr(workspace_close, "_write_discard_marker", boom)
    with pytest.raises(OSError, match="disk exploded"):
        workspace_close.discard("alpha", root=repo, yes=True)
    monkeypatch.setattr(workspace_close, "_write_discard_marker", real_write)

    assert alpha.exists(), "Nothing destructive must run before the marker is written."
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "active"
    assert not workspace_close._discard_marker_path(repo, "alpha").exists()

    result = workspace_close.discard("alpha", root=repo, yes=True)
    assert result.discarded is True and result.last == head_before


def test_a_discard_crash_then_an_invalid_json_marker_raises_instead_of_silently_falling_back(repo, monkeypatch):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha)
    head_before = head(alpha)
    real_save = workspace_store.save

    def boom(*args, **kwargs):
        raise OSError("disk exploded")

    monkeypatch.setattr(workspace_store, "save", boom)
    with pytest.raises(OSError, match="disk exploded"):
        workspace_close.discard("alpha", root=repo, yes=True)
    monkeypatch.setattr(workspace_store, "save", real_save)

    marker = workspace_close._discard_marker_path(repo, "alpha")
    assert marker.exists()
    assert json.loads(marker.read_text())["last"] == head_before

    marker.write_text("{not valid json!!")

    with pytest.raises(workspace_store.WorkspaceError, match=re.escape(str(marker))):
        workspace_close.discard("alpha", root=repo, yes=True)

    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "active"
    assert registry.problems(workspace_store.load(repo)) == []


def test_a_discard_crash_then_a_marker_with_a_non_string_last_raises_cleanly(repo, monkeypatch):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha)
    real_save = workspace_store.save

    def boom(*args, **kwargs):
        raise OSError("disk exploded")

    monkeypatch.setattr(workspace_store, "save", boom)
    with pytest.raises(OSError, match="disk exploded"):
        workspace_close.discard("alpha", root=repo, yes=True)
    monkeypatch.setattr(workspace_store, "save", real_save)

    marker = workspace_close._discard_marker_path(repo, "alpha")
    marker.write_text(json.dumps({"last": 123}))

    with pytest.raises(workspace_store.WorkspaceError):
        workspace_close.discard("alpha", root=repo, yes=True)

    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "active"


def test_a_discard_crash_then_a_marker_that_is_a_json_array_raises_the_same_way(repo, monkeypatch):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha)
    real_save = workspace_store.save

    def boom(*args, **kwargs):
        raise OSError("disk exploded")

    monkeypatch.setattr(workspace_store, "save", boom)
    with pytest.raises(OSError, match="disk exploded"):
        workspace_close.discard("alpha", root=repo, yes=True)
    monkeypatch.setattr(workspace_store, "save", real_save)

    marker = workspace_close._discard_marker_path(repo, "alpha")
    marker.write_text(json.dumps(["not", "a", "dict"]))

    with pytest.raises(workspace_store.WorkspaceError, match=re.escape(str(marker))):
        workspace_close.discard("alpha", root=repo, yes=True)

    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "active"
    assert registry.problems(workspace_store.load(repo)) == []


def test_fixing_a_corrupt_marker_by_hand_lets_the_rerun_succeed(repo, monkeypatch):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    _commit(alpha)
    head_before = head(alpha)
    real_save = workspace_store.save

    def boom(*args, **kwargs):
        raise OSError("disk exploded")

    monkeypatch.setattr(workspace_store, "save", boom)
    with pytest.raises(OSError, match="disk exploded"):
        workspace_close.discard("alpha", root=repo, yes=True)
    monkeypatch.setattr(workspace_store, "save", real_save)

    marker = workspace_close._discard_marker_path(repo, "alpha")
    marker.write_text("{not valid json!!")
    with pytest.raises(workspace_store.WorkspaceError):
        workspace_close.discard("alpha", root=repo, yes=True)

    marker.write_text(json.dumps({"last": head_before}))

    result = workspace_close.discard("alpha", root=repo, yes=True)
    assert result.discarded is True and result.last == head_before
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "discarded" and entry.result == head_before
    assert not marker.exists()


def test_read_discard_marker_returns_none_for_a_name_with_no_marker_ever_written(repo):
    name = "nonexistent-name-with-no-marker-ever-written"
    assert workspace_close._read_discard_marker(repo, name) is None
