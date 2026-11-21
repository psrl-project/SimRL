"""What may be done to a dev workspace, and where an agent working in one may write."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from git_fixtures import git, index_state, stale_stat, write
from workspace_fixtures import head, new, where

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from workspace import close as workspace_close  # noqa: E402
from workspace import dev as workspace_dev  # noqa: E402
from workspace import guard as workspace_guard  # noqa: E402
from workspace import registry  # noqa: E402
from workspace import run as workspace_run  # noqa: E402
from workspace import store as workspace_store  # noqa: E402


def _entry(repo, name):
    return registry.get(workspace_store.load(repo), name)


def _fork(repo, name):
    return workspace_guard.fork_blockers(repo, workspace_store.load(repo), _entry(repo, name))


def _merge(repo, name, **kwargs):
    return workspace_guard.merge_blockers(repo, workspace_store.load(repo), _entry(repo, name), **kwargs)


def _commit(tree, rel="srl/more.py"):
    write(tree, rel, "x = 1\n")
    git(tree, "add", rel)
    git(tree, "commit", "-q", "-m", f"add {rel}")


def _running(repo, name):
    """Place the marker of a command that runs now in `name`, and return its path."""
    return workspace_run._place_marker(repo, name, head(where(repo, name)))


def _dead_marker(repo, name):
    runs = workspace_run.runs_dir(repo)
    runs.mkdir(parents=True, exist_ok=True)
    gone = subprocess.Popen(["true"])
    gone.wait()
    stamp = {"pid": gone.pid, "host": socket.gethostname(), "commit": "c", "started": "2026-11-19T00:00:00+00:00"}
    (runs / f"{name}.{gone.pid}.dead.json").write_text(json.dumps(stamp))


def _close(repo, name, status="discarded"):
    """Close the entry `name` in the registry and leave its directory where it is."""
    reg = registry.closed(workspace_store.load(repo), name, status, "2026-11-19T12:00:00+00:00", head(repo))
    workspace_store.save(reg, repo)


def _symlinked(repo, name):
    """Move the workspace directory of `name` aside, outside the repository, and leave a symlink at its old path."""
    real = where(repo, name)
    moved = repo.parent / f"moved-{name}"
    os.rename(real, moved)
    os.symlink(moved, real)
    return real, moved


# --- fork_blockers: the four reasons a child cannot be forked, worded as workspace_dev._fork_source words them ---


def test_a_clean_leaf_on_its_branch_has_no_fork_blocker(repo):
    new(repo, "alpha")
    assert _fork(repo, "alpha") == []


def test_a_parent_at_its_frozen_head_has_no_fork_blocker(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    assert _entry(repo, "alpha").frozen_head and _fork(repo, "alpha") == []


def test_a_missing_directory_is_the_one_fork_blocker(repo):
    new(repo, "alpha")
    shutil.rmtree(where(repo, "alpha"))
    assert _fork(repo, "alpha") == [f"The directory of 'alpha' is gone: {where(repo, 'alpha')}. Run check."]


def test_a_directory_that_is_not_a_worktree_is_a_missing_directory(repo):
    new(repo, "alpha")
    (where(repo, "alpha") / ".git").unlink()
    (reason,) = _fork(repo, "alpha")
    assert "is gone" in reason


def test_a_symlinked_workspace_directory_is_the_one_fork_blocker(repo):
    new(repo, "alpha")
    real, _moved = _symlinked(repo, "alpha")
    (reason,) = _fork(repo, "alpha")
    assert "symlink" in reason and str(real) in reason, reason


@pytest.mark.parametrize(
    ("switch", "named"),
    [(("switch", "-q", "-c", "elsewhere"), "'elsewhere'"), (("switch", "-q", "--detach"), "no branch")],
    ids=["other-branch", "detached-head"],
)
def test_another_branch_checked_out_names_both_branches(repo, switch, named):
    new(repo, "alpha")
    git(where(repo, "alpha"), *switch)
    (reason,) = _fork(repo, "alpha")
    assert named in reason and "'ws/alpha'" in reason and "wrong commits" in reason, reason


def test_uncommitted_changes_are_named_up_to_five_files(repo):
    new(repo, "alpha")
    for index in range(7):
        write(where(repo, "alpha"), f"srl/dirty{index}.py", "x = 1\n")
    (reason,) = _fork(repo, "alpha")
    assert all(f"srl/dirty{index}.py" in reason for index in range(5)), reason
    assert "srl/dirty5.py" not in reason and "srl/dirty6.py" not in reason, reason
    assert "a child would not get them" in reason


def test_a_head_moved_from_the_frozen_head_is_a_fork_blocker(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    frozen = _entry(repo, "alpha").frozen_head
    _commit(where(repo, "alpha"))
    assert _fork(repo, "alpha") == [f"The workspace 'alpha' moved from its frozen head {frozen[:12]}. Run check."]


def test_a_workspace_without_a_frozen_head_may_have_moved(repo):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    assert _fork(repo, "alpha") == []


def test_independent_fork_blockers_are_all_listed(repo):
    new(repo, "alpha")
    write(where(repo, "alpha"), "srl/dirty.py", "x = 1\n")
    git(where(repo, "alpha"), "switch", "-q", "-c", "elsewhere")
    assert len(_fork(repo, "alpha")) == 2


@pytest.mark.parametrize("case", ["gone", "branch", "dirty", "frozen"])
def test_fork_blockers_are_the_messages_the_fork_source_raises(repo, case):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    tree = where(repo, "alpha")
    if case == "gone":
        shutil.rmtree(tree)
    elif case == "branch":
        git(tree, "switch", "-q", "-c", "elsewhere")
    elif case == "dirty":
        write(tree, "srl/dirty.py", "x = 1\n")
    else:
        _commit(tree)
    (reason,) = _fork(repo, "alpha")
    with pytest.raises(workspace_store.WorkspaceError) as refused:
        workspace_dev._fork_source(workspace_store.load(repo), repo, "alpha")
    assert str(refused.value) == reason


def test_fork_blockers_reads_the_workspaces_index_without_refreshing_it(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")

    before = index_state(tree)
    assert _fork(repo, "alpha") == []
    assert index_state(tree) == before, "fork_blockers of a clean workspace rewrote its index."

    write(tree, "srl/dirty.py", "x = 1\n")
    before = index_state(tree)
    assert len(_fork(repo, "alpha")) == 1
    assert index_state(tree) == before, "fork_blockers of a dirty workspace rewrote its index."
    (tree / "srl" / "dirty.py").unlink()

    stale_stat(tree / "srl" / "__init__.py")
    before = index_state(tree)
    time.sleep(0.05)
    assert _fork(repo, "alpha") == []
    assert index_state(tree) == before, "fork_blockers rewrote the index to refresh its stat data."
    git(tree, "status", "--porcelain")
    assert index_state(tree) != before, "The setup left the stat data fresh, so the check above proves nothing."


# --- merge_blockers: child checks ---


def test_a_healthy_leaf_under_a_clean_root_has_no_merge_blocker(repo):
    new(repo, "alpha")
    assert _merge(repo, "alpha") == []


def test_a_live_child_blocks_the_merge_of_its_parent_and_is_named(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    new(repo, "gamma", source="alpha")
    (reason,) = _merge(repo, "alpha", check_parent=False)
    assert "beta" in reason and "gamma" in reason, reason


def test_a_closed_child_does_not_block_its_parent(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    _close(repo, "beta")
    assert _merge(repo, "alpha") == []


def test_a_missing_directory_blocks_the_merge(repo):
    new(repo, "alpha")
    shutil.rmtree(where(repo, "alpha"))
    (reason,) = _merge(repo, "alpha")
    assert "is gone" in reason and str(where(repo, "alpha")) in reason


def test_a_symlinked_workspace_directory_is_the_one_merge_blocker(repo):
    new(repo, "alpha")
    real, _moved = _symlinked(repo, "alpha")
    (reason,) = _merge(repo, "alpha")
    assert "symlink" in reason and str(real) in reason, reason


def test_a_symlinked_workspace_blocks_merge_before_any_git_state_changes(repo):
    new(repo, "alpha")
    _commit(where(repo, "alpha"))
    _symlinked(repo, "alpha")
    before_head = git(repo, "rev-parse", "HEAD").strip()
    before_registry = workspace_store.registry_path(repo).read_text()
    with pytest.raises(workspace_store.WorkspaceError, match="symlink"):
        workspace_close.merge("alpha", root=repo, yes=True)
    assert git(repo, "rev-parse", "HEAD").strip() == before_head, "A refused merge must not make a merge commit."
    assert workspace_store.registry_path(repo).read_text() == before_registry
    assert not (repo / ".git" / "MERGE_HEAD").exists()


def test_the_wrong_branch_blocks_the_merge_and_names_both(repo):
    new(repo, "alpha")
    git(where(repo, "alpha"), "switch", "-q", "-c", "elsewhere")
    (reason,) = _merge(repo, "alpha")
    assert "'elsewhere'" in reason and "'ws/alpha'" in reason, reason


def test_an_untracked_file_blocks_the_merge_and_is_named(repo):
    new(repo, "alpha")
    write(where(repo, "alpha"), "srl/untracked.py", "x = 1\n")
    (reason,) = _merge(repo, "alpha")
    assert "srl/untracked.py" in reason and "uncommitted" in reason, reason


def test_a_staged_and_a_modified_file_block_the_merge(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    write(tree, "srl/__init__.py", "changed = 1\n")
    assert len(_merge(repo, "alpha")) == 1
    git(tree, "add", "srl/__init__.py")
    assert len(_merge(repo, "alpha")) == 1


def test_uncommitted_files_of_the_merged_workspace_are_named_up_to_five(repo):
    new(repo, "alpha")
    for index in range(7):
        write(where(repo, "alpha"), f"srl/dirty{index}.py", "x = 1\n")
    (reason,) = _merge(repo, "alpha")
    assert all(f"srl/dirty{index}.py" in reason for index in range(5)), reason
    assert "srl/dirty5.py" not in reason and "srl/dirty6.py" not in reason, reason


def test_a_live_run_marker_blocks_the_merge(repo):
    new(repo, "alpha")
    marker = _running(repo, "alpha")
    (reason,) = _merge(repo, "alpha")
    assert "running" in reason and str(os.getpid()) in reason, reason
    marker.unlink()
    assert _merge(repo, "alpha") == []


def test_the_marker_of_a_dead_process_and_of_another_workspace_do_not_block(repo):
    new(repo, "alpha")
    new(repo, "beta")
    _dead_marker(repo, "alpha")
    _running(repo, "beta")
    assert _merge(repo, "alpha") == []


def test_merge_blockers_reads_the_workspaces_index_without_refreshing_it(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")

    before = index_state(tree)
    assert _merge(repo, "alpha", check_parent=False) == []
    assert index_state(tree) == before, "merge_blockers of a clean workspace rewrote its index."

    write(tree, "srl/dirty.py", "x = 1\n")
    before = index_state(tree)
    assert len(_merge(repo, "alpha", check_parent=False)) == 1
    assert index_state(tree) == before, "merge_blockers of a dirty workspace rewrote its index."
    (tree / "srl" / "dirty.py").unlink()

    stale_stat(tree / "srl" / "__init__.py")
    before = index_state(tree)
    time.sleep(0.05)
    assert _merge(repo, "alpha", check_parent=False) == []
    assert index_state(tree) == before, "merge_blockers rewrote the index to refresh its stat data."
    git(tree, "status", "--porcelain")
    assert index_state(tree) != before, "The setup left the stat data fresh, so the check above proves nothing."


# --- merge_blockers: parent checks ---


def test_a_detached_root_blocks_a_merge_into_it(repo):
    new(repo, "alpha")
    git(repo, "switch", "-q", "--detach")
    (reason,) = _merge(repo, "alpha")
    assert "no branch" in reason and "root" in reason, reason
    assert _merge(repo, "alpha", check_parent=False) == []


def test_a_root_with_an_uncommitted_change_blocks_a_merge_into_it(repo):
    new(repo, "alpha")
    write(repo, "srl/unsaved.py", "x = 1\n")
    (reason,) = _merge(repo, "alpha")
    assert "srl/unsaved.py" in reason and "clean root" in reason, reason
    assert _merge(repo, "alpha", check_parent=False) == []


def test_a_modified_tracked_file_of_root_blocks_a_merge_into_it(repo):
    new(repo, "alpha")
    write(repo, "srl/__init__.py", "changed = 1\n")
    (reason,) = _merge(repo, "alpha")
    assert "srl/__init__.py" in reason and "clean root" in reason, reason


def test_the_files_of_a_dirty_root_are_named_up_to_five(repo):
    new(repo, "alpha")
    for index in range(7):
        write(repo, f"srl/unsaved{index}.py", "x = 1\n")
    (reason,) = _merge(repo, "alpha")
    assert all(f"srl/unsaved{index}.py" in reason for index in range(5)), reason
    assert "srl/unsaved5.py" not in reason and "srl/unsaved6.py" not in reason, reason


def test_child_and_parent_blockers_are_listed_together(repo):
    new(repo, "alpha")
    write(repo, "srl/unsaved.py", "x = 1\n")
    write(where(repo, "alpha"), "srl/dirty.py", "x = 1\n")
    child, parent = _merge(repo, "alpha")
    assert "srl/dirty.py" in child and "srl/unsaved.py" in parent
    assert _merge(repo, "alpha", check_parent=False) == [child]


def test_a_healthy_leaf_under_a_healthy_dev_parent_has_no_merge_blocker(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    assert _merge(repo, "beta") == []


def test_a_dev_parent_ignores_a_dirty_root(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    write(repo, "srl/unsaved.py", "x = 1\n")
    assert _merge(repo, "beta") == []


def test_a_dev_parent_with_a_missing_directory_blocks_the_merge(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    shutil.rmtree(where(repo, "alpha"))
    (reason,) = _merge(repo, "beta")
    assert "'alpha'" in reason and "is gone" in reason, reason
    assert _merge(repo, "beta", check_parent=False) == []


def test_a_dev_parent_on_the_wrong_branch_blocks_the_merge(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    git(where(repo, "alpha"), "switch", "-q", "-c", "elsewhere")
    (reason,) = _merge(repo, "beta")
    assert "'alpha'" in reason and "'elsewhere'" in reason and "'ws/alpha'" in reason, reason


def test_a_dev_parent_with_an_uncommitted_change_blocks_the_merge(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    write(where(repo, "alpha"), "srl/dirty.py", "x = 1\n")
    (reason,) = _merge(repo, "beta")
    assert "'alpha'" in reason and "srl/dirty.py" in reason, reason


def test_a_dev_parent_that_moved_from_its_frozen_head_blocks_the_merge(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    frozen = _entry(repo, "alpha").frozen_head
    _commit(where(repo, "alpha"))
    (reason,) = _merge(repo, "beta")
    assert "'alpha'" in reason and frozen[:12] in reason, reason


def test_a_live_run_marker_in_the_dev_parent_blocks_the_merge(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    _running(repo, "alpha")
    (reason,) = _merge(repo, "beta")
    assert "'alpha'" in reason and "running" in reason, reason


# --- allows: which workspace the agent is in ---


def _allows(repo, cwd, *paths):
    return workspace_guard.allows(Path(cwd), list(paths), repo)


def test_a_relative_path_under_the_workspace_is_allowed(repo):
    new(repo, "alpha")
    assert _allows(repo, where(repo, "alpha"), "srl/new.py") == []


def test_an_absolute_path_inside_the_workspace_is_allowed(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    assert _allows(repo, tree, tree / "srl" / "__init__.py", str(tree / "notes.md")) == []


def test_a_path_whose_directories_do_not_exist_yet_is_allowed(repo):
    new(repo, "alpha")
    assert _allows(repo, where(repo, "alpha"), "a/b/c/new.py") == []


def test_a_subdirectory_of_the_workspace_as_cwd_is_allowed(repo):
    new(repo, "alpha")
    sub = where(repo, "alpha") / "srl"
    assert _allows(repo, sub, "x.py", "../tests/y.py") == []


def test_a_path_with_a_trailing_slash_or_a_detour_is_allowed(repo):
    new(repo, "alpha")
    assert _allows(repo, where(repo, "alpha"), "srl/", "srl/../srl/x.py", "./y.py") == []


def test_a_cwd_with_a_trailing_slash_or_a_detour_is_the_same_workspace(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    assert _allows(repo, f"{tree}/", "x.py") == []
    assert _allows(repo, tree / "srl" / "..", "x.py") == []


def test_a_symlink_that_stays_inside_the_workspace_is_allowed(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    (tree / "short").symlink_to(tree / "srl")
    assert _allows(repo, tree, "short/new.py") == []


def test_a_cwd_that_is_a_symlink_into_the_workspace_counts_as_that_workspace(repo, tmp_path):
    new(repo, "alpha")
    hop = tmp_path / "hop"
    hop.symlink_to(where(repo, "alpha") / "srl")
    assert _allows(repo, hop, "x.py") == []
    assert _allows(repo, hop, "../x.py") == []
    assert len(_allows(repo, hop, "../../x.py")) == 1


def test_a_cwd_that_is_root_allows_nothing(repo):
    new(repo, "alpha")
    (reason,) = _allows(repo, repo, "srl/x.py")
    assert "main checkout" in reason, reason
    assert _allows(repo, repo, str(where(repo, "alpha") / "x.py")) == [reason]


def test_a_directory_of_root_allows_nothing(repo):
    new(repo, "alpha")
    assert len(_allows(repo, repo / "srl", "x.py")) == 1
    assert len(_allows(repo, workspace_store.workspaces_dir(repo), "alpha/x.py")) == 1


def test_a_directory_in_the_main_checkout_is_refused_without_mentioning_a_replay(repo):
    reasons = workspace_guard.allows(repo, [repo / "srl" / "__init__.py"], root=repo)
    assert reasons
    assert not any("replay" in reason for reason in reasons)


def test_a_cwd_outside_every_workspace_allows_nothing(repo, tmp_path):
    new(repo, "alpha")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (reason,) = _allows(repo, elsewhere, "x.py")
    assert "no live dev workspace" in reason and "main checkout" not in reason, reason


def test_a_plain_directory_beside_the_workspaces_allows_nothing(repo):
    new(repo, "alpha")
    plain = workspace_store.workspaces_dir(repo) / "alpha-extra"
    plain.mkdir()
    (reason,) = _allows(repo, plain, "x.py")
    assert "no live dev workspace" in reason and "main checkout" not in reason, reason


def test_a_cwd_that_does_not_exist_and_is_in_no_workspace_allows_nothing(repo):
    new(repo, "alpha")
    assert len(_allows(repo, where(repo, "nobody") / "deeper", "x.py")) == 1


def test_a_cwd_that_reaches_root_through_a_link_in_the_workspace_allows_nothing(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    (tree / "back").symlink_to(repo)
    (reason,) = _allows(repo, tree / "back", "srl/x.py")
    assert "main checkout" in reason, reason


def test_a_closed_workspace_allows_nothing(repo):
    new(repo, "alpha")
    _close(repo, "alpha", "merged")
    (reason,) = _allows(repo, where(repo, "alpha"), "x.py")
    assert "merged" in reason and "'alpha'" in reason, reason


def test_a_workspace_with_a_live_child_allows_nothing_and_names_the_child(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    (reason,) = _allows(repo, where(repo, "alpha"), "x.py")
    assert "beta" in reason, reason
    assert _allows(repo, where(repo, "beta"), "x.py") == []


def test_a_workspace_whose_child_closed_is_a_leaf_again(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    _close(repo, "beta")
    assert _allows(repo, where(repo, "alpha"), "x.py") == []


def test_a_live_run_marker_makes_every_write_refused(repo):
    new(repo, "alpha")
    marker = _running(repo, "alpha")
    (reason,) = _allows(repo, where(repo, "alpha"), "x.py", "y.py")
    assert "running" in reason, reason
    marker.unlink()
    assert _allows(repo, where(repo, "alpha"), "x.py", "y.py") == []


def test_a_dead_marker_and_the_marker_of_another_workspace_allow_the_write(repo):
    new(repo, "alpha")
    new(repo, "beta")
    _dead_marker(repo, "alpha")
    _running(repo, "beta")
    assert _allows(repo, where(repo, "alpha"), "x.py") == []


def test_a_workspace_whose_path_is_a_link_to_root_allows_nothing(repo, tmp_path):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    shutil.rmtree(tree)
    tree.symlink_to(repo)
    assert len(_allows(repo, tree, "srl/x.py")) == 1


# --- allows: where the agent may write ---


def test_an_absolute_path_elsewhere_is_refused_and_named(repo, tmp_path):
    new(repo, "alpha")
    other = tmp_path / "elsewhere" / "x.py"
    (reason,) = _allows(repo, where(repo, "alpha"), other)
    assert str(other) in reason and "outside" in reason, reason


def test_a_dot_dot_escape_is_refused(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    assert len(_allows(repo, tree, "../escape.py")) == 1
    assert len(_allows(repo, tree, "srl/../../escape.py")) == 1
    assert len(_allows(repo, tree, "missing/../../escape.py")) == 1
    assert len(_allows(repo, tree, "../../../../../../../../../../tmp/escape.py")) == 1


def test_a_sibling_workspace_is_refused(repo):
    new(repo, "alpha")
    new(repo, "beta")
    assert len(_allows(repo, where(repo, "alpha"), "../beta/x.py", where(repo, "beta") / "x.py")) == 2


def test_a_sibling_whose_name_starts_with_the_workspace_name_is_refused(repo):
    new(repo, "alpha")
    new(repo, "alpha2")
    assert len(_allows(repo, where(repo, "alpha"), "../alpha2/x.py")) == 1
    assert _allows(repo, where(repo, "alpha2"), "x.py") == []
    assert len(_allows(repo, where(repo, "alpha2"), "../alpha/x.py")) == 1


def test_a_path_in_root_is_refused(repo):
    new(repo, "alpha")
    assert len(_allows(repo, where(repo, "alpha"), repo / "srl" / "x.py")) == 1


def test_a_write_through_the_outputs_link_is_refused(repo):
    write(repo, "outputs/keep.txt", "shared\n")
    new(repo, "alpha")
    tree = where(repo, "alpha")
    assert (tree / "outputs").is_symlink(), "The fixture did not link outputs."
    (reason,) = _allows(repo, tree, "outputs/x.txt")
    assert "outputs/x.txt" in reason and str((repo / "outputs").resolve()) in reason, reason
    assert len(_allows(repo, tree, "outputs/keep.txt", "outputs/new/deeper.txt", "outputs")) == 3


def test_a_link_to_outside_is_refused_for_a_path_that_does_not_exist_yet(repo, tmp_path):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    outside = tmp_path / "outside"
    outside.mkdir()
    (tree / "ext").symlink_to(outside)
    (tree / "dangling").symlink_to(tmp_path / "not-yet")
    assert len(_allows(repo, tree, "ext/new/file.py", "dangling", "dangling/x")) == 3


def test_a_path_that_goes_through_a_link_and_dot_dot_is_judged_where_it_lands(repo, tmp_path):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    outside = tmp_path / "outside" / "deep"
    outside.mkdir(parents=True)
    (tree / "ext").symlink_to(outside)
    assert len(_allows(repo, tree, "ext/../x.py")) == 1


def test_a_lexical_escape_through_a_shallow_symlink_is_refused(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    (tree / "a" / "b").mkdir(parents=True)
    (tree / "link_deep").symlink_to(tree / "a" / "b")
    # link_deep resolves to a/b, so following the link and popping twice lands back inside tree.
    assert (tree / "link_deep" / ".." / "..").resolve() == tree
    (reason,) = _allows(repo, tree, "link_deep/../../x")
    assert "link_deep/../../x" in reason, reason


def test_a_lexical_and_physical_safe_dot_dot_is_allowed(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    (tree / "a").mkdir()
    (tree / "b").mkdir()
    assert _allows(repo, tree, "a/../b") == []


def test_a_hard_link_inside_the_workspace_to_a_file_outside_it_is_refused(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    outside = tree.parent / "outside_target.txt"
    outside.write_text("shared\n")
    os.link(outside, tree / "linked.txt")
    (reason,) = _allows(repo, tree, "linked.txt")
    assert "linked.txt" in reason and "hard link" in reason, reason


def test_a_hard_link_whose_other_name_is_also_inside_the_workspace_is_allowed(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    (tree / "a.txt").write_text("shared\n")
    os.link(tree / "a.txt", tree / "b.txt")
    assert os.stat(tree / "a.txt").st_nlink == 2
    assert _allows(repo, tree, "a.txt") == []
    assert _allows(repo, tree, "b.txt") == []


def test_a_normal_file_with_one_link_is_still_allowed(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    assert os.stat(tree / "srl" / "__init__.py").st_nlink == 1
    assert _allows(repo, tree, "srl/__init__.py") == []


def test_a_path_that_cannot_be_resolved_is_refused_and_the_others_are_still_judged(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    (tree / "loop").symlink_to("loop")
    reasons = _allows(repo, tree, "loop/x.py", "fine.py", "bad\0name.py", "../out.py")
    assert len(reasons) == 3
    assert "loop/x.py" in reasons[0] and "cannot be resolved" in reasons[0], reasons
    assert "cannot be resolved" in reasons[1] and "outside" in reasons[2], reasons


def test_a_cwd_that_cannot_be_resolved_allows_nothing(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    (tree / "loop").symlink_to("loop")
    (reason,) = _allows(repo, tree / "loop", "x.py")
    assert "cannot be resolved" in reason, reason


@pytest.mark.parametrize("rel", [".git", ".git/config", ".git/hooks/pre-commit", ".git/new/deeper"])
def test_the_git_link_of_the_workspace_and_what_is_under_it_are_refused(repo, rel):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    (reason,) = _allows(repo, tree, rel)
    assert rel in reason and ".git" in reason, reason
    assert len(_allows(repo, tree, tree / rel)) == 1


def test_a_link_to_the_git_link_is_refused(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    (tree / "g").symlink_to(tree / ".git")
    assert len(_allows(repo, tree, "g")) == 1


def test_a_name_that_only_starts_like_the_git_link_is_allowed(repo):
    new(repo, "alpha")
    assert _allows(repo, where(repo, "alpha"), ".gitignore", ".github/x.yml", ".gitx") == []


def test_several_paths_give_one_list_and_each_reason_names_its_path(repo, tmp_path):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    reasons = _allows(repo, tree, "ok.py", "../bad1.py", "also/ok.py", ".git/config", tmp_path / "bad3.py")
    assert len(reasons) == 3
    assert "../bad1.py" in reasons[0] and ".git/config" in reasons[1] and "bad3.py" in reasons[2], reasons


def test_no_path_means_only_the_state_of_the_workspace_is_judged(repo):
    new(repo, "alpha")
    assert _allows(repo, where(repo, "alpha")) == []
    _running(repo, "alpha")
    assert len(_allows(repo, where(repo, "alpha"))) == 1


def _listing(*roots):
    seen = {}
    for base in roots:
        for path in [base, *base.rglob("*")]:
            stat = path.lstat()
            seen[str(path)] = (stat.st_mtime_ns, stat.st_size)
    return seen


def test_allows_writes_nothing_not_even_a_missing_directory(repo, tmp_path):
    write(repo, "outputs/keep.txt", "shared\n")
    new(repo, "alpha")
    (workspace_store.registry_path(repo).parent / ".workspaces.lock").unlink()
    before = _listing(tmp_path)
    _allows(repo, where(repo, "alpha"), "a/b/c.py", "outputs/x", "../escape", ".git/config")
    _allows(repo, repo, "x")
    assert not workspace_run.runs_dir(repo).exists()
    assert _listing(tmp_path) == before


def test_a_workspace_that_was_not_made_by_the_registry_allows_nothing(repo):
    git(repo, "worktree", "add", "-q", "-b", "ws/stray", str(workspace_store.workspaces_dir(repo) / "stray"))
    assert len(_allows(repo, workspace_store.workspaces_dir(repo) / "stray", "x.py")) == 1


# --- allows: cwd must be absolute, and a path must not be empty or the workspace itself ---


def test_an_empty_cwd_is_refused_before_git_or_the_registry_is_touched(repo, monkeypatch):
    monkeypatch.setattr(workspace_store, "load", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("touched")))
    (reason,) = workspace_guard.allows("", ["x.py"], repo)
    assert "absolute path" in reason, reason


def test_a_relative_cwd_is_refused_before_git_or_the_registry_is_touched(repo, monkeypatch):
    monkeypatch.setattr(workspace_store, "load", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("touched")))
    (reason,) = workspace_guard.allows("relative/dir", ["x.py"], repo)
    assert "absolute path" in reason, reason


def test_an_empty_or_blank_path_is_refused_without_resolving_it(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    assert _allows(repo, tree, "") == ["An empty path is not a write target."]
    assert _allows(repo, tree, "   ") == ["An empty path is not a write target."]


def test_the_workspace_directory_itself_is_refused_as_a_write_target(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    (reason,) = _allows(repo, tree, ".")
    assert "itself" in reason and "'alpha'" in reason, reason
    (reason,) = _allows(repo, tree, str(tree))
    assert "itself" in reason and "'alpha'" in reason, reason


def test_a_real_file_inside_the_workspace_still_succeeds(repo):
    new(repo, "alpha")
    assert _allows(repo, where(repo, "alpha"), "srl/__init__.py") == []
