"""Replay workspaces: detached checkouts of past commits, built on demand and removed by age."""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from git_fixtures import git, init_repo, write
from workspace_fixtures import GITIGNORE, SCRIPTS_IGNORED, linked, plant, repo  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gitwt  # noqa: E402
import pin  # noqa: E402
import workspace_replay  # noqa: E402
import workspace_store  # noqa: E402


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

OLD_GITIGNORE = """\
__pycache__/
workflow/_shared/workspaces/
workflow/validate/experiments/*.py
!workflow/validate/experiments/smoke.py
workflow/analysis/experiments/*.py
"""


@pytest.fixture
def old_commit(tmp_path):
    """
    A repository and a commit of it that predates the ignore rules for what `carry` and `link_shared` place.

    The main checkout has the full rules and holds the scripts and the data, as the real one does.
    """
    root = init_repo(tmp_path / "repo")
    write(root, ".gitignore", OLD_GITIGNORE)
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


def _aged(repo: Path, commit: str) -> None:
    """Make the replay workspace of `commit` look as if it was last run ten days ago."""
    old = time.time() - 10 * 86400
    os.utime(workspace_replay.replays_dir(repo) / f".used-{commit[:12]}", (old, old))


def test_a_replay_of_a_commit_that_predates_the_ignore_rules_is_not_dirty_for_what_carry_placed(old_commit):
    repo, old = old_commit
    tree = workspace_replay.ensure_replay(old, repo)
    assert (tree / "workflow/analysis/experiments/probes/p.py").is_file(), "carry placed no script."
    assert (tree / "outputs").is_symlink() and (tree / "examples/workload/trace.jsonl").is_symlink()
    assert git(tree, "status", "--porcelain") != "", (
        "The commit must predate the rules for this test to mean anything."
    )
    assert workspace_replay.ensure_replay(old, repo) == tree, "A second call did not accept the workspace it built."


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


def test_ensure_replay_from_a_linked_worktree_builds_in_the_main_checkout_from_its_data_and_scripts(repo):
    plant(repo)
    write(repo, "outputs/keep.txt", "shared\n")
    other = linked(repo, "other")
    driver = "workflow/validate/experiments/driver.py"
    assert not (other / "outputs").exists() and not (other / driver).exists()
    commit = git(repo, "rev-parse", "HEAD").strip()
    tree = workspace_replay.ensure_replay(commit, other)
    assert tree.resolve() == repo.resolve() / "workflow" / "_shared" / "workspaces" / "replay" / commit[:12]
    assert os.readlink(tree / "outputs") == str((repo / "outputs").resolve()), "outputs was not linked from the main."
    assert (tree / driver).read_text() == SCRIPTS_IGNORED[driver], "A script of the main checkout was not carried."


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
