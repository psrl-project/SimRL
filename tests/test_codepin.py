"""codepin pins a run to a commit of the working tree and says which code a process imported."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from git_fixtures import git, init_repo, write

import srl

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import codepin  # noqa: E402
import gitwt  # noqa: E402

GITIGNORE = """\
__pycache__/
outputs
**/outputs
third_party/*
!third_party/pins.json
workflow/_shared/trees/
workflow/validate/experiments/*.py
!workflow/validate/experiments/smoke.py
workflow/analysis/experiments/*.py
workflow/analysis/experiments/probes/*.py
workflow/analysis/experiments/readers/*.py
workflow/analysis/experiments/figures/*.py
vault.txt
"""


@pytest.fixture
def repo(tmp_path):
    root = init_repo(tmp_path / "repo")
    write(root, ".gitignore", GITIGNORE)
    write(root, "srl/__init__.py", 'WHO = "head"\n')
    write(root, "workflow/validate/experiments/smoke.py", "x = 1\n")
    write(root, "third_party/pins.json", "{}\n")
    write(root, "vault.txt", "tracked but ignored\n")
    git(root, "add", "-A")
    git(root, "add", "-f", "vault.txt")
    git(root, "commit", "-q", "-m", "init")
    return root


def _files(repo: Path, commit: str) -> set[str]:
    return set(git(repo, "ls-tree", "-r", "--name-only", commit).split())


def test_snap_keeps_a_tracked_file_that_matches_an_ignore_rule(repo):
    write(repo, "vault.txt", "edited\n")
    commit = codepin.snap(repo)
    assert git(repo, "show", f"{commit}:vault.txt") == "edited\n", "A tracked but ignored file was dropped."


def test_snap_captures_untracked_files_and_the_overlay_but_not_outputs(repo):
    write(repo, "srl/new.py", "x = 1\n")
    write(repo, "workflow/validate/experiments/driver.py", "y = 2\n")
    write(repo, "outputs/trace.jsonl", "{}\n")
    files = _files(repo, codepin.snap(repo))
    assert {"srl/new.py", "workflow/validate/experiments/driver.py"} <= files, f"Missing files: {files!r}."
    assert not any(name.startswith("outputs/") for name in files), f"Outputs entered the snapshot: {files!r}."


def test_a_scratch_plugin_does_not_change_the_snapshot(repo):
    before = codepin.snap(repo)
    write(repo, "workflow/analysis/experiments/probes/scratch_probe.py", "x = 1\n")
    write(repo, "workflow/analysis/experiments/readers/scratch_reader.py", "x = 1\n")
    write(repo, "workflow/analysis/experiments/figures/scratch_figure.py", "x = 1\n")
    assert codepin.snap(repo) == before, "A scratch plugin changed the code identity of the run."


def test_an_analysis_driver_is_part_of_the_snapshot(repo):
    write(repo, "workflow/analysis/experiments/scratch_driver.py", "y = 2\n")
    files = _files(repo, codepin.snap(repo))
    assert "workflow/analysis/experiments/scratch_driver.py" in files, f"The driver is missing: {files!r}."


def test_a_clean_tree_snaps_to_head(repo):
    assert codepin.snap(repo) == git(repo, "rev-parse", "HEAD").strip()


def test_a_tracked_file_whose_name_is_not_utf8_does_not_stop_a_snapshot(repo):
    odd = os.fsencode(repo) + b"/srl/odd-\xff.py"
    try:
        with open(odd, "wb") as handle:
            handle.write(b"x = 1\n")
    except OSError:
        pytest.skip("The filesystem refuses a file name that is not UTF-8.")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "odd name")
    assert codepin.snap(repo) == git(repo, "rev-parse", "HEAD").strip()


def test_a_snapshot_has_head_as_its_parent(repo):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    commit = codepin.snap(repo)
    assert git(repo, "rev-parse", f"{commit}^").strip() == git(repo, "rev-parse", "HEAD").strip()


def test_the_same_state_snaps_to_the_same_commit(repo):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    first = codepin.snap(repo)
    time.sleep(1.1)
    assert codepin.snap(repo) == first, "Equal content gave two commits, so a row could not name its code."


def test_a_snapshot_is_kept_alive_by_a_ref(repo):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    commit = codepin.snap(repo)
    assert git(repo, "rev-parse", f"{codepin.REF_PREFIX}{commit}").strip() == commit


def test_a_large_untracked_file_is_refused_and_named(repo, monkeypatch):
    monkeypatch.setattr(codepin, "MAX_UNTRACKED_BYTES", 10)
    write(repo, "dump.bin", "x" * 100)
    with pytest.raises(codepin.CodePinError, match="dump.bin"):
        codepin.snap(repo)


@pytest.fixture
def trees(tmp_path):
    return tmp_path / "trees"


def test_materialize_builds_a_clean_tree_at_the_commit(repo, trees):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    write(repo, "outputs/keep.txt", "shared\n")
    write(repo, "third_party/vllm/setup.py", "an ignored checkout\n")
    commit = codepin.snap(repo)
    tree = codepin.materialize(commit, repo, trees)
    assert (tree / "srl" / "__init__.py").read_text() == 'WHO = "dirty"\n'
    assert git(tree, "rev-parse", "HEAD").strip() == commit
    assert git(tree, "status", "--porcelain") == "", "The pinned tree is not clean."
    assert (tree / "outputs").is_symlink() and (tree / "outputs" / "keep.txt").read_text() == "shared\n"
    assert (tree / "third_party" / "vllm").is_symlink(), "An ignored third_party checkout was not linked."
    assert not (tree / "third_party" / "pins.json").is_symlink(), "A tracked file was replaced by a link."


def test_materialize_survives_its_directory_being_deleted(repo, trees):
    commit = codepin.snap(repo)
    first = codepin.materialize(commit, repo, trees)
    shutil.rmtree(first)
    assert codepin.materialize(commit, repo, trees) == first
    assert (first / "srl" / "__init__.py").is_file()


def test_a_tree_a_run_wrote_into_is_reported_and_kept(repo, trees):
    commit = codepin.snap(repo)
    tree = codepin.materialize(commit, repo, trees)
    write(tree, "session1/bundle.txt", "result\n")
    with pytest.raises(codepin.CodePinError, match="session1") as refused:
        codepin.materialize(commit, repo, trees)
    assert f"git worktree remove --force {tree}" in str(refused.value), "The message does not name the way out."
    assert (tree / "session1" / "bundle.txt").read_text() == "result\n", "A result a run wrote was deleted."


def test_a_modified_tracked_file_is_reported(repo, trees):
    commit = codepin.snap(repo)
    tree = codepin.materialize(commit, repo, trees)
    write(tree, "srl/__init__.py", 'WHO = "edited in the tree"\n')
    with pytest.raises(codepin.CodePinError, match="srl/__init__.py"):
        codepin.materialize(commit, repo, trees)


def test_a_tree_at_the_wrong_commit_is_rebuilt(repo, trees):
    first = codepin.snap(repo)
    tree = codepin.materialize(first, repo, trees)
    write(repo, "srl/__init__.py", 'WHO = "second"\n')
    git(repo, "commit", "-q", "-am", "second")
    git(tree, "checkout", "-q", "--detach", git(repo, "rev-parse", "HEAD").strip())
    assert git(tree, "rev-parse", "HEAD").strip() != first
    assert codepin.materialize(first, repo, trees) == tree
    assert git(tree, "rev-parse", "HEAD").strip() == first, "A tree at another commit was reused."


def _killed_add(repo: Path, trees: Path, commit: str) -> Path:
    """Leave what a killed `materialize` leaves: its lock file and a locked tree that has nothing checked out."""
    trees.mkdir(parents=True, exist_ok=True)
    (trees / f".lock-{commit[:12]}").touch()
    tree = trees / commit[:12]
    git(repo, "worktree", "add", "--no-checkout", "--lock", "--detach", "-q", str(tree), commit)
    return tree


def test_a_tree_whose_add_was_killed_is_rebuilt(repo, trees):
    commit = codepin.snap(repo)
    tree = _killed_add(repo, trees, commit)
    assert codepin.materialize(commit, repo, trees) == tree
    assert (tree / "srl" / "__init__.py").is_file() and git(tree, "status", "--porcelain") == ""
    assert git(tree, "rev-parse", "HEAD").strip() == commit


def test_a_locked_tree_whose_directory_is_gone_is_rebuilt(repo, trees):
    commit = codepin.snap(repo)
    shutil.rmtree(_killed_add(repo, trees, commit))
    tree = codepin.materialize(commit, repo, trees)
    assert (tree / "srl" / "__init__.py").is_file() and git(tree, "status", "--porcelain") == ""


def test_gc_removes_the_registration_of_a_locked_tree(repo, trees):
    commit = codepin.snap(repo)
    tree = _killed_add(repo, trees, commit)
    old = time.time() - 10 * 86400
    os.utime(tree, (old, old))
    assert codepin.gc(1.0, repo, trees) == [tree]
    assert not tree.exists() and str(tree) not in _registered(repo), "gc left a locked registration behind."


def test_a_plain_directory_under_a_tree_path_is_replaced_by_the_tree(tmp_path):
    repo = init_repo(tmp_path / "inside")
    write(repo, ".gitignore", GITIGNORE)
    write(repo, "srl/__init__.py", 'WHO = "head"\n')
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "init")
    commit = git(repo, "rev-parse", "HEAD").strip()
    trees = repo / "workflow" / "_shared" / "trees"
    (trees / commit[:12]).mkdir(parents=True)
    tree = codepin.materialize(commit, repo, trees)
    assert (tree / ".git").is_file(), "A plain directory was taken for the pinned tree."
    assert git(tree, "rev-parse", "HEAD").strip() == commit and (tree / "srl" / "__init__.py").is_file()


def test_materialize_refuses_to_return_a_tree_it_could_not_discard(repo, trees, monkeypatch):
    first = codepin.snap(repo)
    tree = codepin.materialize(first, repo, trees)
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
        codepin.materialize(first, repo, trees)


def test_materialize_records_the_use(repo, trees):
    commit = codepin.snap(repo)
    codepin.materialize(commit, repo, trees)
    assert (trees / f".used-{commit[:12]}").exists(), "A materialized tree has no use marker for gc."


def _registered(repo: Path) -> str:
    return git(repo, "worktree", "list", "--porcelain")


def test_materialize_and_gc_leave_the_registration_of_a_worktree_whose_directory_is_missing(repo, trees, tmp_path):
    ghost = tmp_path / "ghost"
    git(repo, "worktree", "add", "--detach", "-q", str(ghost))
    shutil.rmtree(ghost)
    commit = codepin.snap(repo)
    codepin.materialize(commit, repo, trees)
    assert str(ghost) in _registered(repo), "materialize dropped a registration it does not own."
    old = time.time() - 10 * 86400
    os.utime(trees / f".used-{commit[:12]}", (old, old))
    assert [path.name for path in codepin.gc(1.0, repo, trees)] == [commit[:12]]
    assert str(ghost) in _registered(repo), "gc dropped a registration it does not own."


def _link_tree_to_a_worktree_at_an_older_commit(repo: Path, trees: Path, tmp_path: Path) -> tuple[str, Path, Path]:
    """Link the tree path of a new commit to a registered worktree of the first commit, which holds a result."""
    older = git(repo, "rev-parse", "HEAD").strip()
    borrowed = tmp_path / "borrowed"
    git(repo, "worktree", "add", "-q", "--detach", str(borrowed), older)
    write(borrowed, "outputs/result.jsonl", "kept\n")
    write(repo, "srl/__init__.py", 'WHO = "second"\n')
    git(repo, "commit", "-q", "-am", "second")
    commit = git(repo, "rev-parse", "HEAD").strip()
    trees.mkdir(parents=True)
    link = trees / commit[:12]
    link.symlink_to(borrowed)
    return commit, link, borrowed


def test_materialize_refuses_a_tree_that_is_a_symlink_to_another_worktree_and_leaves_that_worktree(
    repo, trees, tmp_path
):
    commit, link, borrowed = _link_tree_to_a_worktree_at_an_older_commit(repo, trees, tmp_path)
    with pytest.raises(gitwt.GitError, match="symlink"):
        codepin.materialize(commit, repo, trees)
    assert link.is_symlink(), "The link was deleted."
    result = borrowed / "outputs" / "result.jsonl"
    assert result.read_text() == "kept\n", "A worktree the tree linked to lost a file."
    assert str(borrowed) in _registered(repo), "A worktree the tree linked to lost its registration."


def test_materialize_names_a_broken_symlink_instead_of_failing_in_git(repo, trees):
    commit = git(repo, "rev-parse", "HEAD").strip()
    trees.mkdir(parents=True)
    link = trees / commit[:12]
    link.symlink_to(trees / "nowhere")
    with pytest.raises(gitwt.GitError, match="symlink") as refused:
        codepin.materialize(commit, repo, trees)
    assert "already exists" not in str(refused.value), f"Git failed in place of the symlink check: {refused.value}."
    assert link.is_symlink() and not link.exists(), "The link was changed."


def test_gc_skips_a_tree_whose_lock_is_held(repo, trees):
    commit = codepin.snap(repo)
    codepin.materialize(commit, repo, trees)
    old = time.time() - 10 * 86400
    os.utime(trees / f".used-{commit[:12]}", (old, old))
    with gitwt.file_lock(trees / f".lock-{commit[:12]}"):
        removed = codepin.gc(1.0, repo, trees)
    assert removed == [] and (trees / commit[:12]).is_dir(), "gc removed a tree another process holds."


def test_gc_keeps_a_tree_that_holds_changes(repo, trees):
    commit = codepin.snap(repo)
    tree = codepin.materialize(commit, repo, trees)
    write(tree, "session1/bundle.txt", "result\n")
    old = time.time() - 10 * 86400
    os.utime(trees / f".used-{commit[:12]}", (old, old))
    assert codepin.gc(1.0, repo, trees) == []
    assert (tree / "session1" / "bundle.txt").read_text() == "result\n", "gc deleted a result a run wrote."


def test_a_tree_whose_git_file_points_nowhere_holds_no_changes(repo, tmp_path):
    tree = tmp_path / "dangling"
    write(tree, ".git", "gitdir: /nonexistent/worktrees/dangling\n")
    assert codepin._holds_changes(repo, tree) is False, "A tree git cannot read was taken for one that holds changes."


def test_a_locked_tree_holds_no_changes(repo, trees):
    commit = codepin.snap(repo)
    tree = _killed_add(repo, trees, commit)
    assert (tree / "srl").exists() is False, "The killed build is expected to have nothing checked out."
    assert codepin._holds_changes(repo, tree) is False, "A killed build was taken for a tree that holds changes."


def test_a_plain_directory_inside_the_repository_holds_no_changes(repo):
    write(repo, "plain/result.txt", "x\n")
    held = codepin._holds_changes(repo, repo / "plain")
    assert held is False, "git answered with the state of the outer repository."


def test_gc_checks_the_age_again_once_it_holds_the_lock(repo, trees, monkeypatch):
    commit = codepin.snap(repo)
    tree = codepin.materialize(commit, repo, trees)
    ages = iter([0.0, time.time()])
    monkeypatch.setattr(codepin, "_last_use", lambda trees_dir, tree_dir: next(ages))
    assert codepin.gc(1.0, repo, trees) == []
    assert tree.is_dir(), "gc removed a tree that was launched while it waited for the lock."


def test_gc_only_touches_the_trees_codepin_built(repo, trees, tmp_path):
    commit = codepin.snap(repo)
    own = codepin.materialize(commit, repo, trees)
    foreign = trees / "someone-else"
    git(repo, "worktree", "add", "--detach", "-q", str(foreign))
    git(repo, "worktree", "lock", str(foreign))
    (trees / ".lock-someone-else").touch()
    results = trees / "results"
    write(results, "table.csv", "keep\n")
    elsewhere = tmp_path / "elsewhere"
    write(elsewhere, "data.txt", "keep\n")
    link = trees / "0123456789ab"
    link.symlink_to(elsewhere)
    (trees / f".lock-{link.name}").touch()
    unowned = trees / "ba9876543210"
    write(unowned, "data.txt", "keep\n")
    old = time.time() - 10 * 86400
    for path in (own, foreign, results, elsewhere, unowned):
        os.utime(path, (old, old))
    os.utime(trees / f".used-{commit[:12]}", (old, old))

    assert codepin.gc(0.0, repo, trees) == [own]

    assert not own.exists()
    assert foreign.is_dir() and str(foreign) in _registered(repo), "gc removed a worktree codepin did not build."
    assert (results / "table.csv").read_text() == "keep\n", "gc deleted a plain directory."
    assert link.is_symlink() and (elsewhere / "data.txt").read_text() == "keep\n", "gc followed a symlink."
    assert (unowned / "data.txt").read_text() == "keep\n", "gc deleted a directory with no codepin lock."


def test_gc_also_removes_the_registration(repo, trees):
    commit = codepin.snap(repo)
    tree = codepin.materialize(commit, repo, trees)
    assert str(tree) in _registered(repo)
    old = time.time() - 10 * 86400
    os.utime(trees / f".used-{commit[:12]}", (old, old))
    assert codepin.gc(1.0, repo, trees) == [tree]
    assert str(tree) not in _registered(repo), "gc left the registration of a tree it removed."


def test_concurrent_materialize_calls_agree(repo, trees):
    commit = codepin.snap(repo)
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(lambda _: codepin.materialize(commit, repo, trees), range(4)))
    assert len(set(paths)) == 1, f"Callers disagreed on the tree: {paths!r}."
    assert git(paths[0], "status", "--porcelain") == ""


def test_a_tree_links_outputs_and_third_party_from_the_main_checkout_whatever_checkout_builds_it(
    repo, trees, tmp_path
):
    write(repo, "outputs/keep.txt", "shared\n")
    write(repo, "third_party/vllm/setup.py", "an ignored checkout\n")
    linked = tmp_path / "linked"
    git(repo, "worktree", "add", "--detach", "-q", str(linked))
    assert not (linked / "outputs").exists(), "The linked worktree must not have its own outputs for this test."
    tree = codepin.materialize(git(repo, "rev-parse", "HEAD").strip(), linked, trees)
    assert (tree / "outputs" / "keep.txt").read_text() == "shared\n", (
        "outputs was linked from the builder, not the main checkout."
    )
    assert (tree / "third_party" / "vllm").is_symlink(), (
        "third_party was linked from the builder, not the main checkout."
    )


def test_launch_puts_the_pinned_tree_ahead_of_the_parents_pythonpath(repo, trees, tmp_path, monkeypatch):
    decoy = tmp_path / "decoy"
    write(decoy, "srl/__init__.py", 'WHO = "decoy"\n')
    monkeypatch.setenv("PYTHONPATH", str(decoy))
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    who = tmp_path / "who.py"
    who.write_text(
        "import os\nimport srl\nprint(srl.WHO, os.environ['SIMRL_CODE_COMMIT'], os.environ['SIMRL_CODE_ROOT'])\n"
    )
    commit = codepin.snap(repo)
    done = codepin.launch(commit, [sys.executable, str(who)], root=repo, trees=trees, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    who_srl, seen_commit, seen_root = done.stdout.split()
    assert who_srl == "dirty", "The decoy srl on the parent's PYTHONPATH won over the pinned tree."
    assert seen_commit == commit and seen_root == str(codepin.materialize(commit, repo, trees))


def test_launch_records_the_checkout_it_was_started_in_as_the_tool_root(repo, trees):
    commit = git(repo, "rev-parse", "HEAD").strip()
    show = [sys.executable, "-c", "import os; print(os.environ['SIMRL_TOOL_ROOT'])"]
    done = codepin.launch(commit, show, root=repo, trees=trees, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert Path(done.stdout.strip()) == repo.resolve(), f"Unexpected tool root: {done.stdout!r}."


def test_the_tool_root_defaults_to_the_checkout_holding_codepin(monkeypatch):
    monkeypatch.delenv(codepin.ENV_TOOLS, raising=False)
    assert codepin.tool_root() == codepin.ROOT
    monkeypatch.setenv(codepin.ENV_TOOLS, "/somewhere")
    assert codepin.tool_root() == Path("/somewhere")


def test_gc_removes_an_old_tree_and_never_what_outputs_links_to(repo, trees):
    write(repo, "outputs/keep.txt", "shared\n")
    commit = codepin.snap(repo)
    codepin.launch(commit, ["true"], root=repo, trees=trees)
    marker = trees / f".used-{commit[:12]}"
    old = time.time() - 10 * 86400
    os.utime(marker, (old, old))
    removed = codepin.gc(1.0, repo, trees)
    assert [path.name for path in removed] == [commit[:12]]
    assert not (trees / commit[:12]).exists()
    assert (repo / "outputs" / "keep.txt").read_text() == "shared\n", "gc followed the outputs link."
    assert git(repo, "rev-parse", f"{codepin.REF_PREFIX}{commit}").strip() == commit, "gc dropped the commit's ref."


def test_gc_keeps_a_recently_used_tree(repo, trees):
    commit = codepin.snap(repo)
    codepin.launch(commit, ["true"], root=repo, trees=trees)
    assert codepin.gc(1.0, repo, trees) == []
    assert (trees / commit[:12]).is_dir()


def test_the_commit_variable_name_matches_the_one_the_manifest_reads():
    from srl.telemetry.manifest import CODE_COMMIT_ENV

    assert codepin.ENV_COMMIT == CODE_COMMIT_ENV, "launch sets a variable the manifest does not read."


def test_the_root_variable_name_matches_the_one_the_manifest_reads():
    from srl.telemetry.manifest import CODE_ROOT_ENV

    assert codepin.ENV_ROOT == CODE_ROOT_ENV, "launch sets a variable the manifest does not read."


def test_the_code_root_is_the_pinned_tree_when_there_is_one_and_the_default_otherwise(monkeypatch, tmp_path):
    monkeypatch.delenv(codepin.ENV_ROOT, raising=False)
    assert codepin.code_root(tmp_path) == tmp_path
    monkeypatch.setenv(codepin.ENV_ROOT, "/pinned")
    assert codepin.code_root(tmp_path) == Path("/pinned")


def test_identity_reports_the_commit_and_file_of_the_imported_srl(monkeypatch):
    monkeypatch.setenv(codepin.ENV_COMMIT, "abc123")
    assert codepin.identity() == {"commit": "abc123", "srl_file": str(Path(srl.__file__).resolve())}


def test_launched_identity_requires_a_codepin_launch(monkeypatch):
    monkeypatch.delenv(codepin.ENV_COMMIT, raising=False)
    monkeypatch.delenv(codepin.ENV_ROOT, raising=False)
    with pytest.raises(codepin.CodePinError, match="not started by codepin"):
        codepin.launched_identity()


def test_launched_identity_accepts_srl_imported_from_the_pinned_root(monkeypatch):
    monkeypatch.setenv(codepin.ENV_COMMIT, "abc123")
    monkeypatch.setenv(codepin.ENV_ROOT, str(ROOT))
    assert codepin.launched_identity()["commit"] == "abc123"


def test_launched_identity_refuses_srl_imported_from_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setenv(codepin.ENV_COMMIT, "abc123")
    monkeypatch.setenv(codepin.ENV_ROOT, str(tmp_path))
    with pytest.raises(codepin.CodePinError, match="outside"):
        codepin.launched_identity()


def test_launched_identity_refuses_an_engine_imported_from_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setenv(codepin.ENV_COMMIT, "abc123")
    monkeypatch.setenv(codepin.ENV_ROOT, str(ROOT))
    monkeypatch.setattr(codepin, "_engine_file", lambda: str(tmp_path / "elsewhere" / "_engine_cpp.so"))
    with pytest.raises(codepin.CodePinError, match="outside"):
        codepin.launched_identity()


def _pin_to_this_checkout(monkeypatch) -> None:
    """Make this process look started by codepin in this checkout, so `srl` and the engine are inside the tree."""
    monkeypatch.setenv(codepin.ENV_COMMIT, "abc123")
    monkeypatch.setenv(codepin.ENV_ROOT, str(ROOT))
    monkeypatch.setenv(codepin.ENV_TOOLS, str(ROOT))
    monkeypatch.delenv(codepin.ENV_SOURCE, raising=False)


def test_launched_identity_refuses_a_codepin_that_is_not_the_one_of_the_pinned_tree(monkeypatch, tmp_path):
    _pin_to_this_checkout(monkeypatch)
    monkeypatch.setattr(codepin, "__file__", str(tmp_path / "checkout" / "codepin.py"))
    with pytest.raises(codepin.CodePinError, match="outside"):
        codepin.launched_identity()


def test_launched_identity_refuses_a_gitwt_that_is_not_the_one_of_the_pinned_tree(monkeypatch, tmp_path):
    _pin_to_this_checkout(monkeypatch)
    monkeypatch.setattr(gitwt, "__file__", str(tmp_path / "checkout" / "gitwt.py"))
    with pytest.raises(codepin.CodePinError, match="outside"):
        codepin.launched_identity()


def test_launched_identity_refuses_a_main_script_of_the_tool_root_that_is_outside_the_tree(monkeypatch, tmp_path):
    _pin_to_this_checkout(monkeypatch)
    checkout = tmp_path / "checkout"
    monkeypatch.setenv(codepin.ENV_TOOLS, str(checkout))
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__file__=str(checkout / "drv.py")))
    with pytest.raises(codepin.CodePinError, match="outside"):
        codepin.launched_identity()


def test_launched_identity_refuses_a_main_script_of_the_source_checkout_when_the_tools_are_elsewhere(
    monkeypatch, tmp_path
):
    _pin_to_this_checkout(monkeypatch)
    monkeypatch.setenv(codepin.ENV_TOOLS, str(tmp_path / "main"))
    monkeypatch.setenv(codepin.ENV_SOURCE, str(tmp_path / "dev"))
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__file__=str(tmp_path / "dev" / "drv.py")))
    with pytest.raises(codepin.CodePinError, match="outside"):
        codepin.launched_identity()


def test_launched_identity_watches_only_the_tool_root_when_no_source_checkout_is_recorded(monkeypatch, tmp_path):
    _pin_to_this_checkout(monkeypatch)
    monkeypatch.setenv(codepin.ENV_TOOLS, str(tmp_path / "main"))
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__file__=str(tmp_path / "dev" / "drv.py")))
    assert codepin.launched_identity()["commit"] == "abc123"


@pytest.mark.parametrize("main", ["inside", "elsewhere", "none"])
def test_launched_identity_accepts_a_main_script_that_is_in_the_tree_or_not_ours(monkeypatch, tmp_path, main):
    _pin_to_this_checkout(monkeypatch)
    monkeypatch.setenv(codepin.ENV_TOOLS, str(tmp_path / "checkout"))
    files = {"inside": str(ROOT / "drv.py"), "elsewhere": str(tmp_path / "site-packages" / "pytest" / "__main__.py")}
    stub = types.SimpleNamespace(**({"__file__": files[main]} if main in files else {}))
    monkeypatch.setitem(sys.modules, "__main__", stub)
    assert codepin.launched_identity()["commit"] == "abc123"


@pytest.mark.parametrize("main", ["inside", "elsewhere", "none"])
def test_launched_identity_accepts_the_same_main_scripts_when_a_source_checkout_is_recorded(
    monkeypatch, tmp_path, main
):
    _pin_to_this_checkout(monkeypatch)
    monkeypatch.setenv(codepin.ENV_TOOLS, str(tmp_path / "main"))
    monkeypatch.setenv(codepin.ENV_SOURCE, str(tmp_path / "dev"))
    files = {"inside": str(ROOT / "drv.py"), "elsewhere": str(tmp_path / "site-packages" / "pytest" / "__main__.py")}
    stub = types.SimpleNamespace(**({"__file__": files[main]} if main in files else {}))
    monkeypatch.setitem(sys.modules, "__main__", stub)
    assert codepin.launched_identity()["commit"] == "abc123"


def test_a_recorded_commit_must_equal_the_one_this_process_is_pinned_to(monkeypatch):
    monkeypatch.setenv(codepin.ENV_COMMIT, "abc123")
    codepin.require_same_code({"commit": "abc123"}, "Row r1")
    with pytest.raises(codepin.CodeMismatch, match="--commit def4567890"):
        codepin.require_same_code({"commit": "def4567890"}, "Row r1")


def test_a_pinned_process_must_have_imported_srl_from_its_tree(monkeypatch, tmp_path):
    monkeypatch.setenv(codepin.ENV_COMMIT, "abc123")
    monkeypatch.setenv(codepin.ENV_ROOT, str(ROOT))
    codepin.require_same_code({"commit": "abc123"}, "Row r1")
    monkeypatch.setenv(codepin.ENV_ROOT, str(tmp_path))
    with pytest.raises(codepin.CodePinError, match="outside"):
        codepin.require_same_code({"commit": "abc123"}, "Row r1")


def test_an_unpinned_process_cannot_be_checked_against_a_recorded_commit(monkeypatch):
    monkeypatch.delenv(codepin.ENV_COMMIT, raising=False)
    with pytest.raises(codepin.CodeMismatch, match="not pinned"):
        codepin.require_same_code({"commit": "abc123"}, "Row r1")


@pytest.mark.parametrize("recorded", [None, {}, {"commit": None}, {"srl_file": "/x"}])
def test_a_record_without_a_commit_is_refused(recorded, monkeypatch):
    monkeypatch.setenv(codepin.ENV_COMMIT, "abc123")
    with pytest.raises(codepin.CodeMismatch, match="no code identity"):
        codepin.require_same_code(recorded, "Row r1")


def test_the_trees_directory_is_inside_the_main_checkout_from_any_of_its_worktrees(repo, tmp_path):
    expected = (repo / "workflow" / "_shared" / "trees").resolve()
    assert codepin.trees_root(repo).resolve() == expected
    linked = tmp_path / "linked"
    git(repo, "worktree", "add", "--detach", "-q", str(linked))
    assert codepin.trees_root(linked).resolve() == expected, "A linked worktree would nest its trees inside itself."


def test_the_real_repository_ignores_the_trees_directory():
    done = subprocess.run(
        ["git", "check-ignore", "-q", "workflow/_shared/trees/abc123/srl/__init__.py"], cwd=ROOT, check=False
    )
    assert done.returncode == 0, "The trees directory is not gitignored, so a snapshot would swallow every tree."


def test_a_snapshot_does_not_swallow_the_trees_it_builds(repo):
    tree = codepin.materialize(codepin.snap(repo), repo)
    assert tree.resolve().is_relative_to(repo.resolve()), f"The tree was built outside the repository: {tree}."
    write(repo, "srl/new.py", "x = 1\n")
    files = _files(repo, codepin.snap(repo))
    swallowed = [name for name in files if name.startswith("workflow/_shared/trees")]
    assert not swallowed, f"The snapshot contains pinned trees: {swallowed!r}."


def test_check_import_root_is_silent_inside_the_tree_and_names_the_fix_outside(tmp_path):
    assert codepin.check_import_root(ROOT) is None
    message = codepin.check_import_root(tmp_path)
    assert message is not None and str(tmp_path) in message and "codepin.py run --snap" in message
    assert "run --commit <sha>" in message, "The message does not say how to join an earlier snapshot."


@pytest.mark.parametrize("nested", ["workflow/_shared/trees/abc123", ".claude/worktrees/other"])
def test_check_import_root_refuses_an_srl_from_a_tree_nested_under_the_root(tmp_path, nested):
    imported = {"srl_file": str(tmp_path / nested / "srl" / "__init__.py"), "editable_target": None}
    message = codepin.check_import_root(tmp_path, imported)
    assert message is not None and str(tmp_path / "srl") in message, f"A nested tree was accepted: {message!r}."


def test_check_import_root_accepts_exactly_the_srl_of_the_root(tmp_path):
    imported = {"srl_file": str(tmp_path / "srl" / "__init__.py"), "editable_target": None}
    assert codepin.check_import_root(tmp_path, imported) is None


def test_check_import_root_accepts_a_root_that_is_a_symlink_to_the_real_directory(tmp_path):
    real = tmp_path / "real"
    write(real, "srl/__init__.py", "")
    link = tmp_path / "link"
    link.symlink_to(real)
    imported = {"srl_file": str(real / "srl" / "__init__.py"), "editable_target": None}
    assert codepin.check_import_root(link, imported) is None, "A symlinked root was refused."


def test_import_report_names_the_editable_finders_target(monkeypatch):
    fake = types.ModuleType("fake_editable_finder")
    fake.MAPPING = {"srl": "/somewhere/srl"}

    class Finder:
        pass

    Finder.__module__ = "fake_editable_finder"
    monkeypatch.setitem(sys.modules, "fake_editable_finder", fake)
    monkeypatch.setattr(sys, "meta_path", [Finder, *sys.meta_path])
    assert codepin.import_report()["editable_target"] == "/somewhere/srl"


def _cli(repo, trees, *args):
    return codepin.main(["--root", str(repo), "--trees", str(trees), *args])


def test_run_snap_runs_the_command_on_the_snapshot_and_returns_its_exit_code(repo, trees, capfd):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    script = "import sys; print(open('srl/__init__.py').read().strip()); sys.exit(3)"
    code = _cli(repo, trees, "run", "--snap", "--", sys.executable, "-c", script)
    assert code == 3 and 'WHO = "dirty"' in capfd.readouterr().out


def test_run_commit_refuses_an_unknown_commit(repo, trees, capsys):
    assert _cli(repo, trees, "run", "--commit", "deadbeef", "--", "true") == 1
    assert "deadbeef" in capsys.readouterr().err


def test_run_needs_a_command(repo, trees, capsys):
    with pytest.raises(SystemExit) as stop:
        _cli(repo, trees, "run", "--snap")
    assert stop.value.code == 2 and "needs a command" in capsys.readouterr().err, "The exit is not from the check."


def test_snap_and_materialize_print_what_they_made(repo, trees, capsys):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    assert _cli(repo, trees, "snap") == 0
    commit = capsys.readouterr().out.strip()
    assert _cli(repo, trees, "materialize", commit) == 0
    assert capsys.readouterr().out.strip() == str(trees / commit[:12])


@pytest.fixture
def real_clone(tmp_path):
    """
    A throwaway clone of this repository at its HEAD, so a test pins the real srl without writing to the shared .git.

    The clone reads the source object store through alternates and checks nothing out, so a pinned tree built from it
    registers its worktree only in the clone's own .git.
    """
    clone = tmp_path / "clone"
    git(ROOT, "clone", "-q", "--shared", "--no-checkout", str(ROOT), str(clone))
    return clone


def test_a_pinned_process_reports_the_identity_of_the_tree_it_imported(real_clone, trees):
    head = git(real_clone, "rev-parse", "HEAD").strip()
    tree = codepin.materialize(head, real_clone, trees)
    done = codepin.launch(
        head,
        [sys.executable, str(tree / "workflow" / "_shared" / "scripts" / "codepin.py"), "identity"],
        root=real_clone,
        trees=trees,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    found = json.loads(done.stdout)
    assert found["commit"] == head and Path(found["srl_file"]).is_relative_to(tree.resolve()), found


def test_a_relative_trees_directory_is_resolved_against_the_current_directory(repo, tmp_path, monkeypatch, capsys):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    commit = git(repo, "rev-parse", "HEAD").strip()
    assert codepin.main(["--root", str(repo), "--trees", "reltrees", "materialize", commit]) == 0
    printed = Path(capsys.readouterr().out.strip())
    assert printed == (elsewhere / "reltrees" / commit[:12]).resolve(), f"Built in the wrong place: {printed}."
    assert (printed / "srl" / "__init__.py").is_file()
    assert not (repo / "reltrees").exists(), "git built the tree relative to the repository."


def test_launch_pins_an_absolute_tree_path_even_for_a_relative_trees_directory(repo, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    commit = git(repo, "rev-parse", "HEAD").strip()
    show = [sys.executable, "-c", "import os; print(os.environ['SIMRL_CODE_ROOT'])"]
    done = codepin.launch(commit, show, root=repo, trees=Path("rel2"), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert Path(done.stdout.strip()).is_absolute(), f"The pinned root is relative: {done.stdout!r}."


def test_a_command_killed_by_a_signal_exits_with_the_shell_convention(repo, trees):
    assert _cli(repo, trees, "run", "--snap", "--", "sh", "-c", "kill -9 $$") == 137


def test_a_command_that_cannot_be_started_exits_127_with_a_message(repo, trees, capsys):
    assert _cli(repo, trees, "run", "--snap", "--", "definitely-not-a-command") == 127
    assert "Cannot start the command" in capsys.readouterr().err


def test_identity_refuses_a_process_whose_srl_is_not_from_the_pinned_root(tmp_path):
    env = {
        **os.environ,
        codepin.ENV_COMMIT: "abc",
        codepin.ENV_ROOT: str(tmp_path / "elsewhere"),
        "PYTHONPATH": str(ROOT),
    }
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "codepin.py"), "identity"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1 and "outside" in done.stderr, done.stderr


@pytest.fixture
def dev(repo, tmp_path):
    """A linked worktree of `repo`, which has none of the ignored drivers `repo` holds."""
    path = tmp_path / "dev"
    git(repo, "worktree", "add", "-q", "-b", "dev", str(path))
    return path


@pytest.fixture
def nested_dev(repo):
    """A linked worktree of `repo` created inside it, as the worktrees of this repository are."""
    path = repo / ".claude" / "worktrees" / "dev"
    git(repo, "worktree", "add", "-q", "-b", "nested", str(path))
    return path


def test_snap_takes_the_ignored_drivers_of_the_tools_checkout_that_the_code_root_lacks(repo, dev):
    write(repo, "workflow/validate/experiments/driver.py", "y = 2\n")
    write(dev, "srl/new.py", "x = 1\n")
    files = _files(dev, codepin.snap(dev, tools=repo))
    assert {"workflow/validate/experiments/driver.py", "srl/new.py"} <= files, f"Missing files: {files!r}."
    assert "workflow/validate/experiments/driver.py" not in _files(dev, codepin.snap(dev)), (
        "Without --tools the snapshot took a driver from another checkout."
    )


def test_a_driver_the_code_root_has_wins_over_the_one_in_the_tools_checkout(repo, dev):
    write(repo, "workflow/validate/experiments/driver.py", "from tools\n")
    write(dev, "workflow/validate/experiments/driver.py", "from root\n")
    commit = codepin.snap(dev, tools=repo)
    assert git(dev, "show", f"{commit}:workflow/validate/experiments/driver.py") == "from root\n"


def test_a_tracked_driver_the_code_root_deleted_is_not_brought_back_from_the_tools_checkout(repo, dev):
    (dev / "workflow" / "validate" / "experiments" / "smoke.py").unlink()
    files = _files(dev, codepin.snap(dev, tools=repo))
    assert "workflow/validate/experiments/smoke.py" not in files, "A deletion in the code root was undone."


def test_a_driver_taken_from_the_tools_checkout_keeps_its_mode(repo, dev):
    write(repo, "workflow/validate/experiments/run.py", "y = 2\n")
    (repo / "workflow" / "validate" / "experiments" / "run.py").chmod(0o755)
    commit = codepin.snap(dev, tools=repo)
    listed = git(dev, "ls-tree", commit, "workflow/validate/experiments/run.py")
    assert listed.startswith("100755 "), f"The executable bit was lost: {listed!r}."


def test_snap_takes_the_drivers_of_the_tools_checkout_when_the_code_root_is_nested_inside_it(repo, nested_dev):
    write(repo, "workflow/validate/experiments/driver.py", "y = 2\n")
    files = _files(nested_dev, codepin.snap(nested_dev, tools=repo))
    assert "workflow/validate/experiments/driver.py" in files, f"The nested code root got no driver: {files!r}."


def test_a_driver_taken_from_the_checkout_around_the_code_root_keeps_its_mode(repo, nested_dev):
    write(repo, "workflow/validate/experiments/run.py", "y = 2\n")
    (repo / "workflow" / "validate" / "experiments" / "run.py").chmod(0o755)
    commit = codepin.snap(nested_dev, tools=repo)
    listed = git(nested_dev, "ls-tree", commit, "workflow/validate/experiments/run.py")
    assert listed.startswith("100755 "), f"The executable bit was lost: {listed!r}."


def test_a_tracked_path_under_a_driver_name_is_not_replaced_by_a_driver_file_of_the_tools_checkout(repo, dev):
    kept = "workflow/validate/experiments/exe.py/keep.txt"
    write(dev, kept, "tracked\n")
    git(dev, "add", "-f", kept)
    git(dev, "commit", "-q", "-m", "a directory named like a driver")
    write(repo, "workflow/validate/experiments/exe.py", "y = 2\n")
    files = _files(dev, codepin.snap(dev, tools=repo))
    assert kept in files, f"The tracked file under the driver name vanished: {sorted(files)!r}."
    assert "workflow/validate/experiments/exe.py" not in files, "A file replaced the tracked directory."


def test_scratch_plugins_of_the_tools_checkout_stay_out_of_the_snapshot(repo, dev):
    before = codepin.snap(dev, tools=repo)
    write(repo, "workflow/analysis/experiments/probes/scratch_probe.py", "x = 1\n")
    write(repo, "workflow/analysis/experiments/readers/scratch_reader.py", "x = 1\n")
    assert codepin.snap(dev, tools=repo) == before, "A scratch plugin changed the code identity of the run."


def test_a_tools_directory_that_does_not_exist_is_refused(repo, tmp_path):
    with pytest.raises(codepin.CodePinError, match="is not a directory"):
        codepin.snap(repo, tools=tmp_path / "missing")


def test_a_tools_path_that_is_a_file_is_refused(repo, tmp_path):
    write(tmp_path, "tools.txt", "not a checkout\n")
    with pytest.raises(codepin.CodePinError, match="is not a directory"):
        codepin.snap(repo, tools=tmp_path / "tools.txt")


def test_a_missing_code_root_is_not_blamed_on_the_tools_directory(tmp_path):
    with pytest.raises(gitwt.GitError, match="could not run") as refused:
        codepin.working_tree(tmp_path / "missing")
    assert "tools directory" not in str(refused.value)


def test_a_missing_code_root_is_a_message_and_exit_1_from_the_command_line(tmp_path, capsys):
    assert codepin.main(["--root", str(tmp_path / "missing"), "snap"]) == 1
    assert "could not run" in capsys.readouterr().err


def test_launch_records_the_tools_checkout_as_the_tool_root(repo, dev, trees):
    commit = git(repo, "rev-parse", "HEAD").strip()
    show = [sys.executable, "-c", "import os; print(os.environ['SIMRL_TOOL_ROOT'])"]
    done = codepin.launch(commit, show, root=dev, trees=trees, tools=repo, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert Path(done.stdout.strip()) == repo.resolve(), f"Unexpected tool root: {done.stdout!r}."


def test_launch_records_the_checkout_whose_code_is_pinned_as_the_source(repo, dev, trees):
    commit = git(repo, "rev-parse", "HEAD").strip()
    show = [sys.executable, "-c", "import os; print(os.environ['SIMRL_CODE_SOURCE'])"]
    done = codepin.launch(commit, show, root=dev, trees=trees, tools=repo, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert Path(done.stdout.strip()) == dev.resolve(), f"The source is not the code root: {done.stdout!r}."


def test_launch_records_the_source_as_an_absolute_path_for_a_relative_root(repo, trees, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    commit = git(repo, "rev-parse", "HEAD").strip()
    show = [sys.executable, "-c", "import os; print(os.environ['SIMRL_CODE_SOURCE'])"]
    done = codepin.launch(commit, show, root=Path("repo"), trees=trees, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    recorded = Path(done.stdout.strip())
    assert recorded.is_absolute(), f"The source is relative, and the child runs in the pinned tree: {done.stdout!r}."
    assert recorded == repo.resolve(), f"The source is not the code root: {done.stdout!r}."


def test_launch_refuses_a_tools_directory_that_does_not_exist(repo, trees, tmp_path):
    commit = git(repo, "rev-parse", "HEAD").strip()
    with pytest.raises(codepin.CodePinError, match="is not a directory"):
        codepin.launch(commit, ["true"], root=repo, trees=trees, tools=tmp_path / "missing")
    assert not (trees / commit[:12]).exists(), "A tree was built before the tools directory was checked."


def test_the_tools_option_reaches_snap_and_run(repo, dev, trees, capfd):
    driver = "import os\nprint('borrowed driver')\nprint(os.environ['SIMRL_TOOL_ROOT'])\n"
    write(repo, "workflow/validate/experiments/driver.py", driver)
    command = [sys.executable, "workflow/validate/experiments/driver.py"]
    options = ["--root", str(dev), "--trees", str(trees), "--tools", str(repo)]
    assert codepin.main([*options, "run", "--snap", "--", *command]) == 0
    printed = capfd.readouterr().out.splitlines()
    assert printed == ["borrowed driver", str(repo.resolve())], (
        f"The tools checkout did not reach the pinned tree and the tool root: {printed!r}."
    )


def test_a_missing_tools_directory_is_a_message_and_exit_1_from_the_command_line(repo, trees, tmp_path, capsys):
    options = ["--root", str(repo), "--trees", str(trees), "--tools", str(tmp_path / "missing")]
    assert codepin.main([*options, "snap"]) == 1
    assert "is not a directory" in capsys.readouterr().err


def _write_odd_file(checkout: Path, rel: bytes) -> str:
    """Write a file whose name holds the byte 0xff in `checkout` and return the name as Python reads it."""
    try:
        path = os.fsencode(checkout) + b"/" + rel
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(b"x = 1\n")
    except OSError:
        pytest.skip("The filesystem refuses a file name that is not UTF-8.")
    return os.fsdecode(rel)


def _listed(checkout: Path, commit: str) -> set[str]:
    return set(gitwt.run_git(checkout, ["ls-tree", "-r", "-z", "--name-only", commit]).split("\0")) - {""}


def test_a_tracked_file_whose_name_is_not_utf8_does_not_stop_a_snapshot_that_borrows_drivers(repo, dev):
    odd = _write_odd_file(dev, b"srl/odd-\xff.py")
    git(dev, "add", "-A")
    git(dev, "commit", "-q", "-m", "odd name")
    write(repo, "workflow/validate/experiments/driver.py", "y = 2\n")
    files = _listed(dev, codepin.snap(dev, tools=repo))
    assert odd in files and "workflow/validate/experiments/driver.py" in files, f"Missing files: {files!r}."


@pytest.mark.parametrize("owner", ["code root", "tools checkout"])
def test_a_driver_whose_name_is_not_utf8_is_snapshotted(repo, dev, owner):
    holder = dev if owner == "code root" else repo
    odd = _write_odd_file(holder, b"workflow/validate/experiments/odd-\xff.py")
    files = _listed(dev, codepin.snap(dev, tools=None if holder == dev else repo))
    assert odd in files, f"The driver with a name that is not UTF-8 is missing: {files!r}."


def test_the_sequence_of_git_commands_without_a_tools_checkout_is_the_four_it_always_was(repo, monkeypatch):
    write(repo, "workflow/validate/experiments/driver.py", "y = 2\n")
    seen = []
    real_git = gitwt.run_git

    def spy(root, args, env=None, stdin=None):
        seen.append(list(args[:2]))
        return real_git(root, args, env, stdin)

    monkeypatch.setattr(gitwt, "run_git", spy)
    codepin.working_tree(repo, overlay=codepin.OVERLAY)
    assert seen == [["read-tree", "HEAD"], ["add", "-A"], ["add", "-f"], ["write-tree"]], seen


def test_a_driver_is_not_borrowed_into_a_path_whose_parent_is_a_tracked_file(repo, dev):
    write(dev, "workflow/analysis/experiments", "a file where the tools checkout has a directory\n")
    git(dev, "add", "-A")
    git(dev, "commit", "-q", "-m", "a file named like the drivers directory")
    write(repo, "workflow/analysis/experiments/driver.py", "y = 2\n")
    commit = codepin.snap(dev, tools=repo)
    assert (
        git(dev, "show", f"{commit}:workflow/analysis/experiments")
        == "a file where the tools checkout has a directory\n"
    )
    assert "workflow/analysis/experiments/driver.py" not in _files(dev, commit)


def test_a_driver_is_not_borrowed_into_a_path_the_code_root_holds_as_a_directory(repo, dev):
    with open(dev / ".gitignore", "a") as handle:
        handle.write("!workflow/validate/experiments/exe.py\n")
    write(dev, "workflow/validate/experiments/exe.py/inner.txt", "the code root's own file\n")
    write(repo, "workflow/validate/experiments/exe.py", "y = 2\n")
    commit = codepin.snap(dev, tools=repo)
    files = _files(dev, commit)
    assert "workflow/validate/experiments/exe.py/inner.txt" in files, f"The root's file vanished: {sorted(files)!r}."
    assert "workflow/validate/experiments/exe.py" not in files, "A borrowed file replaced the root's directory."


def test_no_module_of_the_shared_scripts_directory_is_named_like_a_standard_library_module():
    clashing = [path.name for path in SCRIPTS.glob("*.py") if path.stem in sys.stdlib_module_names]
    assert not clashing, (
        f"codepin puts this directory first on sys.path, so these shadow the standard library: {clashing}."
    )
