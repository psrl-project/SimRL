"""A workspace holds the code at one commit, its own ignored scripts and links to the shared data."""

from __future__ import annotations

import errno
import json
import os
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import pytest
from git_fixtures import git, init_repo, write

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gitwt  # noqa: E402
import pin  # noqa: E402
import registry  # noqa: E402
import workspace  # noqa: E402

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
"""
SCRIPTS_IGNORED = {
    "workflow/validate/experiments/driver.py": "print('driver')\n",
    "workflow/analysis/experiments/run_row.py": "x = 1\n",
    "workflow/analysis/experiments/probes/p.py": "p = 1\n",
    "workflow/analysis/experiments/readers/r.py": "r = 1\n",
    "workflow/analysis/experiments/figures/f.py": "f = 1\n",
}


@pytest.fixture
def repo(tmp_path):
    root = init_repo(tmp_path / "repo")
    write(root, ".gitignore", GITIGNORE)
    write(root, "srl/__init__.py", 'WHO = "head"\n')
    write(root, "workflow/validate/experiments/smoke.py", "x = 1\n")
    write(root, "third_party/pins.json", "{}\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    return root


def linked(repo: Path, name: str, commit: str = "HEAD") -> Path:
    """Return a new linked worktree of `repo` beside it, checked out at `commit`."""
    tree = repo.parent / name
    git(repo, "worktree", "add", "-q", "--detach", str(tree), commit)
    return tree


def leftovers(checkout: Path) -> list[str]:
    """Return the staging files `carry` left anywhere in `checkout`."""
    return sorted(path.relative_to(checkout).as_posix() for path in checkout.rglob(".carry-*"))


def plant(checkout: Path) -> None:
    for rel, text in SCRIPTS_IGNORED.items():
        write(checkout, rel, text)


def test_carry_copies_the_ignored_scripts_the_new_checkout_lacks(repo, tmp_path):
    plant(repo)
    tree = linked(repo, "tree")
    copied = workspace.carry(repo, tree)
    assert copied == sorted(SCRIPTS_IGNORED)
    for rel, text in SCRIPTS_IGNORED.items():
        assert (tree / rel).read_text() == text
    assert git(tree, "status", "--porcelain") == "", "A carried script shows up as a change."


def test_carry_keeps_the_mode_of_a_script(repo, tmp_path):
    plant(repo)
    (repo / "workflow/validate/experiments/driver.py").chmod(0o755)
    tree = linked(repo, "tree")
    workspace.carry(repo, tree)
    assert stat.S_IMODE((tree / "workflow/validate/experiments/driver.py").stat().st_mode) == 0o755


def test_carry_takes_only_the_scripts_the_globs_name(repo, tmp_path):
    write(repo, "workflow/validate/experiments/notes.txt", "not a script\n")
    write(repo, "workflow/validate/experiments/sub/deep.py", "deep = 1\n")
    write(repo, "srl/scratch.py", "scratch = 1\n")
    tree = linked(repo, "tree")
    assert workspace.carry(repo, tree) == []
    assert not (tree / "workflow/validate/experiments/notes.txt").exists()
    assert not (tree / "workflow/validate/experiments/sub").exists()
    assert not (tree / "srl/scratch.py").exists()


def test_carry_never_replaces_a_file_the_new_checkout_tracks(repo, tmp_path):
    write(repo, "workflow/validate/experiments/smoke.py", "x = 2\n")
    tree = linked(repo, "tree")
    assert workspace.carry(repo, tree) == []
    assert (tree / "workflow/validate/experiments/smoke.py").read_text() == "x = 1\n"


def test_carry_skips_a_symlink(repo, tmp_path):
    target = tmp_path / "elsewhere.py"
    target.write_text("outside = 1\n")
    link = repo / "workflow/validate/experiments/linked.py"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    tree = linked(repo, "tree")
    assert workspace.carry(repo, tree) == []
    assert not (tree / "workflow/validate/experiments/linked.py").exists()


def test_carry_refreshes_a_changed_script_and_leaves_an_identical_one_untouched(repo, tmp_path):
    plant(repo)
    tree = linked(repo, "tree")
    workspace.carry(repo, tree)
    untouched = tree / "workflow/analysis/experiments/probes/p.py"
    before = untouched.stat().st_mtime_ns
    write(repo, "workflow/validate/experiments/driver.py", "print('edited')\n")
    assert workspace.carry(repo, tree) == ["workflow/validate/experiments/driver.py"]
    assert (tree / "workflow/validate/experiments/driver.py").read_text() == "print('edited')\n"
    assert untouched.stat().st_mtime_ns == before


def test_carry_from_a_checkout_into_itself_does_nothing(repo):
    plant(repo)
    assert workspace.carry(repo, repo) == []


def test_carry_leaves_no_temporary_file_behind(repo, tmp_path):
    plant(repo)
    tree = linked(repo, "tree")
    workspace.carry(repo, tree)
    left = sorted(p.name for p in (tree / "workflow/validate/experiments").iterdir())
    assert left == ["driver.py", "smoke.py"]


def test_carry_stages_a_script_under_a_name_git_ignores(repo, monkeypatch):
    plant(repo)
    tree = linked(repo, "tree")
    seen = []
    replace = os.replace

    def spy(staged, target):
        seen.append(git(tree, "status", "--porcelain"))
        replace(staged, target)

    monkeypatch.setattr(workspace.os, "replace", spy)
    workspace.carry(repo, tree)
    assert len(seen) == len(SCRIPTS_IGNORED)
    assert set(seen) == {""}, "A script being copied shows up as a change."


def test_carry_removes_its_staged_file_when_the_copy_fails_and_raises_again(repo, monkeypatch):
    plant(repo)
    tree = linked(repo, "tree")

    def full_disk(source, staged):
        Path(staged).write_text("part")
        raise OSError(errno.EDQUOT, "Disk quota exceeded")

    monkeypatch.setattr(workspace.shutil, "copy2", full_disk)
    with pytest.raises(OSError) as raised:
        workspace.carry(repo, tree)
    assert raised.value.errno == errno.EDQUOT
    assert leftovers(tree) == []


def test_carry_removes_its_staged_file_when_interrupted_before_the_rename(repo, monkeypatch):
    plant(repo)
    tree = linked(repo, "tree")

    def interrupted(staged, target):
        raise KeyboardInterrupt

    monkeypatch.setattr(workspace.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        workspace.carry(repo, tree)
    assert leftovers(tree) == []


def test_carry_does_not_take_the_staged_file_of_a_copy_that_was_killed(repo):
    plant(repo)
    write(repo, "workflow/validate/experiments/.carry-999-driver.py", "part\n")
    tree = linked(repo, "tree")
    assert workspace.carry(repo, tree) == sorted(SCRIPTS_IGNORED)
    assert leftovers(tree) == []


def test_carry_refreshes_a_script_whose_only_change_is_its_mode(repo):
    plant(repo)
    tree = linked(repo, "tree")
    workspace.carry(repo, tree)
    driver = "workflow/validate/experiments/driver.py"
    (repo / driver).chmod(0o755)
    assert workspace.carry(repo, tree) == [driver]
    assert stat.S_IMODE((tree / driver).stat().st_mode) == 0o755


def test_link_shared_links_what_every_workspace_shares_and_git_ignores_the_links(repo, tmp_path):
    write(repo, "outputs/keep.txt", "shared\n")
    write(repo, "third_party/vllm/setup.py", "an ignored checkout\n")
    write(repo, "examples/workload/trace.jsonl", "{}\n")
    tree = linked(repo, "tree")
    linked_paths = workspace.link_shared(repo, tree)
    assert linked_paths == ["examples/workload/trace.jsonl", "outputs", "third_party/vllm"]
    assert (tree / "outputs").resolve() == (repo / "outputs").resolve()
    assert (tree / "third_party/vllm/setup.py").read_text() == "an ignored checkout\n"
    assert (tree / "examples/workload/trace.jsonl").is_symlink()
    assert git(tree, "status", "--porcelain") == "", "A link is not ignored by the repository's own rules."


def test_link_shared_replaces_nothing_and_is_idempotent(repo, tmp_path):
    write(repo, "outputs/keep.txt", "shared\n")
    tree = linked(repo, "tree")
    assert workspace.link_shared(repo, tree) == ["outputs"]
    assert workspace.link_shared(repo, tree) == []
    assert not (tree / "third_party/pins.json").is_symlink(), "A tracked file was replaced by a link."


def test_link_shared_leaves_what_the_source_tracks_to_a_tree_of_an_older_commit(tmp_path):
    root = init_repo(tmp_path / "repo")
    write(root, ".gitignore", GITIGNORE)
    write(root, "srl/__init__.py", 'WHO = "head"\n')
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "old")
    write(root, "third_party/pins.json", "{}\n")
    write(root, "third_party/install.sh", "#!/bin/sh\n")
    git(root, "add", "-f", "third_party/pins.json", "third_party/install.sh")
    git(root, "commit", "-q", "-m", "new")
    write(root, "third_party/vllm/setup.py", "an ignored checkout\n")
    tree = linked(root, "tree", "HEAD~1")
    assert workspace.link_shared(root, tree) == ["third_party/vllm"]
    assert not (tree / "third_party/pins.json").exists()
    assert git(tree, "status", "--porcelain") == ""


def test_link_shared_skips_what_the_source_does_not_have(repo, tmp_path):
    tree = linked(repo, "tree")
    assert workspace.link_shared(repo, tree) == []


def test_the_workspaces_directory_is_inside_the_main_checkout_from_any_of_its_worktrees(repo, tmp_path):
    tree = linked(repo, "tree")
    expected = repo.resolve() / "workflow" / "_shared" / "workspaces"
    assert workspace.workspaces_dir(repo).resolve() == expected
    assert workspace.workspaces_dir(tree).resolve() == expected
    assert workspace.registry_path(tree).resolve() == repo.resolve() / "workflow" / "_shared" / "WORKSPACES.md"
    assert workspace.replays_dir(tree).resolve() == expected / "replay"


def test_loading_a_registry_that_does_not_exist_gives_an_empty_one(repo):
    assert workspace.load(repo) == registry.Registry()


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


def test_save_then_load_round_trips_and_keeps_the_previous_text(repo):
    first = registry.Registry(entries=(_entry("alpha"),))
    workspace.save(first, repo)
    assert workspace.load(repo) == first
    second = registry.Registry(entries=(_entry("alpha"), _entry("beta")))
    workspace.save(second, repo)
    path = workspace.registry_path(repo)
    assert registry.parse(path.read_text()) == second
    assert registry.parse(path.with_name("WORKSPACES.md.bak").read_text()) == first


def test_save_refuses_an_inconsistent_registry_and_leaves_the_file_alone(repo):
    good = registry.Registry(entries=(_entry("alpha"),))
    workspace.save(good, repo)
    before = workspace.registry_path(repo).read_text()
    with pytest.raises(registry.RegistryError):
        workspace.save(registry.Registry(entries=(_entry("alpha"), _entry("alpha"))), repo)
    assert workspace.registry_path(repo).read_text() == before


def test_a_registry_with_non_ascii_text_is_stored_as_utf_8_whatever_the_locale(repo, monkeypatch):
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("PYTHONUTF8", "0")
    entry = _entry("alpha")
    entry = registry.Entry(**{**entry.__dict__, "why": "试一个新的准入规则"})
    workspace.save(registry.Registry(entries=(entry,)), repo)
    assert "试一个新的准入规则".encode() in workspace.registry_path(repo).read_bytes()
    assert workspace.load(repo).entries[0].why == "试一个新的准入规则"


def test_a_text_that_cannot_be_encoded_touches_nothing(repo):
    workspace.save(registry.Registry(entries=(_entry("alpha"),)), repo)
    before = workspace.registry_path(repo).read_bytes()
    bad = registry.Entry(**{**_entry("beta").__dict__, "why": "\ud800"})
    with pytest.raises(UnicodeEncodeError):
        workspace.save(registry.Registry(entries=(_entry("alpha"), bad)), repo)
    assert workspace.registry_path(repo).read_bytes() == before
    assert sorted(p.name for p in workspace.registry_path(repo).parent.glob("WORKSPACES.md*")) == ["WORKSPACES.md"]


def test_saving_does_not_leave_the_registry_looking_like_a_change(repo):
    with workspace.registry_lock(repo):
        workspace.save(registry.Registry(entries=(_entry("alpha"),)), repo)
        workspace.save(registry.Registry(entries=(_entry("alpha"), _entry("beta"))), repo)
        assert workspace.registry_path(repo).with_name("WORKSPACES.md.bak").exists()
        assert git(repo, "status", "--porcelain") == ""


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(lambda text: text.replace("try it", "caf\xe9").encode("latin-1"), id="not-utf-8"),
        pytest.param(lambda text: text[: text.index("- status")].encode(), id="truncated"),
        pytest.param(lambda text: text.replace("- status: active", "- status active").encode(), id="bad-line"),
    ],
)
def test_loading_an_unreadable_registry_names_the_file_and_where_the_backup_is(repo, damage):
    workspace.save(registry.Registry(entries=(_entry("alpha"),)), repo)
    path = workspace.registry_path(repo)
    path.write_bytes(damage(path.read_text(encoding="utf-8")))
    with pytest.raises(registry.RegistryError) as raised:
        workspace.load(repo)
    assert str(path) in str(raised.value)
    assert "WORKSPACES.md.bak" in str(raised.value)


def test_the_registry_lock_excludes_a_second_holder(repo):
    lock = workspace.registry_path(repo).with_name(".workspaces.lock")
    with workspace.registry_lock(repo):
        with gitwt.file_lock(lock, blocking=False) as held:
            assert not held, "A second process could take the registry lock."
    with gitwt.file_lock(lock, blocking=False) as held:
        assert held, "The registry lock was not released."


def test_no_module_of_the_shared_scripts_directory_is_named_like_a_standard_library_module():
    clashing = [path.name for path in SCRIPTS.glob("*.py") if path.stem in sys.stdlib_module_names]
    assert not clashing, (
        f"The shared scripts directory is put first on sys.path, so these shadow the standard library: {clashing}."
    )


def test_a_link_points_at_the_absolute_resolved_path_of_what_it_links(repo, tmp_path):
    write(repo, "outputs/keep.txt", "x\n")
    tree = linked(repo, "tree")
    workspace.link_shared(repo, tree)
    assert os.readlink(tree / "outputs") == str((repo / "outputs").resolve())


# --- ensure_replay: building and reusing a replay workspace ---


def test_replay_builds_a_clean_tree_at_the_commit(repo):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    write(repo, "outputs/keep.txt", "shared\n")
    write(repo, "third_party/vllm/setup.py", "an ignored checkout\n")
    commit = pin.snap(repo)
    tree = workspace.ensure_replay(commit, repo)
    assert (tree / "srl" / "__init__.py").read_text() == 'WHO = "dirty"\n'
    assert git(tree, "rev-parse", "HEAD").strip() == commit
    assert git(tree, "status", "--porcelain") == "", "The replay workspace is not clean."
    assert (tree / "outputs").is_symlink() and (tree / "outputs" / "keep.txt").read_text() == "shared\n"
    assert (tree / "third_party" / "vllm").is_symlink(), "An ignored third_party checkout was not linked."
    assert not (tree / "third_party" / "pins.json").is_symlink(), "A tracked file was replaced by a link."


def test_replay_survives_its_directory_being_deleted(repo):
    commit = pin.snap(repo)
    first = workspace.ensure_replay(commit, repo)
    shutil.rmtree(first)
    assert workspace.ensure_replay(commit, repo) == first
    assert (first / "srl" / "__init__.py").is_file()


def test_a_replay_a_run_wrote_into_is_reported_and_kept(repo):
    commit = pin.snap(repo)
    tree = workspace.ensure_replay(commit, repo)
    write(tree, "session1/bundle.txt", "result\n")
    with pytest.raises(workspace.WorkspaceError, match="session1") as refused:
        workspace.ensure_replay(commit, repo)
    assert f"git worktree remove --force {tree}" in str(refused.value), "The message does not name the way out."
    assert (tree / "session1" / "bundle.txt").read_text() == "result\n", "A result a run wrote was deleted."


def test_a_modified_tracked_file_is_reported(repo):
    commit = pin.snap(repo)
    tree = workspace.ensure_replay(commit, repo)
    write(tree, "srl/__init__.py", 'WHO = "edited in the tree"\n')
    with pytest.raises(workspace.WorkspaceError, match="srl/__init__.py"):
        workspace.ensure_replay(commit, repo)


def test_a_tree_at_the_wrong_commit_is_rebuilt(repo):
    first = pin.snap(repo)
    tree = workspace.ensure_replay(first, repo)
    write(repo, "srl/__init__.py", 'WHO = "second"\n')
    git(repo, "commit", "-q", "-am", "second")
    git(tree, "checkout", "-q", "--detach", git(repo, "rev-parse", "HEAD").strip())
    assert git(tree, "rev-parse", "HEAD").strip() != first
    assert workspace.ensure_replay(first, repo) == tree
    assert git(tree, "rev-parse", "HEAD").strip() == first, "A tree at another commit was reused."


def _killed_add(repo: Path, commit: str) -> Path:
    """Leave what a killed `ensure_replay` leaves: its lock file and a locked tree with nothing checked out."""
    replays = workspace.replays_dir(repo)
    replays.mkdir(parents=True, exist_ok=True)
    (replays / f".lock-{commit[:12]}").touch()
    tree = replays / commit[:12]
    git(repo, "worktree", "add", "--no-checkout", "--lock", "--detach", "-q", str(tree), commit)
    return tree


def test_a_tree_whose_add_was_killed_is_rebuilt(repo):
    commit = pin.snap(repo)
    tree = _killed_add(repo, commit)
    assert workspace.ensure_replay(commit, repo) == tree
    assert (tree / "srl" / "__init__.py").is_file() and git(tree, "status", "--porcelain") == ""
    assert git(tree, "rev-parse", "HEAD").strip() == commit


def test_a_locked_tree_whose_directory_is_gone_is_rebuilt(repo):
    commit = pin.snap(repo)
    shutil.rmtree(_killed_add(repo, commit))
    tree = workspace.ensure_replay(commit, repo)
    assert (tree / "srl" / "__init__.py").is_file() and git(tree, "status", "--porcelain") == ""


def _registered(repo: Path) -> str:
    return git(repo, "worktree", "list", "--porcelain")


def test_gc_removes_the_registration_of_a_locked_tree(repo):
    commit = pin.snap(repo)
    tree = _killed_add(repo, commit)
    old = time.time() - 10 * 86400
    os.utime(tree, (old, old))
    assert workspace.gc_replays(1.0, repo) == [tree]
    assert not tree.exists() and str(tree) not in _registered(repo), "gc left a locked registration behind."


def test_a_plain_directory_under_a_tree_path_is_replaced_by_the_tree(tmp_path):
    repo = init_repo(tmp_path / "inside")
    write(repo, ".gitignore", GITIGNORE)
    write(repo, "srl/__init__.py", 'WHO = "head"\n')
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "init")
    commit = git(repo, "rev-parse", "HEAD").strip()
    replays = workspace.replays_dir(repo)
    (replays / commit[:12]).mkdir(parents=True)
    tree = workspace.ensure_replay(commit, repo)
    assert (tree / ".git").is_file(), "A plain directory was taken for the replay workspace."
    assert git(tree, "rev-parse", "HEAD").strip() == commit and (tree / "srl" / "__init__.py").is_file()


def test_replay_refuses_to_return_a_tree_it_could_not_discard(repo, monkeypatch):
    first = pin.snap(repo)
    tree = workspace.ensure_replay(first, repo)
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
        workspace.ensure_replay(first, repo)


def test_replay_records_the_use(repo):
    commit = pin.snap(repo)
    workspace.ensure_replay(commit, repo)
    replays = workspace.replays_dir(repo)
    assert (replays / f".used-{commit[:12]}").exists(), "A replay workspace has no use marker for gc."


def test_replay_and_gc_leave_the_registration_of_a_worktree_whose_directory_is_missing(repo, tmp_path):
    ghost = tmp_path / "ghost"
    git(repo, "worktree", "add", "--detach", "-q", str(ghost))
    shutil.rmtree(ghost)
    commit = pin.snap(repo)
    workspace.ensure_replay(commit, repo)
    assert str(ghost) in _registered(repo), "ensure_replay dropped a registration it does not own."
    replays = workspace.replays_dir(repo)
    old = time.time() - 10 * 86400
    os.utime(replays / f".used-{commit[:12]}", (old, old))
    assert [path.name for path in workspace.gc_replays(1.0, repo)] == [commit[:12]]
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
    replays = workspace.replays_dir(repo)
    replays.mkdir(parents=True)
    link = replays / commit[:12]
    link.symlink_to(borrowed)
    return commit, link, borrowed


def test_replay_refuses_a_tree_that_is_a_symlink_to_another_worktree_and_leaves_that_worktree(repo, tmp_path):
    commit, link, borrowed = _link_tree_to_a_worktree_at_an_older_commit(repo, tmp_path)
    with pytest.raises(gitwt.GitError, match="symlink"):
        workspace.ensure_replay(commit, repo)
    assert link.is_symlink(), "The link was deleted."
    result = borrowed / "outputs" / "result.jsonl"
    assert result.read_text() == "kept\n", "A worktree the tree linked to lost a file."
    assert str(borrowed) in _registered(repo), "A worktree the tree linked to lost its registration."


def test_replay_names_a_broken_symlink_instead_of_failing_in_git(repo):
    commit = git(repo, "rev-parse", "HEAD").strip()
    replays = workspace.replays_dir(repo)
    replays.mkdir(parents=True)
    link = replays / commit[:12]
    link.symlink_to(replays / "nowhere")
    with pytest.raises(gitwt.GitError, match="symlink") as refused:
        workspace.ensure_replay(commit, repo)
    assert "already exists" not in str(refused.value), f"Git failed in place of the symlink check: {refused.value}."
    assert link.is_symlink() and not link.exists(), "The link was changed."


def test_gc_skips_a_tree_whose_lock_is_held(repo):
    commit = pin.snap(repo)
    workspace.ensure_replay(commit, repo)
    replays = workspace.replays_dir(repo)
    old = time.time() - 10 * 86400
    os.utime(replays / f".used-{commit[:12]}", (old, old))
    with gitwt.file_lock(replays / f".lock-{commit[:12]}"):
        removed = workspace.gc_replays(1.0, repo)
    assert removed == [] and (replays / commit[:12]).is_dir(), "gc removed a tree another process holds."


def test_gc_keeps_a_tree_that_holds_changes(repo):
    commit = pin.snap(repo)
    tree = workspace.ensure_replay(commit, repo)
    write(tree, "session1/bundle.txt", "result\n")
    replays = workspace.replays_dir(repo)
    old = time.time() - 10 * 86400
    os.utime(replays / f".used-{commit[:12]}", (old, old))
    assert workspace.gc_replays(1.0, repo) == []
    assert (tree / "session1" / "bundle.txt").read_text() == "result\n", "gc deleted a result a run wrote."


def test_a_tree_whose_git_file_points_nowhere_holds_no_changes(repo, tmp_path):
    tree = tmp_path / "dangling"
    write(tree, ".git", "gitdir: /nonexistent/worktrees/dangling\n")
    held = workspace._holds_changes(repo, tree)
    assert held is False, "A tree git cannot read was taken for one that holds changes."


def test_a_locked_tree_holds_no_changes(repo):
    commit = pin.snap(repo)
    tree = _killed_add(repo, commit)
    assert (tree / "srl").exists() is False, "The killed build is expected to have nothing checked out."
    assert workspace._holds_changes(repo, tree) is False, "A killed build was taken for a tree that holds changes."


def test_a_plain_directory_inside_the_repository_holds_no_changes(repo):
    write(repo, "plain/result.txt", "x\n")
    held = workspace._holds_changes(repo, repo / "plain")
    assert held is False, "git answered with the state of the outer repository."


def test_unplaced_changes_names_a_modified_tracked_path_that_has_a_space(repo):
    write(repo, "srl/with space.py", "x = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "spaced")
    tree = linked(repo, "tree")
    write(tree, "srl/with space.py", "x = 2\n")
    assert workspace._unplaced_changes(tree) == [" M srl/with space.py"]


def test_unplaced_changes_names_an_untracked_file_whose_name_is_not_utf_8(repo):
    tree = linked(repo, "tree")
    name = os.fsdecode(b"srl/caf\xe9.py")
    (tree / name).write_text("x = 1\n")
    assert workspace._unplaced_changes(tree) == [f"?? {name}"]


def test_unplaced_changes_lists_a_staged_rename_once_and_keeps_the_entry_after_it(repo):
    write(repo, "srl/old_name.py", "x = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "named")
    tree = linked(repo, "tree")
    git(tree, "mv", "srl/old_name.py", "srl/new_name.py")
    write(tree, "zzz_after.txt", "after\n")
    assert workspace._unplaced_changes(tree) == ["R  srl/new_name.py", "?? zzz_after.txt"]


def test_gc_checks_the_age_again_once_it_holds_the_lock(repo, monkeypatch):
    commit = pin.snap(repo)
    tree = workspace.ensure_replay(commit, repo)
    ages = iter([0.0, time.time()])
    monkeypatch.setattr(workspace, "_last_use", lambda replays_dir, tree_dir: next(ages))
    assert workspace.gc_replays(1.0, repo) == []
    assert tree.is_dir(), "gc removed a tree that was run again while it waited for the lock."


def test_gc_only_touches_the_replays_ensure_replay_built(repo, tmp_path):
    commit = pin.snap(repo)
    own = workspace.ensure_replay(commit, repo)
    replays = workspace.replays_dir(repo)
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

    assert workspace.gc_replays(0.0, repo) == [own]

    assert not own.exists()
    assert foreign.is_dir() and str(foreign) in _registered(repo), "gc removed a worktree it did not build."
    assert (results / "table.csv").read_text() == "keep\n", "gc deleted a plain directory."
    assert link.is_symlink() and (elsewhere / "data.txt").read_text() == "keep\n", "gc followed a symlink."
    assert (unowned / "data.txt").read_text() == "keep\n", "gc deleted a directory with no lock."


def test_gc_also_removes_the_registration(repo):
    commit = pin.snap(repo)
    tree = workspace.ensure_replay(commit, repo)
    assert str(tree) in _registered(repo)
    replays = workspace.replays_dir(repo)
    old = time.time() - 10 * 86400
    os.utime(replays / f".used-{commit[:12]}", (old, old))
    assert workspace.gc_replays(1.0, repo) == [tree]
    assert str(tree) not in _registered(repo), "gc left the registration of a tree it removed."


def test_gc_removes_an_old_replay_and_never_what_outputs_links_to(repo):
    write(repo, "outputs/keep.txt", "shared\n")
    commit = pin.snap(repo)
    tree = workspace.ensure_replay(commit, repo)
    pin.launch(tree, commit, ["true"])
    replays = workspace.replays_dir(repo)
    marker = replays / f".used-{commit[:12]}"
    old = time.time() - 10 * 86400
    os.utime(marker, (old, old))
    removed = workspace.gc_replays(1.0, repo)
    assert [path.name for path in removed] == [commit[:12]]
    assert not (replays / commit[:12]).exists()
    assert (repo / "outputs" / "keep.txt").read_text() == "shared\n", "gc followed the outputs link."
    assert git(repo, "rev-parse", f"{pin.REF_PREFIX}{commit}").strip() == commit, "gc dropped the commit's ref."


def test_gc_keeps_a_recently_used_replay(repo):
    commit = pin.snap(repo)
    tree = workspace.ensure_replay(commit, repo)
    pin.launch(tree, commit, ["true"])
    assert workspace.gc_replays(1.0, repo) == []
    replays = workspace.replays_dir(repo)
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
    os.utime(workspace.replays_dir(repo) / f".used-{commit[:12]}", (old, old))


def test_a_replay_of_a_commit_that_predates_the_ignore_rules_is_not_dirty_for_what_carry_placed(old_commit):
    repo, old = old_commit
    tree = workspace.ensure_replay(old, repo)
    assert (tree / "workflow/analysis/experiments/probes/p.py").is_file(), "carry placed no script."
    assert (tree / "outputs").is_symlink() and (tree / "examples/workload/trace.jsonl").is_symlink()
    assert git(tree, "status", "--porcelain") != "", (
        "The commit must predate the rules for this test to mean anything."
    )
    assert workspace.ensure_replay(old, repo) == tree, "A second call did not accept the workspace it built."


def test_gc_removes_a_replay_of_an_old_commit_whose_only_changes_are_what_carry_placed(old_commit):
    repo, old = old_commit
    tree = workspace.ensure_replay(old, repo)
    _aged(repo, old)
    assert workspace.gc_replays(0.0, repo) == [tree]
    assert not tree.exists()


def test_a_tracked_file_edited_in_a_replay_of_an_old_commit_is_still_reported(old_commit):
    repo, old = old_commit
    tree = workspace.ensure_replay(old, repo)
    write(tree, "srl/__init__.py", 'WHO = "edited"\n')
    with pytest.raises(workspace.WorkspaceError) as refused:
        workspace.ensure_replay(old, repo)
    assert "srl/__init__.py" in str(refused.value)


def test_a_tracked_script_edited_in_a_replay_is_still_reported_though_it_matches_the_carry_globs(old_commit):
    repo, old = old_commit
    tree = workspace.ensure_replay(old, repo)
    write(tree, "workflow/validate/experiments/smoke.py", "x = 2\n")
    with pytest.raises(workspace.WorkspaceError) as refused:
        workspace.ensure_replay(old, repo)
    assert "smoke.py" in str(refused.value)


def test_a_new_untracked_file_in_a_replay_of_an_old_commit_is_still_reported(old_commit):
    repo, old = old_commit
    tree = workspace.ensure_replay(old, repo)
    write(tree, "result.json", "{}\n")
    with pytest.raises(workspace.WorkspaceError) as refused:
        workspace.ensure_replay(old, repo)
    assert "result.json" in str(refused.value)


def test_a_file_under_a_carried_directory_that_carry_does_not_place_is_still_reported(old_commit):
    repo, old = old_commit
    tree = workspace.ensure_replay(old, repo)
    write(tree, "workflow/validate/experiments/sub/result.py", "x = 1\n")
    write(tree, "vendor/workflow/validate/experiments/copy.py", "x = 1\n")
    with pytest.raises(workspace.WorkspaceError) as refused:
        workspace.ensure_replay(old, repo)
    assert "sub/result.py" in str(refused.value), "A glob crossed a directory separator."
    assert "vendor/workflow/validate/experiments/copy.py" in str(refused.value), "A glob matched from the right."


def test_gc_keeps_a_replay_of_an_old_commit_that_holds_a_result(old_commit):
    repo, old = old_commit
    tree = workspace.ensure_replay(old, repo)
    write(tree, "result.json", "{}\n")
    _aged(repo, old)
    assert workspace.gc_replays(0.0, repo) == []
    assert (tree / "result.json").is_file(), "gc deleted a result a run wrote."


# --- concurrency, and a linked worktree as the checkout the caller names ---


def test_concurrent_replay_calls_agree(repo):
    commit = pin.snap(repo)
    workers = 6
    start = threading.Barrier(workers)

    def build(_):
        start.wait()
        return workspace.ensure_replay(commit, repo)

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
    tree = workspace.ensure_replay(commit, other)
    assert tree.resolve() == repo.resolve() / "workflow" / "_shared" / "workspaces" / "replay" / commit[:12]
    assert os.readlink(tree / "outputs") == str((repo / "outputs").resolve()), "outputs was not linked from the main."
    assert (tree / driver).read_text() == SCRIPTS_IGNORED[driver], "A script of the main checkout was not carried."


def test_gc_from_a_linked_worktree_removes_the_replay_in_the_main_checkout(repo):
    commit = pin.snap(repo)
    tree = workspace.ensure_replay(commit, repo)
    _aged(repo, commit)
    removed = workspace.gc_replays(0.0, linked(repo, "other"))
    assert [path.resolve() for path in removed] == [tree.resolve()]
    assert not tree.exists()


def test_run_root_from_a_linked_worktree_runs_the_snapshot_of_the_main_checkout(repo, capfd):
    plant(repo)
    write(repo, "outputs/keep.txt", "shared\n")
    write(repo, "srl/__init__.py", 'WHO = "dirty main"\n')
    other = linked(repo, "other")
    write(other, "srl/__init__.py", 'WHO = "dirty other"\n')
    show = [
        sys.executable,
        "-c",
        "import os; print(open('srl/__init__.py').read().strip()); print(open('outputs/keep.txt').read().strip());"
        " print(os.path.exists('workflow/validate/experiments/driver.py'))",
    ]
    done = workspace.run("root", show, root=other)
    assert capfd.readouterr().out.splitlines() == ['WHO = "dirty main"', "shared", "True"]
    assert done.commit == pin.snap(repo)
    assert (workspace.replays_dir(repo) / done.commit[:12]).is_dir()


# --- run: pinning a command to root, a commit, or (from Task 6) a dev workspace ---


def test_run_root_runs_the_snapshot_of_the_main_checkout_in_a_replay_workspace(repo, capfd):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    show = [sys.executable, "-c", "import os; print(os.getcwd()); print(open('srl/__init__.py').read().strip())"]
    done = workspace.run("root", show, root=repo)
    expected = workspace.replays_dir(repo) / done.commit[:12]
    cwd, content = capfd.readouterr().out.splitlines()
    assert expected.is_dir() and done.returncode == 0
    assert Path(cwd).resolve() == expected.resolve(), "The command did not run in the replay workspace."
    assert content == 'WHO = "dirty"', "The command did not see the edited file of the main checkout."
    assert done.commit == pin.snap(repo)


def test_a_run_from_root_sees_the_commit_root_and_scratch_plugins_of_the_main_checkout(repo, capfd):
    plant(repo)
    script = (
        "import os; print(os.environ['SIMRL_CODE_COMMIT']); print(os.environ['SIMRL_CODE_ROOT']);"
        " print(os.path.exists('workflow/analysis/experiments/probes/p.py'))"
    )
    done = workspace.run("root", [sys.executable, "-c", script], root=repo)
    commit, code_root, plugin = capfd.readouterr().out.split()
    assert commit == done.commit and code_root == str(workspace.replays_dir(repo) / done.commit[:12])
    assert plugin == "True", "The scratch plugin of the main checkout did not reach the replay workspace."


def test_a_second_run_from_root_refreshes_a_plugin_that_changed_without_changing_the_commit(repo, capfd):
    plant(repo)
    show = [sys.executable, "-c", "print(open('workflow/analysis/experiments/probes/p.py').read().strip())"]
    first = workspace.run("root", show, root=repo)
    write(repo, "workflow/analysis/experiments/probes/p.py", "p = 2\n")
    second = workspace.run("root", show, root=repo)
    assert first.commit == second.commit, "A plugin changed the code identity."
    assert capfd.readouterr().out.split("\n")[:2] == ["p = 1", "p = 2"]


def test_run_commit_runs_that_commit(repo, capfd):
    head = git(repo, "rev-parse", "HEAD").strip()
    done = workspace.run(None, [sys.executable, "-c", "print(1)"], commit=head, root=repo)
    assert done.commit == head and capfd.readouterr().out.strip() == "1"


def test_run_needs_exactly_one_of_a_target_and_a_commit(repo):
    with pytest.raises(workspace.WorkspaceError, match="exactly one"):
        workspace.run(None, ["true"], root=repo)
    with pytest.raises(workspace.WorkspaceError, match="exactly one"):
        workspace.run("root", ["true"], commit="HEAD", root=repo)


def test_run_names_a_workspace_that_does_not_exist(repo):
    with pytest.raises(workspace.WorkspaceError, match="ghost"):
        workspace.run("ghost", ["true"], root=repo)


# --- workspace.main: the CLI wrapper around run and gc ---


def _cli(repo, *args):
    return workspace.main(["--root", str(repo), *args])


def test_cli_run_needs_a_command(repo, capsys):
    with pytest.raises(SystemExit) as stop:
        _cli(repo, "run", "root")
    assert stop.value.code == 2 and "needs a command" in capsys.readouterr().err, "The exit is not from the check."


def test_cli_run_refuses_an_unknown_commit(repo, capsys):
    assert _cli(repo, "run", "--commit", "deadbeef", "--", "true") == 1
    assert "deadbeef" in capsys.readouterr().err


def test_cli_run_reports_a_signal_kill_with_the_shell_convention(repo):
    assert _cli(repo, "run", "root", "--", "sh", "-c", "kill -9 $$") == 137


def test_cli_run_reports_a_command_that_cannot_be_started(repo, capsys):
    assert _cli(repo, "run", "root", "--", "definitely-not-a-command") == 127
    assert "Cannot start the command" in capsys.readouterr().err


def test_cli_run_reports_a_command_that_cannot_be_executed(repo, tmp_path, capsys):
    script = tmp_path / "plain.sh"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o644)
    assert _cli(repo, "run", "root", "--", str(script)) == 126
    assert "Cannot execute the command" in capsys.readouterr().err


def test_cli_run_reports_a_command_the_kernel_cannot_execute_without_a_traceback(repo, tmp_path, capsys):
    script = tmp_path / "no_shebang.sh"
    script.write_text("echo hello\n")
    script.chmod(0o755)
    assert _cli(repo, "run", "root", "--", str(script)) == 126
    err = capsys.readouterr().err
    assert "Cannot execute the command" in err and "Exec format error" in err


def test_cli_run_passes_the_exit_code_of_the_command_through(repo):
    assert _cli(repo, "run", "root", "--", sys.executable, "-c", "import sys; sys.exit(3)") == 3


def test_cli_gc_prints_what_it_removed_and_exits_0(repo, capsys):
    commit = pin.snap(repo)
    tree = workspace.ensure_replay(commit, repo)
    _aged(repo, commit)
    assert _cli(repo, "gc", "--older-than-days", "0") == 0
    assert capsys.readouterr().out.strip() == str(tree)
    assert not tree.exists()


# --- dev workspaces: new, ls, check and note ---


def at(hour: int) -> datetime:
    return datetime(2026, 11, 18, hour, 0, tzinfo=timezone.utc)


def head(path: Path) -> str:
    return git(path, "rev-parse", "HEAD").strip()


def new(repo: Path, name: str, source: str = "root", hour: int = 10) -> workspace.Created:
    return workspace.new_dev(name, source=source, why=f"why {name}", root=repo, now=at(hour))


def where(repo: Path, name: str) -> Path:
    return workspace.workspaces_dir(repo) / name


def test_new_from_root_makes_a_workspace_on_its_own_branch_at_the_head_of_root(repo):
    created = workspace.new_dev("alpha", source="root", why="try a new gate", root=repo, now=at(10))
    path = where(repo, "alpha")
    assert created.path.resolve() == path.resolve() and created.forked_at == head(repo)
    assert git(path, "rev-parse", "--abbrev-ref", "HEAD").strip() == "ws/alpha"
    assert head(path) == head(repo)
    entry = registry.get(workspace.load(repo), "alpha")
    assert (entry.parent, entry.status, entry.forked_at, entry.why) == ("root", "active", head(repo), "try a new gate")
    assert entry.created == entry.last_used == "2026-11-18T10:00:00+00:00"
    assert not registry.is_frozen(workspace.load(repo), "alpha")


def test_a_new_workspace_holds_the_ignored_scripts_and_the_links_and_is_clean(repo):
    plant(repo)
    write(repo, "outputs/keep.txt", "shared\n")
    new(repo, "alpha")
    path = where(repo, "alpha")
    assert (path / "workflow/validate/experiments/driver.py").read_text() == "print('driver')\n"
    assert (path / "outputs").is_symlink()
    assert git(path, "status", "--porcelain") == ""


def test_a_child_forks_from_the_head_of_its_parent_takes_its_scripts_and_freezes_it(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "workflow/validate/experiments/mine.py", "mine = 1\n")
    write(alpha, "srl/new.py", "x = 1\n")
    git(alpha, "add", "srl/new.py")
    git(alpha, "commit", "-q", "-m", "work")
    new(repo, "beta", source="alpha", hour=11)
    beta = where(repo, "beta")
    assert (beta / "workflow/validate/experiments/mine.py").is_file()
    assert (beta / "srl/new.py").is_file(), "The child did not start from the head of its parent."
    reg = workspace.load(repo)
    assert registry.get(reg, "beta").forked_at == head(alpha)
    assert registry.get(reg, "alpha").frozen_head == head(alpha) and registry.is_frozen(reg, "alpha")


def test_several_children_can_fork_from_the_same_parent(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    new(repo, "gamma", source="alpha")
    assert [e.name for e in registry.children(workspace.load(repo), "alpha")] == ["beta", "gamma"]


def test_a_parent_with_uncommitted_changes_is_refused_and_the_files_are_named(repo):
    new(repo, "alpha")
    write(where(repo, "alpha"), "srl/dirty.py", "x\n")
    with pytest.raises(workspace.WorkspaceError, match="srl/dirty.py"):
        new(repo, "beta", source="alpha")
    assert not where(repo, "beta").exists() and registry.get(workspace.load(repo), "beta") is None


def test_a_dirty_root_only_warns_and_its_changes_do_not_reach_the_child(repo):
    write(repo, "srl/wip.py", "wip\n")
    created = new(repo, "alpha")
    assert any("uncommitted" in warning for warning in created.warnings)
    assert not (where(repo, "alpha") / "srl/wip.py").exists()


@pytest.mark.parametrize("name", ["Bad Name", "root", "replay", "-x", ""])
def test_a_bad_name_is_refused(repo, name):
    with pytest.raises(workspace.WorkspaceError):
        new(repo, name)


@pytest.mark.parametrize("why", ["", " padded", "two\nlines", "a\rb", "a\u2028b"])
def test_a_reason_that_is_not_one_plain_line_is_refused_before_anything_is_built(repo, why):
    with pytest.raises(workspace.WorkspaceError, match="reason"):
        workspace.new_dev("alpha", source="root", why=why, root=repo, now=at(10))
    assert not where(repo, "alpha").exists()


def test_a_registered_name_is_never_reused_closed_ones_included(repo):
    closed = registry.Entry(
        name="old",
        parent="root",
        branch="ws/old",
        path=f"{registry.WORKSPACES_REL}/old",
        status="merged",
        created="2026-11-17T10:00:00+00:00",
        last_used="2026-11-17T10:00:00+00:00",
        forked_at="a" * 40,
        why="done",
        closed_at="2026-11-17T12:00:00+00:00",
        result="b" * 40,
    )
    workspace.save(registry.Registry(entries=(closed,)), repo)
    with pytest.raises(workspace.WorkspaceError, match="already registered"):
        new(repo, "old")
    with pytest.raises(workspace.WorkspaceError, match="no live workspace"):
        new(repo, "fresh", source="old")


def test_a_source_that_is_not_registered_is_refused(repo):
    with pytest.raises(workspace.WorkspaceError, match="no live workspace"):
        new(repo, "alpha", source="ghost")


def test_the_limit_on_live_workspaces_stops_a_new_one_and_names_the_live_ones(repo):
    workspace.save(registry.Registry(max_live=1), repo)
    new(repo, "alpha")
    with pytest.raises(workspace.WorkspaceLimit, match="alpha"):
        new(repo, "beta")
    assert issubclass(workspace.WorkspaceLimit, workspace.WorkspaceError)
    assert not where(repo, "beta").exists()


def test_a_failure_after_the_worktree_exists_leaves_nothing_behind(repo, monkeypatch):
    def boom(source, dest):
        raise RuntimeError("disk full")

    monkeypatch.setattr(workspace, "carry", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        new(repo, "alpha")
    assert not where(repo, "alpha").exists()
    assert git(repo, "branch", "--list", "ws/alpha") == ""
    assert "alpha" not in git(repo, "worktree", "list", "--porcelain")
    assert workspace.load(repo) == registry.Registry()


def _nothing_of(repo: Path, name: str) -> None:
    """Assert that no directory, branch or registration of the workspace `name` is left."""
    assert not where(repo, name).exists()
    assert git(repo, "branch", "--list", f"ws/{name}") == ""
    assert name not in git(repo, "worktree", "list", "--porcelain")


@pytest.mark.parametrize("keeps_directory", [True, False], ids=["directory-kept", "directory-removed"])
def test_a_failed_worktree_add_leaves_nothing_behind_and_the_name_can_be_made_again(
    repo, monkeypatch, keeps_directory
):
    real = gitwt.add_worktree

    def add_then_fail(root, tree, ref, **kwargs):
        real(root, tree, ref, **kwargs)
        if not keeps_directory:
            git(root, "worktree", "remove", "--force", str(tree))
        raise gitwt.GitError("The checkout failed.")

    monkeypatch.setattr(gitwt, "add_worktree", add_then_fail)
    with pytest.raises(gitwt.GitError, match="checkout failed"):
        new(repo, "alpha")
    _nothing_of(repo, "alpha")
    assert workspace.load(repo) == registry.Registry()
    monkeypatch.setattr(gitwt, "add_worktree", real)
    new(repo, "alpha")
    assert registry.get(workspace.load(repo), "alpha") is not None


def test_a_branch_that_is_already_there_refuses_before_anything_is_built_and_names_the_way_out(repo):
    git(repo, "branch", "ws/alpha")
    with pytest.raises(workspace.WorkspaceError, match="already exists") as refused:
        new(repo, "alpha")
    message = str(refused.value)
    assert "git branch -D ws/alpha" in message
    assert f"git worktree remove --force --force {shlex.quote(str(where(repo, 'alpha')))}" in message
    assert not where(repo, "alpha").exists() and workspace.load(repo) == registry.Registry()
    assert git(repo, "branch", "--list", "ws/alpha").strip() == "ws/alpha", (
        "A branch this call did not make was deleted."
    )


def test_a_directory_that_is_already_there_names_the_way_out(repo):
    where(repo, "alpha").mkdir(parents=True)
    with pytest.raises(workspace.WorkspaceError, match="already exists") as refused:
        new(repo, "alpha")
    assert "git worktree remove --force" in str(refused.value) and "git branch -D ws/alpha" in str(refused.value)
    assert where(repo, "alpha").is_dir() and workspace.load(repo) == registry.Registry()


def test_a_parent_that_moved_from_its_frozen_head_is_refused(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/sneaky.py", "x = 1\n")
    git(alpha, "add", "srl/sneaky.py")
    git(alpha, "commit", "-q", "-m", "sneaky")
    with pytest.raises(workspace.WorkspaceError, match="frozen"):
        new(repo, "gamma", source="alpha")
    _nothing_of(repo, "gamma")


def test_a_parent_whose_directory_is_gone_is_refused(repo):
    new(repo, "alpha")
    shutil.rmtree(where(repo, "alpha"))
    with pytest.raises(workspace.WorkspaceError, match="gone"):
        new(repo, "beta", source="alpha")
    _nothing_of(repo, "beta")


@pytest.mark.parametrize(
    ("switch", "named"),
    [(("switch", "-q", "-c", "elsewhere"), "elsewhere"), (("switch", "-q", "--detach"), "no branch")],
    ids=["other-branch", "detached-head"],
)
def test_a_parent_that_is_not_on_its_registered_branch_is_refused_naming_both(repo, switch, named):
    new(repo, "alpha")
    git(where(repo, "alpha"), *switch)
    with pytest.raises(workspace.WorkspaceError) as refused:
        new(repo, "beta", source="alpha")
    assert named in str(refused.value) and "ws/alpha" in str(refused.value)
    _nothing_of(repo, "beta")


def test_new_refuses_to_build_on_an_inconsistent_registry(repo):
    entry = registry.Entry(
        name="a",
        parent="root",
        branch="ws/a",
        path=f"{registry.WORKSPACES_REL}/a",
        status="active",
        created="2026-11-18T10:00:00+00:00",
        last_used="2026-11-18T10:00:00+00:00",
        forked_at="a" * 40,
        why="w",
    )
    path = workspace.registry_path(repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(registry.render(registry.Registry(entries=(entry, entry))))
    with pytest.raises(workspace.WorkspaceError, match="inconsistent"):
        new(repo, "beta")


def test_two_callers_making_the_same_name_get_one_workspace(repo):
    def attempt(_):
        try:
            new(repo, "alpha")
        except workspace.WorkspaceError as error:
            return error
        return None

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(attempt, range(4)))
    assert sum(result is None for result in results) == 1, results
    assert [e.name for e in workspace.load(repo).entries] == ["alpha"]


def test_ls_lists_root_dev_and_replay_workspaces(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/new.py", "x = 1\n")
    git(alpha, "add", "srl/new.py")
    git(alpha, "commit", "-q", "-m", "work")
    new(repo, "beta", source="alpha")
    replay = workspace.ensure_replay(head(repo), repo)
    rows = {row["name"]: row for row in workspace.describe(repo, now=at(12))}
    assert rows["root"]["kind"] == "root"
    assert rows["alpha"]["kind"] == "dev" and rows["alpha"]["frozen"] and rows["alpha"]["clean"]
    assert rows["alpha"]["ahead"] == 1 and rows["alpha"]["idle_days"] == pytest.approx(2 / 24, abs=0.01)
    assert rows["beta"]["parent"] == "alpha" and rows["beta"]["ahead"] == 0 and not rows["beta"]["frozen"]
    assert rows[replay.name]["kind"] == "replay"


def test_ls_reports_an_uncommitted_change_as_not_clean(repo):
    new(repo, "alpha")
    write(where(repo, "alpha"), "srl/dirty.py", "x\n")
    assert not {row["name"]: row for row in workspace.describe(repo)}["alpha"]["clean"]


@pytest.mark.parametrize(
    ("stamp", "idle"),
    [("2026-11-18T10:00:00", pytest.approx(2 / 24, abs=0.01)), ("yesterday", None)],
    ids=["no-zone-is-read-as-utc", "not-a-time-leaves-idleness-out"],
)
def test_ls_survives_a_hand_edited_last_used_that_a_check_would_report(repo, stamp, idle):
    new(repo, "alpha")
    path = workspace.registry_path(repo)
    path.write_text(path.read_text().replace("- last_used: 2026-11-18T10:00:00+00:00", f"- last_used: {stamp}"))
    row = {row["name"]: row for row in workspace.describe(repo, now=at(12))}["alpha"]
    assert row.get("idle_days") == idle and row["clean"]


def test_ls_gives_a_workspace_whose_directory_is_gone_a_problem_and_the_table_shows_it(repo):
    new(repo, "alpha")
    shutil.rmtree(where(repo, "alpha"))
    rows = workspace.describe(repo)
    row = {row["name"]: row for row in rows}["alpha"]
    assert "missing" in row["problem"] and "clean" not in row
    lines = workspace.format_rows(rows).splitlines()
    assert lines[0].split()[-1] == "problem" and len(lines) == len(rows) + 1
    assert any(line.startswith("alpha") and "missing" in line for line in lines)


def test_a_problem_of_several_lines_stays_one_line_of_the_table(repo):
    rows = [{"name": "x", "kind": "dev", "problem": "git failed:\nfatal: bad\n"}]
    lines = workspace.format_rows(rows).splitlines()
    assert len(lines) == 2 and lines[1].endswith("git failed: fatal: bad")


def test_ls_rows_are_json_and_the_table_has_a_line_per_workspace(repo):
    new(repo, "alpha")
    rows = workspace.describe(repo)
    assert json.loads(json.dumps(rows)) == rows
    text = workspace.format_rows(rows)
    assert len(text.splitlines()) == len(rows) + 1 and "alpha" in text and "why alpha" in text


def test_check_has_nothing_to_say_about_a_healthy_registry(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    assert workspace.check(repo)[0] == []


def test_check_names_a_workspace_whose_directory_is_gone(repo):
    new(repo, "alpha")
    shutil.rmtree(where(repo, "alpha"))
    problems, _ = workspace.check(repo)
    assert any("alpha" in problem and "missing" in problem for problem in problems), problems


def test_check_names_a_worktree_under_the_workspaces_directory_that_is_not_registered(repo):
    stray = where(repo, "stray")
    stray.parent.mkdir(parents=True, exist_ok=True)
    git(repo, "worktree", "add", "-q", "--detach", str(stray))
    problems, _ = workspace.check(repo)
    assert any("stray" in problem and "not registered" in problem for problem in problems), problems
    clear = f"git worktree remove --force --force {shlex.quote(str(stray))}"
    assert any(clear in p and "git branch -D ws/stray" in p for p in problems)


def test_check_names_a_frozen_workspace_that_moved(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/sneaky.py", "x = 1\n")
    git(alpha, "add", "srl/sneaky.py")
    git(alpha, "commit", "-q", "-m", "sneaky")
    problems, _ = workspace.check(repo)
    assert any("frozen" in problem and "alpha" in problem for problem in problems), problems


def test_check_names_a_workspace_on_another_branch_than_the_registered_one(repo):
    new(repo, "alpha")
    git(where(repo, "alpha"), "switch", "-q", "-c", "elsewhere")
    problems, _ = workspace.check(repo)
    assert any("alpha" in problem and "elsewhere" in problem for problem in problems), problems


def test_check_names_a_workspace_whose_registered_branch_is_gone(repo):
    new(repo, "alpha")
    git(repo, "update-ref", "-d", "refs/heads/ws/alpha")
    problems, _ = workspace.check(repo)
    assert any("alpha" in p and "ws/alpha" in p and "does not exist" in p for p in problems), problems


def test_check_names_a_ws_branch_that_no_entry_owns_and_says_how_to_clear_it(repo):
    git(repo, "branch", "ws/orphan")
    problems, _ = workspace.check(repo)
    path = where(repo, "orphan")
    assert any(
        "ws/orphan" in p
        and f"git worktree remove --force --force {shlex.quote(str(path))}" in p
        and "git branch -D ws/orphan" in p
        for p in problems
    ), problems


def test_check_leaves_the_branch_of_a_closed_entry_alone(repo):
    closed = registry.Entry(
        name="old",
        parent="root",
        branch="ws/old",
        path=f"{registry.WORKSPACES_REL}/old",
        status="merged",
        created="2026-11-17T10:00:00+00:00",
        last_used="2026-11-17T10:00:00+00:00",
        forked_at="a" * 40,
        why="done",
        closed_at="2026-11-17T12:00:00+00:00",
        result="b" * 40,
    )
    workspace.save(registry.Registry(entries=(closed,)), repo)
    git(repo, "branch", "ws/old")
    assert workspace.check(repo)[0] == []


def test_a_foreign_worktree_alone_is_listed_and_is_not_a_problem(repo, capsys):
    foreign = linked(repo, "foreign")
    problems, found = workspace.check(repo)
    assert problems == [] and [path.resolve() for path in found] == [foreign.resolve()]
    assert _cli(repo, "check") == 0
    assert "No problems." in capsys.readouterr().out


def test_check_waits_for_a_new_that_is_still_building_and_then_finds_nothing_wrong(repo, monkeypatch):
    inside, release = threading.Event(), threading.Event()
    real_carry = workspace.carry

    def slow_carry(source, dest):
        inside.set()
        release.wait(20)
        return real_carry(source, dest)

    monkeypatch.setattr(workspace, "carry", slow_carry)
    with ThreadPoolExecutor(2) as pool:
        try:
            making = pool.submit(new, repo, "alpha")
            assert inside.wait(20), "new never reached carry."
            checking = pool.submit(workspace.check, repo)
            wait([checking], timeout=0.5)
            assert not checking.done(), "check read the repository while a workspace was half built."
        finally:
            release.set()
        making.result(20)
        assert checking.result(20)[0] == []


def test_check_lists_foreign_worktrees_and_leaves_them_registered(repo, tmp_path):
    foreign = linked(repo, "foreign")
    _, found = workspace.check(repo)
    assert foreign.resolve() in [path.resolve() for path in found]
    assert str(foreign) in git(repo, "worktree", "list", "--porcelain")


def test_note_appends_a_stamped_line_and_refuses_an_unknown_workspace(repo):
    new(repo, "alpha")
    workspace.note("alpha", "moved the gate", root=repo, now=at(11))
    assert registry.get(workspace.load(repo), "alpha").notes == ("2026-11-18T11:00:00+00:00 moved the gate",)
    with pytest.raises(registry.RegistryError, match="ghost"):
        workspace.note("ghost", "x", root=repo, now=at(11))


def test_new_ls_check_and_note_leave_the_registration_of_a_worktree_whose_directory_is_missing(repo, tmp_path):
    ghost = linked(repo, "ghost")
    shutil.rmtree(ghost)
    new(repo, "alpha")
    workspace.describe(repo)
    workspace.check(repo)
    workspace.note("alpha", "x", root=repo, now=at(11))
    assert str(ghost) in git(repo, "worktree", "list", "--porcelain"), (
        "A registration this tool does not own was dropped."
    )


def test_the_new_command_prints_the_path_and_warns_on_stderr(repo, capsys):
    write(repo, "srl/wip.py", "wip\n")
    assert _cli(repo, "new", "alpha", "--from", "root", "--why", "try it") == 0
    out = capsys.readouterr()
    assert out.out.strip() == str(where(repo, "alpha")) and "uncommitted" in out.err


def test_the_new_command_exits_3_at_the_limit_and_names_the_live_ones(repo, capsys):
    workspace.save(registry.Registry(max_live=1), repo)
    assert _cli(repo, "new", "alpha", "--from", "root", "--why", "w") == 0
    capsys.readouterr()
    assert _cli(repo, "new", "beta", "--from", "root", "--why", "w") == 3
    assert "alpha" in capsys.readouterr().err


def test_ls_prints_a_table_or_json(repo, capsys):
    new(repo, "alpha")
    assert _cli(repo, "ls") == 0 and "alpha" in capsys.readouterr().out
    assert _cli(repo, "ls", "--json") == 0
    assert "alpha" in [row["name"] for row in json.loads(capsys.readouterr().out)]


def test_check_exits_0_when_healthy_and_1_with_the_problems_otherwise(repo, capsys):
    new(repo, "alpha")
    assert _cli(repo, "check") == 0
    capsys.readouterr()
    shutil.rmtree(where(repo, "alpha"))
    assert _cli(repo, "check") == 1
    assert "alpha" in capsys.readouterr().out


def test_a_double_dash_is_a_parser_error_for_every_command_but_run(repo, capsys):
    for args in (
        ("new", "alpha", "--from", "root", "--why", "w", "--", "junk"),
        ("ls", "--", "junk"),
        ("check", "--", "junk"),
        ("note", "alpha", "text", "--", "junk"),
    ):
        with pytest.raises(SystemExit) as stop:
            _cli(repo, *args)
        assert stop.value.code == 2, args
        capsys.readouterr()
    assert not where(repo, "alpha").exists()


def test_a_note_or_a_reason_that_starts_with_a_dash_has_a_way_in(repo):
    assert _cli(repo, "new", "alpha", "--from", "root", "--why=-x") == 0
    assert _cli(repo, "note", "alpha", "--", "-fix") == 0
    entry = registry.get(workspace.load(repo), "alpha")
    assert entry.why == "-x" and entry.notes[-1].endswith(" -fix")


def test_run_cuts_its_command_at_the_first_double_dash_and_keeps_a_later_one(repo):
    code = "import sys; sys.exit(0 if sys.argv[1:] == ['--', 'x'] else 5)"
    assert _cli(repo, "run", "root", "--", sys.executable, "-c", code, "--", "x") == 0


def test_a_registry_error_is_a_message_and_exit_1(repo, capsys):
    assert _cli(repo, "note", "ghost", "text") == 1
    assert "ghost" in capsys.readouterr().err


# --- run in a dev workspace, where it stands ---


def test_run_in_a_dev_workspace_runs_there_pinned_to_the_snapshot_of_that_workspace(repo, capfd):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/__init__.py", 'WHO = "alpha edit"\n')
    script = (
        "import os\n"
        "print(os.getcwd()); print(os.environ['SIMRL_CODE_COMMIT']); print(os.environ['SIMRL_CODE_ROOT'])\n"
        "print(os.environ['PYTHONPATH'].split(os.pathsep)[0]); print(open('srl/__init__.py').read().strip())\n"
    )
    done = workspace.run("alpha", [sys.executable, "-c", script], root=repo)
    cwd, commit, code_root, first, text = capfd.readouterr().out.strip().split("\n")
    assert Path(cwd).resolve() == Path(code_root).resolve() == Path(first).resolve() == alpha.resolve()
    assert commit == done.commit == pin.snap(alpha)
    assert text == 'WHO = "alpha edit"' and done.returncode == 0 and done.changed == ()
    assert not workspace.replays_dir(repo).exists(), "A run in place built a replay workspace."


def test_a_run_in_a_workspace_returns_the_exit_code_of_the_command(repo):
    new(repo, "alpha")
    assert workspace.run("alpha", [sys.executable, "-c", "import sys; sys.exit(3)"], root=repo).returncode == 3


def test_a_command_that_edits_a_tracked_file_is_reported_with_the_path(repo):
    new(repo, "alpha")
    script = "open('srl/__init__.py', 'a').write('# edited\\n')"
    done = workspace.run("alpha", [sys.executable, "-c", script], root=repo)
    assert done.changed == ("srl/__init__.py",)


def test_a_command_that_writes_a_new_file_into_the_workspace_is_reported(repo):
    new(repo, "alpha")
    done = workspace.run("alpha", [sys.executable, "-c", "open('result.json', 'w').write('{}')"], root=repo)
    assert done.changed == ("result.json",)


def test_a_command_that_deletes_a_tracked_file_is_reported(repo):
    new(repo, "alpha")
    done = workspace.run("alpha", [sys.executable, "-c", "import os; os.remove('srl/__init__.py')"], root=repo)
    assert done.changed == ("srl/__init__.py",)


def test_a_command_that_deletes_an_untracked_file_the_workspace_held_is_reported(repo):
    new(repo, "alpha")
    write(where(repo, "alpha"), "scratch/notes.txt", "kept for the run\n")
    done = workspace.run("alpha", [sys.executable, "-c", "import os; os.remove('scratch/notes.txt')"], root=repo)
    assert done.changed == ("scratch/notes.txt",)


def test_a_changed_path_with_a_space_a_quote_or_a_non_ascii_name_is_reported_as_it_is_named(repo):
    new(repo, "alpha")
    script = "[open(n, 'w').write('{}') for n in ('result one.json', 'odd\"name.json', '结果.json')]"
    done = workspace.run("alpha", [sys.executable, "-c", script], root=repo)
    assert set(done.changed) == {"result one.json", 'odd"name.json', "结果.json"}


def test_a_command_that_writes_under_outputs_leaves_the_workspace_as_it_was(repo):
    write(repo, "outputs/.keep", "x\n")
    new(repo, "alpha")
    script = "open('outputs/row.json', 'w').write('{}')"
    done = workspace.run("alpha", [sys.executable, "-c", script], root=repo)
    assert done.changed == () and (repo / "outputs" / "row.json").is_file()


def test_a_live_run_leaves_a_marker_for_its_duration_and_none_after(repo, capfd):
    new(repo, "alpha")
    runs = workspace.runs_dir(repo)
    script = f"import os; print(sorted(os.listdir({str(runs)!r})))"
    workspace.run("alpha", [sys.executable, "-c", script], root=repo)
    during = capfd.readouterr().out.strip()
    assert "alpha." in during and during.count("alpha.") == 1, during
    assert list(runs.glob("alpha.*")) == []


def test_the_marker_of_a_live_run_names_its_process_host_and_commit(repo, capfd):
    new(repo, "alpha")
    script = (
        f"import glob, json; print(json.dumps([json.load(open(p)) for p in glob.glob({str(workspace.runs_dir(repo))!r}"
        " + '/alpha.*.json')]))"
    )
    done = workspace.run("alpha", [sys.executable, "-c", script], root=repo)
    (marker,) = json.loads(capfd.readouterr().out)
    assert (marker["pid"], marker["host"], marker["commit"]) == (os.getpid(), socket.gethostname(), done.commit)
    assert marker["started"]


def test_a_marker_is_removed_even_when_the_command_cannot_start(repo):
    new(repo, "alpha")
    with pytest.raises(FileNotFoundError):
        workspace.run("alpha", ["/no/such/binary"], root=repo)
    assert list(workspace.runs_dir(repo).glob("alpha.*")) == []


def test_live_runs_lists_running_processes_and_other_hosts_but_not_dead_ones_on_this_host(repo):
    runs = workspace.runs_dir(repo)
    runs.mkdir(parents=True)
    gone = subprocess.Popen(["true"])
    gone.wait()
    here = socket.gethostname()
    markers = {
        "alpha.1.aaaa.json": {"pid": os.getpid(), "host": here, "commit": "c1", "started": "t"},
        "alpha.2.bbbb.json": {"pid": gone.pid, "host": here, "commit": "c2", "started": "t"},
        "alpha.3.cccc.json": {"pid": gone.pid, "host": "another-host", "commit": "c3", "started": "t"},
        "beta.4.dddd.json": {"pid": os.getpid(), "host": here, "commit": "c4", "started": "t"},
        "alpha.6.ffff.json": {"pid": 0, "host": here, "commit": "c6", "started": "t"},
        "alpha.7.gggg.json": {"pid": True, "host": here, "commit": "c7", "started": "t"},
        "alpha.9.iiii.json": {"pid": 2**70, "host": here, "commit": "c9", "started": "t"},
    }
    for name, data in markers.items():
        (runs / name).write_text(json.dumps(data))
    (runs / "alpha.5.eeee.json").write_text("not json")
    (runs / "alpha.8.hhhh.json").write_text("[1, 2]")
    assert {run["commit"] for run in workspace.live_runs("alpha", repo)} == {"c1", "c3"}
    assert workspace.live_runs("nobody", repo) == []


def test_live_runs_takes_the_name_literally_and_not_as_a_pattern(repo):
    runs = workspace.runs_dir(repo)
    runs.mkdir(parents=True)
    here = socket.gethostname()
    for file, commit in (("ab.1.aaaa.json", "other"), ("a*.2.bbbb.json", "star")):
        (runs / file).write_text(json.dumps({"pid": os.getpid(), "host": here, "commit": commit, "started": "t"}))
    assert [run["commit"] for run in workspace.live_runs("a*", repo)] == ["star"]


def test_live_runs_is_empty_when_no_run_ever_started(repo):
    assert workspace.live_runs("alpha", repo) == []


def test_a_run_updates_last_used(repo):
    new(repo, "alpha", hour=10)
    workspace.run("alpha", [sys.executable, "-c", "pass"], root=repo, now=at(15))
    assert registry.get(workspace.load(repo), "alpha").last_used == "2026-11-18T15:00:00+00:00"


def test_a_run_whose_after_snapshot_fails_still_updates_last_used_and_leaves_no_marker(repo, monkeypatch):
    new(repo, "alpha", hour=10)
    monkeypatch.setattr(pin, "MAX_UNTRACKED_BYTES", 50)
    script = "open('big.bin', 'w').write('x' * 100)"
    with pytest.raises(workspace.WorkspaceError, match="big.bin") as refused:
        workspace.run("alpha", [sys.executable, "-c", script], root=repo, now=at(15))
    assert "The command ran and exited with 0" in str(refused.value)
    assert "Untracked files too large for a code snapshot: big.bin (100 bytes). Move or ignore them." in str(
        refused.value
    )
    assert isinstance(refused.value.__cause__, pin.PinError)
    assert registry.get(workspace.load(repo), "alpha").last_used == "2026-11-18T15:00:00+00:00"
    assert list(workspace.runs_dir(repo).glob("alpha.*")) == []


def test_a_run_changes_the_registry_only_while_it_holds_the_registry_lock(repo, monkeypatch):
    new(repo, "alpha")
    lock = workspace.registry_path(repo).with_name(".workspaces.lock")

    def lock_is_held() -> bool:
        with gitwt.file_lock(lock, blocking=False) as free:
            return not free

    held = []
    real_touched, real_save = registry.touched, workspace.save

    def touched(*args):
        held.append(("touched", lock_is_held()))
        return real_touched(*args)

    def save(*args):
        held.append(("save", lock_is_held()))
        return real_save(*args)

    monkeypatch.setattr(registry, "touched", touched)
    monkeypatch.setattr(workspace, "save", save)
    workspace.run("alpha", [sys.executable, "-c", "pass"], root=repo)
    assert held == [("touched", True), ("save", True)]


def test_run_refuses_a_closed_workspace_and_one_whose_directory_is_gone(repo):
    closed = registry.Entry(
        name="old",
        parent="root",
        branch="ws/old",
        path=f"{registry.WORKSPACES_REL}/old",
        status="discarded",
        created="2026-11-17T10:00:00+00:00",
        last_used="2026-11-17T10:00:00+00:00",
        forked_at="a" * 40,
        why="done",
        closed_at="2026-11-17T12:00:00+00:00",
        result="b" * 40,
    )
    workspace.save(registry.Registry(entries=(closed,)), repo)
    with pytest.raises(workspace.WorkspaceError, match="no live workspace"):
        workspace.run("old", ["true"], root=repo)
    new(repo, "alpha")
    shutil.rmtree(where(repo, "alpha"))
    with pytest.raises(workspace.WorkspaceError, match="missing"):
        workspace.run("alpha", ["true"], root=repo)


def _waiter(flag: Path) -> str:
    """Return a script that exits 0 once `flag` exists and 1 when ten seconds pass without it."""
    return (
        "import os, sys, time\n"
        "for _ in range(200):\n"
        f"    if os.path.exists({str(flag)!r}):\n"
        "        sys.exit(0)\n"
        "    time.sleep(0.05)\n"
        "sys.exit(1)\n"
    )


def test_two_runs_in_one_workspace_at_once_are_both_allowed(repo, tmp_path):
    new(repo, "alpha")
    flag = tmp_path / "flag"
    waiter = _waiter(flag)
    setter = f"open({str(flag)!r}, 'w').write('x')"
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(workspace.run, "alpha", [sys.executable, "-c", waiter], root=repo)
        deadline = time.monotonic() + 10
        while not workspace.live_runs("alpha", repo) and time.monotonic() < deadline:
            time.sleep(0.05)
        second = pool.submit(workspace.run, "alpha", [sys.executable, "-c", setter], root=repo)
        results = [first.result(timeout=30), second.result(timeout=30)]
    assert [r.returncode for r in results] == [0, 0], "The first command did not see the second one finish."
    assert [r.changed for r in results] == [(), ()]


def test_a_running_command_does_not_hold_the_registry_lock(repo, tmp_path):
    new(repo, "alpha")
    flag = tmp_path / "flag"
    waiter = _waiter(flag)
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(workspace.run, "alpha", [sys.executable, "-c", waiter], root=repo)
        deadline = time.monotonic() + 10
        while not workspace.live_runs("alpha", repo) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert workspace.live_runs("alpha", repo), "The run did not start."
        started = time.monotonic()
        new(repo, "beta", hour=11)
        waited = time.monotonic() - started
        flag.write_text("x")
        running.result(timeout=30)
    assert waited < 5, f"A new workspace waited {waited:.1f}s for a command that was running."
    assert registry.get(workspace.load(repo), "beta") is not None


def test_the_run_command_reports_a_changed_workspace_and_exits_70(repo, capsys):
    new(repo, "alpha")
    code = _cli(repo, "run", "alpha", "--", sys.executable, "-c", "open('x.txt', 'w').write('1')")
    err = capsys.readouterr().err
    assert code == workspace.EXIT_CHANGED == 70
    assert "x.txt" in err and "workspace: running on" in err


def test_a_changed_workspace_exits_70_whatever_the_command_returned(repo):
    new(repo, "alpha")
    script = "import sys; open('x.txt', 'w').write('1'); sys.exit(4)"
    assert _cli(repo, "run", "alpha", "--", sys.executable, "-c", script) == workspace.EXIT_CHANGED


def test_the_run_command_returns_the_exit_code_of_an_unchanging_command(repo):
    new(repo, "alpha")
    assert _cli(repo, "run", "alpha", "--", sys.executable, "-c", "import sys; sys.exit(4)") == 4


def test_the_run_command_keeps_its_signal_and_start_failure_codes_in_a_dev_workspace(repo, tmp_path, capsys):
    new(repo, "alpha")
    assert _cli(repo, "run", "alpha", "--", "sh", "-c", "kill -9 $$") == 137
    assert _cli(repo, "run", "alpha", "--", "definitely-not-a-command") == 127
    assert "Cannot start the command" in capsys.readouterr().err
    script = tmp_path / "plain.sh"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o644)
    assert _cli(repo, "run", "alpha", "--", str(script)) == 126
    assert "Cannot execute the command" in capsys.readouterr().err
    assert list(workspace.runs_dir(repo).glob("alpha.*")) == []


def test_the_run_command_names_a_workspace_that_is_not_live_and_exits_1(repo, capsys):
    assert _cli(repo, "run", "ghost", "--", "true") == 1
    assert "ghost" in capsys.readouterr().err


def _quota(*args, **kwargs):
    raise OSError(errno.EDQUOT, "Disk quota exceeded")


def _save_fails(monkeypatch) -> str:
    monkeypatch.setattr(workspace, "save", _quota)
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


@pytest.mark.parametrize("breaker", [_save_fails, _registry_fails, _second_snapshot_fails])
def test_a_step_that_fails_after_the_command_ran_says_so_and_names_its_exit_code(repo, monkeypatch, capsys, breaker):
    new(repo, "alpha")
    detail = breaker(monkeypatch)
    code = _cli(repo, "run", "alpha", "--", sys.executable, "-c", "import sys; sys.exit(7)")
    err = capsys.readouterr().err
    assert code == 1
    assert "The command ran and exited with 7, but " in err and detail in err, err
    assert "Cannot execute" not in err
    assert list(workspace.runs_dir(repo).glob("alpha.*")) == []


def test_the_failure_after_a_command_keeps_its_cause_for_a_caller_of_run(repo, monkeypatch):
    new(repo, "alpha")
    _save_fails(monkeypatch)
    with pytest.raises(workspace.WorkspaceError, match="exited with 7") as refused:
        workspace.run("alpha", [sys.executable, "-c", "import sys; sys.exit(7)"], root=repo)
    assert isinstance(refused.value.__cause__, OSError) and refused.value.__cause__.errno == errno.EDQUOT


def test_a_changed_workspace_is_reported_even_when_recording_the_run_failed(repo, monkeypatch):
    new(repo, "alpha")
    _save_fails(monkeypatch)
    assert _cli(repo, "run", "alpha", "--", sys.executable, "-c", "open('x.txt', 'w').write('1')") == 70


def test_a_failure_to_build_the_replay_workspace_exits_1_and_does_not_say_a_command_ran(
    repo, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(workspace, "carry", _quota)
    ran = tmp_path / "ran"
    assert _cli(repo, "run", "root", "--", sys.executable, "-c", f"open({str(ran)!r}, 'w')") == 1
    err = capsys.readouterr().err
    assert "Disk quota exceeded" in err and "Cannot execute" not in err and "exited with" not in err, err
    assert not ran.exists()


def test_a_run_that_cannot_write_its_marker_exits_1_without_starting_the_command(repo, tmp_path, capsys):
    new(repo, "alpha")
    workspace.runs_dir(repo).write_text("a file where the directory goes\n")
    ran = tmp_path / "ran"
    assert _cli(repo, "run", "alpha", "--", sys.executable, "-c", f"open({str(ran)!r}, 'w')") == 1
    err = capsys.readouterr().err
    assert "Cannot execute" not in err and "exited with" not in err, err
    assert not ran.exists()


def test_a_file_too_large_for_the_snapshot_before_the_command_exits_1_without_starting_it(
    repo, tmp_path, monkeypatch, capsys
):
    new(repo, "alpha")
    monkeypatch.setattr(pin, "MAX_UNTRACKED_BYTES", 50)
    write(where(repo, "alpha"), "big.bin", "x" * 100)
    ran = tmp_path / "ran"
    assert _cli(repo, "run", "alpha", "--", sys.executable, "-c", f"open({str(ran)!r}, 'w')") == 1
    err = capsys.readouterr().err
    assert "big.bin" in err and "exited with" not in err, err
    assert not ran.exists()


@pytest.mark.parametrize("target", ["alpha", "root"])
def test_announce_is_called_once_with_the_commit_before_the_command_starts(repo, tmp_path, target):
    new(repo, "alpha")
    order = tmp_path / "order"
    seen = []

    def announce(commit: str) -> None:
        seen.append(commit)
        with order.open("a") as handle:
            handle.write("announce\n")

    script = f"open({str(order)!r}, 'a').write('command\\n')"
    done = workspace.run(target, [sys.executable, "-c", script], root=repo, announce=announce)
    assert seen == [done.commit]
    assert order.read_text().split() == ["announce", "command"]


def test_a_command_that_only_commits_what_the_workspace_held_leaves_it_held_still(repo, capsys):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/__init__.py", 'WHO = "pending"\n')
    first = head(alpha)
    commit = "import subprocess, sys; subprocess.run(['git', 'commit', '-qam', 'c'], check=True); sys.exit(5)"
    done = workspace.run("alpha", [sys.executable, "-c", commit], root=repo)
    assert head(alpha) != first, "The command did not commit."
    assert done.changed == () and done.returncode == 5
    second = head(alpha)
    empty = "import subprocess; subprocess.run(['git', 'commit', '--allow-empty', '-qm', 'e'], check=True)"
    assert _cli(repo, "run", "alpha", "--", sys.executable, "-c", empty) == 0
    assert head(alpha) != second, "The command did not commit."
    assert "changed while the command ran" not in capsys.readouterr().err


def test_a_renamed_file_is_reported_under_both_names(repo):
    new(repo, "alpha")
    script = "import os; os.rename('srl/__init__.py', 'srl/renamed.py')"
    done = workspace.run("alpha", [sys.executable, "-c", script], root=repo)
    assert set(done.changed) == {"srl/__init__.py", "srl/renamed.py"}


def test_the_run_command_names_five_changed_paths_and_counts_the_rest(repo, capsys):
    def writing(count: int) -> list[str]:
        return [sys.executable, "-c", f"[open(f'f{{n}}.txt', 'w').write('1') for n in range({count})]"]

    new(repo, "alpha")
    assert _cli(repo, "run", "alpha", "--", *writing(7)) == 70
    err = capsys.readouterr().err
    assert "f4.txt" in err and "f5.txt" not in err and "and 2 more" in err, err
    new(repo, "beta")
    assert _cli(repo, "run", "beta", "--", *writing(5)) == 70
    assert " more" not in capsys.readouterr().err


# --- the words of the recovery message and the spelling of an option ---


def test_the_recovery_message_forces_twice_quotes_the_path_and_forbids_prune():
    message = workspace._recovery(Path("/tmp/a b/alpha"), "ws/alpha")
    assert f"git worktree remove --force --force {shlex.quote('/tmp/a b/alpha')}" in message, message
    assert "git branch -D ws/alpha" in message
    assert "Never run git worktree prune." in message


def test_an_abbreviated_root_option_is_a_usage_error_and_runs_nothing(repo, tmp_path, capsys):
    ran = tmp_path / "ran"
    for args in (
        ["--ro", str(repo), "ls"],
        ["--ro", str(repo), "run", "root", "--", sys.executable, "-c", f"open({str(ran)!r}, 'w')"],
    ):
        with pytest.raises(SystemExit) as stop:
            workspace.main(args)
        assert stop.value.code == 2, args
        capsys.readouterr()
    assert not ran.exists()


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
    tree = workspace.ensure_replay(head, real_clone)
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
