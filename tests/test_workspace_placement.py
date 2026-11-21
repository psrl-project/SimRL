"""What a workspace gets from the main checkout: scripts copied once, shared data linked."""

from __future__ import annotations

import errno
import os
import stat
import sys
from pathlib import Path

import pytest
from git_fixtures import git, init_repo, write
from workspace_fixtures import GITIGNORE, ROOT, SCRIPTS_IGNORED, linked, plant

sys.path.insert(0, str(ROOT / "workflow" / "_shared" / "scripts"))

from workspace import placement as workspace_placement  # noqa: E402


def leftovers(checkout: Path) -> list[str]:
    """Return the staging files `copy_ignored` left anywhere in `checkout`."""
    return sorted(path.relative_to(checkout).as_posix() for path in checkout.rglob(".carry-*"))


def test_what_a_workspace_gets_is_two_kinds_and_no_more():
    """Copied or linked. The driver/plugin split existed only so a snapshot could hold the drivers."""
    assert workspace_placement.COPY == (
        "workflow/validate/experiments/**/*.py",
        "workflow/analysis/experiments/**/*.py",
    )
    assert workspace_placement.LINKS == ("outputs", "third_party/*", "examples/workload/*.jsonl")
    for name in (
        "DRIVERS",
        "PLUGINS",
        "CARRY",
        "DEV_PLACED",
        "REPLAY_PLACED",
        "carry",
        "is_placed",
        "unplaced_changes",
        "unplaced_paths",
    ):
        assert not hasattr(workspace_placement, name), f"workspace_placement.{name} survives."


def test_one_copy_reaches_every_depth_of_the_experiments_directories(repo, tmp_path):
    """A recursive glob covers a plugin subdirectory and a driver beside it, with no list to maintain."""
    plant(repo)
    dest = linked(repo, "dest")
    copied = workspace_placement.copy_ignored(repo, dest)
    assert "workflow/analysis/experiments/run_row.py" in copied
    assert "workflow/analysis/experiments/probes/p.py" in copied
    assert "workflow/analysis/experiments/standalone/s.py" in copied
    assert "workflow/validate/experiments/driver.py" in copied


def test_the_repository_ignores_a_script_in_a_new_experiments_subdirectory():
    """One recursive rule, so a new plugin kind cannot be committed by accident."""
    rules = (ROOT / ".gitignore").read_text().splitlines()
    assert "workflow/analysis/experiments/**/*.py" in rules
    assert "workflow/validate/experiments/**/*.py" in rules


def test_copy_ignored_copies_the_ignored_scripts_the_new_checkout_lacks(repo, tmp_path):
    plant(repo)
    tree = linked(repo, "tree")
    copied = workspace_placement.copy_ignored(repo, tree)
    assert copied == sorted(SCRIPTS_IGNORED)
    for rel, text in SCRIPTS_IGNORED.items():
        assert (tree / rel).read_text() == text
    assert git(tree, "status", "--porcelain") == "", "A carried script shows up as a change."


def test_copy_ignored_keeps_the_mode_of_a_script(repo, tmp_path):
    plant(repo)
    (repo / "workflow/validate/experiments/driver.py").chmod(0o755)
    tree = linked(repo, "tree")
    workspace_placement.copy_ignored(repo, tree)
    assert stat.S_IMODE((tree / "workflow/validate/experiments/driver.py").stat().st_mode) == 0o755


def test_copy_ignored_takes_only_the_scripts_the_globs_name(repo, tmp_path):
    write(repo, "workflow/validate/experiments/notes.txt", "not a script\n")
    write(repo, "workflow/validate/experiments/sub/deep.py", "deep = 1\n")
    write(repo, "srl/scratch.py", "scratch = 1\n")
    tree = linked(repo, "tree")
    assert workspace_placement.copy_ignored(repo, tree) == ["workflow/validate/experiments/sub/deep.py"]
    assert not (tree / "workflow/validate/experiments/notes.txt").exists()
    assert not (tree / "srl/scratch.py").exists()


def test_copy_ignored_never_replaces_a_file_the_new_checkout_tracks(repo, tmp_path):
    write(repo, "workflow/validate/experiments/smoke.py", "x = 2\n")
    tree = linked(repo, "tree")
    assert workspace_placement.copy_ignored(repo, tree) == []
    assert (tree / "workflow/validate/experiments/smoke.py").read_text() == "x = 1\n"


def test_copy_ignored_skips_a_symlink(repo, tmp_path):
    target = tmp_path / "elsewhere.py"
    target.write_text("outside = 1\n")
    link = repo / "workflow/validate/experiments/linked.py"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    tree = linked(repo, "tree")
    assert workspace_placement.copy_ignored(repo, tree) == []
    assert not (tree / "workflow/validate/experiments/linked.py").exists()


def test_copy_ignored_refreshes_a_changed_script_and_leaves_an_identical_one_untouched(repo, tmp_path):
    plant(repo)
    tree = linked(repo, "tree")
    workspace_placement.copy_ignored(repo, tree)
    untouched = tree / "workflow/analysis/experiments/probes/p.py"
    before = untouched.stat().st_mtime_ns
    write(repo, "workflow/validate/experiments/driver.py", "print('edited')\n")
    assert workspace_placement.copy_ignored(repo, tree) == ["workflow/validate/experiments/driver.py"]
    assert (tree / "workflow/validate/experiments/driver.py").read_text() == "print('edited')\n"
    assert untouched.stat().st_mtime_ns == before


def test_copy_ignored_from_a_checkout_into_itself_does_nothing(repo):
    plant(repo)
    assert workspace_placement.copy_ignored(repo, repo) == []


def test_copy_ignored_leaves_no_temporary_file_behind(repo, tmp_path):
    plant(repo)
    tree = linked(repo, "tree")
    workspace_placement.copy_ignored(repo, tree)
    left = sorted(p.name for p in (tree / "workflow/validate/experiments").iterdir())
    assert left == ["driver.py", "smoke.py"]


def test_copy_ignored_stages_a_script_under_a_name_git_ignores(repo, monkeypatch):
    plant(repo)
    tree = linked(repo, "tree")
    seen = []
    replace = os.replace

    def spy(staged, target):
        seen.append(git(tree, "status", "--porcelain"))
        replace(staged, target)

    monkeypatch.setattr(workspace_placement.os, "replace", spy)
    workspace_placement.copy_ignored(repo, tree)
    assert len(seen) == len(SCRIPTS_IGNORED)
    assert set(seen) == {""}, "A script being copied shows up as a change."


def test_copy_ignored_removes_its_staged_file_when_the_copy_fails_and_raises_again(repo, monkeypatch):
    plant(repo)
    tree = linked(repo, "tree")

    def full_disk(source, staged):
        Path(staged).write_text("part")
        raise OSError(errno.EDQUOT, "Disk quota exceeded")

    monkeypatch.setattr(workspace_placement.shutil, "copy2", full_disk)
    with pytest.raises(OSError) as raised:
        workspace_placement.copy_ignored(repo, tree)
    assert raised.value.errno == errno.EDQUOT
    assert leftovers(tree) == []


def test_copy_ignored_removes_its_staged_file_when_interrupted_before_the_rename(repo, monkeypatch):
    plant(repo)
    tree = linked(repo, "tree")

    def interrupted(staged, target):
        raise KeyboardInterrupt

    monkeypatch.setattr(workspace_placement.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        workspace_placement.copy_ignored(repo, tree)
    assert leftovers(tree) == []


def test_copy_ignored_does_not_take_the_staged_file_of_a_copy_that_was_killed(repo):
    plant(repo)
    write(repo, "workflow/validate/experiments/.carry-999-driver.py", "part\n")
    tree = linked(repo, "tree")
    assert workspace_placement.copy_ignored(repo, tree) == sorted(SCRIPTS_IGNORED)
    assert leftovers(tree) == []


def test_copy_ignored_refreshes_a_script_whose_only_change_is_its_mode(repo):
    plant(repo)
    tree = linked(repo, "tree")
    workspace_placement.copy_ignored(repo, tree)
    driver = "workflow/validate/experiments/driver.py"
    (repo / driver).chmod(0o755)
    assert workspace_placement.copy_ignored(repo, tree) == [driver]
    assert stat.S_IMODE((tree / driver).stat().st_mode) == 0o755


def test_link_shared_links_what_every_workspace_shares_and_git_ignores_the_links(repo, tmp_path):
    write(repo, "outputs/keep.txt", "shared\n")
    write(repo, "third_party/vllm/setup.py", "an ignored checkout\n")
    write(repo, "examples/workload/trace.jsonl", "{}\n")
    tree = linked(repo, "tree")
    linked_paths = workspace_placement.link_shared(repo, tree)
    assert linked_paths == ["examples/workload/trace.jsonl", "outputs", "third_party/vllm"]
    assert (tree / "outputs").resolve() == (repo / "outputs").resolve()
    assert (tree / "third_party/vllm/setup.py").read_text() == "an ignored checkout\n"
    assert (tree / "examples/workload/trace.jsonl").is_symlink()
    assert git(tree, "status", "--porcelain") == "", "A link is not ignored by the repository's own rules."


def test_link_shared_replaces_nothing_and_is_idempotent(repo, tmp_path):
    write(repo, "outputs/keep.txt", "shared\n")
    tree = linked(repo, "tree")
    assert workspace_placement.link_shared(repo, tree) == ["outputs"]
    assert workspace_placement.link_shared(repo, tree) == []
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
    assert workspace_placement.link_shared(root, tree) == ["third_party/vllm"]
    assert not (tree / "third_party/pins.json").exists()
    assert git(tree, "status", "--porcelain") == ""


def test_link_shared_skips_what_the_source_does_not_have(repo, tmp_path):
    tree = linked(repo, "tree")
    assert workspace_placement.link_shared(repo, tree) == []


def test_a_link_points_at_the_absolute_resolved_path_of_what_it_links(repo, tmp_path):
    write(repo, "outputs/keep.txt", "x\n")
    tree = linked(repo, "tree")
    workspace_placement.link_shared(repo, tree)
    assert os.readlink(tree / "outputs") == str((repo / "outputs").resolve())
