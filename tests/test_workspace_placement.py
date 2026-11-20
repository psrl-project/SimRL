"""What a workspace gets from the main checkout, and how to tell it from a change."""

from __future__ import annotations

import errno
import os
import stat
import sys
import time
from pathlib import Path

import pytest
from git_fixtures import git, index_state, init_repo, stale_stat, write
from workspace_fixtures import GITIGNORE, SCRIPTS_IGNORED, linked, plant

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import pin  # noqa: E402
import workspace_placement  # noqa: E402


def leftovers(checkout: Path) -> list[str]:
    """Return the staging files `carry` left anywhere in `checkout`."""
    return sorted(path.relative_to(checkout).as_posix() for path in checkout.rglob(".carry-*"))


PLUGINS = [
    "workflow/analysis/experiments/probes/p.py",
    "workflow/analysis/experiments/readers/r.py",
    "workflow/analysis/experiments/figures/f.py",
    "workflow/analysis/experiments/standalone/s.py",
]
DRIVERS = ["workflow/validate/experiments/driver.py", "workflow/analysis/experiments/run_row.py"]


def test_carry_is_the_drivers_followed_by_the_plugins():
    assert workspace_placement.DRIVERS == pin.OVERLAY
    assert workspace_placement.PLUGINS == (
        "workflow/analysis/experiments/probes/*.py",
        "workflow/analysis/experiments/readers/*.py",
        "workflow/analysis/experiments/figures/*.py",
        "workflow/analysis/experiments/standalone/*.py",
    )
    assert workspace_placement.CARRY == (
        "workflow/validate/experiments/*.py",
        "workflow/analysis/experiments/*.py",
        "workflow/analysis/experiments/probes/*.py",
        "workflow/analysis/experiments/readers/*.py",
        "workflow/analysis/experiments/figures/*.py",
        "workflow/analysis/experiments/standalone/*.py",
    )


def test_the_repository_ignores_a_standalone_script_like_every_other_plugin():
    """A standalone script is scratch. The other three plugin kinds are ignored; this one was not."""
    rules = (ROOT / ".gitignore").read_text().splitlines()
    assert "workflow/analysis/experiments/standalone/*.py" in rules, (
        "A standalone script would be committed, unlike every other scratch plugin kind."
    )


def test_carry_copies_the_ignored_scripts_the_new_checkout_lacks(repo, tmp_path):
    plant(repo)
    tree = linked(repo, "tree")
    copied = workspace_placement.carry(repo, tree)
    assert copied == sorted(SCRIPTS_IGNORED)
    for rel, text in SCRIPTS_IGNORED.items():
        assert (tree / rel).read_text() == text
    assert git(tree, "status", "--porcelain") == "", "A carried script shows up as a change."


def test_carry_keeps_the_mode_of_a_script(repo, tmp_path):
    plant(repo)
    (repo / "workflow/validate/experiments/driver.py").chmod(0o755)
    tree = linked(repo, "tree")
    workspace_placement.carry(repo, tree)
    assert stat.S_IMODE((tree / "workflow/validate/experiments/driver.py").stat().st_mode) == 0o755


def test_carry_given_the_plugin_globs_copies_the_plugins_and_no_driver(repo):
    plant(repo)
    tree = linked(repo, "tree")
    assert workspace_placement.carry(repo, tree, workspace_placement.PLUGINS) == sorted(PLUGINS)
    for rel in DRIVERS:
        assert not (tree / rel).exists(), f"{rel} is a driver and was carried by the plugin globs."


def test_carry_given_the_driver_globs_copies_the_drivers_and_no_plugin(repo):
    plant(repo)
    tree = linked(repo, "tree")
    assert workspace_placement.carry(repo, tree, workspace_placement.DRIVERS) == sorted(DRIVERS)
    for rel in PLUGINS:
        assert not (tree / rel).exists(), f"{rel} is a plugin and was carried by the driver globs."


def test_carry_takes_only_the_scripts_the_globs_name(repo, tmp_path):
    write(repo, "workflow/validate/experiments/notes.txt", "not a script\n")
    write(repo, "workflow/validate/experiments/sub/deep.py", "deep = 1\n")
    write(repo, "srl/scratch.py", "scratch = 1\n")
    tree = linked(repo, "tree")
    assert workspace_placement.carry(repo, tree) == []
    assert not (tree / "workflow/validate/experiments/notes.txt").exists()
    assert not (tree / "workflow/validate/experiments/sub").exists()
    assert not (tree / "srl/scratch.py").exists()


def test_carry_never_replaces_a_file_the_new_checkout_tracks(repo, tmp_path):
    write(repo, "workflow/validate/experiments/smoke.py", "x = 2\n")
    tree = linked(repo, "tree")
    assert workspace_placement.carry(repo, tree) == []
    assert (tree / "workflow/validate/experiments/smoke.py").read_text() == "x = 1\n"


def test_carry_skips_a_symlink(repo, tmp_path):
    target = tmp_path / "elsewhere.py"
    target.write_text("outside = 1\n")
    link = repo / "workflow/validate/experiments/linked.py"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    tree = linked(repo, "tree")
    assert workspace_placement.carry(repo, tree) == []
    assert not (tree / "workflow/validate/experiments/linked.py").exists()


def test_carry_refreshes_a_changed_script_and_leaves_an_identical_one_untouched(repo, tmp_path):
    plant(repo)
    tree = linked(repo, "tree")
    workspace_placement.carry(repo, tree)
    untouched = tree / "workflow/analysis/experiments/probes/p.py"
    before = untouched.stat().st_mtime_ns
    write(repo, "workflow/validate/experiments/driver.py", "print('edited')\n")
    assert workspace_placement.carry(repo, tree) == ["workflow/validate/experiments/driver.py"]
    assert (tree / "workflow/validate/experiments/driver.py").read_text() == "print('edited')\n"
    assert untouched.stat().st_mtime_ns == before


def test_carry_from_a_checkout_into_itself_does_nothing(repo):
    plant(repo)
    assert workspace_placement.carry(repo, repo) == []


def test_carry_leaves_no_temporary_file_behind(repo, tmp_path):
    plant(repo)
    tree = linked(repo, "tree")
    workspace_placement.carry(repo, tree)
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

    monkeypatch.setattr(workspace_placement.os, "replace", spy)
    workspace_placement.carry(repo, tree)
    assert len(seen) == len(SCRIPTS_IGNORED)
    assert set(seen) == {""}, "A script being copied shows up as a change."


def test_carry_removes_its_staged_file_when_the_copy_fails_and_raises_again(repo, monkeypatch):
    plant(repo)
    tree = linked(repo, "tree")

    def full_disk(source, staged):
        Path(staged).write_text("part")
        raise OSError(errno.EDQUOT, "Disk quota exceeded")

    monkeypatch.setattr(workspace_placement.shutil, "copy2", full_disk)
    with pytest.raises(OSError) as raised:
        workspace_placement.carry(repo, tree)
    assert raised.value.errno == errno.EDQUOT
    assert leftovers(tree) == []


def test_carry_removes_its_staged_file_when_interrupted_before_the_rename(repo, monkeypatch):
    plant(repo)
    tree = linked(repo, "tree")

    def interrupted(staged, target):
        raise KeyboardInterrupt

    monkeypatch.setattr(workspace_placement.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        workspace_placement.carry(repo, tree)
    assert leftovers(tree) == []


def test_carry_does_not_take_the_staged_file_of_a_copy_that_was_killed(repo):
    plant(repo)
    write(repo, "workflow/validate/experiments/.carry-999-driver.py", "part\n")
    tree = linked(repo, "tree")
    assert workspace_placement.carry(repo, tree) == sorted(SCRIPTS_IGNORED)
    assert leftovers(tree) == []


def test_carry_refreshes_a_script_whose_only_change_is_its_mode(repo):
    plant(repo)
    tree = linked(repo, "tree")
    workspace_placement.carry(repo, tree)
    driver = "workflow/validate/experiments/driver.py"
    (repo / driver).chmod(0o755)
    assert workspace_placement.carry(repo, tree) == [driver]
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


# --- unplaced_changes: what carry and link_shared place is not a change ---


def test_unplaced_changes_names_a_modified_tracked_path_that_has_a_space(repo):
    write(repo, "srl/with space.py", "x = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "spaced")
    tree = linked(repo, "tree")
    write(tree, "srl/with space.py", "x = 2\n")
    assert workspace_placement.unplaced_changes(tree) == [" M srl/with space.py"]


def test_unplaced_changes_names_an_untracked_file_whose_name_is_not_utf_8(repo):
    tree = linked(repo, "tree")
    name = os.fsdecode(b"srl/caf\xe9.py")
    (tree / name).write_text("x = 1\n")
    assert workspace_placement.unplaced_changes(tree) == [f"?? {name}"]


def test_unplaced_changes_lists_a_staged_rename_once_and_keeps_the_entry_after_it(repo):
    write(repo, "srl/old_name.py", "x = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "named")
    tree = linked(repo, "tree")
    git(tree, "mv", "srl/old_name.py", "srl/new_name.py")
    write(tree, "zzz_after.txt", "after\n")
    assert workspace_placement.unplaced_changes(tree) == ["R  srl/new_name.py", "?? zzz_after.txt"]


def test_unplaced_paths_lists_both_paths_of_a_staged_rename_and_the_paths_after_it(repo):
    write(repo, "srl/old_name.py", "x = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "named")
    tree = linked(repo, "tree")
    git(tree, "mv", "srl/old_name.py", "srl/new_name.py")
    write(tree, "zzz_after.txt", "after\n")
    assert workspace_placement.unplaced_paths(tree) == ["srl/new_name.py", "srl/old_name.py", "zzz_after.txt"]


def test_unplaced_paths_names_a_path_that_has_a_space_and_one_that_is_not_utf_8(repo):
    tree = linked(repo, "tree")
    odd = os.fsdecode(b"srl/caf\xe9.py")
    write(tree, "srl/with space.py", "x = 1\n")
    (tree / odd).write_text("x = 1\n")
    assert sorted(workspace_placement.unplaced_paths(tree)) == sorted([odd, "srl/with space.py"])


def test_unplaced_changes_reads_the_status_without_refreshing_the_index(repo):
    tree = linked(repo, "tree")
    stale_stat(tree / "srl/__init__.py")
    before = index_state(tree)
    time.sleep(0.05)
    assert workspace_placement.unplaced_changes(tree) == []
    assert index_state(tree) == before, "unplaced_changes rewrote the index to refresh its stat data."
    git(tree, "status", "--porcelain")
    assert index_state(tree) != before, "The setup left the stat data fresh, so the check above proves nothing."


# --- unplaced_changes: which entries a workspace kind explains ---


def test_a_driver_left_untracked_is_a_change_for_a_replay_workspace_and_not_for_a_dev_workspace(bare_old_commit):
    repo, old = bare_old_commit
    tree = linked(repo, "tree", old)
    driver = "workflow/validate/experiments/stray.py"
    write(tree, driver, "x = 1\n")
    write(tree, PLUGINS[0], "p = 1\n")
    assert workspace_placement.unplaced_paths(tree, workspace_placement.REPLAY_PLACED) == [driver]
    assert workspace_placement.unplaced_changes(tree, workspace_placement.REPLAY_PLACED) == [f"?? {driver}"]
    assert workspace_placement.unplaced_paths(tree) == [], (
        "A dev workspace gets its drivers and plugins from its parent."
    )


def test_a_link_is_placed_only_while_it_is_a_symlink_in_the_tree(old_commit):
    repo, old = old_commit
    tree = linked(repo, "tree", old)
    placed = workspace_placement.REPLAY_PLACED
    workspace_placement.link_shared(repo, tree)
    assert workspace_placement.unplaced_paths(tree, placed) == []
    (tree / "outputs").unlink()
    write(tree, "outputs", "a result\n")
    (tree / "examples/workload/trace.jsonl").unlink()
    write(tree, "examples/workload/trace.jsonl", "{}\n")
    assert sorted(workspace_placement.unplaced_paths(tree, placed)) == ["examples/workload/trace.jsonl", "outputs"]
    assert sorted(workspace_placement.unplaced_paths(tree)) == ["examples/workload/trace.jsonl", "outputs"]


def test_a_plugin_is_placed_as_the_regular_file_carry_copied(old_commit):
    repo, old = old_commit
    tree = linked(repo, "tree", old)
    workspace_placement.carry(repo, tree, workspace_placement.PLUGINS)
    assert workspace_placement.unplaced_paths(tree, workspace_placement.REPLAY_PLACED) == []
    assert sorted(workspace_placement.unplaced_paths(tree, workspace_placement.LINKS)) == sorted(PLUGINS)


def test_is_placed_matches_a_path_level_by_level_against_the_patterns_it_is_given(old_commit):
    repo, old = old_commit
    tree = linked(repo, "tree", old)
    link = tree / "outputs"
    link.symlink_to(repo / "outputs")
    assert workspace_placement.is_placed(tree, "outputs", workspace_placement.LINKS)
    assert not workspace_placement.is_placed(tree, "outputs", workspace_placement.PLUGINS)
    assert not workspace_placement.is_placed(tree, "sub/outputs", workspace_placement.LINKS)
    assert workspace_placement.is_placed(tree, PLUGINS[0], workspace_placement.PLUGINS)
    assert not workspace_placement.is_placed(
        tree, "workflow/analysis/experiments/probes/sub/p.py", workspace_placement.PLUGINS
    )
