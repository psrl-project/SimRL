"""A workspace holds the code at one commit, its own ignored scripts and links to the shared data."""

from __future__ import annotations

import errno
import os
import stat
import sys
from pathlib import Path

import pytest
from git_fixtures import git, init_repo, write

SCRIPTS = Path(__file__).resolve().parents[1] / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gitwt  # noqa: E402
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
