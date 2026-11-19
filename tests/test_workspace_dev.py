"""Dev workspaces: branches a person works on, made, listed, checked and annotated."""

from __future__ import annotations

import json
import shlex
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path

import pytest
from git_fixtures import git, write
from workspace_fixtures import SCRIPTS_IGNORED, at, dead_marker, head, linked, new, plant, where

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gitwt  # noqa: E402
import registry  # noqa: E402
import workspace_dev  # noqa: E402
import workspace_guard  # noqa: E402
import workspace_placement  # noqa: E402
import workspace_replay  # noqa: E402
import workspace_run  # noqa: E402
import workspace_store  # noqa: E402
import workspace_summary  # noqa: E402


def test_new_from_root_makes_a_workspace_on_its_own_branch_at_the_head_of_root(repo):
    created = workspace_dev.new_dev("alpha", source="root", why="try a new gate", root=repo, now=at(10))
    path = where(repo, "alpha")
    assert created.path.resolve() == path.resolve() and created.forked_at == head(repo)
    assert git(path, "rev-parse", "--abbrev-ref", "HEAD").strip() == "ws/alpha"
    assert head(path) == head(repo)
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert (entry.parent, entry.status, entry.forked_at, entry.why) == ("root", "active", head(repo), "try a new gate")
    assert entry.created == entry.last_used == "2026-11-18T10:00:00+00:00"
    assert not registry.is_frozen(workspace_store.load(repo), "alpha")


def test_new_dev_registers_the_entry_with_the_auto_block_of_a_fresh_fork(repo):
    created = new(repo, "alpha")
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.auto == f"no commits since the fork at {created.forked_at[:7]}"


def test_a_new_workspace_holds_the_ignored_scripts_and_the_links_and_is_clean(repo):
    plant(repo)
    write(repo, "outputs/keep.txt", "shared\n")
    new(repo, "alpha")
    path = where(repo, "alpha")
    assert (path / "workflow/validate/experiments/driver.py").read_text() == "print('driver')\n"
    assert (path / "outputs").is_symlink()
    assert git(path, "status", "--porcelain") == ""


def test_a_new_workspace_gets_every_driver_and_every_plugin_of_its_parent(repo):
    plant(repo)
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "workflow/validate/experiments/mine.py", "mine = 1\n")
    new(repo, "beta", source="alpha", hour=11)
    for rel, text in SCRIPTS_IGNORED.items():
        assert (where(repo, "alpha") / rel).read_text() == text, f"{rel} did not reach a child of the main checkout."
    assert (where(repo, "beta") / "workflow/validate/experiments/mine.py").read_text() == "mine = 1\n"
    for rel, text in SCRIPTS_IGNORED.items():
        assert (where(repo, "beta") / rel).read_text() == text, f"{rel} did not reach a child of a dev workspace."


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
    reg = workspace_store.load(repo)
    assert registry.get(reg, "beta").forked_at == head(alpha)
    assert registry.get(reg, "alpha").frozen_head == head(alpha) and registry.is_frozen(reg, "alpha")


def test_several_children_can_fork_from_the_same_parent(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    new(repo, "gamma", source="alpha")
    assert [e.name for e in registry.children(workspace_store.load(repo), "alpha")] == ["beta", "gamma"]


def test_a_parent_with_uncommitted_changes_is_refused_and_the_files_are_named(repo):
    new(repo, "alpha")
    write(where(repo, "alpha"), "srl/dirty.py", "x\n")
    with pytest.raises(workspace_store.WorkspaceError, match="srl/dirty.py"):
        new(repo, "beta", source="alpha")
    assert not where(repo, "beta").exists() and registry.get(workspace_store.load(repo), "beta") is None


def test_a_dirty_root_only_warns_and_its_changes_do_not_reach_the_child(repo):
    write(repo, "srl/wip.py", "wip\n")
    created = new(repo, "alpha")
    assert any("uncommitted" in warning for warning in created.warnings)
    assert not (where(repo, "alpha") / "srl/wip.py").exists()


@pytest.mark.parametrize("name", ["Bad Name", "root", "replay", "-x", ""])
def test_a_bad_name_is_refused(repo, name):
    with pytest.raises(workspace_store.WorkspaceError):
        new(repo, name)


@pytest.mark.parametrize("why", ["", " padded", "two\nlines", "a\rb", "a b"])
def test_a_reason_that_is_not_one_plain_line_is_refused_before_anything_is_built(repo, why):
    with pytest.raises(workspace_store.WorkspaceError, match="reason"):
        workspace_dev.new_dev("alpha", source="root", why=why, root=repo, now=at(10))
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
    workspace_store.save(registry.Registry(entries=(closed,)), repo)
    with pytest.raises(workspace_store.WorkspaceError, match="already registered"):
        new(repo, "old")
    with pytest.raises(workspace_store.WorkspaceError, match="no live workspace"):
        new(repo, "fresh", source="old")


def test_a_source_that_is_not_registered_is_refused(repo):
    with pytest.raises(workspace_store.WorkspaceError, match="no live workspace"):
        new(repo, "alpha", source="ghost")


def test_the_limit_on_live_workspaces_stops_a_new_one_and_lists_the_candidates(repo):
    workspace_store.save(registry.Registry(max_live=1), repo)
    new(repo, "alpha")
    with pytest.raises(workspace_dev.WorkspaceLimit, match="alpha") as refused:
        new(repo, "beta")
    assert issubclass(workspace_dev.WorkspaceLimit, workspace_store.WorkspaceError)
    assert not where(repo, "beta").exists()
    message = str(refused.value)
    assert "alpha" in message and "ahead" in message and "clean" in message and "why" in message
    way_out = (
        "Merge or discard one with the user's agreement (workspace.py candidates lists them), "
        "or raise max_live in WORKSPACES.md."
    )
    assert way_out in message


def test_a_failure_after_the_worktree_exists_leaves_nothing_behind(repo, monkeypatch):
    def boom(source, dest):
        raise RuntimeError("disk full")

    monkeypatch.setattr(workspace_placement, "carry", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        new(repo, "alpha")
    assert not where(repo, "alpha").exists()
    assert git(repo, "branch", "--list", "ws/alpha") == ""
    assert "alpha" not in git(repo, "worktree", "list", "--porcelain")
    assert workspace_store.load(repo) == registry.Registry()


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
    assert workspace_store.load(repo) == registry.Registry()
    monkeypatch.setattr(gitwt, "add_worktree", real)
    new(repo, "alpha")
    assert registry.get(workspace_store.load(repo), "alpha") is not None


def test_a_branch_that_is_already_there_refuses_before_anything_is_built_and_names_the_way_out(repo):
    git(repo, "branch", "ws/alpha")
    with pytest.raises(workspace_store.WorkspaceError, match="already exists") as refused:
        new(repo, "alpha")
    message = str(refused.value)
    assert "git branch -D ws/alpha" in message
    assert f"git worktree remove --force --force {shlex.quote(str(where(repo, 'alpha')))}" in message
    assert not where(repo, "alpha").exists() and workspace_store.load(repo) == registry.Registry()
    assert git(repo, "branch", "--list", "ws/alpha").strip() == "ws/alpha", (
        "A branch this call did not make was deleted."
    )


def test_a_directory_that_is_already_there_names_the_way_out(repo):
    where(repo, "alpha").mkdir(parents=True)
    with pytest.raises(workspace_store.WorkspaceError, match="already exists") as refused:
        new(repo, "alpha")
    assert "git worktree remove --force" in str(refused.value) and "git branch -D ws/alpha" in str(refused.value)
    assert where(repo, "alpha").is_dir() and workspace_store.load(repo) == registry.Registry()


def test_a_symbolic_link_at_the_path_is_never_offered_to_git_worktree_remove(repo):
    new(repo, "alpha")
    link = where(repo, "beta")
    link.symlink_to(where(repo, "alpha"))
    with pytest.raises(workspace_store.WorkspaceError, match="already exists") as refused:
        new(repo, "beta")
    message = str(refused.value)
    assert "symbolic link" in message and f"rm {shlex.quote(str(link))}" in message, message
    assert "git worktree remove" not in message, message
    assert link.is_symlink() and gitwt.is_linked_worktree(where(repo, "alpha"))
    assert str(where(repo, "alpha").resolve()) in git(repo, "worktree", "list", "--porcelain")
    assert [e.name for e in workspace_store.load(repo).entries] == ["alpha"]
    assert git(repo, "branch", "--list", "ws/beta") == ""


def test_a_dangling_symbolic_link_at_the_path_is_offered_rm_and_nothing_else(repo):
    link = where(repo, "beta")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(link.parent / "nowhere")
    with pytest.raises(workspace_store.WorkspaceError, match="already exists") as refused:
        new(repo, "beta")
    assert f"rm {shlex.quote(str(link))}" in str(refused.value) and "git worktree remove" not in str(refused.value)
    assert link.is_symlink()


def test_a_branch_that_is_already_there_beside_a_link_at_the_path_names_rm_for_the_link(repo):
    new(repo, "alpha")
    link = where(repo, "beta")
    link.symlink_to(where(repo, "alpha"))
    git(repo, "branch", "ws/beta")
    with pytest.raises(workspace_store.WorkspaceError, match="already exists") as refused:
        new(repo, "beta")
    message = str(refused.value)
    assert f"rm {shlex.quote(str(link))}" in message and "git branch -D ws/beta" in message, message
    assert "git worktree remove" not in message, message


def test_a_branch_made_between_the_check_and_the_add_is_never_deleted_by_the_failed_new(repo, monkeypatch):
    git(repo, "commit", "-q", "--allow-empty", "-m", "later")
    person = git(repo, "rev-parse", "HEAD~1").strip()
    git(repo, "branch", "ws/alpha", person)
    monkeypatch.setattr(workspace_dev, "_ws_branches", lambda main: set())
    with pytest.raises(gitwt.GitError, match="ws/alpha"):
        new(repo, "alpha")
    assert git(repo, "rev-parse", "refs/heads/ws/alpha").strip() == person, "A branch this call did not make moved."
    assert not where(repo, "alpha").exists() and workspace_store.load(repo) == registry.Registry()


def test_a_parent_that_moved_from_its_frozen_head_is_refused(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/sneaky.py", "x = 1\n")
    git(alpha, "add", "srl/sneaky.py")
    git(alpha, "commit", "-q", "-m", "sneaky")
    with pytest.raises(workspace_store.WorkspaceError, match="frozen"):
        new(repo, "gamma", source="alpha")
    _nothing_of(repo, "gamma")


def test_a_parent_whose_directory_is_gone_is_refused(repo):
    new(repo, "alpha")
    shutil.rmtree(where(repo, "alpha"))
    with pytest.raises(workspace_store.WorkspaceError, match="gone"):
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
    with pytest.raises(workspace_store.WorkspaceError) as refused:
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
    path = workspace_store.registry_path(repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(registry.render(registry.Registry(entries=(entry, entry))))
    with pytest.raises(workspace_store.WorkspaceError, match="inconsistent"):
        new(repo, "beta")


def test_two_callers_making_the_same_name_get_one_workspace(repo):
    def attempt(_):
        try:
            new(repo, "alpha")
        except workspace_store.WorkspaceError as error:
            return error
        return None

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(attempt, range(4)))
    assert sum(result is None for result in results) == 1, results
    assert [e.name for e in workspace_store.load(repo).entries] == ["alpha"]


def test_ls_lists_root_dev_and_replay_workspaces(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/new.py", "x = 1\n")
    git(alpha, "add", "srl/new.py")
    git(alpha, "commit", "-q", "-m", "work")
    new(repo, "beta", source="alpha")
    replay = workspace_replay.ensure_replay(head(repo), repo)
    rows = {row["name"]: row for row in workspace_dev.describe(repo, now=at(12))}
    assert rows["root"]["kind"] == "root"
    assert rows["alpha"]["kind"] == "dev" and rows["alpha"]["frozen"] and rows["alpha"]["clean"]
    assert rows["alpha"]["ahead"] == 1 and rows["alpha"]["idle_days"] == pytest.approx(2 / 24, abs=0.01)
    assert rows["beta"]["parent"] == "alpha" and rows["beta"]["ahead"] == 0 and not rows["beta"]["frozen"]
    assert rows[replay.name]["kind"] == "replay"


def test_ls_reports_an_uncommitted_change_as_not_clean(repo):
    new(repo, "alpha")
    write(where(repo, "alpha"), "srl/dirty.py", "x\n")
    assert not {row["name"]: row for row in workspace_dev.describe(repo)}["alpha"]["clean"]


@pytest.mark.parametrize(
    ("stamp", "idle"),
    [("2026-11-18T10:00:00", pytest.approx(2 / 24, abs=0.01)), ("yesterday", None)],
    ids=["no-zone-is-read-as-utc", "not-a-time-leaves-idleness-out"],
)
def test_ls_survives_a_hand_edited_last_used_that_a_check_would_report(repo, stamp, idle):
    new(repo, "alpha")
    path = workspace_store.registry_path(repo)
    path.write_text(path.read_text().replace("- last_used: 2026-11-18T10:00:00+00:00", f"- last_used: {stamp}"))
    row = {row["name"]: row for row in workspace_dev.describe(repo, now=at(12))}["alpha"]
    assert row.get("idle_days") == idle and row["clean"]


def test_ls_gives_a_workspace_whose_directory_is_gone_a_problem_and_the_table_shows_it(repo):
    new(repo, "alpha")
    shutil.rmtree(where(repo, "alpha"))
    rows = workspace_dev.describe(repo)
    row = {row["name"]: row for row in rows}["alpha"]
    assert "missing" in row["problem"] and "clean" not in row
    lines = workspace_dev.format_rows(rows).splitlines()
    assert lines[0].split()[-1] == "problem" and len(lines) == len(rows) + 1
    assert any(line.startswith("alpha") and "missing" in line for line in lines)


def test_a_problem_of_several_lines_stays_one_line_of_the_table(repo):
    rows = [{"name": "x", "kind": "dev", "problem": "git failed:\nfatal: bad\n"}]
    lines = workspace_dev.format_rows(rows).splitlines()
    assert len(lines) == 2 and lines[1].endswith("git failed: fatal: bad")


def test_ls_rows_are_json_and_the_table_has_a_line_per_workspace(repo):
    new(repo, "alpha")
    rows = workspace_dev.describe(repo)
    assert json.loads(json.dumps(rows)) == rows
    text = workspace_dev.format_rows(rows)
    assert len(text.splitlines()) == len(rows) + 1 and "alpha" in text and "why alpha" in text


def test_check_has_nothing_to_say_about_a_healthy_registry(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    assert workspace_dev.check(repo)[0] == []


def test_check_names_a_workspace_whose_directory_is_gone(repo):
    new(repo, "alpha")
    shutil.rmtree(where(repo, "alpha"))
    problems, _ = workspace_dev.check(repo)
    assert any("alpha" in problem and "missing" in problem for problem in problems), problems


def test_check_names_a_worktree_under_the_workspaces_directory_that_is_not_registered(repo):
    stray = where(repo, "stray")
    stray.parent.mkdir(parents=True, exist_ok=True)
    git(repo, "worktree", "add", "-q", "--detach", str(stray))
    problems, _ = workspace_dev.check(repo)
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
    problems, _ = workspace_dev.check(repo)
    assert any("frozen" in problem and "alpha" in problem for problem in problems), problems


def test_check_names_a_workspace_on_another_branch_than_the_registered_one(repo):
    new(repo, "alpha")
    git(where(repo, "alpha"), "switch", "-q", "-c", "elsewhere")
    problems, _ = workspace_dev.check(repo)
    assert any("alpha" in problem and "elsewhere" in problem for problem in problems), problems


def test_check_names_a_workspace_whose_registered_branch_is_gone(repo):
    new(repo, "alpha")
    git(repo, "update-ref", "-d", "refs/heads/ws/alpha")
    problems, _ = workspace_dev.check(repo)
    assert any("alpha" in p and "ws/alpha" in p and "does not exist" in p for p in problems), problems


def test_check_names_a_ws_branch_that_no_entry_owns_and_says_how_to_clear_it(repo):
    git(repo, "branch", "ws/orphan")
    problems, _ = workspace_dev.check(repo)
    path = where(repo, "orphan")
    assert any(
        "ws/orphan" in p
        and f"git worktree remove --force --force {shlex.quote(str(path))}" in p
        and "git branch -D ws/orphan" in p
        for p in problems
    ), problems


def test_check_never_offers_a_link_at_the_path_of_a_leftover_branch_to_git_worktree_remove(repo):
    new(repo, "alpha")
    link = where(repo, "beta")
    link.symlink_to(where(repo, "alpha"))
    git(repo, "branch", "ws/beta")
    problems, _ = workspace_dev.check(repo)
    assert len(problems) == 1, problems
    assert f"rm {shlex.quote(str(link))}" in problems[0] and "ws/beta" in problems[0], problems
    assert "git worktree remove" not in problems[0], problems
    assert gitwt.is_linked_worktree(where(repo, "alpha"))


def test_check_never_offers_a_listed_worktree_path_that_is_a_link_to_git_worktree_remove(repo):
    stray = where(repo, "stray")
    stray.parent.mkdir(parents=True, exist_ok=True)
    git(repo, "worktree", "add", "-q", "--detach", str(stray))
    moved = stray.with_name("stray.real")
    stray.rename(moved)
    stray.symlink_to(moved)
    problems, _ = workspace_dev.check(repo)
    mine = [p for p in problems if "stray" in p]
    assert mine, problems
    assert all("git worktree remove" not in p for p in mine), mine
    assert any(f"rm {shlex.quote(str(stray))}" in p for p in mine), mine


def _close_by_hand(repo: Path, name: str) -> None:
    """Close the entry `name` in the registry as a person editing WORKSPACES.md does, leaving the disk alone."""
    reg = workspace_store.load(repo)
    stamp = "2026-11-18T12:00:00+00:00"
    closed = replace(registry.get(reg, name), status="discarded", closed_at=stamp, result=head(repo))
    entries = tuple(closed if entry.name == name else entry for entry in reg.entries)
    workspace_store.save(replace(reg, entries=entries), repo)


def test_check_reports_the_branch_of_a_closed_entry_as_a_leftover(repo):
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
    workspace_store.save(registry.Registry(entries=(closed,)), repo)
    assert workspace_dev.check(repo)[0] == []
    git(repo, "branch", "ws/old")
    problems, _ = workspace_dev.check(repo)
    assert any("ws/old" in p and "git branch -D ws/old" in p for p in problems), problems


def test_an_entry_closed_by_hand_does_not_hide_its_worktree_and_branch_from_check(repo):
    new(repo, "alpha")
    _close_by_hand(repo, "alpha")
    path = where(repo, "alpha")
    problems, _ = workspace_dev.check(repo)
    clear = f"git worktree remove --force --force {shlex.quote(str(path))}"
    assert any(str(path) in p and "not registered" in p and clear in p for p in problems), problems
    assert any("'ws/alpha'" in p and "belongs to no registered workspace" in p for p in problems), problems
    git(repo, "worktree", "remove", "--force", "--force", str(path))
    assert any("'ws/alpha'" in p for p in workspace_dev.check(repo)[0])
    git(repo, "branch", "-D", "ws/alpha")
    assert workspace_dev.check(repo)[0] == []


def test_check_waits_for_a_new_that_is_still_building_and_then_finds_nothing_wrong(repo, monkeypatch):
    inside, release = threading.Event(), threading.Event()
    real_carry = workspace_placement.carry

    def slow_carry(source, dest):
        inside.set()
        release.wait(20)
        return real_carry(source, dest)

    monkeypatch.setattr(workspace_placement, "carry", slow_carry)
    with ThreadPoolExecutor(2) as pool:
        try:
            making = pool.submit(new, repo, "alpha")
            assert inside.wait(20), "new never reached carry."
            checking = pool.submit(workspace_dev.check, repo)
            wait([checking], timeout=0.5)
            assert not checking.done(), "check read the repository while a workspace was half built."
        finally:
            release.set()
        making.result(20)
        assert checking.result(20)[0] == []


def test_check_lists_foreign_worktrees_and_leaves_them_registered(repo, tmp_path):
    foreign = linked(repo, "foreign")
    _, found = workspace_dev.check(repo)
    assert foreign.resolve() in [path.resolve() for path in found]
    assert str(foreign) in git(repo, "worktree", "list", "--porcelain")


def test_note_appends_a_stamped_line_and_refuses_an_unknown_workspace(repo):
    new(repo, "alpha")
    workspace_dev.note("alpha", "moved the gate", root=repo, now=at(11))
    assert registry.get(workspace_store.load(repo), "alpha").notes == ("2026-11-18T11:00:00+00:00 moved the gate",)
    with pytest.raises(registry.RegistryError, match="ghost"):
        workspace_dev.note("ghost", "x", root=repo, now=at(11))


def test_note_refreshes_the_auto_block_in_the_same_write_after_a_commit(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/new.py", "x = 1\n")
    git(alpha, "add", "-A")
    git(alpha, "commit", "-q", "-m", "add a module")
    workspace_dev.note("alpha", "added a module", root=repo, now=at(11))
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.auto.startswith("1 commit since the fork")
    assert "add a module" in entry.auto


def test_note_on_a_workspace_whose_directory_is_missing_still_appends_and_leaves_auto_as_it_was(repo):
    new(repo, "alpha")
    before = registry.get(workspace_store.load(repo), "alpha").auto
    shutil.rmtree(where(repo, "alpha"))
    workspace_dev.note("alpha", "later", root=repo, now=at(11))
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.auto == before
    assert entry.notes == ("2026-11-18T11:00:00+00:00 later",)


def test_note_on_a_closed_entry_still_appends_and_leaves_auto_as_it_was(repo):
    new(repo, "alpha")
    before = registry.get(workspace_store.load(repo), "alpha").auto
    _close_by_hand(repo, "alpha")
    workspace_dev.note("alpha", "later", root=repo, now=at(11))
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.auto == before
    assert entry.notes == ("2026-11-18T11:00:00+00:00 later",)


def test_the_auto_refresh_of_note_changes_only_the_auto_and_notes_fields(repo):
    new(repo, "alpha")
    before = registry.get(workspace_store.load(repo), "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/new.py", "x = 1\n")
    git(alpha, "add", "-A")
    git(alpha, "commit", "-q", "-m", "work")
    workspace_dev.note("alpha", "did work", root=repo, now=at(11))
    after = registry.get(workspace_store.load(repo), "alpha")
    assert replace(after, auto=before.auto, notes=before.notes) == before, "A field besides auto and notes changed."
    assert after.auto != before.auto and after.notes != before.notes


def test_new_ls_check_and_note_leave_the_registration_of_a_worktree_whose_directory_is_missing(repo, tmp_path):
    ghost = linked(repo, "ghost")
    shutil.rmtree(ghost)
    new(repo, "alpha")
    workspace_dev.describe(repo)
    workspace_dev.check(repo)
    workspace_dev.note("alpha", "x", root=repo, now=at(11))
    assert str(ghost) in git(repo, "worktree", "list", "--porcelain"), (
        "A registration this tool does not own was dropped."
    )


def test_the_recovery_message_forces_twice_quotes_the_path_and_forbids_prune():
    message = workspace_dev._recovery(Path("/tmp/a b/alpha"), "ws/alpha")
    assert f"git worktree remove --force --force {shlex.quote('/tmp/a b/alpha')}" in message, message
    assert "git branch -D ws/alpha" in message
    assert "Never run git worktree prune." in message


def test_the_recovery_message_for_a_link_names_rm_and_never_git_worktree_remove(tmp_path):
    target = tmp_path / "a b" / "alpha"
    target.mkdir(parents=True)
    link = target.with_name("beta")
    link.symlink_to(target)
    message = workspace_dev._recovery(link, "ws/beta")
    assert "symbolic link" in message and f"rm {shlex.quote(str(link))}" in message, message
    assert "points to" in message and "git worktree remove" not in message, message
    assert "git branch -D ws/beta" in message and "Never run git worktree prune." in message, message


def test_the_recovery_message_for_a_real_directory_keeps_the_double_force_text(tmp_path):
    directory = tmp_path / "a b" / "alpha"
    directory.mkdir(parents=True)
    message = workspace_dev._recovery(directory, "ws/alpha")
    assert f"git worktree remove --force --force {shlex.quote(str(directory))}" in message, message
    assert "git branch -D ws/alpha" in message and "Never run git worktree prune." in message, message
    assert "symbolic link" not in message and "rm " not in message, message


def test_refresh_with_no_name_refreshes_every_active_workspace_with_a_present_directory(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha", hour=11)
    beta = where(repo, "beta")
    write(beta, "srl/new.py", "x = 1\n")
    git(beta, "add", "-A")
    git(beta, "commit", "-q", "-m", "beta work")
    shutil.rmtree(where(repo, "alpha"))
    assert sorted(workspace_dev.refresh(root=repo)) == ["beta"]
    entry = registry.get(workspace_store.load(repo), "beta")
    assert entry.auto.startswith("1 commit since the fork") and "beta work" in entry.auto


def test_refresh_of_one_name_refreshes_only_that_one(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha", hour=11)
    beta_before = registry.get(workspace_store.load(repo), "beta").auto
    alpha = where(repo, "alpha")
    write(alpha, "srl/new.py", "x = 1\n")
    git(alpha, "add", "-A")
    git(alpha, "commit", "-q", "-m", "alpha work")
    assert workspace_dev.refresh("alpha", root=repo) == ["alpha"]
    reg = workspace_store.load(repo)
    assert registry.get(reg, "alpha").auto.startswith("1 commit since the fork")
    assert registry.get(reg, "beta").auto == beta_before


def test_refresh_raises_for_an_unknown_name(repo):
    with pytest.raises(workspace_store.WorkspaceError, match="ghost"):
        workspace_dev.refresh("ghost", root=repo)


def test_refresh_raises_for_a_closed_name(repo):
    new(repo, "alpha")
    _close_by_hand(repo, "alpha")
    with pytest.raises(workspace_store.WorkspaceError, match="alpha"):
        workspace_dev.refresh("alpha", root=repo)


def test_refresh_skips_a_missing_directory_silently_when_refreshing_everything(repo):
    new(repo, "alpha")
    shutil.rmtree(where(repo, "alpha"))
    assert workspace_dev.refresh(root=repo) == []


def test_refresh_of_everything_holds_the_lock_for_the_whole_pass_and_saves_once(repo, monkeypatch):
    new(repo, "alpha")
    new(repo, "beta", source="alpha", hour=11)
    calls = []
    real_save = workspace_store.save

    def save(*args):
        calls.append(1)
        return real_save(*args)

    monkeypatch.setattr(workspace_store, "save", save)
    assert sorted(workspace_dev.refresh(root=repo)) == ["alpha", "beta"]
    assert calls == [1], "refresh must save the registry exactly once for the whole pass."


# --- describe: notes, summary, can_fork, can_merge, already_in_parent ---


def test_describe_rows_can_fork_and_can_merge_are_ok_for_a_healthy_leaf(repo):
    new(repo, "alpha")
    row = {row["name"]: row for row in workspace_dev.describe(repo)}["alpha"]
    assert row["can_fork"] == {"ok": True, "reasons": []}
    assert row["can_merge"] == {"ok": True, "reasons": []}


def test_describe_rows_can_fork_and_can_merge_are_not_ok_for_a_dirty_workspace(repo):
    new(repo, "alpha")
    write(where(repo, "alpha"), "srl/dirty.py", "x = 1\n")
    reg = workspace_store.load(repo)
    entry = registry.get(reg, "alpha")
    expected_fork = workspace_guard.fork_blockers(repo, reg, entry)
    expected_merge = workspace_guard.merge_blockers(repo, reg, entry)
    row = {row["name"]: row for row in workspace_dev.describe(repo)}["alpha"]
    assert row["can_fork"] == {"ok": False, "reasons": expected_fork}
    assert row["can_merge"] == {"ok": False, "reasons": expected_merge}


def test_describe_rows_a_live_child_blocks_can_merge_but_not_can_fork(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    row = {row["name"]: row for row in workspace_dev.describe(repo)}["alpha"]
    assert row["can_fork"] == {"ok": True, "reasons": []}
    assert row["can_merge"]["ok"] is False
    assert any("beta" in reason and "leaf" in reason for reason in row["can_merge"]["reasons"]), row["can_merge"]


def test_describe_notes_holds_every_note_oldest_first(repo):
    new(repo, "alpha")
    workspace_dev.note("alpha", "first", root=repo, now=at(11))
    workspace_dev.note("alpha", "second", root=repo, now=at(12))
    row = {row["name"]: row for row in workspace_dev.describe(repo)}["alpha"]
    assert row["notes"] == ["2026-11-18T11:00:00+00:00 first", "2026-11-18T12:00:00+00:00 second"]


def test_describe_summary_equals_workspace_summary_summary(repo):
    created = new(repo, "alpha")
    row = {row["name"]: row for row in workspace_dev.describe(repo)}["alpha"]
    assert row["summary"] == workspace_summary.summary(where(repo, "alpha"), created.forked_at)


def test_describe_a_closed_row_has_notes_but_no_summary_or_verdicts(repo):
    new(repo, "alpha")
    workspace_dev.note("alpha", "did a thing", root=repo, now=at(11))
    _close_by_hand(repo, "alpha")
    row = {row["name"]: row for row in workspace_dev.describe(repo)}["alpha"]
    assert row["notes"] == ["2026-11-18T11:00:00+00:00 did a thing"]
    assert "summary" not in row and "can_fork" not in row and "can_merge" not in row
    assert "already_in_parent" not in row


def test_describe_rows_survive_json_dumps(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    rows = workspace_dev.describe(repo)
    assert json.loads(json.dumps(rows)) == rows


def test_already_in_parent_is_true_when_the_head_is_contained_in_the_parents_head(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/more.py", "x = 1\n")
    git(alpha, "add", "-A")
    git(alpha, "commit", "-q", "-m", "work")
    git(repo, "merge", "-q", "--ff-only", "ws/alpha")
    row = {row["name"]: row for row in workspace_dev.describe(repo)}["alpha"]
    assert row["already_in_parent"] is True


def test_already_in_parent_is_false_for_a_fresh_workspace_with_no_commit(repo):
    new(repo, "alpha")
    row = {row["name"]: row for row in workspace_dev.describe(repo)}["alpha"]
    assert row["head"] == row["summary"]["forked_at"]
    assert row["already_in_parent"] is False


def test_already_in_parent_is_false_for_a_commit_the_parent_lacks(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/more.py", "x = 1\n")
    git(alpha, "add", "-A")
    git(alpha, "commit", "-q", "-m", "work")
    row = {row["name"]: row for row in workspace_dev.describe(repo)}["alpha"]
    assert row["ahead"] == 1
    assert row["already_in_parent"] is False


def test_already_in_parent_makes_can_merge_ignore_the_parents_cleanliness(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/more.py", "x = 1\n")
    git(alpha, "add", "-A")
    git(alpha, "commit", "-q", "-m", "work")
    git(repo, "merge", "-q", "--ff-only", "ws/alpha")
    write(repo, "srl/dirty.py", "x = 1\n")
    row = {row["name"]: row for row in workspace_dev.describe(repo)}["alpha"]
    assert row["already_in_parent"] is True
    assert row["can_merge"] == {"ok": True, "reasons": []}


# --- candidates: the active leaves that can be merged or discarded ---


def test_candidates_orders_active_leaves_most_idle_first(repo):
    new(repo, "alpha", hour=8)
    new(repo, "beta", hour=10)
    rows = workspace_dev.candidates(repo, now=at(12))
    assert [row["name"] for row in rows] == ["alpha", "beta"]
    assert rows[0]["idle_days"] > rows[1]["idle_days"]


def test_candidates_excludes_a_workspace_with_a_live_child_and_a_closed_one(repo):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    new(repo, "gamma")
    _close_by_hand(repo, "gamma")
    assert [row["name"] for row in workspace_dev.candidates(repo)] == ["beta"]


def test_candidates_rows_hold_ahead_clean_why_and_the_last_note_or_empty(repo):
    new(repo, "alpha")
    write(where(repo, "alpha"), "srl/dirty.py", "x = 1\n")
    new(repo, "beta", hour=11)
    workspace_dev.note("beta", "progress", root=repo, now=at(12))
    rows = {row["name"]: row for row in workspace_dev.candidates(repo, now=at(13))}
    assert rows["alpha"]["clean"] is False and rows["alpha"]["ahead"] == 0 and rows["alpha"]["why"] == "why alpha"
    assert rows["alpha"]["note"] == ""
    assert rows["beta"]["note"] == "2026-11-18T12:00:00+00:00 progress"


def test_candidates_is_empty_when_there_is_none(repo):
    assert workspace_dev.candidates(repo) == []


# --- check additions: stale run markers, a workspace already merged into its parent ---


def test_check_reports_a_stale_marker_with_a_dead_pid_on_this_host(repo):
    new(repo, "alpha")
    marker = dead_marker(repo, "alpha")
    problems, _ = workspace_dev.check(repo)
    assert any(
        "A run marker no longer describes a running command" in p
        and str(marker) in p
        and f"rm {shlex.quote(str(marker))}" in p
        for p in problems
    ), problems


def test_check_does_not_report_a_live_marker(repo):
    new(repo, "alpha")
    workspace_run._place_marker(repo, "alpha", head(where(repo, "alpha")))
    problems, _ = workspace_dev.check(repo)
    assert not any("run marker" in p for p in problems), problems


def test_check_reports_a_workspace_already_merged_by_hand(repo):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/more.py", "x = 1\n")
    git(alpha, "add", "-A")
    git(alpha, "commit", "-q", "-m", "work")
    git(repo, "merge", "-q", "--ff-only", "ws/alpha")
    problems, _ = workspace_dev.check(repo)
    assert any(
        "The head of 'alpha' is already in 'root'" in p and "workspace.py merge alpha --yes" in p for p in problems
    ), problems


def test_check_does_not_report_a_fresh_workspace_as_already_merged(repo):
    new(repo, "alpha")
    assert workspace_dev.check(repo)[0] == []
