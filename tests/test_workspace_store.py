"""Where workspaces live and how their registry is stored."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from git_fixtures import git
from workspace_fixtures import _entry, linked, repo  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gitwt  # noqa: E402
import registry  # noqa: E402
import workspace_replay  # noqa: E402
import workspace_store  # noqa: E402


def test_the_workspaces_directory_is_inside_the_main_checkout_from_any_of_its_worktrees(repo, tmp_path):
    tree = linked(repo, "tree")
    expected = repo.resolve() / "workflow" / "_shared" / "workspaces"
    assert workspace_store.workspaces_dir(repo).resolve() == expected
    assert workspace_store.workspaces_dir(tree).resolve() == expected
    assert workspace_store.registry_path(tree).resolve() == repo.resolve() / "workflow" / "_shared" / "WORKSPACES.md"
    assert workspace_replay.replays_dir(tree).resolve() == expected / "replay"


def test_loading_a_registry_that_does_not_exist_gives_an_empty_one(repo):
    assert workspace_store.load(repo) == registry.Registry()


def test_save_then_load_round_trips_and_keeps_the_previous_text(repo):
    first = registry.Registry(entries=(_entry("alpha"),))
    workspace_store.save(first, repo)
    assert workspace_store.load(repo) == first
    second = registry.Registry(entries=(_entry("alpha"), _entry("beta")))
    workspace_store.save(second, repo)
    path = workspace_store.registry_path(repo)
    assert registry.parse(path.read_text()) == second
    assert registry.parse(path.with_name("WORKSPACES.md.bak").read_text()) == first


def test_save_refuses_an_inconsistent_registry_and_leaves_the_file_alone(repo):
    good = registry.Registry(entries=(_entry("alpha"),))
    workspace_store.save(good, repo)
    before = workspace_store.registry_path(repo).read_text()
    with pytest.raises(registry.RegistryError):
        workspace_store.save(registry.Registry(entries=(_entry("alpha"), _entry("alpha"))), repo)
    assert workspace_store.registry_path(repo).read_text() == before


def test_a_registry_with_non_ascii_text_is_stored_as_utf_8_whatever_the_locale(repo, monkeypatch):
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("PYTHONUTF8", "0")
    entry = _entry("alpha")
    entry = registry.Entry(**{**entry.__dict__, "why": "试一个新的准入规则"})
    workspace_store.save(registry.Registry(entries=(entry,)), repo)
    assert "试一个新的准入规则".encode() in workspace_store.registry_path(repo).read_bytes()
    assert workspace_store.load(repo).entries[0].why == "试一个新的准入规则"


def test_a_text_that_cannot_be_encoded_touches_nothing(repo):
    workspace_store.save(registry.Registry(entries=(_entry("alpha"),)), repo)
    before = workspace_store.registry_path(repo).read_bytes()
    bad = registry.Entry(**{**_entry("beta").__dict__, "why": "\ud800"})
    with pytest.raises(UnicodeEncodeError):
        workspace_store.save(registry.Registry(entries=(_entry("alpha"), bad)), repo)
    assert workspace_store.registry_path(repo).read_bytes() == before
    assert sorted(p.name for p in workspace_store.registry_path(repo).parent.glob("WORKSPACES.md*")) == [
        "WORKSPACES.md"
    ]


def test_saving_does_not_leave_the_registry_looking_like_a_change(repo):
    with workspace_store.registry_lock(repo):
        workspace_store.save(registry.Registry(entries=(_entry("alpha"),)), repo)
        workspace_store.save(registry.Registry(entries=(_entry("alpha"), _entry("beta"))), repo)
        assert workspace_store.registry_path(repo).with_name("WORKSPACES.md.bak").exists()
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
    workspace_store.save(registry.Registry(entries=(_entry("alpha"),)), repo)
    path = workspace_store.registry_path(repo)
    path.write_bytes(damage(path.read_text(encoding="utf-8")))
    with pytest.raises(registry.RegistryError) as raised:
        workspace_store.load(repo)
    assert str(path) in str(raised.value)
    assert "WORKSPACES.md.bak" in str(raised.value)


def test_the_registry_lock_excludes_a_second_holder(repo):
    lock = workspace_store.registry_path(repo).with_name(".workspaces.lock")
    with workspace_store.registry_lock(repo):
        with gitwt.file_lock(lock, blocking=False) as held:
            assert not held, "A second process could take the registry lock."
    with gitwt.file_lock(lock, blocking=False) as held:
        assert held, "The registry lock was not released."
