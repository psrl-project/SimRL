"""What a workspace changed relative to its fork point, read from git and written as text for people."""

from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from pathlib import Path

import pytest
from git_fixtures import git, write
from workspace_fixtures import _entry, head, linked

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import registry  # noqa: E402
import workspace_store  # noqa: E402
import workspace_summary  # noqa: E402

PINNED_TIME = "2026-11-19T04:12:31+00:00"
FLATTENED = frozenset({"Cc", "Cs", "Zl", "Zp"})
LATE_TIME = "2026-11-20T00:00:00+00:00"
EDGE_PATHS = [
    pytest.param(" both ends ", " both ends ", id="spaces-at-both-ends"),
    pytest.param("tab\t", "tab ", id="a-tab-becomes-a-space"),
    pytest.param("\u00a0nbsp\u00a0", "\u00a0nbsp\u00a0", id="no-break-spaces-are-kept"),
    pytest.param("  ", "  ", id="only-spaces"),
]
LINE_STARTS = (
    " ",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "A",
    "M",
    "D",
    "T",
    "U",
    "and",
    "no",
    "uncommitted",
)


@pytest.fixture
def fork(repo):
    """A linked worktree of `repo` at its head, and that head."""
    return linked(repo, "tree"), head(repo)


@pytest.fixture
def pinned_time(monkeypatch):
    """Give every commit made while the test runs the same author and committer time."""
    monkeypatch.setenv("GIT_COMMITTER_DATE", PINNED_TIME)
    monkeypatch.setenv("GIT_AUTHOR_DATE", PINNED_TIME)


def commit(tree: Path, rel: str, text: str, message: str) -> str:
    """Write `rel` in `tree`, commit everything under `message` and return the new head."""
    write(tree, rel, text)
    git(tree, "add", "-A")
    git(tree, "commit", "-q", "-m", message)
    return head(tree)


def payload(**changes) -> dict:
    """Return a summary of a workspace that changed nothing, with `changes` applied."""
    return {
        "forked_at": "a" * 40,
        "commit_count": 0,
        "commits": [],
        "commits_more": 0,
        "last_commit_at": PINNED_TIME,
        "files": [],
        "files_more": 0,
        "uncommitted": [],
        "uncommitted_more": 0,
    } | changes


def strings(value) -> list[str]:
    """Return every string in a JSON-like value."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in strings(item)]
    return []


def land_commits_after(monkeypatch, tree: Path, subcommand: str) -> list[str]:
    """
    Make two commits on `tree` right after `summary` runs its first git `subcommand`, as another process would.

    Returns:
        list[str]: Empty until the commits landed, then the shas of the two new commits.
    """
    real = workspace_summary.gitwt.run_git
    landed: list[str] = []

    def run_git(root, args, *rest, **options):
        out = real(root, args, *rest, **options)
        if not landed and args[0] == subcommand:
            monkeypatch.setenv("GIT_COMMITTER_DATE", LATE_TIME)
            landed.append(commit(tree, "late/one.txt", "x\n", "late one"))
            landed.append(commit(tree, "late/two.txt", "x\n", "late two"))
        return out

    monkeypatch.setattr(workspace_summary.gitwt, "run_git", run_git)
    return landed


def state(tree: Path) -> dict:
    """Return the git state that a read must leave alone, without running a command that could change it."""
    index = Path(git(tree, "rev-parse", "--path-format=absolute", "--git-path", "index").strip())
    return {
        "index": index.read_bytes(),
        "refs": git(tree, "for-each-ref", "--format=%(refname) %(objectname)"),
        "head": git(tree, "rev-parse", "HEAD"),
        "objects": git(tree, "count-objects", "-v"),
    }


def test_the_caps_are_twenty_commits_forty_files_and_ten_uncommitted():
    assert workspace_summary.COMMIT_CAP == 20
    assert workspace_summary.FILE_CAP == 40
    assert workspace_summary.UNCOMMITTED_CAP == 10


def test_no_commit_since_the_fork(fork):
    tree, base = fork
    data = workspace_summary.summary(tree, base)
    assert data == payload(forked_at=base, last_commit_at=git(tree, "log", "-1", "--format=%cI", "HEAD").strip())
    assert workspace_summary.render_auto(data) == f"no commits since the fork at {base[:7]}"


def test_three_commits_are_listed_newest_first_with_their_files(fork):
    tree, base = fork
    first = commit(tree, "srl/new.py", "a = 1\n", "add new")
    second = commit(tree, "srl/__init__.py", 'WHO = "tree"\n', "change who")
    git(tree, "rm", "-q", "workflow/validate/experiments/smoke.py")
    git(tree, "commit", "-q", "-m", "drop smoke")
    third = head(tree)
    data = workspace_summary.summary(tree, base)
    assert data["forked_at"] == base
    assert data["commit_count"] == 3
    assert data["commits"] == [
        {"sha": third, "subject": "drop smoke"},
        {"sha": second, "subject": "change who"},
        {"sha": first, "subject": "add new"},
    ]
    assert all(len(item["sha"]) == 40 for item in data["commits"])
    assert data["commits_more"] == 0
    assert data["files"] == [
        {"status": "M", "path": "srl/__init__.py"},
        {"status": "A", "path": "srl/new.py"},
        {"status": "D", "path": "workflow/validate/experiments/smoke.py"},
    ]
    assert data["files_more"] == 0
    assert data["last_commit_at"] == git(tree, "log", "-1", "--format=%cI", "HEAD").strip()


def test_a_rename_is_one_deletion_and_one_addition(fork):
    tree, base = fork
    git(tree, "mv", "srl/__init__.py", "srl/renamed.py")
    git(tree, "commit", "-q", "-m", "rename")
    assert workspace_summary.summary(tree, base)["files"] == [
        {"status": "D", "path": "srl/__init__.py"},
        {"status": "A", "path": "srl/renamed.py"},
    ]


def test_commits_are_capped_and_the_rest_counted(fork):
    tree, base = fork
    for number in range(21):
        git(tree, "commit", "-q", "--allow-empty", "-m", f"c{number:02}")
    data = workspace_summary.summary(tree, base)
    assert data["commit_count"] == 21
    assert [item["subject"] for item in data["commits"]] == [f"c{number:02}" for number in range(20, 0, -1)]
    assert data["commits_more"] == 1


def test_commits_at_the_cap_leave_nothing_over(fork):
    tree, base = fork
    for number in range(20):
        git(tree, "commit", "-q", "--allow-empty", "-m", f"c{number:02}")
    data = workspace_summary.summary(tree, base)
    assert (data["commit_count"], len(data["commits"]), data["commits_more"]) == (20, 20, 0)
    assert "more" not in workspace_summary.render_auto(data)


def test_files_are_capped_and_the_rest_counted(fork):
    tree, base = fork
    for number in range(45):
        write(tree, f"many/f{number:02}.txt", "x\n")
    git(tree, "add", "-A")
    git(tree, "commit", "-q", "-m", "many")
    data = workspace_summary.summary(tree, base)
    assert [item["path"] for item in data["files"]] == [f"many/f{number:02}.txt" for number in range(40)]
    assert data["files_more"] == 5


def test_files_at_the_cap_leave_nothing_over(fork):
    tree, base = fork
    for number in range(40):
        write(tree, f"many/f{number:02}.txt", "x\n")
    git(tree, "add", "-A")
    git(tree, "commit", "-q", "-m", "many")
    data = workspace_summary.summary(tree, base)
    assert (len(data["files"]), data["files_more"]) == (40, 0)


def test_uncommitted_paths_are_capped_and_the_rest_counted(fork):
    tree, base = fork
    for number in range(12):
        write(tree, f"loose/u{number:02}.txt", "x\n")
    data = workspace_summary.summary(tree, base)
    assert data["uncommitted"] == [f"?? loose/u{number:02}.txt" for number in range(10)]
    assert data["uncommitted_more"] == 2


def test_uncommitted_paths_at_the_cap_leave_nothing_over(fork):
    tree, base = fork
    for number in range(10):
        write(tree, f"loose/u{number:02}.txt", "x\n")
    data = workspace_summary.summary(tree, base)
    assert (len(data["uncommitted"]), data["uncommitted_more"]) == (10, 0)


def test_a_modified_an_untracked_and_a_renamed_path_each_appear_once(fork):
    tree, base = fork
    commit(tree, "docs/old.md", "text\n", "add doc")
    git(tree, "mv", "docs/old.md", "docs/new.md")
    write(tree, "srl/__init__.py", 'WHO = "edited"\n')
    write(tree, "notes.txt", "scratch\n")
    data = workspace_summary.summary(tree, base)
    assert sorted(data["uncommitted"]) == [" M srl/__init__.py", "?? notes.txt", "R  docs/new.md"]
    assert data["uncommitted_more"] == 0


def test_a_copied_path_appears_under_its_new_path_only(fork):
    tree, base = fork
    git(tree, "config", "status.renames", "copies")
    write(tree, "srl/copy.py", 'WHO = "head"\n')
    write(tree, "srl/__init__.py", 'WHO = "edited"\n')
    git(tree, "add", "-A")
    entries = workspace_summary.summary(tree, base)["uncommitted"]
    assert sorted(entries) == ["C  srl/copy.py", "M  srl/__init__.py"]


def test_render_for_one_commit_and_one_changed_file(fork, pinned_time):
    tree, base = fork
    sha = commit(tree, "srl/__init__.py", 'WHO = "gate"\n', "raise the gate")
    assert workspace_summary.render_auto(workspace_summary.summary(tree, base)) == (
        f"1 commit since the fork at {base[:7]}, last at {PINNED_TIME}\n  {sha[:7]} raise the gate\nM srl/__init__.py"
    )


def test_render_for_two_commits_names_both_newest_first(fork, pinned_time):
    tree, base = fork
    first = commit(tree, "srl/__init__.py", 'WHO = "gate"\n', "raise the gate")
    second = commit(tree, "srl/__init__.py", 'WHO = "gate 2"\n', "raise it again")
    assert workspace_summary.render_auto(workspace_summary.summary(tree, base)).split("\n") == [
        f"2 commits since the fork at {base[:7]}, last at {PINNED_TIME}",
        f"  {second[:7]} raise it again",
        f"  {first[:7]} raise the gate",
        "M srl/__init__.py",
    ]


def test_render_ends_with_the_uncommitted_entries(fork, pinned_time):
    tree, base = fork
    sha = commit(tree, "srl/__init__.py", 'WHO = "gate"\n', "raise the gate")
    write(tree, "notes.txt", "scratch\n")
    write(tree, "srl/__init__.py", 'WHO = "edited"\n')
    lines = workspace_summary.render_auto(workspace_summary.summary(tree, base)).split("\n")
    assert lines[:4] == [
        f"1 commit since the fork at {base[:7]}, last at {PINNED_TIME}",
        f"  {sha[:7]} raise the gate",
        "M srl/__init__.py",
        "uncommitted:",
    ]
    assert sorted(lines[4:]) == ["   M srl/__init__.py", "  ?? notes.txt"]


def test_render_lists_the_uncommitted_entries_of_a_workspace_without_commits(fork):
    tree, base = fork
    write(tree, "notes.txt", "scratch\n")
    assert workspace_summary.render_auto(workspace_summary.summary(tree, base)) == (
        f"no commits since the fork at {base[:7]}\nuncommitted:\n  ?? notes.txt"
    )


def test_render_says_how_much_of_each_capped_list_is_left():
    data = payload(
        commit_count=22,
        commits=[{"sha": "b" * 40, "subject": "s"}],
        commits_more=21,
        files=[{"status": "M", "path": "p"}],
        files_more=5,
        uncommitted=[" M p"],
        uncommitted_more=2,
    )
    assert workspace_summary.render_auto(data).split("\n") == [
        f"22 commits since the fork at aaaaaaa, last at {PINNED_TIME}",
        "  bbbbbbb s",
        "  and 21 more commits",
        "M p",
        "and 5 more files",
        "uncommitted:",
        "   M p",
        "  and 2 more",
    ]


def test_hostile_text_is_flattened_and_the_registry_keeps_it(fork, repo):
    tree, base = fork
    write(tree, os.fsdecode(b"bad\xffname.txt"), "x\n")
    write(tree, "## heading", "x\n")
    write(tree, "line\n## break.txt", "x\n")
    git(tree, "add", "-A")
    git(tree, "commit", "-q", "-m", "a\u2028b\x1fc\td")
    write(tree, "u x.txt", "x\n")
    write(tree, os.fsdecode(b"loose\xfe.txt"), "x\n")
    write(tree, "## also", "x\n")
    data = workspace_summary.summary(tree, base)
    assert data["commits"][0]["subject"] == "a b c d"
    assert [item["path"] for item in data["files"]] == ["## heading", "bad name.txt", "line ## break.txt"]
    assert sorted(data["uncommitted"]) == ["?? ## also", "?? loose .txt", "?? u x.txt"]
    assert not [text for text in strings(data) if any(unicodedata.category(char) in FLATTENED for char in text)]
    text = workspace_summary.render_auto(data)
    assert not text.startswith("\n") and not text.endswith("\n")
    assert all(line.startswith(LINE_STARTS) for line in text.split("\n"))
    reg = registry.refreshed(registry.Registry(entries=(_entry("alpha"),)), "alpha", text)
    workspace_store.save(reg, repo)
    assert workspace_store.load(repo).entries[0].auto == text


def test_summary_changes_no_git_state(fork):
    tree, base = fork
    commit(tree, "docs/a.md", "text\n", "add doc")
    write(tree, "notes.txt", "scratch\n")
    write(tree, "srl/__init__.py", 'WHO = "edited"\n')
    os.utime(tree / "third_party" / "pins.json", (1_000_000_000, 1_000_000_000))
    before = state(tree)
    workspace_summary.summary(tree, base)
    assert state(tree) == before


def test_the_summary_survives_json(fork):
    tree, base = fork
    commit(tree, "srl/new.py", "a = 1\n", "add new")
    write(tree, "notes.txt", "scratch\n")
    data = workspace_summary.summary(tree, base)
    assert data["commits"] and data["files"] and data["uncommitted"]
    assert json.loads(json.dumps(data)) == data


@pytest.mark.parametrize(("name", "reported"), EDGE_PATHS)
def test_a_committed_path_keeps_the_edges_of_its_name(fork, name, reported):
    tree, base = fork
    commit(tree, name, "x\n", "add it")
    assert workspace_summary.summary(tree, base)["files"] == [{"status": "A", "path": reported}]


@pytest.mark.parametrize(("name", "reported"), EDGE_PATHS)
def test_an_uncommitted_path_keeps_the_edges_of_its_name(fork, name, reported):
    tree, base = fork
    write(tree, name, "x\n")
    assert workspace_summary.summary(tree, base)["uncommitted"] == [f"?? {reported}"]


@pytest.mark.parametrize(
    ("message", "reported"),
    [
        pytest.param(" leading and trailing\u2028", " leading and trailing ", id="spaces-at-both-ends"),
        pytest.param("\u00a0nbsp\u00a0", "\u00a0nbsp\u00a0", id="no-break-spaces-are-kept"),
    ],
)
def test_a_subject_keeps_its_edges(fork, message, reported):
    # git itself drops the ASCII whitespace that ends a subject, so a space at the end comes from a flattened U+2028.
    tree, base = fork
    git(tree, "commit", "-q", "--allow-empty", "--cleanup=verbatim", "-m", message)
    assert workspace_summary.summary(tree, base)["commits"][0]["subject"] == reported


def test_the_time_of_the_last_commit_carries_no_line_break(fork, pinned_time):
    tree, base = fork
    commit(tree, "srl/new.py", "a = 1\n", "add new")
    assert workspace_summary.summary(tree, base)["last_commit_at"] == PINNED_TIME


@pytest.mark.parametrize("names", [("trail ",), ("  ",), (" lead", "trail ")], ids=["trail", "spaces", "both"])
def test_spaces_at_the_end_of_the_last_line_survive_the_registry(fork, repo, names):
    tree, base = fork
    for name in names:
        write(tree, name, "x\n")
    git(tree, "add", "-A")
    git(tree, "commit", "-q", "-m", "edges")
    text = workspace_summary.render_auto(workspace_summary.summary(tree, base))
    assert text.endswith(" ")
    reg = registry.refreshed(registry.Registry(entries=(_entry("alpha"),)), "alpha", text)
    assert registry.parse(registry.render(reg)).entries[0].auto == text
    workspace_store.save(reg, repo)
    assert workspace_store.load(repo).entries[0].auto == text


@pytest.mark.parametrize("after", ["rev-parse", "rev-list", "log"])
def test_a_commit_that_lands_during_the_summary_changes_none_of_its_numbers(fork, monkeypatch, pinned_time, after):
    tree, base = fork
    commit(tree, "base/one.txt", "x\n", "add one")
    for number in range(18):
        git(tree, "commit", "-q", "--allow-empty", "-m", f"c{number:02}")
    expected = workspace_summary.summary(tree, base)
    assert expected["commit_count"] == 19
    landed = land_commits_after(monkeypatch, tree, after)
    data = workspace_summary.summary(tree, base)
    assert len(landed) == 2
    assert data == expected
    assert data["commits_more"] >= 0
    assert data["commit_count"] == len(data["commits"]) + data["commits_more"]
    assert not re.search(r"(?<!\S)-\d", workspace_summary.render_auto(data))
