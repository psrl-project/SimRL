"""codepin pins a run to a commit of the working tree and says which code a process imported."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
from git_fixtures import git, init_repo, write

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import codepin  # noqa: E402

GITIGNORE = """\
outputs
**/outputs
third_party/*
!third_party/pins.json
workflow/validate/experiments/*.py
!workflow/validate/experiments/smoke.py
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


def test_a_clean_tree_snaps_to_head(repo):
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
