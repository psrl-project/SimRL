"""codepin pins a run to a commit of the working tree and says which code a process imported."""

from __future__ import annotations

import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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


def test_materialize_repairs_a_tree_a_run_dirtied(repo, trees):
    commit = codepin.snap(repo)
    tree = codepin.materialize(commit, repo, trees)
    write(tree, "srl/stray.py", "oops\n")
    codepin.materialize(commit, repo, trees)
    assert not (tree / "srl" / "stray.py").exists(), "A dirty tree was reused."


def test_concurrent_materialize_calls_agree(repo, trees):
    commit = codepin.snap(repo)
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(lambda _: codepin.materialize(commit, repo, trees), range(4)))
    assert len(set(paths)) == 1, f"Callers disagreed on the tree: {paths!r}."
    assert git(paths[0], "status", "--porcelain") == ""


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
