"""The identity module fingerprints a working tree and says which code a process imported."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
from git_fixtures import init_repo, run_git, write

import srl
import srl.telemetry.manifest as manifest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from workspace import identity  # noqa: E402

GITIGNORE = """\
__pycache__/
outputs
**/outputs
third_party/*
!third_party/pins.json
workflow/validate/experiments/**/*.py
!workflow/validate/experiments/smoke.py
workflow/analysis/experiments/**/*.py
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
    run_git(root, "add", "-A")
    run_git(root, "add", "-f", "vault.txt")
    run_git(root, "commit", "-q", "-m", "init")
    return root


def _files(repo: Path, commit: str) -> set[str]:
    return set(run_git(repo, "ls-tree", "-r", "--name-only", commit).split())


def test_the_snapshot_machinery_is_gone():
    """A snapshot existed to re-run an old commit with its gitignored drivers. Nothing does that now."""
    for name in ("snap", "overlay_deviations", "resolve_commit", "require_same_code", "OVERLAY", "REF_PREFIX"):
        assert not hasattr(identity, name), f"identity.{name} survives, so the snapshot code is only half removed."


def test_a_fingerprint_keeps_a_tracked_file_that_matches_an_ignore_rule(repo):
    before = identity.fingerprint(repo)
    write(repo, "vault.txt", "edited\n")
    assert identity.fingerprint(repo) != before, "A tracked but ignored file was dropped."


def test_a_fingerprint_covers_untracked_files_but_neither_outputs_nor_an_ignored_driver(repo):
    write(repo, "srl/new.py", "x = 1\n")
    write(repo, "workflow/validate/experiments/driver.py", "y = 2\n")
    write(repo, "outputs/trace.jsonl", "{}\n")
    files = _files(repo, identity.fingerprint(repo))
    assert "srl/new.py" in files, f"A new source file is missing: {files!r}."
    assert not any(name.startswith("outputs/") for name in files), f"Outputs entered the fingerprint: {files!r}."
    assert "workflow/validate/experiments/driver.py" not in files, f"An ignored driver entered it: {files!r}."


def test_a_fingerprint_of_a_clean_tree_is_the_tree_of_head(repo):
    assert identity.fingerprint(repo) == run_git(repo, "rev-parse", "HEAD^{tree}").strip()


def test_a_tracked_file_whose_name_is_not_utf8_does_not_stop_a_fingerprint(repo):
    odd = os.fsencode(repo) + b"/srl/odd-\xff.py"
    try:
        with open(odd, "wb") as handle:
            handle.write(b"x = 1\n")
    except OSError:
        pytest.skip("The filesystem refuses a file name that is not UTF-8.")
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-q", "-m", "odd name")
    assert identity.fingerprint(repo) == run_git(repo, "rev-parse", "HEAD^{tree}").strip()


def test_the_fingerprint_variable_name_matches_the_one_the_manifest_reads():
    from srl.telemetry.manifest import CODE_FINGERPRINT_ENV

    assert identity.ENV_FINGERPRINT == CODE_FINGERPRINT_ENV, "launch sets a variable the manifest does not read."


def test_the_root_variable_name_matches_the_one_the_manifest_reads():
    from srl.telemetry.manifest import CODE_ROOT_ENV

    assert identity.ENV_ROOT == CODE_ROOT_ENV, "launch sets a variable the manifest does not read."


def test_the_code_root_is_the_pinned_tree_when_there_is_one_and_the_default_otherwise(monkeypatch, tmp_path):
    monkeypatch.delenv(identity.ENV_ROOT, raising=False)
    assert identity.code_root(tmp_path) == tmp_path
    monkeypatch.setenv(identity.ENV_ROOT, "/pinned")
    assert identity.code_root(tmp_path) == Path("/pinned")


def test_the_scratch_root_is_one_directory_per_code_root(monkeypatch, tmp_path):
    monkeypatch.delenv(identity.ENV_ROOT, raising=False)
    assert identity.scratch_root() == Path("/tmp/simrl_analysis") / identity.ROOT.name
    monkeypatch.setenv(identity.ENV_ROOT, str(tmp_path / "alpha"))
    assert identity.scratch_root() == Path("/tmp/simrl_analysis") / "alpha"


def test_two_code_roots_never_share_a_scratch_directory(monkeypatch, tmp_path):
    monkeypatch.setenv(identity.ENV_ROOT, str(tmp_path / "alpha"))
    first = identity.scratch_root()
    monkeypatch.setenv(identity.ENV_ROOT, str(tmp_path / "beta"))
    assert identity.scratch_root() != first


@pytest.mark.parametrize("value", ["/", "/..", "/./"])
def test_a_code_root_without_a_directory_name_has_no_scratch_directory(monkeypatch, value):
    monkeypatch.setenv(identity.ENV_ROOT, value)
    with pytest.raises(identity.PinError) as raised:
        identity.scratch_root()
    assert identity.ENV_ROOT in str(raised.value) and repr(value) in str(raised.value), str(raised.value)


@pytest.mark.parametrize("suffix", ["/", "/.", "//"])
def test_a_code_root_written_with_a_trailing_separator_scratches_under_its_name(monkeypatch, tmp_path, suffix):
    monkeypatch.setenv(identity.ENV_ROOT, f"{tmp_path / 'alpha'}{suffix}")
    assert identity.scratch_root() == identity.SCRATCH_BASE / "alpha"


# --- scratch_size and remove_scratch: the local trace directory a workspace owns ---


def test_scratch_size_is_zero_for_a_missing_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(identity, "SCRATCH_BASE", tmp_path / "scratch")
    assert identity.scratch_size("alpha") == 0


def test_scratch_size_sums_the_bytes_of_nested_files(monkeypatch, tmp_path):
    monkeypatch.setattr(identity, "SCRATCH_BASE", tmp_path / "scratch")
    write(identity.SCRATCH_BASE, "alpha/a.txt", "12345")
    write(identity.SCRATCH_BASE, "alpha/nested/b.txt", "1234567")
    assert identity.scratch_size("alpha") == 12


def test_remove_scratch_frees_the_bytes_and_removes_the_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(identity, "SCRATCH_BASE", tmp_path / "scratch")
    write(identity.SCRATCH_BASE, "alpha/a.txt", "12345")
    assert identity.remove_scratch("alpha") == 5
    assert not (identity.SCRATCH_BASE / "alpha").exists()


def test_remove_scratch_of_a_missing_directory_returns_zero_and_creates_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(identity, "SCRATCH_BASE", tmp_path / "scratch")
    assert identity.remove_scratch("alpha") == 0
    assert not identity.SCRATCH_BASE.exists()


@pytest.mark.parametrize("name", ["a/b", "..", "", "root", "Alpha", "-alpha"])
def test_scratch_size_and_remove_scratch_refuse_a_name_that_is_not_a_valid_workspace_name(monkeypatch, tmp_path, name):
    monkeypatch.setattr(identity, "SCRATCH_BASE", tmp_path / "scratch")
    with pytest.raises(identity.PinError, match="is not a valid workspace name"):
        identity.scratch_size(name)
    with pytest.raises(identity.PinError, match="is not a valid workspace name"):
        identity.remove_scratch(name)


def test_a_symbolic_link_at_the_scratch_path_is_refused_and_left(monkeypatch, tmp_path):
    monkeypatch.setattr(identity, "SCRATCH_BASE", tmp_path / "scratch")
    real = tmp_path / "elsewhere"
    write(real, "secret.txt", "12345")
    identity.SCRATCH_BASE.mkdir(parents=True)
    (identity.SCRATCH_BASE / "alpha").symlink_to(real)
    with pytest.raises(identity.PinError, match="symbolic link"):
        identity.scratch_size("alpha")
    with pytest.raises(identity.PinError, match="symbolic link"):
        identity.remove_scratch("alpha")
    assert (identity.SCRATCH_BASE / "alpha").is_symlink(), "The link was removed though it must be left."
    assert real.is_dir(), "The real directory the link points to was removed."


def test_scratch_size_does_not_follow_a_symlinked_subdirectory(monkeypatch, tmp_path):
    monkeypatch.setattr(identity, "SCRATCH_BASE", tmp_path / "scratch")
    outside = tmp_path / "outside"
    write(outside, "big.txt", "x" * 100)
    write(identity.SCRATCH_BASE, "alpha/a.txt", "12345")
    (identity.SCRATCH_BASE / "alpha" / "link").symlink_to(outside)
    assert identity.scratch_size("alpha") == 5
    identity.remove_scratch("alpha")
    assert outside.is_dir(), "A symlinked subdirectory was followed and its target removed."


def test_identity_reports_the_fingerprint_and_file_of_the_imported_srl(monkeypatch):
    monkeypatch.setenv(identity.ENV_FINGERPRINT, "abc123")
    monkeypatch.delenv(identity.ENV_ROOT, raising=False)
    assert identity.identity() == {
        "fingerprint": "abc123",
        "root": None,
        "srl_file": str(Path(srl.__file__).resolve()),
    }


def test_launch_puts_the_tree_ahead_of_the_parents_pythonpath_and_records_the_fingerprint(tmp_path, monkeypatch):
    decoy = tmp_path / "decoy"
    write(decoy, "srl/__init__.py", 'WHO = "decoy"\n')
    write(tmp_path, "tree/srl/__init__.py", 'WHO = "tree"\n')
    script = tmp_path / "bin" / "who.py"
    write(
        tmp_path, "bin/who.py", "import json, os, srl\nprint(json.dumps([srl.WHO, os.getcwd(), dict(os.environ)]))\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(decoy))
    monkeypatch.setenv("FROM_PARENT", "parent")
    monkeypatch.chdir(tmp_path)
    done = identity.launch(
        Path("tree"),
        "abc123",
        [sys.executable, str(script)],
        env={"FROM_CALLER": "caller"},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    who, cwd, env = json.loads(done.stdout)
    tree = str((tmp_path / "tree").resolve())
    assert who == "tree", "The decoy srl on the parent's PYTHONPATH won over the tree."
    assert env["PYTHONPATH"].split(os.pathsep) == [tree, str(decoy)]
    assert cwd == tree and env[identity.ENV_ROOT] == tree, "A relative tree was not resolved to an absolute path."
    assert env[identity.ENV_FINGERPRINT] == "abc123"
    assert env["FROM_CALLER"] == "caller" and env["FROM_PARENT"] == "parent", "env= did not merge over the parent's."


def test_launched_identity_requires_a_workspace_run_launch(monkeypatch):
    monkeypatch.delenv(identity.ENV_FINGERPRINT, raising=False)
    monkeypatch.delenv(identity.ENV_ROOT, raising=False)
    with pytest.raises(identity.PinError, match="not started by the workspace command"):
        identity.launched_identity()


def test_a_code_mismatch_names_the_workspace_and_the_tree_the_output_was_produced_under(monkeypatch, tmp_path):
    monkeypatch.setenv(identity.ENV_FINGERPRINT, "current00000")
    monkeypatch.setenv(identity.ENV_ROOT, str(ROOT))
    recorded = {"fingerprint": "stale0000000", "root": str(tmp_path / "other")}
    with pytest.raises(identity.CodeMismatch) as raised:
        identity.same_code(recorded, "The bundle b")
    message = str(raised.value)
    assert f"The workspace is {ROOT}." in message
    assert f"The output was produced under {tmp_path / 'other'}." in message
    assert "stale0000000"[:12] in message and "current00000" in message


def test_a_code_mismatch_omits_the_recorded_tree_when_the_output_did_not_record_one(monkeypatch):
    monkeypatch.setenv(identity.ENV_FINGERPRINT, "current00000")
    monkeypatch.setenv(identity.ENV_ROOT, str(ROOT))
    with pytest.raises(identity.CodeMismatch) as raised:
        identity.same_code({"fingerprint": "stale0000000"}, "The bundle b")
    assert "The workspace is" in str(raised.value) and "was produced under" not in str(raised.value)


def test_launched_identity_names_how_to_start_a_pinned_run(monkeypatch):
    monkeypatch.delenv(identity.ENV_FINGERPRINT, raising=False)
    monkeypatch.delenv(identity.ENV_ROOT, raising=False)
    with pytest.raises(identity.PinError, match=r"workspace run <workspace> -- <command>") as raised:
        identity.launched_identity()
    assert "--commit" not in str(raised.value), "The message names a flag that no longer exists."


def test_launched_identity_accepts_srl_imported_from_the_pinned_root(monkeypatch):
    monkeypatch.setenv(identity.ENV_FINGERPRINT, "abc123")
    monkeypatch.setenv(identity.ENV_ROOT, str(ROOT))
    assert identity.launched_identity()["srl_file"] == str(Path(srl.__file__).resolve())


def test_launched_identity_refuses_srl_imported_from_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setenv(identity.ENV_FINGERPRINT, "abc123")
    monkeypatch.setenv(identity.ENV_ROOT, str(tmp_path))
    with pytest.raises(identity.PinError, match="outside"):
        identity.launched_identity()


def test_launched_identity_refuses_an_engine_imported_from_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setenv(identity.ENV_FINGERPRINT, "abc123")
    monkeypatch.setenv(identity.ENV_ROOT, str(ROOT))
    monkeypatch.setattr(identity, "_engine_file", lambda: str(tmp_path / "elsewhere" / "_engine_cpp.so"))
    with pytest.raises(identity.PinError, match="outside"):
        identity.launched_identity()


def test_launched_identity_accepts_a_main_script_from_another_checkout(repo, monkeypatch):
    """The analysis tooling now runs from the main checkout against a workspace's srl, by design."""
    monkeypatch.setenv(identity.ENV_ROOT, str(repo))
    monkeypatch.setenv(identity.ENV_FINGERPRINT, "abc123")
    monkeypatch.setattr(identity, "_srl_file", lambda: str(repo / "srl" / "__init__.py"))
    monkeypatch.setattr(identity, "_engine_file", lambda: None)
    monkeypatch.setattr(manifest, "__file__", str(repo / "srl" / "telemetry" / "manifest.py"))
    assert identity.launched_identity()["fingerprint"] == "abc123"


def test_same_code_accepts_a_matching_fingerprint(monkeypatch):
    monkeypatch.setenv(identity.ENV_FINGERPRINT, "abc123")
    identity.same_code({"fingerprint": "abc123"}, "The bundle b")


def test_same_code_refuses_a_fingerprint_from_other_code(monkeypatch):
    monkeypatch.setenv(identity.ENV_FINGERPRINT, "abc123")
    with pytest.raises(identity.CodeMismatch, match="changed"):
        identity.same_code({"fingerprint": "def456"}, "The bundle b")


def test_same_code_refuses_a_process_that_is_not_pinned(monkeypatch):
    monkeypatch.delenv(identity.ENV_FINGERPRINT, raising=False)
    with pytest.raises(identity.CodeMismatch, match="not pinned"):
        identity.same_code({"fingerprint": "abc123"}, "The bundle b")


@pytest.mark.parametrize("recorded", [None, {}, {"fingerprint": None}, {"commit": "abc123"}])
def test_same_code_refuses_a_record_with_no_fingerprint(recorded, monkeypatch):
    monkeypatch.setenv(identity.ENV_FINGERPRINT, "abc123")
    with pytest.raises(identity.CodeMismatch, match="no code identity"):
        identity.same_code(recorded, "The bundle b")


def test_same_code_needs_srl_from_the_pinned_tree_when_the_process_is_pinned(monkeypatch, tmp_path):
    monkeypatch.setenv(identity.ENV_FINGERPRINT, "abc123")
    monkeypatch.setenv(identity.ENV_ROOT, str(ROOT))
    identity.same_code({"fingerprint": "abc123"}, "The bundle b")
    monkeypatch.setenv(identity.ENV_ROOT, str(tmp_path))
    with pytest.raises(identity.PinError, match="outside"):
        identity.same_code({"fingerprint": "abc123"}, "The bundle b")


def test_check_import_root_is_silent_inside_the_tree_and_names_the_fix_outside(tmp_path):
    assert identity.check_import_root(ROOT) is None
    message = identity.check_import_root(tmp_path)
    assert message is not None and str(tmp_path) in message and "workspace run <workspace>" in message
    assert "--commit" not in message, "The message names a flag that no longer exists."


@pytest.mark.parametrize("nested", ["workflow/_shared/workspaces/alpha", ".claude/worktrees/other"])
def test_check_import_root_refuses_an_srl_from_a_tree_nested_under_the_root(tmp_path, nested):
    imported = {"srl_file": str(tmp_path / nested / "srl" / "__init__.py"), "editable_target": None}
    message = identity.check_import_root(tmp_path, imported)
    assert message is not None and str(tmp_path / "srl") in message, f"A nested tree was accepted: {message!r}."


def test_check_import_root_accepts_exactly_the_srl_of_the_root(tmp_path):
    imported = {"srl_file": str(tmp_path / "srl" / "__init__.py"), "editable_target": None}
    assert identity.check_import_root(tmp_path, imported) is None


def test_check_import_root_accepts_a_root_that_is_a_symlink_to_the_real_directory(tmp_path):
    real = tmp_path / "real"
    write(real, "srl/__init__.py", "")
    link = tmp_path / "link"
    link.symlink_to(real)
    imported = {"srl_file": str(real / "srl" / "__init__.py"), "editable_target": None}
    assert identity.check_import_root(link, imported) is None, "A symlinked root was refused."


def test_import_report_names_the_editable_finders_target(monkeypatch):
    fake = types.ModuleType("fake_editable_finder")
    fake.MAPPING = {"srl": "/somewhere/srl"}

    class Finder:
        pass

    Finder.__module__ = "fake_editable_finder"
    monkeypatch.setitem(sys.modules, "fake_editable_finder", fake)
    monkeypatch.setattr(sys, "meta_path", [Finder, *sys.meta_path])
    assert identity.import_report()["editable_target"] == "/somewhere/srl"


def test_the_fingerprint_command_prints_the_fingerprint(repo, capsys):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    assert identity.main(["--root", str(repo), "fingerprint"]) == 0
    printed = capsys.readouterr().out.strip()
    assert printed == identity.fingerprint(repo) and printed != run_git(repo, "rev-parse", "HEAD^{tree}").strip()


def test_the_command_line_refuses_an_abbreviated_option(repo, capsys):
    with pytest.raises(SystemExit) as refused:
        identity.main(["--ro", str(repo), "fingerprint"])
    assert refused.value.code == 2
    assert capsys.readouterr().out == ""
    assert identity.main(["--root", str(repo), "fingerprint"]) == 0
    assert capsys.readouterr().out.strip() == identity.fingerprint(repo)


def test_a_missing_code_root_is_a_message_and_exit_1_from_the_command_line(tmp_path, capsys):
    assert identity.main(["--root", str(tmp_path / "missing"), "fingerprint"]) == 1
    assert "could not run" in capsys.readouterr().err


def test_identity_refuses_a_process_whose_srl_is_not_from_the_pinned_root(tmp_path):
    env = {
        **os.environ,
        identity.ENV_FINGERPRINT: "abc",
        identity.ENV_ROOT: str(tmp_path / "elsewhere"),
        "PYTHONPATH": os.pathsep.join([str(ROOT), str(SCRIPTS)]),
    }
    done = subprocess.run(
        [sys.executable, "-m", "workspace.identity", "identity"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1 and "outside" in done.stderr, done.stderr


def test_a_fingerprint_is_stable_for_the_same_content(repo):
    """Equal working state must give an equal fingerprint, or no comparison of two runs means anything."""
    assert identity.fingerprint(repo) == identity.fingerprint(repo)


def test_a_fingerprint_changes_when_code_changes(repo):
    before = identity.fingerprint(repo)
    write(repo, "srl/__init__.py", 'WHO = "edited"\n')
    assert identity.fingerprint(repo) != before


def test_a_fingerprint_ignores_a_document_a_note_a_test_and_any_markdown(repo):
    """Another session editing a note must not invalidate a run in the shared main checkout."""
    before = identity.fingerprint(repo)
    write(repo, "docs/a.txt", "a doc\n")
    write(repo, "notes/b.txt", "a note\n")
    write(repo, "tests/test_c.py", "def test_c(): pass\n")
    write(repo, "README.md", "# readme\n")
    write(repo, "docs/deep/d.md", "# deep\n")
    assert identity.fingerprint(repo) == before


def test_a_fingerprint_drops_a_tracked_document_too(repo):
    """The exclusion is by path, not by trackedness: a committed doc is out either way."""
    write(repo, "docs/tracked.md", "# tracked\n")
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-q", "-m", "a tracked doc")
    with_doc = identity.fingerprint(repo)
    run_git(repo, "rm", "-q", "docs/tracked.md")
    run_git(repo, "commit", "-q", "-m", "drop it")
    assert identity.fingerprint(repo) == with_doc


def test_a_fingerprint_creates_no_commit_and_no_ref(repo):
    """A fingerprint is a tree hash. Nothing is kept alive, nothing is written to refs."""
    before = run_git(repo, "for-each-ref", "--format=%(refname)").splitlines()
    head = run_git(repo, "rev-parse", "HEAD").strip()
    identity.fingerprint(repo)
    assert run_git(repo, "for-each-ref", "--format=%(refname)").splitlines() == before
    assert run_git(repo, "rev-parse", "HEAD").strip() == head


def test_a_fingerprint_refuses_a_large_untracked_file(repo):
    write(repo, "big.bin", "x" * (identity.MAX_UNTRACKED_BYTES + 1))
    with pytest.raises(identity.PinError, match="too large"):
        identity.fingerprint(repo)


def _sparse(root, name):
    """Create an untracked file one byte over the size limit."""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.truncate(identity.MAX_UNTRACKED_BYTES + 1)


@pytest.mark.parametrize("name", ["notes/big.csv", "docs/big.csv", "tests/big.csv", "x.md", "srl/deep/x.md"])
def test_a_large_untracked_file_in_an_unhashed_path_does_not_block_a_fingerprint(repo, name):
    """The size check guards the cost of hashing, so a path the fingerprint never hashes is not measured."""
    before = identity.fingerprint(repo)
    _sparse(repo, name)
    assert identity.fingerprint(repo) == before


@pytest.mark.parametrize("name", ["srl/big.bin", "sub/notes/big.csv", "docsfoo.bin"])
def test_a_large_untracked_file_in_a_hashed_path_still_blocks_a_fingerprint(repo, name):
    """`notes`, `docs` and `tests` are excluded at the root only, exactly as the hash drops them."""
    _sparse(repo, name)
    with pytest.raises(identity.PinError, match=f"too large.*{name}"):
        identity.fingerprint(repo)


def test_two_fingerprints_can_be_diffed_by_git(repo):
    """`run` names the files that moved by diffing the two fingerprints, so git must accept them as trees."""
    before = identity.fingerprint(repo)
    write(repo, "srl/__init__.py", 'WHO = "moved"\n')
    after = identity.fingerprint(repo)
    names = run_git(repo, "diff", "--name-only", "--no-renames", before, after).split()
    assert names == ["srl/__init__.py"]
