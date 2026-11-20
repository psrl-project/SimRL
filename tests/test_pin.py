"""The pin module snapshots a working tree into a commit and says which code a process imported."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest
from git_fixtures import git, init_repo, write

import srl

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gitwt  # noqa: E402
import pin  # noqa: E402

GITIGNORE = """\
__pycache__/
outputs
**/outputs
third_party/*
!third_party/pins.json
workflow/validate/experiments/*.py
!workflow/validate/experiments/smoke.py
workflow/analysis/experiments/*.py
workflow/analysis/experiments/probes/*.py
workflow/analysis/experiments/readers/*.py
workflow/analysis/experiments/figures/*.py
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
    commit = pin.snap(repo)
    assert git(repo, "show", f"{commit}:vault.txt") == "edited\n", "A tracked but ignored file was dropped."


def test_snap_captures_untracked_files_and_the_overlay_but_not_outputs(repo):
    write(repo, "srl/new.py", "x = 1\n")
    write(repo, "workflow/validate/experiments/driver.py", "y = 2\n")
    write(repo, "outputs/trace.jsonl", "{}\n")
    files = _files(repo, pin.snap(repo))
    assert {"srl/new.py", "workflow/validate/experiments/driver.py"} <= files, f"Missing files: {files!r}."
    assert not any(name.startswith("outputs/") for name in files), f"Outputs entered the snapshot: {files!r}."


def test_a_scratch_plugin_does_not_change_the_snapshot(repo):
    before = pin.snap(repo)
    write(repo, "workflow/analysis/experiments/probes/scratch_probe.py", "x = 1\n")
    write(repo, "workflow/analysis/experiments/readers/scratch_reader.py", "x = 1\n")
    write(repo, "workflow/analysis/experiments/figures/scratch_figure.py", "x = 1\n")
    assert pin.snap(repo) == before, "A scratch plugin changed the code identity of the run."


def test_an_analysis_driver_is_part_of_the_snapshot(repo):
    write(repo, "workflow/analysis/experiments/scratch_driver.py", "y = 2\n")
    files = _files(repo, pin.snap(repo))
    assert "workflow/analysis/experiments/scratch_driver.py" in files, f"The driver is missing: {files!r}."


def test_a_carry_staging_file_does_not_change_the_snapshot(repo):
    write(repo, "workflow/validate/experiments/driver.py", "y = 2\n")
    before = pin.snap(repo)
    write(repo, "workflow/validate/experiments/.carry-999-driver.py", "y = 2\n")
    after = pin.snap(repo)
    assert after == before, "A staging file left behind by carry changed the code identity."
    files = _files(repo, after)
    assert "workflow/validate/experiments/driver.py" in files, f"The driver is missing: {files!r}."
    assert "workflow/validate/experiments/.carry-999-driver.py" not in files, f"The staging file leaked in: {files!r}."


def test_a_clean_tree_snaps_to_head(repo):
    assert pin.snap(repo) == git(repo, "rev-parse", "HEAD").strip()


def test_a_tracked_file_whose_name_is_not_utf8_does_not_stop_a_snapshot(repo):
    odd = os.fsencode(repo) + b"/srl/odd-\xff.py"
    try:
        with open(odd, "wb") as handle:
            handle.write(b"x = 1\n")
    except OSError:
        pytest.skip("The filesystem refuses a file name that is not UTF-8.")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "odd name")
    assert pin.snap(repo) == git(repo, "rev-parse", "HEAD").strip()


def _write_odd_file(checkout: Path, rel: bytes) -> str:
    """Write a file whose name holds the byte 0xff in `checkout` and return the name as Python reads it."""
    try:
        path = os.fsencode(checkout) + b"/" + rel
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(b"x = 1\n")
    except OSError:
        pytest.skip("The filesystem refuses a file name that is not UTF-8.")
    return os.fsdecode(rel)


def test_a_driver_whose_name_is_not_utf8_is_snapshotted(repo):
    odd = _write_odd_file(repo, b"workflow/validate/experiments/odd-\xff.py")
    listed = gitwt.run_git(repo, ["ls-tree", "-r", "-z", "--name-only", pin.snap(repo)]).split("\0")
    assert odd in listed, f"The driver with a name that is not UTF-8 is missing: {listed!r}."


def test_a_snapshot_has_head_as_its_parent(repo):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    commit = pin.snap(repo)
    assert git(repo, "rev-parse", f"{commit}^").strip() == git(repo, "rev-parse", "HEAD").strip()


def test_the_same_state_snaps_to_the_same_commit(repo):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    first = pin.snap(repo)
    time.sleep(1.1)
    assert pin.snap(repo) == first, "Equal content gave two commits, so a row could not name its code."


def test_a_snapshot_is_kept_alive_by_a_ref(repo):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    commit = pin.snap(repo)
    assert git(repo, "rev-parse", f"{pin.REF_PREFIX}{commit}").strip() == commit


def test_a_large_untracked_file_is_refused_and_named(repo, monkeypatch):
    monkeypatch.setattr(pin, "MAX_UNTRACKED_BYTES", 10)
    write(repo, "dump.bin", "x" * 100)
    with pytest.raises(pin.PinError, match="dump.bin"):
        pin.snap(repo)


def test_the_commit_variable_name_matches_the_one_the_manifest_reads():
    from srl.telemetry.manifest import CODE_COMMIT_ENV

    assert pin.ENV_COMMIT == CODE_COMMIT_ENV, "launch sets a variable the manifest does not read."


def test_the_root_variable_name_matches_the_one_the_manifest_reads():
    from srl.telemetry.manifest import CODE_ROOT_ENV

    assert pin.ENV_ROOT == CODE_ROOT_ENV, "launch sets a variable the manifest does not read."


def test_the_code_root_is_the_pinned_tree_when_there_is_one_and_the_default_otherwise(monkeypatch, tmp_path):
    monkeypatch.delenv(pin.ENV_ROOT, raising=False)
    assert pin.code_root(tmp_path) == tmp_path
    monkeypatch.setenv(pin.ENV_ROOT, "/pinned")
    assert pin.code_root(tmp_path) == Path("/pinned")


def test_the_scratch_root_is_one_directory_per_code_root(monkeypatch, tmp_path):
    monkeypatch.delenv(pin.ENV_ROOT, raising=False)
    assert pin.scratch_root() == Path("/tmp/simrl_analysis") / pin.ROOT.name
    monkeypatch.setenv(pin.ENV_ROOT, str(tmp_path / "alpha"))
    assert pin.scratch_root() == Path("/tmp/simrl_analysis") / "alpha"


def test_two_code_roots_never_share_a_scratch_directory(monkeypatch, tmp_path):
    monkeypatch.setenv(pin.ENV_ROOT, str(tmp_path / "alpha"))
    first = pin.scratch_root()
    monkeypatch.setenv(pin.ENV_ROOT, str(tmp_path / "beta"))
    assert pin.scratch_root() != first


@pytest.mark.parametrize("value", ["/", "/..", "/./"])
def test_a_code_root_without_a_directory_name_has_no_scratch_directory(monkeypatch, value):
    monkeypatch.setenv(pin.ENV_ROOT, value)
    with pytest.raises(pin.PinError) as raised:
        pin.scratch_root()
    assert pin.ENV_ROOT in str(raised.value) and repr(value) in str(raised.value), str(raised.value)


@pytest.mark.parametrize("suffix", ["/", "/.", "//"])
def test_a_code_root_written_with_a_trailing_separator_scratches_under_its_name(monkeypatch, tmp_path, suffix):
    monkeypatch.setenv(pin.ENV_ROOT, f"{tmp_path / 'alpha'}{suffix}")
    assert pin.scratch_root() == pin.SCRATCH_BASE / "alpha"


# --- scratch_size and remove_scratch: the local trace directory a workspace owns ---


def test_scratch_size_is_zero_for_a_missing_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")
    assert pin.scratch_size("alpha") == 0


def test_scratch_size_sums_the_bytes_of_nested_files(monkeypatch, tmp_path):
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")
    write(pin.SCRATCH_BASE, "alpha/a.txt", "12345")
    write(pin.SCRATCH_BASE, "alpha/nested/b.txt", "1234567")
    assert pin.scratch_size("alpha") == 12


def test_remove_scratch_frees_the_bytes_and_removes_the_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")
    write(pin.SCRATCH_BASE, "alpha/a.txt", "12345")
    assert pin.remove_scratch("alpha") == 5
    assert not (pin.SCRATCH_BASE / "alpha").exists()


def test_remove_scratch_of_a_missing_directory_returns_zero_and_creates_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")
    assert pin.remove_scratch("alpha") == 0
    assert not pin.SCRATCH_BASE.exists()


@pytest.mark.parametrize("name", ["a/b", "..", "", "root", "replay", "Alpha", "-alpha"])
def test_scratch_size_and_remove_scratch_refuse_a_name_that_is_not_registered_or_twelve_hex(
    monkeypatch, tmp_path, name
):
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")
    with pytest.raises(pin.PinError, match="scratch directory"):
        pin.scratch_size(name)
    with pytest.raises(pin.PinError, match="scratch directory"):
        pin.remove_scratch(name)


def test_scratch_size_and_remove_scratch_accept_twelve_hex_digits_though_reserved_as_a_registry_name(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")
    write(pin.SCRATCH_BASE, "0123456789ab/a.txt", "123")
    assert pin.scratch_size("0123456789ab") == 3
    assert pin.remove_scratch("0123456789ab") == 3


def test_a_symbolic_link_at_the_scratch_path_is_refused_and_left(monkeypatch, tmp_path):
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")
    real = tmp_path / "elsewhere"
    write(real, "secret.txt", "12345")
    pin.SCRATCH_BASE.mkdir(parents=True)
    (pin.SCRATCH_BASE / "alpha").symlink_to(real)
    with pytest.raises(pin.PinError, match="symbolic link"):
        pin.scratch_size("alpha")
    with pytest.raises(pin.PinError, match="symbolic link"):
        pin.remove_scratch("alpha")
    assert (pin.SCRATCH_BASE / "alpha").is_symlink(), "The link was removed though it must be left."
    assert real.is_dir(), "The real directory the link points to was removed."


def test_scratch_size_does_not_follow_a_symlinked_subdirectory(monkeypatch, tmp_path):
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")
    outside = tmp_path / "outside"
    write(outside, "big.txt", "x" * 100)
    write(pin.SCRATCH_BASE, "alpha/a.txt", "12345")
    (pin.SCRATCH_BASE / "alpha" / "link").symlink_to(outside)
    assert pin.scratch_size("alpha") == 5
    pin.remove_scratch("alpha")
    assert outside.is_dir(), "A symlinked subdirectory was followed and its target removed."


def test_a_process_launched_in_a_replay_workspace_scratches_under_the_twelve_digits_of_its_commit(tmp_path):
    tree = tmp_path / "replays" / "0123456789ab"
    tree.mkdir(parents=True)
    code = f"import sys; sys.path.insert(0, {str(SCRIPTS)!r}); import pin; print(pin.scratch_root())"
    done = pin.launch(tree, "0123456789ab" + "0" * 28, [sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == str(pin.SCRATCH_BASE / "0123456789ab"), done.stdout


def test_identity_reports_the_commit_and_file_of_the_imported_srl(monkeypatch):
    monkeypatch.setenv(pin.ENV_COMMIT, "abc123")
    assert pin.identity() == {"commit": "abc123", "srl_file": str(Path(srl.__file__).resolve())}


def test_launch_puts_the_tree_ahead_of_the_parents_pythonpath_and_records_the_pin(tmp_path, monkeypatch):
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
    done = pin.launch(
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
    assert cwd == tree and env[pin.ENV_ROOT] == tree, "A relative tree was not resolved to an absolute path."
    assert env[pin.ENV_FINGERPRINT] == "abc123"
    assert env["FROM_CALLER"] == "caller" and env["FROM_PARENT"] == "parent", "env= did not merge over the parent's."


def test_launched_identity_requires_a_pin_launch(monkeypatch):
    monkeypatch.delenv(pin.ENV_COMMIT, raising=False)
    monkeypatch.delenv(pin.ENV_ROOT, raising=False)
    with pytest.raises(pin.PinError, match="not started by pin"):
        pin.launched_identity()


def test_launched_identity_accepts_srl_imported_from_the_pinned_root(monkeypatch):
    monkeypatch.setenv(pin.ENV_COMMIT, "abc123")
    monkeypatch.setenv(pin.ENV_ROOT, str(ROOT))
    assert pin.launched_identity()["commit"] == "abc123"


def test_launched_identity_refuses_srl_imported_from_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setenv(pin.ENV_COMMIT, "abc123")
    monkeypatch.setenv(pin.ENV_ROOT, str(tmp_path))
    with pytest.raises(pin.PinError, match="outside"):
        pin.launched_identity()


def test_launched_identity_refuses_an_engine_imported_from_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setenv(pin.ENV_COMMIT, "abc123")
    monkeypatch.setenv(pin.ENV_ROOT, str(ROOT))
    monkeypatch.setattr(pin, "_engine_file", lambda: str(tmp_path / "elsewhere" / "_engine_cpp.so"))
    with pytest.raises(pin.PinError, match="outside"):
        pin.launched_identity()


def _pin_to_this_checkout(monkeypatch) -> None:
    """Make this process look started by pin in this checkout, so `srl` and the engine are inside the tree."""
    monkeypatch.setenv(pin.ENV_COMMIT, "abc123")
    monkeypatch.setenv(pin.ENV_ROOT, str(ROOT))


def test_launched_identity_refuses_a_pin_that_is_not_the_one_of_the_pinned_tree(monkeypatch, tmp_path):
    _pin_to_this_checkout(monkeypatch)
    monkeypatch.setattr(pin, "__file__", str(tmp_path / "checkout" / "pin.py"))
    with pytest.raises(pin.PinError, match="outside"):
        pin.launched_identity()


def test_launched_identity_refuses_a_gitwt_that_is_not_the_one_of_the_pinned_tree(monkeypatch, tmp_path):
    _pin_to_this_checkout(monkeypatch)
    monkeypatch.setattr(gitwt, "__file__", str(tmp_path / "checkout" / "gitwt.py"))
    with pytest.raises(pin.PinError, match="outside"):
        pin.launched_identity()


def _pin_this_process_to(monkeypatch, tree: Path) -> None:
    """Make this process look started by `launch` in `tree`, with srl and the scripts inside it."""
    monkeypatch.setenv(pin.ENV_COMMIT, "abc123")
    monkeypatch.setenv(pin.ENV_ROOT, str(tree))
    monkeypatch.setattr(pin, "_srl_file", lambda: str(tree / "srl" / "__init__.py"))
    monkeypatch.setattr(pin, "_engine_file", lambda: None)
    monkeypatch.setattr(pin, "identity", lambda: {"commit": "abc123", "srl_file": "x"})
    monkeypatch.setattr(pin, "__file__", str(tree / "pin.py"))
    monkeypatch.setattr(gitwt, "__file__", str(tree / "gitwt.py"))


@pytest.fixture
def pinned_tree(repo, tmp_path, monkeypatch):
    """A linked worktree beside the repository that this process pretends `launch` started in."""
    tree = tmp_path / "tree"
    git(repo, "worktree", "add", "-q", "--detach", str(tree))
    _pin_this_process_to(monkeypatch, tree)
    return tree


@pytest.fixture
def nested_pinned_tree(repo, monkeypatch):
    """A replay workspace in the place `workspace.py` builds it, inside the main checkout."""
    tree = repo / "workflow" / "_shared" / "workspaces" / "replay" / "abc123abc123"
    git(repo, "worktree", "add", "-q", "--detach", str(tree))
    _pin_this_process_to(monkeypatch, tree)
    return tree


def _main_script(monkeypatch, path: Path | None) -> None:
    stub = types.SimpleNamespace(**({"__file__": str(path)} if path else {}))
    monkeypatch.setitem(sys.modules, "__main__", stub)


def test_a_main_script_of_another_checkout_is_refused(pinned_tree, repo, monkeypatch):
    _main_script(monkeypatch, repo / "drv.py")
    with pytest.raises(pin.PinError, match="outside"):
        pin.launched_identity()


def test_a_main_script_of_a_sibling_worktree_is_refused(pinned_tree, repo, tmp_path, monkeypatch):
    sibling = tmp_path / "sibling"
    git(repo, "worktree", "add", "-q", "--detach", str(sibling))
    _main_script(monkeypatch, sibling / "drv.py")
    with pytest.raises(pin.PinError, match="outside"):
        pin.launched_identity()


@pytest.mark.parametrize("where", ["tree", "elsewhere", "none"])
def test_a_main_script_in_the_tree_or_of_no_checkout_is_accepted(pinned_tree, tmp_path, monkeypatch, where):
    paths = {
        "tree": pinned_tree / "drv.py",
        "elsewhere": tmp_path / "site-packages" / "pytest" / "__main__.py",
        "none": None,
    }
    _main_script(monkeypatch, paths[where])
    assert pin.launched_identity()["commit"] == "abc123"


def test_a_pinned_tree_nested_in_the_main_checkout_accepts_its_own_script_and_refuses_the_others(
    nested_pinned_tree, repo, monkeypatch
):
    sibling = nested_pinned_tree.parent / "def456def456"
    git(repo, "worktree", "add", "-q", "--detach", str(sibling))
    _main_script(monkeypatch, nested_pinned_tree / "drv.py")
    assert pin.launched_identity()["commit"] == "abc123"
    for refused in (repo / "drv.py", sibling / "drv.py"):
        _main_script(monkeypatch, refused)
        with pytest.raises(pin.PinError, match="outside"):
            pin.launched_identity()


def test_a_pinned_tree_that_is_not_a_repository_is_named_when_the_checkouts_cannot_be_listed(tmp_path, monkeypatch):
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.setenv(pin.ENV_COMMIT, "abc123")
    monkeypatch.setenv(pin.ENV_ROOT, str(plain))
    monkeypatch.setattr(pin, "_srl_file", lambda: str(plain / "srl" / "__init__.py"))
    monkeypatch.setattr(pin, "_engine_file", lambda: None)
    monkeypatch.setattr(pin, "__file__", str(plain / "pin.py"))
    monkeypatch.setattr(gitwt, "__file__", str(plain / "gitwt.py"))
    _main_script(monkeypatch, tmp_path / "elsewhere" / "drv.py")
    with pytest.raises(pin.PinError, match="cannot be listed"):
        pin.launched_identity()


def test_a_recorded_commit_must_equal_the_one_this_process_is_pinned_to(monkeypatch):
    monkeypatch.setenv(pin.ENV_COMMIT, "abc123")
    pin.require_same_code({"commit": "abc123"}, "Row r1")
    with pytest.raises(pin.CodeMismatch, match="--commit def4567890"):
        pin.require_same_code({"commit": "def4567890"}, "Row r1")


def test_a_pinned_process_must_have_imported_srl_from_its_tree(monkeypatch, tmp_path):
    monkeypatch.setenv(pin.ENV_COMMIT, "abc123")
    monkeypatch.setenv(pin.ENV_ROOT, str(ROOT))
    pin.require_same_code({"commit": "abc123"}, "Row r1")
    monkeypatch.setenv(pin.ENV_ROOT, str(tmp_path))
    with pytest.raises(pin.PinError, match="outside"):
        pin.require_same_code({"commit": "abc123"}, "Row r1")


def test_an_unpinned_process_cannot_be_checked_against_a_recorded_commit(monkeypatch):
    monkeypatch.delenv(pin.ENV_COMMIT, raising=False)
    with pytest.raises(pin.CodeMismatch, match="not pinned"):
        pin.require_same_code({"commit": "abc123"}, "Row r1")


@pytest.mark.parametrize("recorded", [None, {}, {"commit": None}, {"srl_file": "/x"}])
def test_a_record_without_a_commit_is_refused(recorded, monkeypatch):
    monkeypatch.setenv(pin.ENV_COMMIT, "abc123")
    with pytest.raises(pin.CodeMismatch, match="no code identity"):
        pin.require_same_code(recorded, "Row r1")


def test_check_import_root_is_silent_inside_the_tree_and_names_the_fix_outside(tmp_path):
    assert pin.check_import_root(ROOT) is None
    message = pin.check_import_root(tmp_path)
    assert message is not None and str(tmp_path) in message and "workspace.py run <workspace>" in message
    assert "run --commit <sha>" in message, "The message does not say how to join an earlier snapshot."


@pytest.mark.parametrize("nested", ["workflow/_shared/workspaces/replay/abc123", ".claude/worktrees/other"])
def test_check_import_root_refuses_an_srl_from_a_tree_nested_under_the_root(tmp_path, nested):
    imported = {"srl_file": str(tmp_path / nested / "srl" / "__init__.py"), "editable_target": None}
    message = pin.check_import_root(tmp_path, imported)
    assert message is not None and str(tmp_path / "srl") in message, f"A nested tree was accepted: {message!r}."


def test_check_import_root_accepts_exactly_the_srl_of_the_root(tmp_path):
    imported = {"srl_file": str(tmp_path / "srl" / "__init__.py"), "editable_target": None}
    assert pin.check_import_root(tmp_path, imported) is None


def test_check_import_root_accepts_a_root_that_is_a_symlink_to_the_real_directory(tmp_path):
    real = tmp_path / "real"
    write(real, "srl/__init__.py", "")
    link = tmp_path / "link"
    link.symlink_to(real)
    imported = {"srl_file": str(real / "srl" / "__init__.py"), "editable_target": None}
    assert pin.check_import_root(link, imported) is None, "A symlinked root was refused."


def test_import_report_names_the_editable_finders_target(monkeypatch):
    fake = types.ModuleType("fake_editable_finder")
    fake.MAPPING = {"srl": "/somewhere/srl"}

    class Finder:
        pass

    Finder.__module__ = "fake_editable_finder"
    monkeypatch.setitem(sys.modules, "fake_editable_finder", fake)
    monkeypatch.setattr(sys, "meta_path", [Finder, *sys.meta_path])
    assert pin.import_report()["editable_target"] == "/somewhere/srl"


def test_the_snap_command_prints_the_sha_of_the_snapshot(repo, capsys):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    assert pin.main(["--root", str(repo), "snap"]) == 0
    printed = capsys.readouterr().out.strip()
    assert printed == pin.snap(repo) and printed != git(repo, "rev-parse", "HEAD").strip()


def test_the_command_line_refuses_an_abbreviated_option(repo, capsys):
    with pytest.raises(SystemExit) as refused:
        pin.main(["--ro", str(repo), "snap"])
    assert refused.value.code == 2
    assert capsys.readouterr().out == ""
    assert pin.main(["--root", str(repo), "snap"]) == 0
    assert capsys.readouterr().out.strip() == pin.snap(repo)


def test_a_missing_code_root_is_a_message_and_exit_1_from_the_command_line(tmp_path, capsys):
    assert pin.main(["--root", str(tmp_path / "missing"), "snap"]) == 1
    assert "could not run" in capsys.readouterr().err


def test_identity_refuses_a_process_whose_srl_is_not_from_the_pinned_root(tmp_path):
    env = {
        **os.environ,
        pin.ENV_COMMIT: "abc",
        pin.ENV_ROOT: str(tmp_path / "elsewhere"),
        "PYTHONPATH": str(ROOT),
    }
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "pin.py"), "identity"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1 and "outside" in done.stderr, done.stderr


def test_a_snapshot_runs_the_four_git_commands_it_needs(repo, monkeypatch):
    write(repo, "workflow/validate/experiments/driver.py", "y = 2\n")
    seen = []
    real_git = gitwt.run_git

    def spy(root, args, env=None, stdin=None):
        seen.append(list(args[:2]))
        return real_git(root, args, env, stdin)

    monkeypatch.setattr(gitwt, "run_git", spy)
    pin.working_tree(repo, overlay=pin.OVERLAY)
    assert seen == [["read-tree", "HEAD"], ["add", "-A"], ["add", "-f"], ["write-tree"]], seen


# --- overlay_deviations: where a working tree disagrees with a commit about the drivers ---

DRIVER = "workflow/validate/experiments/driver.py"


def _with_driver(repo: Path, text: str = "y = 2\n") -> str:
    """Write the driver, which the repository ignores, and return the snapshot that holds it."""
    write(repo, DRIVER, text)
    return pin.snap(repo)


def test_a_tree_that_equals_its_commit_has_no_deviation(repo):
    commit = _with_driver(repo)
    assert pin.overlay_deviations(repo, commit) == []


def test_a_driver_the_tree_lacks_is_a_deviation(repo):
    commit = _with_driver(repo)
    (repo / DRIVER).unlink()
    assert pin.overlay_deviations(repo, commit) == [DRIVER]


def test_a_driver_the_commit_lacks_is_a_deviation(repo):
    commit = _with_driver(repo)
    write(repo, "workflow/validate/experiments/late.py", "z = 3\n")
    write(repo, "workflow/analysis/experiments/other.py", "z = 3\n")
    expected = ["workflow/analysis/experiments/other.py", "workflow/validate/experiments/late.py"]
    assert pin.overlay_deviations(repo, commit) == expected


def test_a_driver_with_other_content_is_a_deviation_even_at_the_same_size(repo):
    commit = _with_driver(repo, "y = 2\n")
    write(repo, DRIVER, "y = 3\n")
    assert pin.overlay_deviations(repo, commit) == [DRIVER]


def test_a_driver_with_another_executable_bit_is_a_deviation(repo):
    commit = _with_driver(repo)
    (repo / DRIVER).chmod(0o755)
    assert pin.overlay_deviations(repo, commit) == [DRIVER]
    (repo / DRIVER).chmod(0o644)
    assert pin.overlay_deviations(repo, commit) == []


def test_a_driver_that_became_a_symlink_is_a_deviation_though_the_bytes_are_the_same(repo, tmp_path):
    commit = _with_driver(repo)
    target = tmp_path / "same.py"
    target.write_text("y = 2\n")
    (repo / DRIVER).unlink()
    (repo / DRIVER).symlink_to(target)
    assert pin.overlay_deviations(repo, commit) == [DRIVER]


def test_a_symlinked_driver_is_no_deviation_only_when_the_commit_holds_the_same_link(repo, tmp_path):
    elsewhere = tmp_path / "elsewhere.py"
    elsewhere.write_text("y = 2\n")
    (repo / DRIVER).parent.mkdir(parents=True, exist_ok=True)
    (repo / DRIVER).symlink_to(elsewhere)
    commit = pin.snap(repo)
    assert git(repo, "ls-tree", commit, DRIVER).startswith("120000 "), "The snapshot must hold the link itself."
    assert pin.overlay_deviations(repo, commit) == []
    (repo / DRIVER).unlink()
    (repo / DRIVER).symlink_to(tmp_path / "other.py")
    assert pin.overlay_deviations(repo, commit) == [DRIVER]


def test_a_dangling_symlink_where_the_commit_has_a_driver_is_a_deviation(repo, tmp_path):
    commit = _with_driver(repo)
    (repo / DRIVER).unlink()
    (repo / DRIVER).symlink_to(tmp_path / "nowhere.py")
    assert pin.overlay_deviations(repo, commit) == [DRIVER]


def test_a_directory_or_a_dangling_link_in_place_of_a_driver_is_a_deviation(repo, tmp_path):
    commit = pin.snap(repo)
    (repo / "workflow/validate/experiments/dir.py").mkdir()
    (repo / "workflow/validate/experiments/dangling.py").symlink_to(tmp_path / "nowhere.py")
    expected = ["workflow/validate/experiments/dangling.py", "workflow/validate/experiments/dir.py"]
    assert pin.overlay_deviations(repo, commit) == expected


def test_a_staging_leftover_is_no_deviation_on_either_side(repo):
    commit = _with_driver(repo)
    write(repo, "workflow/validate/experiments/.carry-999-driver.py", "part\n")
    assert pin.overlay_deviations(repo, commit) == []
    git(repo, "add", "-f", DRIVER, "workflow/validate/experiments/.carry-999-driver.py")
    git(repo, "commit", "-q", "-m", "tracks the driver and a leftover")
    (repo / "workflow/validate/experiments/.carry-999-driver.py").unlink()
    assert pin.overlay_deviations(repo, "HEAD") == []


def test_a_hidden_driver_is_compared_like_any_other(repo):
    write(repo, "workflow/validate/experiments/.hidden.py", "h = 1\n")
    commit = pin.snap(repo)
    assert pin.overlay_deviations(repo, commit) == []
    write(repo, "workflow/validate/experiments/.hidden.py", "h = 2\n")
    assert pin.overlay_deviations(repo, commit) == ["workflow/validate/experiments/.hidden.py"]


def test_only_files_that_match_a_glob_as_a_whole_are_compared(repo):
    commit = pin.snap(repo)
    write(repo, "workflow/validate/experiments/notes.txt", "n\n")
    write(repo, "workflow/validate/experiments/sub/deep.py", "d = 1\n")
    write(repo, "vendor/workflow/validate/experiments/copy.py", "c = 1\n")
    write(repo, "workflow/analysis/experiments/probes/p.py", "p = 1\n")
    assert pin.overlay_deviations(repo, commit) == [], "A file that is not a driver was compared."


def test_a_commit_that_tracks_a_driver_the_tree_deleted_is_a_deviation(repo):
    (repo / "workflow/validate/experiments/smoke.py").unlink()
    assert pin.overlay_deviations(repo, "HEAD") == ["workflow/validate/experiments/smoke.py"]


def test_the_overlay_that_is_compared_can_be_chosen(repo):
    commit = pin.snap(repo)
    write(repo, "workflow/validate/experiments/late.py", "z = 3\n")
    write(repo, "workflow/analysis/experiments/probes/p.py", "p = 1\n")
    plugins = ("workflow/analysis/experiments/probes/*.py",)
    assert pin.overlay_deviations(repo, commit, plugins) == ["workflow/analysis/experiments/probes/p.py"]


def test_a_driver_whose_name_is_not_utf8_is_compared(repo):
    odd = _write_odd_file(repo, b"workflow/validate/experiments/odd-\xff.py")
    commit = pin.snap(repo)
    assert pin.overlay_deviations(repo, commit) == []
    (repo / odd).write_text("x = 2\n")
    assert pin.overlay_deviations(repo, commit) == [odd]


def test_a_driver_whose_name_holds_a_quote_a_backslash_and_a_newline_is_compared(repo):
    rel = 'workflow/validate/experiments/we"ird\\na\nme.py'
    write(repo, rel, "x = 1\n")
    commit = pin.snap(repo)
    assert pin.overlay_deviations(repo, commit) == []
    write(repo, rel, "x = 2\n")
    assert pin.overlay_deviations(repo, commit) == [rel]


def test_the_comparison_changes_no_git_state(repo, tmp_path):
    commit = _with_driver(repo)
    write(repo, DRIVER, "y = 3\n")
    (repo / "workflow/validate/experiments/smoke.py").chmod(0o755)
    (repo / "workflow/validate/experiments/link.py").symlink_to(tmp_path / "nowhere.py")

    def state() -> tuple:
        git_dir = repo / ".git"
        return (
            (git_dir / "index").read_bytes(),
            git(repo, "for-each-ref"),
            git(repo, "count-objects", "-v"),
            git(repo, "status", "--porcelain"),
        )

    before = state()
    assert pin.overlay_deviations(repo, commit)
    assert state() == before


def test_a_fingerprint_is_stable_for_the_same_content(repo):
    """Equal working state must give an equal fingerprint, or no comparison of two runs means anything."""
    assert pin.fingerprint(repo) == pin.fingerprint(repo)


def test_a_fingerprint_changes_when_code_changes(repo):
    before = pin.fingerprint(repo)
    write(repo, "srl/__init__.py", 'WHO = "edited"\n')
    assert pin.fingerprint(repo) != before


def test_a_fingerprint_ignores_a_document_a_note_a_test_and_any_markdown(repo):
    """Another session editing a note must not invalidate a run in the shared main checkout."""
    before = pin.fingerprint(repo)
    write(repo, "docs/a.txt", "a doc\n")
    write(repo, "notes/b.txt", "a note\n")
    write(repo, "tests/test_c.py", "def test_c(): pass\n")
    write(repo, "README.md", "# readme\n")
    write(repo, "docs/deep/d.md", "# deep\n")
    assert pin.fingerprint(repo) == before


def test_a_fingerprint_drops_a_tracked_document_too(repo):
    """The exclusion is by path, not by trackedness: a committed doc is out either way."""
    write(repo, "docs/tracked.md", "# tracked\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "a tracked doc")
    with_doc = pin.fingerprint(repo)
    git(repo, "rm", "-q", "docs/tracked.md")
    git(repo, "commit", "-q", "-m", "drop it")
    assert pin.fingerprint(repo) == with_doc


def test_a_fingerprint_creates_no_commit_and_no_ref(repo):
    """A fingerprint is a tree hash. Nothing is kept alive, nothing is written to refs."""
    before = git(repo, "for-each-ref", "--format=%(refname)").splitlines()
    head = git(repo, "rev-parse", "HEAD").strip()
    pin.fingerprint(repo)
    assert git(repo, "for-each-ref", "--format=%(refname)").splitlines() == before
    assert git(repo, "rev-parse", "HEAD").strip() == head


def test_a_fingerprint_refuses_a_large_untracked_file(repo):
    write(repo, "big.bin", "x" * (pin.MAX_UNTRACKED_BYTES + 1))
    with pytest.raises(pin.PinError, match="too large"):
        pin.fingerprint(repo)


def test_two_fingerprints_can_be_diffed_by_git(repo):
    """`run` names the files that moved by diffing the two fingerprints, so git must accept them as trees."""
    before = pin.fingerprint(repo)
    write(repo, "srl/__init__.py", 'WHO = "moved"\n')
    after = pin.fingerprint(repo)
    names = git(repo, "diff", "--name-only", "--no-renames", before, after).split()
    assert names == ["srl/__init__.py"]
