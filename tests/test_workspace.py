"""Workspaces: the directories code runs in, and how they are made, listed, run in and removed."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from git_fixtures import git, write
from workspace_fixtures import (
    _aged,
    _quota,
    _registry_fails,
    _save_fails,
    _second_snapshot_fails,
    head,
    linked,
    new,
    where,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import pin  # noqa: E402
import registry  # noqa: E402
import workspace  # noqa: E402
import workspace_dev  # noqa: E402
import workspace_guard  # noqa: E402
import workspace_placement  # noqa: E402
import workspace_replay  # noqa: E402
import workspace_run  # noqa: E402
import workspace_store  # noqa: E402


def test_no_module_of_the_shared_scripts_directory_is_named_like_a_standard_library_module():
    clashing = [path.name for path in SCRIPTS.glob("*.py") if path.stem in sys.stdlib_module_names]
    assert not clashing, (
        f"The shared scripts directory is put first on sys.path, so these shadow the standard library: {clashing}."
    )


# --- workspace.main: the CLI wrapper around run and gc ---


def _cli(repo, *args):
    return workspace.main(["--root", str(repo), *args])


def test_cli_run_needs_a_command(repo, capsys):
    with pytest.raises(SystemExit) as stop:
        _cli(repo, "run", "root")
    assert stop.value.code == 2 and "needs a command" in capsys.readouterr().err, "The exit is not from the check."


def test_cli_run_refuses_an_unknown_commit(repo, capsys):
    assert _cli(repo, "run", "--commit", "deadbeef", "--", "true") == 1
    assert "deadbeef" in capsys.readouterr().err


def test_cli_run_reports_a_signal_kill_with_the_shell_convention(repo):
    assert _cli(repo, "run", "root", "--", "sh", "-c", "kill -9 $$") == 137


def test_cli_run_reports_a_command_that_cannot_be_started(repo, capsys):
    assert _cli(repo, "run", "root", "--", "definitely-not-a-command") == 127
    assert "Cannot start the command" in capsys.readouterr().err


def test_cli_run_reports_a_command_that_cannot_be_executed(repo, tmp_path, capsys):
    script = tmp_path / "plain.sh"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o644)
    assert _cli(repo, "run", "root", "--", str(script)) == 126
    assert "Cannot execute the command" in capsys.readouterr().err


def test_cli_run_reports_a_command_the_kernel_cannot_execute_without_a_traceback(repo, tmp_path, capsys):
    script = tmp_path / "no_shebang.sh"
    script.write_text("echo hello\n")
    script.chmod(0o755)
    assert _cli(repo, "run", "root", "--", str(script)) == 126
    err = capsys.readouterr().err
    assert "Cannot execute the command" in err and "Exec format error" in err


def test_cli_run_passes_the_exit_code_of_the_command_through(repo):
    assert _cli(repo, "run", "root", "--", sys.executable, "-c", "import sys; sys.exit(3)") == 3


def test_cli_gc_prints_what_it_removed_and_exits_0(repo, capsys):
    commit = pin.snap(repo)
    tree = workspace_replay.ensure_replay(commit, repo)
    _aged(repo, commit)
    assert _cli(repo, "gc", "--older-than-days", "0") == 0
    assert capsys.readouterr().out.strip() == str(tree)
    assert not tree.exists()


def test_a_foreign_worktree_alone_is_listed_and_is_not_a_problem(repo, capsys):
    foreign = linked(repo, "foreign")
    problems, found = workspace_dev.check(repo)
    assert problems == [] and [path.resolve() for path in found] == [foreign.resolve()]
    assert _cli(repo, "check") == 0
    assert "No problems." in capsys.readouterr().out


def test_the_new_command_prints_the_path_and_warns_on_stderr(repo, capsys):
    write(repo, "srl/wip.py", "wip\n")
    assert _cli(repo, "new", "alpha", "--from", "root", "--why", "try it") == 0
    out = capsys.readouterr()
    assert out.out.strip() == str(where(repo, "alpha")) and "uncommitted" in out.err


def test_the_new_command_exits_3_at_the_limit_and_names_the_live_ones(repo, capsys):
    workspace_store.save(registry.Registry(max_live=1), repo)
    assert _cli(repo, "new", "alpha", "--from", "root", "--why", "w") == 0
    capsys.readouterr()
    assert _cli(repo, "new", "beta", "--from", "root", "--why", "w") == 3
    assert "alpha" in capsys.readouterr().err


def test_ls_prints_a_table_or_json(repo, capsys):
    new(repo, "alpha")
    assert _cli(repo, "ls") == 0 and "alpha" in capsys.readouterr().out
    assert _cli(repo, "ls", "--json") == 0
    assert "alpha" in [row["name"] for row in json.loads(capsys.readouterr().out)]


def test_cli_candidates_prints_a_table_or_json(repo, capsys):
    new(repo, "alpha")
    assert _cli(repo, "candidates") == 0
    assert "alpha" in capsys.readouterr().out
    assert _cli(repo, "candidates", "--json") == 0
    rows = json.loads(capsys.readouterr().out)
    assert [row["name"] for row in rows] == ["alpha"]


def test_check_exits_0_when_healthy_and_1_with_the_problems_otherwise(repo, capsys):
    new(repo, "alpha")
    assert _cli(repo, "check") == 0
    capsys.readouterr()
    shutil.rmtree(where(repo, "alpha"))
    assert _cli(repo, "check") == 1
    assert "alpha" in capsys.readouterr().out


def test_a_double_dash_is_a_parser_error_for_every_command_but_run(repo, capsys):
    for args in (
        ("new", "alpha", "--from", "root", "--why", "w", "--", "junk"),
        ("ls", "--", "junk"),
        ("check", "--", "junk"),
        ("note", "alpha", "text", "--", "junk"),
    ):
        with pytest.raises(SystemExit) as stop:
            _cli(repo, *args)
        assert stop.value.code == 2, args
        capsys.readouterr()
    assert not where(repo, "alpha").exists()


def test_a_note_or_a_reason_that_starts_with_a_dash_has_a_way_in(repo):
    assert _cli(repo, "new", "alpha", "--from", "root", "--why=-x") == 0
    assert _cli(repo, "note", "alpha", "--", "-fix") == 0
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.why == "-x" and entry.notes[-1].endswith(" -fix")


def test_run_cuts_its_command_at_the_first_double_dash_and_keeps_a_later_one(repo):
    code = "import sys; sys.exit(0 if sys.argv[1:] == ['--', 'x'] else 5)"
    assert _cli(repo, "run", "root", "--", sys.executable, "-c", code, "--", "x") == 0


def test_a_registry_error_is_a_message_and_exit_1(repo, capsys):
    assert _cli(repo, "note", "ghost", "text") == 1
    assert "ghost" in capsys.readouterr().err


def test_cli_refresh_prints_the_refreshed_names_and_exits_0(repo, capsys):
    new(repo, "alpha")
    new(repo, "beta", source="alpha")
    assert _cli(repo, "refresh") == 0
    assert sorted(capsys.readouterr().out.split()) == ["alpha", "beta"]
    assert _cli(repo, "refresh", "alpha") == 0
    assert capsys.readouterr().out.strip() == "alpha"


def test_cli_refresh_of_an_unknown_name_exits_1_with_a_message(repo, capsys):
    assert _cli(repo, "refresh", "ghost") == 1
    assert "ghost" in capsys.readouterr().err


# --- merge: close a clean leaf into its direct parent ---


def test_cli_merge_prints_the_plan_and_exits_0_without_yes(repo, capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")
    new(repo, "alpha")
    write(where(repo, "alpha"), "srl/more.py", "x = 1\n")
    git(where(repo, "alpha"), "add", "-A")
    git(where(repo, "alpha"), "commit", "-q", "-m", "add more")
    assert _cli(repo, "merge", "alpha") == 0
    out = capsys.readouterr().out
    assert "alpha" in out and "root" in out
    assert where(repo, "alpha").exists(), "merge without --yes must not touch the workspace."


def test_cli_merge_with_yes_does_it_and_exits_0(repo, capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")
    new(repo, "alpha")
    write(where(repo, "alpha"), "srl/more.py", "x = 1\n")
    git(where(repo, "alpha"), "add", "-A")
    git(where(repo, "alpha"), "commit", "-q", "-m", "add more")
    assert _cli(repo, "merge", "alpha", "--yes") == 0
    assert not where(repo, "alpha").exists()
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "merged"


def test_cli_merge_of_an_unknown_name_exits_1_with_a_message(repo, capsys):
    assert _cli(repo, "merge", "ghost") == 1
    assert "ghost" in capsys.readouterr().err


# --- discard: throw a leaf away ---


def test_cli_discard_prints_the_plan_and_exits_0_without_yes(repo, capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")
    new(repo, "alpha")
    write(where(repo, "alpha"), "srl/more.py", "x = 1\n")
    git(where(repo, "alpha"), "add", "-A")
    git(where(repo, "alpha"), "commit", "-q", "-m", "add more")
    assert _cli(repo, "discard", "alpha") == 0
    out = capsys.readouterr().out
    assert "alpha" in out
    assert where(repo, "alpha").exists(), "discard without --yes must not touch the workspace."


def test_cli_discard_with_yes_does_it_and_exits_0(repo, capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(pin, "SCRATCH_BASE", tmp_path / "scratch")
    new(repo, "alpha")
    assert _cli(repo, "discard", "alpha", "--yes") == 0
    assert not where(repo, "alpha").exists()
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.status == "discarded"


def test_cli_discard_of_an_unknown_name_exits_1_with_a_message(repo, capsys):
    assert _cli(repo, "discard", "ghost") == 1
    assert "ghost" in capsys.readouterr().err


def test_the_run_command_reports_a_changed_workspace_and_exits_70(repo, capsys):
    new(repo, "alpha")
    code = _cli(repo, "run", "alpha", "--", sys.executable, "-c", "open('x.txt', 'w').write('1')")
    err = capsys.readouterr().err
    assert code == workspace_run.EXIT_CHANGED == 70
    assert "x.txt" in err and "workspace: running on" in err


def test_a_changed_workspace_exits_70_whatever_the_command_returned(repo):
    new(repo, "alpha")
    script = "import sys; open('x.txt', 'w').write('1'); sys.exit(4)"
    assert _cli(repo, "run", "alpha", "--", sys.executable, "-c", script) == workspace_run.EXIT_CHANGED


@pytest.mark.parametrize("which", [["root"], ["--commit", "HEAD"]])
def test_a_replay_run_that_left_a_file_exits_70_whatever_the_command_returned_and_names_it(repo, capsys, which):
    script = "import sys; open('stray.txt', 'w').write('x'); sys.exit(4)"
    code = _cli(repo, "run", *which, "--", sys.executable, "-c", script)
    err = capsys.readouterr().err
    assert code == workspace_run.EXIT_CHANGED and "stray.txt" in err and "workspace: running on" in err, err


@pytest.mark.parametrize("which", [["root"], ["--commit", "HEAD"]])
def test_a_replay_run_that_wrote_an_ignored_driver_exits_70_and_names_it(repo, capsys, which):
    rel = "workflow/validate/experiments/evil.py"
    code = _cli(repo, "run", *which, "--", sys.executable, "-c", f"open({rel!r}, 'w').write('x = 1\\n')")
    err = capsys.readouterr().err
    assert code == workspace_run.EXIT_CHANGED and rel in err and "workspace: running on" in err, err


def test_a_driver_written_to_main_after_a_commit_does_not_run_on_that_commit(repo, capsys, tmp_path):
    commit = git(repo, "rev-parse", "HEAD").strip()
    rel = "workflow/validate/experiments/late.py"
    ran = tmp_path / "ran"
    write(repo, rel, f"open({str(ran)!r}, 'w').write('ran')\n")
    code = _cli(repo, "run", "--commit", commit, "--", sys.executable, rel)
    assert not ran.exists(), "A driver that is not in the commit ran on it."
    assert code != 0 and f"workspace: running on {commit}" in capsys.readouterr().err


@pytest.mark.parametrize("which", [["root"], ["--commit", "HEAD"]])
def test_a_replay_run_that_left_nothing_returns_the_exit_code_of_the_command(repo, which):
    assert _cli(repo, "run", *which, "--", sys.executable, "-c", "import sys; sys.exit(4)") == 4


@pytest.mark.parametrize("which", [["root", "--commit", "HEAD"], []])
def test_naming_both_or_neither_of_a_workspace_and_a_commit_is_a_workspace_error_and_exits_1(repo, capsys, which):
    assert _cli(repo, "run", *which, "--", "true") == 1
    assert "exactly one" in capsys.readouterr().err


def test_the_run_command_returns_the_exit_code_of_an_unchanging_command(repo):
    new(repo, "alpha")
    assert _cli(repo, "run", "alpha", "--", sys.executable, "-c", "import sys; sys.exit(4)") == 4


def test_the_run_command_keeps_its_signal_and_start_failure_codes_in_a_dev_workspace(repo, tmp_path, capsys):
    new(repo, "alpha")
    assert _cli(repo, "run", "alpha", "--", "sh", "-c", "kill -9 $$") == 137
    assert _cli(repo, "run", "alpha", "--", "definitely-not-a-command") == 127
    assert "Cannot start the command" in capsys.readouterr().err
    script = tmp_path / "plain.sh"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o644)
    assert _cli(repo, "run", "alpha", "--", str(script)) == 126
    assert "Cannot execute the command" in capsys.readouterr().err
    assert list(workspace_run.runs_dir(repo).glob("alpha.*")) == []


def test_the_run_command_names_a_workspace_that_is_not_live_and_exits_1(repo, capsys):
    assert _cli(repo, "run", "ghost", "--", "true") == 1
    assert "ghost" in capsys.readouterr().err


@pytest.mark.parametrize("breaker", [_save_fails, _registry_fails, _second_snapshot_fails])
def test_a_step_that_fails_after_the_command_ran_says_so_and_names_its_exit_code(repo, monkeypatch, capsys, breaker):
    new(repo, "alpha")
    detail = breaker(monkeypatch)
    code = _cli(repo, "run", "alpha", "--", sys.executable, "-c", "import sys; sys.exit(7)")
    err = capsys.readouterr().err
    assert code == 1
    assert "The command ran and exited with 7, but " in err and detail in err, err
    assert "Cannot execute" not in err
    assert list(workspace_run.runs_dir(repo).glob("alpha.*")) == []


def test_a_changed_workspace_is_reported_even_when_recording_the_run_failed(repo, monkeypatch):
    new(repo, "alpha")
    _save_fails(monkeypatch)
    assert _cli(repo, "run", "alpha", "--", sys.executable, "-c", "open('x.txt', 'w').write('1')") == 70


def test_a_failure_to_build_the_replay_workspace_exits_1_and_does_not_say_a_command_ran(
    repo, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(workspace_placement, "carry", _quota)
    ran = tmp_path / "ran"
    assert _cli(repo, "run", "root", "--", sys.executable, "-c", f"open({str(ran)!r}, 'w')") == 1
    err = capsys.readouterr().err
    assert "Disk quota exceeded" in err and "Cannot execute" not in err and "exited with" not in err, err
    assert not ran.exists()


def test_a_run_that_cannot_write_its_marker_exits_1_without_starting_the_command(repo, tmp_path, capsys):
    new(repo, "alpha")
    workspace_run.runs_dir(repo).write_text("a file where the directory goes\n")
    ran = tmp_path / "ran"
    assert _cli(repo, "run", "alpha", "--", sys.executable, "-c", f"open({str(ran)!r}, 'w')") == 1
    err = capsys.readouterr().err
    assert "Cannot execute" not in err and "exited with" not in err, err
    assert not ran.exists()


def test_a_file_too_large_for_the_snapshot_before_the_command_exits_1_without_starting_it(
    repo, tmp_path, monkeypatch, capsys
):
    new(repo, "alpha")
    monkeypatch.setattr(pin, "MAX_UNTRACKED_BYTES", 50)
    write(where(repo, "alpha"), "big.bin", "x" * 100)
    ran = tmp_path / "ran"
    assert _cli(repo, "run", "alpha", "--", sys.executable, "-c", f"open({str(ran)!r}, 'w')") == 1
    err = capsys.readouterr().err
    assert "big.bin" in err and "exited with" not in err, err
    assert not ran.exists()


def test_a_command_that_only_commits_what_the_workspace_held_leaves_it_held_still(repo, capsys):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/__init__.py", 'WHO = "pending"\n')
    first = head(alpha)
    commit = "import subprocess, sys; subprocess.run(['git', 'commit', '-qam', 'c'], check=True); sys.exit(5)"
    done = workspace_run.run("alpha", [sys.executable, "-c", commit], root=repo)
    assert head(alpha) != first, "The command did not commit."
    assert done.changed == () and done.returncode == 5
    second = head(alpha)
    empty = "import subprocess; subprocess.run(['git', 'commit', '--allow-empty', '-qm', 'e'], check=True)"
    assert _cli(repo, "run", "alpha", "--", sys.executable, "-c", empty) == 0
    assert head(alpha) != second, "The command did not commit."
    assert "changed while the command ran" not in capsys.readouterr().err


def test_the_run_command_names_five_changed_paths_and_counts_the_rest(repo, capsys):
    def writing(count: int) -> list[str]:
        return [sys.executable, "-c", f"[open(f'f{{n}}.txt', 'w').write('1') for n in range({count})]"]

    new(repo, "alpha")
    assert _cli(repo, "run", "alpha", "--", *writing(7)) == 70
    err = capsys.readouterr().err
    assert "f4.txt" in err and "f5.txt" not in err and "and 2 more" in err, err
    new(repo, "beta")
    assert _cli(repo, "run", "beta", "--", *writing(5)) == 70
    assert " more" not in capsys.readouterr().err


def test_an_abbreviated_root_option_is_a_usage_error_and_runs_nothing(repo, tmp_path, capsys):
    ran = tmp_path / "ran"
    for args in (
        ["--ro", str(repo), "ls"],
        ["--ro", str(repo), "run", "root", "--", sys.executable, "-c", f"open({str(ran)!r}, 'w')"],
    ):
        with pytest.raises(SystemExit) as stop:
            workspace.main(args)
        assert stop.value.code == 2, args
        capsys.readouterr()
    assert not ran.exists()


# --- allows: where an agent working in a workspace may write ---


def test_allows_exits_0_for_a_path_in_the_workspace_and_prints_nothing(repo, capsys):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    assert _cli(repo, "allows", "--cwd", str(tree), "srl/new.py", str(tree / "notes.md")) == 0
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_allows_resolves_a_relative_path_against_cwd_and_not_against_the_process(repo, tmp_path, monkeypatch):
    new(repo, "alpha")
    monkeypatch.chdir(tmp_path)
    assert _cli(repo, "allows", "--cwd", str(where(repo, "alpha")), "new.py") == 0
    assert _cli(repo, "allows", "--cwd", str(where(repo, "alpha")), "../new.py") == 2


def test_allows_exits_2_with_each_reason_on_stderr_for_a_refused_path(repo, capsys):
    write(repo, "outputs/keep.txt", "shared\n")
    new(repo, "alpha")
    tree = where(repo, "alpha")
    assert _cli(repo, "allows", "--cwd", str(tree), "outputs/x.txt", "ok.py", ".git/config") == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.splitlines()
    assert len(lines) == 2 and "outputs/x.txt" in lines[0] and ".git/config" in lines[1], captured.err


def test_allows_exits_2_for_a_cwd_that_is_root(repo, capsys):
    new(repo, "alpha")
    assert _cli(repo, "allows", "--cwd", str(repo), "srl/x.py") == 2
    assert "main checkout" in capsys.readouterr().err


def test_allows_takes_a_path_that_starts_with_a_dash_after_a_double_dash(repo):
    new(repo, "alpha")
    assert _cli(repo, "allows", "--cwd", str(where(repo, "alpha")), "--", "-x.py") == 0


def test_allows_needs_a_cwd_and_a_path(repo, capsys):
    new(repo, "alpha")
    for args in (["allows", "x.py"], ["allows", "--cwd", str(where(repo, "alpha"))]):
        with pytest.raises(SystemExit) as stop:
            _cli(repo, *args)
        assert stop.value.code == 2, args
        capsys.readouterr()


def test_allows_reports_a_registry_it_cannot_read_as_a_message_and_exit_2(repo, capsys):
    new(repo, "alpha")
    workspace_store.registry_path(repo).write_text("not a registry\n")
    assert _cli(repo, "allows", "--cwd", str(where(repo, "alpha")), "x.py") == 2
    captured = capsys.readouterr()
    assert "registry" in captured.err and captured.out == ""


def test_allows_exits_2_for_a_root_that_is_not_a_git_repository(tmp_path, capsys):
    plain = tmp_path / "not-a-repo"
    plain.mkdir()
    assert _cli(plain, "allows", "--cwd", str(plain), "x.py") == 2
    captured = capsys.readouterr()
    assert captured.err != "" and captured.out == ""


def test_allows_exits_2_for_a_root_that_does_not_exist(tmp_path, capsys):
    missing = tmp_path / "does-not-exist"
    assert _cli(missing, "allows", "--cwd", str(missing), "x.py") == 2
    captured = capsys.readouterr()
    assert captured.err != "" and captured.out == ""


def test_allows_refuses_with_the_exception_type_and_message_when_the_guard_raises(repo, monkeypatch, capsys):
    new(repo, "alpha")

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(workspace_guard, "allows", boom)
    assert _cli(repo, "allows", "--cwd", str(where(repo, "alpha")), "x.py") == 2
    captured = capsys.readouterr()
    assert "RuntimeError: boom" in captured.err and captured.out == ""


def test_allows_refuses_on_an_unhandled_os_error_instead_of_a_traceback(repo, monkeypatch, capsys):
    new(repo, "alpha")

    def boom(*args, **kwargs):
        raise OSError("disk exploded")

    monkeypatch.setattr(workspace_store, "load", boom)
    assert _cli(repo, "allows", "--cwd", str(where(repo, "alpha")), "x.py") == 2
    captured = capsys.readouterr()
    assert "OSError: disk exploded" in captured.err and captured.out == ""


def test_allows_refuses_an_empty_or_relative_cwd_at_the_cli_too(repo, capsys):
    assert _cli(repo, "allows", "--cwd", "", "x.py") == 2
    assert "absolute path" in capsys.readouterr().err
    assert _cli(repo, "allows", "--cwd", "relative/dir", "x.py") == 2
    assert "absolute path" in capsys.readouterr().err


def test_allows_refuses_an_empty_path_and_the_workspace_directory_itself(repo, capsys):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    assert _cli(repo, "allows", "--cwd", str(tree), "") == 2
    assert "empty path" in capsys.readouterr().err
    assert _cli(repo, "allows", "--cwd", str(tree), ".") == 2
    assert "itself" in capsys.readouterr().err


def test_allows_subparser_refuses_an_abbreviation_of_cwd(repo, tmp_path, capsys):
    cwd = tmp_path / "wherever"
    with pytest.raises(SystemExit) as stop:
        workspace.main(["--root", str(repo), "allows", "--cw", str(cwd), "x"])
    # argparse itself rejects the abbreviation here, which coincides with allows's own exit 2 by accident.
    assert stop.value.code == 2
    capsys.readouterr()
    new(repo, "alpha")
    assert _cli(repo, "allows", "--cwd", str(where(repo, "alpha")), "x.py") == 0


# --- allows: exit code is always in {0, 2}, even when stderr is already closed ---


def _run_allows_with_closed_stderr(repo: Path, *args: str) -> int:
    """
    Run `workspace.py allows ...` as a subprocess with fd 2 closed before the module runs, and return its exit code.

    A PreToolUse hook that blocks only on exit 2 must never see anything else, even when its own stderr pipe is
    already broken, so this closes fd 2 at the OS level first, the way a broken hook pipe would.
    """
    argv = ["--root", str(repo), "allows", *args]
    code = (
        "import os, runpy, sys\n"
        "os.close(2)\n"
        f"sys.argv = ['workspace.py', *{argv!r}]\n"
        f"sys.path.insert(0, {str(SCRIPTS)!r})\n"
        f"runpy.run_path({str(SCRIPTS / 'workspace.py')!r}, run_name='__main__')\n"
    )
    return subprocess.run([sys.executable, "-c", code], stdout=subprocess.DEVNULL, check=False).returncode


def test_allows_with_closed_stderr_exits_2_for_a_refused_path(repo):
    new(repo, "alpha")
    code = _run_allows_with_closed_stderr(repo, "--cwd", str(where(repo, "alpha")), "../../escape.py")
    assert code == 2, f"A PreToolUse hook that blocks only on exit 2 would let this write through: exit {code}."


def test_allows_with_closed_stderr_exits_0_for_an_allowed_path(repo):
    new(repo, "alpha")
    code = _run_allows_with_closed_stderr(repo, "--cwd", str(where(repo, "alpha")), "ok.py")
    assert code == 0


def test_allows_with_closed_stderr_exits_2_when_the_guard_raises(repo):
    new(repo, "alpha")
    workspace_store.registry_path(repo).write_text("not a registry\n")
    code = _run_allows_with_closed_stderr(repo, "--cwd", str(where(repo, "alpha")), "x.py")
    assert code == 2, f"A PreToolUse hook that blocks only on exit 2 would let this write through: exit {code}."
