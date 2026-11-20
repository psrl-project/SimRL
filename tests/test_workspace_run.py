"""Running a command pinned to the code of a dev workspace or of the main checkout."""

from __future__ import annotations

import errno
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from git_fixtures import write
from workspace_fixtures import _save_fails, _second_snapshot_fails, at, linked, new, where

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gitwt  # noqa: E402
import pin  # noqa: E402
import registry  # noqa: E402
import workspace_close  # noqa: E402
import workspace_run  # noqa: E402
import workspace_store  # noqa: E402
import workspace_summary  # noqa: E402


def test_running_root_runs_in_the_main_checkout_itself(repo):
    """There is no replay workspace to run in any more, so root runs where it stands."""
    write(repo, "where.py", "from pathlib import Path\nprint(Path.cwd())\n")
    result = workspace_run.run("root", [sys.executable, "where.py"], root=repo)
    assert result.returncode == 0
    assert not (workspace_store.workspaces_dir(repo) / "replay").exists()


def test_root_run_from_a_linked_worktree_runs_in_the_main_checkout(repo, capfd):
    write(repo, "outputs/keep.txt", "shared\n")
    write(repo, "srl/__init__.py", 'WHO = "dirty main"\n')
    other = linked(repo, "other")
    write(other, "srl/__init__.py", 'WHO = "dirty other"\n')
    show = [
        sys.executable,
        "-c",
        "import os; print(os.getcwd()); print(open('srl/__init__.py').read().strip());"
        " print(open('outputs/keep.txt').read().strip())",
    ]
    done = workspace_run.run("root", show, root=other)
    cwd, content, shared = capfd.readouterr().out.splitlines()
    assert Path(cwd).resolve() == repo.resolve()
    assert (content, shared) == ('WHO = "dirty main"', "shared")
    assert done.fingerprint == pin.fingerprint(repo)


def test_a_root_run_sees_the_fingerprint_and_root_of_the_main_checkout(repo, capfd):
    script = "import os; print(os.environ['SIMRL_CODE_FINGERPRINT']); print(os.environ['SIMRL_CODE_ROOT'])"
    done = workspace_run.run("root", [sys.executable, "-c", script], root=repo)
    fingerprint, code_root = capfd.readouterr().out.split()
    assert fingerprint == done.fingerprint == pin.fingerprint(repo)
    assert Path(code_root).resolve() == repo.resolve()


def test_a_run_reports_the_fingerprint_it_pinned(repo):
    result = workspace_run.run("root", [sys.executable, "-c", "print('ran')"], root=repo)
    assert result.fingerprint == pin.fingerprint(repo)
    assert result.changed == ()


def test_a_run_that_changes_the_code_names_the_file(repo):
    new(repo, "alpha")
    script = "from pathlib import Path\nPath('srl/__init__.py').write_text('WHO = \"moved\"\\n')\n"
    write(repo, "mover.py", script)
    result = workspace_run.run("alpha", [sys.executable, str(repo / "mover.py")], root=repo)
    assert result.changed == ("srl/__init__.py",)


def test_a_run_that_only_writes_a_note_holds_still(repo):
    """The fingerprint excludes notes, so another session's note during a run does not void it."""
    new(repo, "alpha")
    write(
        repo,
        "writer.py",
        "from pathlib import Path\nPath('notes').mkdir(exist_ok=True)\nPath('notes/n.md').write_text('hi\\n')\n",
    )
    result = workspace_run.run("alpha", [sys.executable, str(repo / "writer.py")], root=repo)
    assert result.changed == ()


def test_run_no_longer_takes_a_commit(repo):
    with pytest.raises(TypeError):
        workspace_run.run("root", [sys.executable, "-c", "pass"], commit="abc", root=repo)


# --- run in a dev workspace, where it stands ---


def test_run_names_a_workspace_that_does_not_exist(repo):
    with pytest.raises(workspace_store.WorkspaceError, match="ghost"):
        workspace_run.run("ghost", ["true"], root=repo)


def test_run_in_a_dev_workspace_runs_there_pinned_to_the_fingerprint_of_that_workspace(repo, capfd):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/__init__.py", 'WHO = "alpha edit"\n')
    script = (
        "import os\n"
        "print(os.getcwd()); print(os.environ['SIMRL_CODE_FINGERPRINT']); print(os.environ['SIMRL_CODE_ROOT'])\n"
        "print(os.environ['PYTHONPATH'].split(os.pathsep)[0]); print(open('srl/__init__.py').read().strip())\n"
    )
    done = workspace_run.run("alpha", [sys.executable, "-c", script], root=repo)
    cwd, fingerprint, code_root, first, text = capfd.readouterr().out.strip().split("\n")
    assert Path(cwd).resolve() == Path(code_root).resolve() == Path(first).resolve() == alpha.resolve()
    assert fingerprint == done.fingerprint == pin.fingerprint(alpha)
    assert text == 'WHO = "alpha edit"' and done.returncode == 0 and done.changed == ()


def test_a_run_in_a_workspace_returns_the_exit_code_of_the_command(repo):
    new(repo, "alpha")
    assert workspace_run.run("alpha", [sys.executable, "-c", "import sys; sys.exit(3)"], root=repo).returncode == 3


def test_a_command_that_edits_a_tracked_file_is_reported_with_the_path(repo):
    new(repo, "alpha")
    script = "open('srl/__init__.py', 'a').write('# edited\\n')"
    done = workspace_run.run("alpha", [sys.executable, "-c", script], root=repo)
    assert done.changed == ("srl/__init__.py",)


def test_a_command_that_writes_a_new_file_into_the_workspace_is_reported(repo):
    new(repo, "alpha")
    done = workspace_run.run("alpha", [sys.executable, "-c", "open('result.json', 'w').write('{}')"], root=repo)
    assert done.changed == ("result.json",)


def test_a_command_that_deletes_a_tracked_file_is_reported(repo):
    new(repo, "alpha")
    done = workspace_run.run("alpha", [sys.executable, "-c", "import os; os.remove('srl/__init__.py')"], root=repo)
    assert done.changed == ("srl/__init__.py",)


def test_a_command_that_deletes_an_untracked_file_the_workspace_held_is_reported(repo):
    new(repo, "alpha")
    write(where(repo, "alpha"), "scratch/notes.txt", "kept for the run\n")
    done = workspace_run.run("alpha", [sys.executable, "-c", "import os; os.remove('scratch/notes.txt')"], root=repo)
    assert done.changed == ("scratch/notes.txt",)


def test_a_changed_path_with_a_space_a_quote_or_a_non_ascii_name_is_reported_as_it_is_named(repo):
    new(repo, "alpha")
    script = "[open(n, 'w').write('{}') for n in ('result one.json', 'odd\"name.json', '结果.json')]"
    done = workspace_run.run("alpha", [sys.executable, "-c", script], root=repo)
    assert set(done.changed) == {"result one.json", 'odd"name.json', "结果.json"}


def test_a_command_that_writes_under_outputs_leaves_the_workspace_as_it_was(repo):
    write(repo, "outputs/.keep", "x\n")
    new(repo, "alpha")
    script = "open('outputs/row.json', 'w').write('{}')"
    done = workspace_run.run("alpha", [sys.executable, "-c", script], root=repo)
    assert done.changed == () and (repo / "outputs" / "row.json").is_file()


def test_a_dev_workspace_made_before_outputs_existed_gets_the_link_when_it_runs(repo):
    new(repo, "alpha")
    tree = where(repo, "alpha")
    assert not (tree / "outputs").exists()
    (repo / "outputs").mkdir()
    script = (
        "import os, sys; os.makedirs('outputs', exist_ok=True); open('outputs/x.txt', 'w').write('x'); sys.exit(3)"
    )
    done = workspace_run.run("alpha", [sys.executable, "-c", script], root=repo)
    assert (tree / "outputs").is_symlink() and (tree / "outputs").resolve() == (repo / "outputs").resolve()
    assert (repo / "outputs" / "x.txt").read_text() == "x"
    assert done.changed == () and done.returncode == 3


def test_a_live_run_leaves_a_marker_for_its_duration_and_none_after(repo, capfd):
    new(repo, "alpha")
    runs = workspace_run.runs_dir(repo)
    script = f"import os; print(sorted(os.listdir({str(runs)!r})))"
    workspace_run.run("alpha", [sys.executable, "-c", script], root=repo)
    during = capfd.readouterr().out.strip()
    assert "alpha." in during and during.count("alpha.") == 1, during
    assert list(runs.glob("alpha.*")) == []


def test_the_marker_of_a_live_run_names_its_process_host_and_fingerprint(repo, capfd):
    new(repo, "alpha")
    script = (
        "import glob, json; print(json.dumps([json.load(open(p)) for p in "
        f"glob.glob({str(workspace_run.runs_dir(repo))!r} + '/alpha.*.json')]))"
    )
    done = workspace_run.run("alpha", [sys.executable, "-c", script], root=repo)
    (marker,) = json.loads(capfd.readouterr().out)
    assert (marker["pid"], marker["host"], marker["fingerprint"]) == (
        os.getpid(),
        socket.gethostname(),
        done.fingerprint,
    )
    assert marker["started"]


def test_a_marker_is_removed_even_when_the_command_cannot_start(repo):
    new(repo, "alpha")
    with pytest.raises(FileNotFoundError):
        workspace_run.run("alpha", ["/no/such/binary"], root=repo)
    assert list(workspace_run.runs_dir(repo).glob("alpha.*")) == []


def test_live_runs_lists_running_processes_and_other_hosts_but_not_dead_ones_on_this_host(repo):
    runs = workspace_run.runs_dir(repo)
    runs.mkdir(parents=True)
    gone = subprocess.Popen(["true"])
    gone.wait()
    here = socket.gethostname()
    markers = {
        "alpha.1.aaaa.json": {"pid": os.getpid(), "host": here, "fingerprint": "c1", "started": "t"},
        "alpha.2.bbbb.json": {"pid": gone.pid, "host": here, "fingerprint": "c2", "started": "t"},
        "alpha.3.cccc.json": {"pid": gone.pid, "host": "another-host", "fingerprint": "c3", "started": "t"},
        "beta.4.dddd.json": {"pid": os.getpid(), "host": here, "fingerprint": "c4", "started": "t"},
        "alpha.6.ffff.json": {"pid": 0, "host": here, "fingerprint": "c6", "started": "t"},
        "alpha.7.gggg.json": {"pid": True, "host": here, "fingerprint": "c7", "started": "t"},
        "alpha.9.iiii.json": {"pid": 2**70, "host": here, "fingerprint": "c9", "started": "t"},
    }
    for name, data in markers.items():
        (runs / name).write_text(json.dumps(data))
    (runs / "alpha.5.eeee.json").write_text("not json")
    (runs / "alpha.8.hhhh.json").write_text("[1, 2]")
    assert {run["fingerprint"] for run in workspace_run.live_runs("alpha", repo)} == {"c1", "c3"}
    assert workspace_run.live_runs("nobody", repo) == []


def test_live_runs_takes_the_name_literally_and_not_as_a_pattern(repo):
    runs = workspace_run.runs_dir(repo)
    runs.mkdir(parents=True)
    here = socket.gethostname()
    for file, fingerprint in (("ab.1.aaaa.json", "other"), ("a*.2.bbbb.json", "star")):
        stamp = {"pid": os.getpid(), "host": here, "fingerprint": fingerprint, "started": "t"}
        (runs / file).write_text(json.dumps(stamp))
    assert [run["fingerprint"] for run in workspace_run.live_runs("a*", repo)] == ["star"]


def test_live_runs_is_empty_when_no_run_ever_started(repo):
    assert workspace_run.live_runs("alpha", repo) == []


def test_a_run_updates_last_used(repo):
    new(repo, "alpha", hour=10)
    workspace_run.run("alpha", [sys.executable, "-c", "pass"], root=repo, now=at(15))
    assert registry.get(workspace_store.load(repo), "alpha").last_used == "2026-11-18T15:00:00+00:00"


def test_a_run_that_commits_shows_it_in_the_auto_block_afterward(repo):
    new(repo, "alpha")
    script = "import subprocess; subprocess.run(['git', 'commit', '--allow-empty', '-qm', 'from the run'], check=True)"
    workspace_run.run("alpha", [sys.executable, "-c", script], root=repo)
    entry = registry.get(workspace_store.load(repo), "alpha")
    assert entry.auto.startswith("1 commit since the fork") and "from the run" in entry.auto


def test_the_auto_refresh_of_a_run_happens_inside_the_locked_write_that_records_last_used(repo, monkeypatch):
    new(repo, "alpha")
    lock = workspace_store.registry_path(repo).with_name(".workspaces.lock")

    def lock_is_held() -> bool:
        with gitwt.file_lock(lock, blocking=False) as free:
            return not free

    held = []
    real_summary, real_save = workspace_summary.summary, workspace_store.save

    def summary(*args, **kwargs):
        held.append(("summary", lock_is_held()))
        return real_summary(*args, **kwargs)

    def save(*args):
        held.append(("save", lock_is_held()))
        return real_save(*args)

    monkeypatch.setattr(workspace_summary, "summary", summary)
    monkeypatch.setattr(workspace_store, "save", save)
    workspace_run.run("alpha", [sys.executable, "-c", "pass"], root=repo)
    assert held == [("summary", True), ("save", True)]


def test_a_failing_summary_after_a_run_is_reported_with_the_commands_exit_code_kept(repo, monkeypatch):
    new(repo, "alpha")

    def boom(*args, **kwargs):
        raise gitwt.GitError("summary exploded")

    monkeypatch.setattr(workspace_summary, "summary", boom)
    with pytest.raises(workspace_store.WorkspaceError, match="exited with 7") as refused:
        workspace_run.run("alpha", [sys.executable, "-c", "import sys; sys.exit(7)"], root=repo)
    assert "summary exploded" in str(refused.value)
    assert isinstance(refused.value.__cause__, gitwt.GitError)
    assert list(workspace_run.runs_dir(repo).glob("alpha.*")) == []


def test_a_run_whose_after_snapshot_fails_still_updates_last_used_and_leaves_no_marker(repo, monkeypatch):
    new(repo, "alpha", hour=10)
    monkeypatch.setattr(pin, "MAX_UNTRACKED_BYTES", 50)
    script = "open('big.bin', 'w').write('x' * 100)"
    with pytest.raises(workspace_store.WorkspaceError, match="big.bin") as refused:
        workspace_run.run("alpha", [sys.executable, "-c", script], root=repo, now=at(15))
    assert "The command ran and exited with 0" in str(refused.value)
    assert "Untracked files too large for a code fingerprint: big.bin (100 bytes). Move or ignore them." in str(
        refused.value
    )
    assert isinstance(refused.value.__cause__, pin.PinError)
    assert registry.get(workspace_store.load(repo), "alpha").last_used == "2026-11-18T15:00:00+00:00"
    assert list(workspace_run.runs_dir(repo).glob("alpha.*")) == []


def test_a_run_changes_the_registry_only_while_it_holds_the_registry_lock(repo, monkeypatch):
    new(repo, "alpha")
    lock = workspace_store.registry_path(repo).with_name(".workspaces.lock")

    def lock_is_held() -> bool:
        with gitwt.file_lock(lock, blocking=False) as free:
            return not free

    held = []
    real_touched, real_save = registry.touched, workspace_store.save

    def touched(*args):
        held.append(("touched", lock_is_held()))
        return real_touched(*args)

    def save(*args):
        held.append(("save", lock_is_held()))
        return real_save(*args)

    monkeypatch.setattr(registry, "touched", touched)
    monkeypatch.setattr(workspace_store, "save", save)
    workspace_run.run("alpha", [sys.executable, "-c", "pass"], root=repo)
    assert held == [("touched", True), ("save", True)]


def test_run_refuses_a_closed_workspace_and_one_whose_directory_is_gone(repo):
    closed = registry.Entry(
        name="old",
        parent="root",
        branch="ws/old",
        path=f"{registry.WORKSPACES_REL}/old",
        status="discarded",
        created="2026-11-17T10:00:00+00:00",
        last_used="2026-11-17T10:00:00+00:00",
        forked_at="a" * 40,
        why="done",
        closed_at="2026-11-17T12:00:00+00:00",
        result="b" * 40,
    )
    workspace_store.save(registry.Registry(entries=(closed,)), repo)
    with pytest.raises(workspace_store.WorkspaceError, match="no live workspace"):
        workspace_run.run("old", ["true"], root=repo)
    new(repo, "alpha")
    shutil.rmtree(where(repo, "alpha"))
    with pytest.raises(workspace_store.WorkspaceError, match="missing"):
        workspace_run.run("alpha", ["true"], root=repo)


def _waiter(flag: Path) -> str:
    """Return a script that exits 0 once `flag` exists and 1 when ten seconds pass without it."""
    return (
        "import os, sys, time\n"
        "for _ in range(200):\n"
        f"    if os.path.exists({str(flag)!r}):\n"
        "        sys.exit(0)\n"
        "    time.sleep(0.05)\n"
        "sys.exit(1)\n"
    )


def test_two_runs_in_one_workspace_at_once_are_both_allowed(repo, tmp_path):
    new(repo, "alpha")
    flag = tmp_path / "flag"
    waiter = _waiter(flag)
    setter = f"open({str(flag)!r}, 'w').write('x')"
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(workspace_run.run, "alpha", [sys.executable, "-c", waiter], root=repo)
        deadline = time.monotonic() + 10
        while not workspace_run.live_runs("alpha", repo) and time.monotonic() < deadline:
            time.sleep(0.05)
        second = pool.submit(workspace_run.run, "alpha", [sys.executable, "-c", setter], root=repo)
        results = [first.result(timeout=30), second.result(timeout=30)]
    assert [r.returncode for r in results] == [0, 0], "The first command did not see the second one finish."
    assert [r.changed for r in results] == [(), ()]


def test_a_running_command_does_not_hold_the_registry_lock(repo, tmp_path):
    new(repo, "alpha")
    flag = tmp_path / "flag"
    waiter = _waiter(flag)
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(workspace_run.run, "alpha", [sys.executable, "-c", waiter], root=repo)
        deadline = time.monotonic() + 10
        while not workspace_run.live_runs("alpha", repo) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert workspace_run.live_runs("alpha", repo), "The run did not start."
        started = time.monotonic()
        new(repo, "beta", hour=11)
        waited = time.monotonic() - started
        flag.write_text("x")
        running.result(timeout=30)
    assert waited < 5, f"A new workspace waited {waited:.1f}s for a command that was running."
    assert registry.get(workspace_store.load(repo), "beta") is not None


def test_a_close_cannot_race_a_runs_setup_past_the_registry_lock(repo, monkeypatch):
    """
    A closer that is already past its `live_runs` check must not race a run's setup for the same workspace.

    `_discard_blockers`'s `live_runs` check runs inside `discard`'s `registry_lock`. This widens the window after
    that check artificially, the way a real crash or a slow disk would, and confirms the run's own setup is
    excluded from the same window by the same lock: it must never place its marker and launch the command while
    the closer, already past its own check, is mid-flight to removing the worktree.
    """
    new(repo, "alpha")
    checked = threading.Event()
    real_live_runs = workspace_run.live_runs

    def spy(name, root=None):
        out = real_live_runs(name, root)
        checked.set()
        time.sleep(1.0)  # widen the window between the blocker check and the destructive steps that follow it.
        return out

    monkeypatch.setattr(workspace_run, "live_runs", spy)
    script = (
        "import pathlib, sys, time\n"
        "out = pathlib.Path('tick.txt')\n"
        "for i in range(40):\n"
        "    try:\n"
        "        out.write_text(str(i))\n"
        "    except OSError:\n"
        "        sys.exit(7)\n"
        "    time.sleep(0.1)\n"
        "sys.exit(0)\n"
    )
    with ThreadPoolExecutor(1) as pool:
        closing = pool.submit(workspace_close.discard, "alpha", root=repo, yes=True)
        assert checked.wait(timeout=10), "The closer never reached its blocker check."
        raised = None
        try:
            done = workspace_run.run("alpha", [sys.executable, "-c", script], root=repo)
        except workspace_store.WorkspaceError as error:
            raised = error
            done = None
        discarded = closing.result(timeout=10)

    assert discarded.discarded is True
    assert raised is not None, f"The run must not have started once the closer was already past its own check: {done}"
    assert "no live workspace" in str(raised), raised


def test_the_failure_after_a_command_keeps_its_cause_for_a_caller_of_run(repo, monkeypatch):
    new(repo, "alpha")
    _save_fails(monkeypatch)
    with pytest.raises(workspace_store.WorkspaceError, match="exited with 7") as refused:
        workspace_run.run("alpha", [sys.executable, "-c", "import sys; sys.exit(7)"], root=repo)
    assert isinstance(refused.value.__cause__, OSError) and refused.value.__cause__.errno == errno.EDQUOT


@pytest.mark.parametrize("target", ["alpha", "root"])
def test_announce_is_called_once_with_the_fingerprint_before_the_command_starts(repo, tmp_path, target):
    new(repo, "alpha")
    order = tmp_path / "order"
    seen = []

    def announce(fingerprint: str) -> None:
        seen.append(fingerprint)
        with order.open("a") as handle:
            handle.write("announce\n")

    script = f"open({str(order)!r}, 'a').write('command\\n')"
    done = workspace_run.run(target, [sys.executable, "-c", script], root=repo, announce=announce)
    assert seen == [done.fingerprint]
    assert order.read_text().split() == ["announce", "command"]


def test_a_renamed_file_is_reported_under_both_names(repo):
    new(repo, "alpha")
    script = "import os; os.rename('srl/__init__.py', 'srl/renamed.py')"
    done = workspace_run.run("alpha", [sys.executable, "-c", script], root=repo)
    assert set(done.changed) == {"srl/__init__.py", "srl/renamed.py"}


# --- a run in the main checkout is checked the same way ---


def test_a_root_run_that_writes_a_new_file_is_reported(repo):
    script = "import sys; open('stray.txt', 'w').write('x'); sys.exit(4)"
    done = workspace_run.run("root", [sys.executable, "-c", script], root=repo)
    assert done.changed == ("stray.txt",) and done.returncode == 4


def test_a_root_run_that_edits_a_tracked_file_is_reported(repo):
    script = "open('srl/__init__.py', 'a').write('# edited\\n')"
    assert workspace_run.run("root", [sys.executable, "-c", script], root=repo).changed == ("srl/__init__.py",)


def test_a_root_run_that_only_writes_outputs_or_an_ignored_file_holds_still(repo):
    write(repo, "outputs/.keep", "x\n")
    script = "open('outputs/row.json', 'w').write('{}'); open('trace.jsonl', 'w').write('{}')"
    done = workspace_run.run("root", [sys.executable, "-c", script], root=repo)
    assert done.changed == () and (repo / "outputs" / "row.json").is_file()


def test_a_failure_of_the_check_after_a_root_run_says_the_command_ran_and_what_it_returned(repo, monkeypatch):
    _second_snapshot_fails(monkeypatch)
    with pytest.raises(workspace_store.WorkspaceError, match="The command ran and exited with 3, but ") as refused:
        workspace_run.run("root", [sys.executable, "-c", "import sys; sys.exit(3)"], root=repo)
    assert "git exploded" in str(refused.value) and isinstance(refused.value.__cause__, gitwt.GitError)


# --- markers and stale_markers: which markers no longer describe a running command ---


def _stamp(host, pid, started):
    return {"pid": pid, "host": host, "fingerprint": "c", "started": started}


def _plant_marker(repo, file, data):
    runs = workspace_run.runs_dir(repo)
    runs.mkdir(parents=True, exist_ok=True)
    (runs / file).write_text(data if isinstance(data, str) else json.dumps(data))
    return runs / file


def _gone_pid():
    gone = subprocess.Popen(["true"])
    gone.wait()
    return gone.pid


def test_markers_lists_every_json_file_parsed_and_none_for_one_that_is_not_an_object(repo):
    good = _plant_marker(repo, "alpha.1.aaaa.json", _stamp("h", 1, "t"))
    bad = _plant_marker(repo, "alpha.2.bbbb.json", "not json")
    listed = _plant_marker(repo, "alpha.3.cccc.json", "[1, 2]")
    _plant_marker(repo, "alpha.4.dddd.json.tmp", _stamp("h", 1, "t"))
    assert workspace_run.markers(repo) == [(good, _stamp("h", 1, "t")), (bad, None), (listed, None)]


def test_markers_is_empty_and_creates_nothing_when_no_run_ever_started(repo):
    assert workspace_run.markers(repo) == []
    assert not workspace_run.runs_dir(repo).exists()


def test_a_marker_of_a_live_process_on_this_host_is_not_stale(repo):
    _plant_marker(repo, "alpha.1.aaaa.json", _stamp(socket.gethostname(), os.getpid(), "2020-01-01T00:00:00+00:00"))
    assert workspace_run.stale_markers(repo, now=at(10)) == []


def test_a_marker_of_a_dead_process_on_this_host_is_stale_and_names_the_pid(repo):
    pid = _gone_pid()
    path = _plant_marker(repo, "alpha.1.aaaa.json", _stamp(socket.gethostname(), pid, "2026-11-18T09:59:00+00:00"))
    ((found, reason),) = workspace_run.stale_markers(repo, now=at(10))
    assert found == path and str(pid) in reason, reason


@pytest.mark.parametrize("pid", [0, True, "12", None, 2**70], ids=["zero", "bool", "string", "none", "huge"])
def test_a_marker_of_this_host_without_a_usable_pid_is_stale(repo, pid):
    _plant_marker(repo, "alpha.1.aaaa.json", _stamp(socket.gethostname(), pid, "2026-11-18T09:59:00+00:00"))
    assert len(workspace_run.stale_markers(repo, now=at(10))) == 1


def test_a_marker_of_another_host_is_stale_after_48_hours_and_not_before(repo):
    old = _plant_marker(repo, "alpha.1.aaaa.json", _stamp("another-host", 1, "2026-11-16T09:00:00+00:00"))
    _plant_marker(repo, "alpha.2.bbbb.json", _stamp("another-host", 1, "2026-11-18T09:00:00+00:00"))
    _plant_marker(repo, "alpha.3.cccc.json", _stamp("another-host", 1, "2026-11-16T10:00:01+00:00"))
    ((found, reason),) = workspace_run.stale_markers(repo, now=at(10))
    assert found == old and "another-host" in reason and "48 hours" in reason, reason


def test_a_marker_of_another_host_with_a_start_time_that_has_no_zone_counts_it_as_utc(repo):
    _plant_marker(repo, "alpha.1.aaaa.json", _stamp("another-host", 1, "2026-11-16T09:00:00"))
    assert len(workspace_run.stale_markers(repo, now=at(10))) == 1


def test_the_age_of_a_marker_of_another_host_is_measured_to_now_by_default(repo):
    _plant_marker(repo, "alpha.1.aaaa.json", _stamp("another-host", 1, "2020-01-01T00:00:00+00:00"))
    assert len(workspace_run.stale_markers(repo)) == 1


def test_a_marker_of_another_host_whose_age_cannot_be_read_is_not_called_stale(repo):
    for index, started in enumerate(["yesterday", "", None, 5]):
        _plant_marker(repo, f"alpha.{index}.aaaa.json", _stamp("another-host", 1, started))
    assert workspace_run.stale_markers(repo, now=at(10)) == []


def test_an_unreadable_marker_and_a_staging_leftover_are_listed(repo):
    garbage = _plant_marker(repo, "alpha.1.aaaa.json", "not json")
    array = _plant_marker(repo, "alpha.2.bbbb.json", "[1, 2]")
    leftover = _plant_marker(repo, "alpha.3.cccc.json.tmp", "{")
    found = workspace_run.stale_markers(repo, now=at(10))
    assert sorted(path for path, _ in found) == sorted([garbage, array, leftover])
    assert all(reason for _, reason in found)


def test_stale_markers_removes_nothing_and_live_runs_still_counts_a_young_foreign_marker(repo):
    paths = [
        _plant_marker(repo, "alpha.1.aaaa.json", _stamp(socket.gethostname(), _gone_pid(), "t")),
        _plant_marker(repo, "alpha.2.bbbb.json", _stamp("another-host", 1, "2026-11-16T09:00:00+00:00")),
        _plant_marker(repo, "alpha.3.cccc.json.tmp", "{"),
    ]
    assert len(workspace_run.stale_markers(repo, now=at(10))) == 3
    assert all(path.exists() for path in paths)
    assert [run["host"] for run in workspace_run.live_runs("alpha", repo)] == ["another-host"]


def test_stale_markers_is_empty_and_creates_nothing_when_no_run_ever_started(repo):
    assert workspace_run.stale_markers(repo, now=at(10)) == []
    assert not workspace_run.runs_dir(repo).exists()
