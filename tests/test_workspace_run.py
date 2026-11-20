"""Running a command pinned to the code of a workspace, the main checkout, or a commit."""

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
from git_fixtures import git, write
from workspace_fixtures import SCRIPTS_IGNORED, _save_fails, at, linked, new, plant, where

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "workflow" / "_shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gitwt  # noqa: E402
import pin  # noqa: E402
import registry  # noqa: E402
import workspace_close  # noqa: E402
import workspace_placement  # noqa: E402
import workspace_replay  # noqa: E402
import workspace_run  # noqa: E402
import workspace_store  # noqa: E402
import workspace_summary  # noqa: E402

LATE = "workflow/validate/experiments/late.py"
EVIL = "workflow/validate/experiments/evil.py"
DRIVERS = ["workflow/validate/experiments/driver.py", "workflow/analysis/experiments/run_row.py"]


def test_run_root_from_a_linked_worktree_runs_the_snapshot_of_the_main_checkout(repo, capfd):
    plant(repo)
    write(repo, "outputs/keep.txt", "shared\n")
    write(repo, "srl/__init__.py", 'WHO = "dirty main"\n')
    other = linked(repo, "other")
    write(other, "srl/__init__.py", 'WHO = "dirty other"\n')
    show = [
        sys.executable,
        "-c",
        "import os; print(open('srl/__init__.py').read().strip()); print(open('outputs/keep.txt').read().strip());"
        " print(os.path.exists('workflow/validate/experiments/driver.py'))",
    ]
    done = workspace_run.run("root", show, root=other)
    assert capfd.readouterr().out.splitlines() == ['WHO = "dirty main"', "shared", "True"]
    assert done.commit == pin.snap(repo)
    assert (workspace_replay.replays_dir(repo) / done.commit[:12]).is_dir()


# --- run: pinning a command to root, a commit, or a dev workspace ---


def test_run_root_runs_the_snapshot_of_the_main_checkout_in_a_replay_workspace(repo, capfd):
    write(repo, "srl/__init__.py", 'WHO = "dirty"\n')
    show = [sys.executable, "-c", "import os; print(os.getcwd()); print(open('srl/__init__.py').read().strip())"]
    done = workspace_run.run("root", show, root=repo)
    expected = workspace_replay.replays_dir(repo) / done.commit[:12]
    cwd, content = capfd.readouterr().out.splitlines()
    assert expected.is_dir() and done.returncode == 0
    assert Path(cwd).resolve() == expected.resolve(), "The command did not run in the replay workspace."
    assert content == 'WHO = "dirty"', "The command did not see the edited file of the main checkout."
    assert done.commit == pin.snap(repo)


def test_a_run_from_root_sees_the_commit_root_and_scratch_plugins_of_the_main_checkout(repo, capfd):
    plant(repo)
    script = (
        "import os; print(os.environ['SIMRL_CODE_COMMIT']); print(os.environ['SIMRL_CODE_ROOT']);"
        " print(os.path.exists('workflow/analysis/experiments/probes/p.py'))"
    )
    done = workspace_run.run("root", [sys.executable, "-c", script], root=repo)
    commit, code_root, plugin = capfd.readouterr().out.split()
    assert commit == done.commit and code_root == str(workspace_replay.replays_dir(repo) / done.commit[:12])
    assert plugin == "True", "The scratch plugin of the main checkout did not reach the replay workspace."


def test_a_second_run_from_root_refreshes_a_plugin_that_changed_without_changing_the_commit(repo, capfd):
    plant(repo)
    show = [sys.executable, "-c", "print(open('workflow/analysis/experiments/probes/p.py').read().strip())"]
    first = workspace_run.run("root", show, root=repo)
    write(repo, "workflow/analysis/experiments/probes/p.py", "p = 2\n")
    second = workspace_run.run("root", show, root=repo)
    assert first.commit == second.commit, "A plugin changed the code identity."
    assert capfd.readouterr().out.split("\n")[:2] == ["p = 1", "p = 2"]


def test_run_commit_runs_that_commit(repo, capfd):
    head = git(repo, "rev-parse", "HEAD").strip()
    done = workspace_run.run(None, [sys.executable, "-c", "print(1)"], commit=head, root=repo)
    assert done.commit == head and capfd.readouterr().out.strip() == "1"


def test_run_needs_exactly_one_of_a_target_and_a_commit(repo):
    with pytest.raises(workspace_store.WorkspaceError, match="exactly one"):
        workspace_run.run(None, ["true"], root=repo)
    with pytest.raises(workspace_store.WorkspaceError, match="exactly one"):
        workspace_run.run("root", ["true"], commit="HEAD", root=repo)


def test_run_names_a_workspace_that_does_not_exist(repo):
    with pytest.raises(workspace_store.WorkspaceError, match="ghost"):
        workspace_run.run("ghost", ["true"], root=repo)


# --- run in a dev workspace, where it stands ---


def test_run_in_a_dev_workspace_runs_there_pinned_to_the_snapshot_of_that_workspace(repo, capfd):
    new(repo, "alpha")
    alpha = where(repo, "alpha")
    write(alpha, "srl/__init__.py", 'WHO = "alpha edit"\n')
    script = (
        "import os\n"
        "print(os.getcwd()); print(os.environ['SIMRL_CODE_COMMIT']); print(os.environ['SIMRL_CODE_ROOT'])\n"
        "print(os.environ['PYTHONPATH'].split(os.pathsep)[0]); print(open('srl/__init__.py').read().strip())\n"
    )
    done = workspace_run.run("alpha", [sys.executable, "-c", script], root=repo)
    cwd, commit, code_root, first, text = capfd.readouterr().out.strip().split("\n")
    assert Path(cwd).resolve() == Path(code_root).resolve() == Path(first).resolve() == alpha.resolve()
    assert commit == done.commit == pin.snap(alpha)
    assert text == 'WHO = "alpha edit"' and done.returncode == 0 and done.changed == ()
    assert not workspace_replay.replays_dir(repo).exists(), "A run in place built a replay workspace."


def test_a_dev_workspace_run_gets_a_plugin_written_after_the_workspace_was_made(repo, capfd):
    """A probe written in the main checkout must attach to a run in a live dev workspace."""
    new(repo, "alpha")
    write(repo, "workflow/analysis/experiments/probes/later.py", "later = 1\n")
    tree = where(repo, "alpha")
    assert not (tree / "workflow/analysis/experiments/probes/later.py").is_file()
    workspace_run.run("alpha", [sys.executable, "-c", "print('ran')"], root=repo)
    assert (tree / "workflow/analysis/experiments/probes/later.py").read_text() == "later = 1\n"


def test_refreshing_the_plugins_does_not_change_the_snapshot_the_run_is_pinned_to(repo):
    """PLUGINS are not in the snapshot overlay, so refreshing them cannot change code identity."""
    new(repo, "alpha")
    first = workspace_run.run("alpha", [sys.executable, "-c", "print('ran')"], root=repo)
    write(repo, "workflow/analysis/experiments/probes/later.py", "later = 1\n")
    second = workspace_run.run("alpha", [sys.executable, "-c", "print('ran')"], root=repo)
    assert second.commit == first.commit, (
        "A plugin refresh changed the snapshot sha, so it altered recorded code identity."
    )
    assert second.changed == (), f"A plugin refresh tripped the held-still check: {second.changed}."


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


def test_the_marker_of_a_live_run_names_its_process_host_and_commit(repo, capfd):
    new(repo, "alpha")
    script = (
        "import glob, json; print(json.dumps([json.load(open(p)) for p in "
        f"glob.glob({str(workspace_run.runs_dir(repo))!r} + '/alpha.*.json')]))"
    )
    done = workspace_run.run("alpha", [sys.executable, "-c", script], root=repo)
    (marker,) = json.loads(capfd.readouterr().out)
    assert (marker["pid"], marker["host"], marker["commit"]) == (os.getpid(), socket.gethostname(), done.commit)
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
        "alpha.1.aaaa.json": {"pid": os.getpid(), "host": here, "commit": "c1", "started": "t"},
        "alpha.2.bbbb.json": {"pid": gone.pid, "host": here, "commit": "c2", "started": "t"},
        "alpha.3.cccc.json": {"pid": gone.pid, "host": "another-host", "commit": "c3", "started": "t"},
        "beta.4.dddd.json": {"pid": os.getpid(), "host": here, "commit": "c4", "started": "t"},
        "alpha.6.ffff.json": {"pid": 0, "host": here, "commit": "c6", "started": "t"},
        "alpha.7.gggg.json": {"pid": True, "host": here, "commit": "c7", "started": "t"},
        "alpha.9.iiii.json": {"pid": 2**70, "host": here, "commit": "c9", "started": "t"},
    }
    for name, data in markers.items():
        (runs / name).write_text(json.dumps(data))
    (runs / "alpha.5.eeee.json").write_text("not json")
    (runs / "alpha.8.hhhh.json").write_text("[1, 2]")
    assert {run["commit"] for run in workspace_run.live_runs("alpha", repo)} == {"c1", "c3"}
    assert workspace_run.live_runs("nobody", repo) == []


def test_live_runs_takes_the_name_literally_and_not_as_a_pattern(repo):
    runs = workspace_run.runs_dir(repo)
    runs.mkdir(parents=True)
    here = socket.gethostname()
    for file, commit in (("ab.1.aaaa.json", "other"), ("a*.2.bbbb.json", "star")):
        (runs / file).write_text(json.dumps({"pid": os.getpid(), "host": here, "commit": commit, "started": "t"}))
    assert [run["commit"] for run in workspace_run.live_runs("a*", repo)] == ["star"]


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
def test_announce_is_called_once_with_the_commit_before_the_command_starts(repo, tmp_path, target):
    new(repo, "alpha")
    order = tmp_path / "order"
    seen = []

    def announce(commit: str) -> None:
        seen.append(commit)
        with order.open("a") as handle:
            handle.write("announce\n")

    script = f"open({str(order)!r}, 'a').write('command\\n')"
    done = workspace_run.run(target, [sys.executable, "-c", script], root=repo, announce=announce)
    assert seen == [done.commit]
    assert order.read_text().split() == ["announce", "command"]


def test_a_renamed_file_is_reported_under_both_names(repo):
    new(repo, "alpha")
    script = "import os; os.rename('srl/__init__.py', 'srl/renamed.py')"
    done = workspace_run.run("alpha", [sys.executable, "-c", script], root=repo)
    assert set(done.changed) == {"srl/__init__.py", "srl/renamed.py"}


# --- every run is checked: a replay workspace holds nothing the command left ---

REPLAYS = pytest.mark.parametrize("how", ["root", "commit"])


def _run_replay(repo, how, script):
    """Run the Python `script` from root or by commit, the two ways to get a replay workspace."""
    argv = [sys.executable, "-c", script]
    if how == "root":
        return workspace_run.run("root", argv, root=repo)
    return workspace_run.run(None, argv, commit=git(repo, "rev-parse", "HEAD").strip(), root=repo)


@REPLAYS
def test_a_command_that_writes_a_new_file_into_a_replay_workspace_is_reported(repo, how):
    done = _run_replay(repo, how, "import sys; open('stray.txt', 'w').write('x'); sys.exit(4)")
    assert done.changed == ("stray.txt",) and done.returncode == 4


@REPLAYS
def test_a_command_that_edits_a_tracked_file_in_a_replay_workspace_is_reported(repo, how):
    done = _run_replay(repo, how, "open('srl/__init__.py', 'a').write('# edited\\n')")
    assert done.changed == ("srl/__init__.py",)


@REPLAYS
def test_a_command_that_renames_a_tracked_file_in_a_replay_workspace_is_reported_under_both_names(repo, how):
    script = "import subprocess; subprocess.run(['git', 'mv', 'srl/__init__.py', 'srl/moved.py'])"
    done = _run_replay(repo, how, script)
    assert set(done.changed) == {"srl/__init__.py", "srl/moved.py"}


@REPLAYS
def test_a_command_that_writes_only_under_outputs_or_an_ignored_file_leaves_a_replay_workspace_as_it_was(repo, how):
    write(repo, "outputs/.keep", "x\n")
    done = _run_replay(repo, how, "open('outputs/row.json', 'w').write('{}'); open('trace.jsonl', 'w').write('{}')")
    assert done.changed == () and (repo / "outputs" / "row.json").is_file()


@REPLAYS
def test_a_command_that_writes_nothing_leaves_a_replay_workspace_as_it_was_though_it_holds_carried_scripts(repo, how):
    plant(repo)
    assert _run_replay(repo, how, "pass").changed == ()


def test_a_replay_of_a_commit_that_predates_the_ignore_rules_reports_nothing_when_the_command_wrote_nothing(
    old_commit,
):
    repo, old = old_commit
    done = workspace_run.run(None, [sys.executable, "-c", "pass"], commit=old, root=repo)
    tree = workspace_replay.replays_dir(repo) / old[:12]
    assert git(tree, "status", "--porcelain") != "", "The commit must predate the rules for this test to mean much."
    assert done.changed == ()


def test_a_replay_of_a_commit_that_predates_the_ignore_rules_reports_only_what_the_command_wrote(old_commit):
    repo, old = old_commit
    script = "open('result.json', 'w').write('{}')"
    done = workspace_run.run(None, [sys.executable, "-c", script], commit=old, root=repo)
    assert done.changed == ("result.json",)


@REPLAYS
def test_the_next_run_of_a_replay_workspace_that_holds_a_stray_file_is_refused(repo, how):
    _run_replay(repo, how, "open('stray.txt', 'w').write('x')")
    with pytest.raises(workspace_store.WorkspaceError, match=r"holds changes: \?\? stray\.txt"):
        _run_replay(repo, how, "pass")


@REPLAYS
def test_a_failure_of_the_check_after_a_replay_run_says_the_command_ran_and_what_it_returned(repo, monkeypatch, how):
    def broken(*args):
        raise gitwt.GitError("git exploded")

    monkeypatch.setattr(workspace_placement, "unplaced_paths", broken)
    with pytest.raises(workspace_store.WorkspaceError, match="The command ran and exited with 3, but ") as refused:
        _run_replay(repo, how, "import sys; sys.exit(3)")
    assert "git exploded" in str(refused.value) and isinstance(refused.value.__cause__, gitwt.GitError)


@REPLAYS
def test_a_failure_to_compare_the_drivers_after_a_replay_run_says_the_command_ran_and_what_it_returned(
    repo, monkeypatch, how
):
    def broken(*args):
        raise gitwt.GitError("git exploded")

    real = pin.overlay_deviations
    calls = []

    def after_the_build(*args):
        calls.append(args)
        return real(*args) if len(calls) == 1 else broken()

    monkeypatch.setattr(pin, "overlay_deviations", after_the_build)
    with pytest.raises(workspace_store.WorkspaceError, match="The command ran and exited with 3, but ") as refused:
        _run_replay(repo, how, "import sys; sys.exit(3)")
    assert "git exploded" in str(refused.value) and isinstance(refused.value.__cause__, gitwt.GitError)
    assert len(calls) == 2, "The drivers were compared once in the build and once after the command."


# --- a replay workspace is the commit it is named after, so a run neither gets nor leaves a driver ---


def test_run_commit_does_not_run_a_driver_that_only_the_main_checkout_holds(repo, tmp_path):
    commit = git(repo, "rev-parse", "HEAD").strip()
    ran = tmp_path / "ran"
    write(repo, LATE, f"open({str(ran)!r}, 'w').write('ran')\n")
    done = workspace_run.run(None, [sys.executable, LATE], commit=commit, root=repo)
    assert not ran.exists(), "A driver that is not in the commit ran on it."
    assert done.returncode != 0 and done.commit == commit and done.changed == ()


def test_run_root_of_a_main_checkout_that_holds_drivers_snapshots_replays_and_accepts_them(repo):
    plant(repo)
    first = workspace_run.run("root", [sys.executable, "-c", "pass"], root=repo)
    tracked = git(repo, "ls-tree", "-r", "--name-only", first.commit).split()
    tree = workspace_replay.replays_dir(repo) / first.commit[:12]
    for rel in DRIVERS:
        assert rel in tracked, f"The snapshot does not hold {rel}."
        assert (tree / rel).read_text() == SCRIPTS_IGNORED[rel], f"The replay does not hold {rel}."
    assert pin.overlay_deviations(tree, first.commit) == []
    second = workspace_run.run("root", [sys.executable, "-c", "pass"], root=repo)
    assert second.commit == first.commit and second.changed == () and first.changed == ()


@REPLAYS
def test_a_command_that_writes_an_ignored_driver_into_a_replay_workspace_is_reported(repo, how):
    done = _run_replay(repo, how, f"open({EVIL!r}, 'w').write('x = 1\\n')")
    assert done.changed == (EVIL,)


@REPLAYS
def test_the_next_run_of_a_replay_workspace_that_holds_an_ignored_driver_is_refused(repo, how):
    done = _run_replay(repo, how, f"open({EVIL!r}, 'w').write('x = 1\\n')")
    tree = workspace_replay.replays_dir(repo) / done.commit[:12]
    with pytest.raises(workspace_store.WorkspaceError, match="experiment drivers") as refused:
        _run_replay(repo, how, "pass")
    assert EVIL in str(refused.value) and f"git worktree remove --force {tree}" in str(refused.value)
    assert (tree / EVIL).is_file()


def test_gc_keeps_the_replay_workspace_a_run_left_an_ignored_driver_in(repo):
    done = _run_replay(repo, "commit", f"open({EVIL!r}, 'w').write('x = 1\\n')")
    tree = workspace_replay.replays_dir(repo) / done.commit[:12]
    old = time.time() - 10 * 86400
    os.utime(workspace_replay.replays_dir(repo) / f".used-{done.commit[:12]}", (old, old))
    assert workspace_replay.gc_replays(0.0, repo) == []
    assert (tree / EVIL).is_file()


@REPLAYS
def test_a_command_that_edits_a_driver_the_commit_holds_is_reported(repo, how):
    plant(repo)
    if how == "commit":
        git(repo, "add", "-f", DRIVERS[0])
        git(repo, "commit", "-q", "-m", "track the driver")
    done = _run_replay(repo, how, f"open({DRIVERS[0]!r}, 'a').write('# edited\\n')")
    assert done.changed == (DRIVERS[0],)


def test_the_changes_of_a_replay_run_are_the_sorted_union_without_repeats(bare_old_commit):
    repo, old = bare_old_commit
    script = (
        f"open({EVIL!r}, 'w').write('x = 1\\n'); open('stray.txt', 'w').write('x'); "
        "open('srl/__init__.py', 'a').write('#')"
    )
    done = workspace_run.run(None, [sys.executable, "-c", script], commit=old, root=repo)
    assert done.changed == tuple(sorted({"srl/__init__.py", "stray.txt", EVIL}))


def test_a_driver_left_untracked_in_the_replay_of_a_commit_with_no_ignore_rule_is_reported(bare_old_commit):
    repo, old = bare_old_commit
    assert workspace_run.run(None, [sys.executable, "-c", "pass"], commit=old, root=repo).changed == ()
    done = workspace_run.run(
        None, [sys.executable, "-c", f"open({EVIL!r}, 'w').write('x = 1\\n')"], commit=old, root=repo
    )
    assert done.changed == (EVIL,)


def test_a_regular_file_written_at_outputs_of_a_replay_is_reported_without_an_outputs_rule(
    old_commit,
):
    """On a commit whose `.gitignore` ignores `outputs`, git never shows the path and the change is not seen."""
    repo, old = old_commit
    shutil.rmtree(repo / "outputs")
    done = workspace_run.run(None, [sys.executable, "-c", "open('outputs', 'w').write('x')"], commit=old, root=repo)
    assert done.changed == ("outputs",)


def test_a_command_that_writes_through_the_outputs_link_of_a_replay_workspace_reports_nothing(old_commit):
    repo, old = old_commit
    script = "open('outputs/row.json', 'w').write('{}')"
    done = workspace_run.run(None, [sys.executable, "-c", script], commit=old, root=repo)
    assert done.changed == () and (repo / "outputs" / "row.json").is_file()


# --- markers and stale_markers: which markers no longer describe a running command ---


def _stamp(host, pid, started):
    return {"pid": pid, "host": host, "commit": "c", "started": started}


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
