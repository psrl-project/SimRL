"""Running a command pinned to the code of a workspace, the main checkout, or a commit.

`run` pins the code a command sees before it starts: a dev workspace runs where it stands, pinned to a snapshot of
it, while the main checkout and a commit run in a replay workspace. After the command, `run` reports what the
command left in that workspace. A marker in `runs_dir` names the commands still running in a dev workspace.
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
import socket
import sys
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gitwt  # noqa: E402
import pin  # noqa: E402
import registry  # noqa: E402
import workspace_placement  # noqa: E402
import workspace_replay  # noqa: E402
import workspace_store  # noqa: E402
import workspace_summary  # noqa: E402
from workspace_store import ROOT  # noqa: E402

EXIT_CHANGED = 70
FOREIGN_STALE_HOURS = 48
"""How long after its start the marker of another host is called stale."""


@dataclass(frozen=True)
class RunResult:
    """
    How a command ended.

    Attributes:
        returncode (int): The exit code of the command.
        commit (str): The commit the command was pinned to.
        changed (tuple[str, ...]): Paths the command left changed in the workspace, a renamed file under both names,
            empty when the workspace held still. For a dev workspace these are the paths whose content differs
            between the snapshot before the command and the one after it, and held still means the content is
            unchanged, not that its HEAD is: a command that only commits what the workspace held leaves it held
            still. For a replay workspace these are the files git reports as modified, deleted or new, leaving out
            what `carry` and `link_shared` place, and the experiment drivers that differ from the commit, which git
            ignores. They are sorted. An edit that the same command reverts is not seen, and neither is any other
            file that git ignores.
    """

    returncode: int
    commit: str
    changed: tuple[str, ...] = ()


def runs_dir(root: Path = ROOT) -> Path:
    """
    Return the directory that holds one marker per command running in a dev workspace.

    Args:
        root (Path): Any checkout of the repository.

    Returns:
        Path: A directory inside `workspaces_dir`. It may not exist yet.

    Raises:
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    return workspace_store.workspaces_dir(root) / ".runs"


def _place_marker(main: Path, name: str, commit: str) -> Path:
    """Write a marker saying a command runs in the workspace `name` on `commit`, and return its path."""
    directory = runs_dir(main)
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / f"{name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.json"
    staged = marker.with_name(f"{marker.name}.tmp")
    stamp = {"pid": os.getpid(), "host": socket.gethostname(), "commit": commit, "started": workspace_store.iso(None)}
    try:
        staged.write_text(json.dumps(stamp))
        os.replace(staged, marker)
    finally:
        staged.unlink(missing_ok=True)
    return marker


@contextlib.contextmanager
def _reported(step: str, returncode: int | None = None) -> Iterator[None]:
    """
    Turn the failure of a step of `run` into a WorkspaceError, which the command line prints before it exits 1.

    The start of the command is not a step: its failure reaches the caller as it is, so the caller can tell a command
    that cannot start from a step of `run` that failed.

    Args:
        step (str): What the step does, such as "recording the run", worded to follow "but" and precede "failed".
        returncode (int | None): None for a step before the command starts, where only an OSError is turned into a
            WorkspaceError, since the other errors of a step are already printed as they are. The exit code of the
            command for a step after it ran, where an OSError, a RegistryError, a PinError and a GitError are all
            turned into a WorkspaceError that says the command ran and what it returned.

    Yields:
        None: While the step runs.

    Raises:
        WorkspaceError: When the step fails with one of those errors. The error is its cause.
    """
    caught = (OSError,) if returncode is None else (OSError, registry.RegistryError, pin.PinError, gitwt.GitError)
    try:
        yield
    except caught as error:
        detail = f"{str(error).rstrip('.')}."
        if returncode is None:
            raise workspace_store.WorkspaceError(f"{step.capitalize()} failed: {detail}") from error
        raise workspace_store.WorkspaceError(
            f"The command ran and exited with {returncode}, but {step} failed: {detail}"
        ) from error


def _alive(pid: object) -> bool:
    """Return whether a process with the id `pid` exists on this machine."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):
        return False
    except PermissionError:
        return True
    return True


def live_runs(name: str, root: Path = ROOT) -> list[dict]:
    """
    Return the markers of commands that may still be running in the dev workspace `name`.

    A marker made on this machine counts when its process still exists. A marker made on another machine always
    counts, because its process cannot be checked from here. A marker that cannot be read is skipped. A marker is
    advice for a guard, not a lock: it does not stop anything from running, a process id can be reused by another
    process after the run died, and the marker of a run that was killed stays on disk.

    Args:
        name (str): The workspace name.
        root (Path): Any checkout of the repository.

    Returns:
        list[dict]: One dict per marker, with `pid` (the process that supervises the command), `host`, `commit`
            (the snapshot the command is pinned to) and `started` (an ISO time).

    Raises:
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    directory = runs_dir(root)
    if not directory.is_dir():
        return []
    here = socket.gethostname()
    found = []
    for marker in sorted(directory.glob(f"{glob.escape(name)}.*.json")):
        try:
            data = json.loads(marker.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or (data.get("host") == here and not _alive(data.get("pid"))):
            continue
        found.append(data)
    return found


def markers(root: Path = ROOT) -> list[tuple[Path, dict | None]]:
    """
    Return every marker file in `runs_dir`, parsed, whatever workspace it names and whether or not it is still alive.

    A marker whose process id was reused by another process on this host after the original one exited reads as
    live, since nothing but the process id and host it records are checked.

    Args:
        root (Path): Any checkout of the repository.

    Returns:
        list[tuple[Path, dict | None]]: The `*.json` files by path, each with its content, or None when the file cannot
            be read as a JSON object. Nothing is created, so a repository where no run ever started gives `[]`.

    Raises:
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    directory = runs_dir(root)
    if not directory.is_dir():
        return []
    found: list[tuple[Path, dict | None]] = []
    for marker in sorted(directory.glob("*.json")):
        try:
            data = json.loads(marker.read_text())
        except (OSError, ValueError):
            data = None
        found.append((marker, data if isinstance(data, dict) else None))
    return found


def _started(data: dict) -> datetime | None:
    """Return the time a marker says its command started, UTC when it names no zone, None when it is not a time."""
    stamp = data.get("started")
    if not isinstance(stamp, str):
        return None
    try:
        then = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    return then if then.tzinfo is not None else then.replace(tzinfo=timezone.utc)


def _staleness(data: dict, here: str, moment: datetime) -> str | None:
    """Return why the readable marker `data` no longer describes a running command, None when it may."""
    if data.get("host") == here:
        return None if _alive(data.get("pid")) else f"The process {data.get('pid')!r} of this host is gone."
    then = _started(data)
    if then is None or moment - then <= timedelta(hours=FOREIGN_STALE_HOURS):
        return None
    return f"The command started on {data.get('host')!r} more than {FOREIGN_STALE_HOURS} hours ago, at {then}."


def stale_markers(root: Path = ROOT, now: datetime | None = None) -> list[tuple[Path, str]]:
    """
    Return the markers that no longer describe a running command, each with the reason.

    A marker is stale when its host is this machine and its process is gone, when its host is another machine and
    its `started` lies more than `FOREIGN_STALE_HOURS` hours before `now`, or when the file cannot be read as a JSON
    object. A leftover `*.tmp` file of a marker that was never completed is listed too. The marker of another
    machine whose `started` is not a time is left out, because its age cannot be told. Nothing is removed: the
    caller says what to run.

    A marker whose process id was reused by another process on this host after the original one exited reads as
    live, since nothing but the process id and host are checked. A killed run's marker written on another machine
    reads as live, not stale, until `FOREIGN_STALE_HOURS` hours pass, since its process cannot be checked from
    here: the marker is advice, not a lock.

    Args:
        root (Path): Any checkout of the repository.
        now (datetime | None): The time to measure ages to, the current time by default.

    Returns:
        list[tuple[Path, str]]: The stale markers by path, each with a sentence saying why.

    Raises:
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    here = socket.gethostname()
    found: list[tuple[Path, str]] = []
    for marker, data in markers(root):
        why = "The file cannot be read as a JSON object." if data is None else _staleness(data, here, moment)
        if why is not None:
            found.append((marker, why))
    directory = runs_dir(root)
    if directory.is_dir():
        found += [(path, "A marker that was never completed.") for path in directory.glob("*.tmp")]
    return sorted(found)


def _run_in_place(
    main: Path, name: str, argv: Sequence[str], announce: Callable[[str], None] | None, now: datetime | None
) -> RunResult:
    """
    Run `argv` in the dev workspace `name` where it stands, pinned to a snapshot of it taken first.

    The shared data the workspace lacks, such as an `outputs` directory the main checkout made after the workspace
    was, is linked before the snapshot, so a command that writes there writes into the main checkout. The setup
    is done inside one `registry_lock` acquisition, held only for that, so it is exclusive with a `merge`'s or a
    `discard`'s blocker check: whichever acquires the lock first completes its own check-then-act atomically, so
    either this run sees the entry already closed and refuses to start, or the closer sees the freshly placed
    marker and refuses to proceed.
    """
    with _reported("preparing the run"):
        with workspace_store.registry_lock(main):
            entry = registry.get(workspace_store.load(main), name)
            if entry is None or entry.status != "active":
                raise workspace_store.WorkspaceError(f"There is no live workspace named {name!r}.")
            tree = main / entry.path
            if not gitwt.is_linked_worktree(tree):
                raise workspace_store.WorkspaceError(f"The directory of {name!r} is missing: {tree}. Run check.")
            workspace_placement.link_shared(main, tree)
            workspace_placement.carry(main, tree, workspace_placement.PLUGINS)
            before = pin.snap(tree)
            marker = _place_marker(main, name, before)
        if announce is not None:
            announce(before)
    try:
        returncode = pin.launch(tree, before, argv).returncode
    except BaseException:
        with contextlib.suppress(OSError):
            marker.unlink(missing_ok=True)
        raise
    # A failure to record the run is raised only after the snapshot after the command was taken. When the workspace
    # also changed, that result is returned and the failure is dropped: exit 70 wins over exit 1 because it carries
    # the more useful information.
    recording: workspace_store.WorkspaceError | None = None
    try:
        with _reported("recording the run", returncode):
            try:
                with workspace_store.registry_lock(main):
                    reg = registry.touched(workspace_store.load(main), name, workspace_store.iso(now))
                    text = workspace_summary.render_auto(workspace_summary.summary(tree, entry.forked_at))
                    workspace_store.save(registry.refreshed(reg, name, text), main)
            finally:
                marker.unlink(missing_ok=True)
    except workspace_store.WorkspaceError as error:
        recording = error
    with _reported("checking whether the workspace held still", returncode):
        after = pin.snap(tree)
        changed: tuple[str, ...] = ()
        if after != before:
            names = gitwt.run_git(tree, ["diff", "--name-only", "--no-renames", "-z", before, after])
            changed = tuple(filter(None, names.split("\0")))
    if recording is not None and not changed:
        raise recording
    return RunResult(returncode, before, changed)


def run(
    target: str | None,
    argv: Sequence[str],
    *,
    commit: str | None = None,
    root: Path = ROOT,
    announce: Callable[[str], None] | None = None,
    now: datetime | None = None,
) -> RunResult:
    """
    Run `argv` pinned to the code of a workspace, of the main checkout, or of a commit.

    A dev workspace runs where it stands, pinned to a snapshot of it taken before the command, after `link_shared`
    gave it the links it lacks, with a marker in `runs_dir` for the duration. The registry lock is not held while
    the command runs. Recording the run, which sets `last_used` and refreshes the auto block of the registry
    entry, happens in the one registry write made under that lock afterward. A second snapshot after the command
    tells whether the workspace held still, which means its content is unchanged, not that its HEAD is: a command
    that only commits what the workspace held changed nothing, and an edit the command reverts is not seen.
    The main checkout and a commit run in a replay workspace, which `ensure_replay` hands over clean and holding the
    drivers of that commit alone. After the command, whatever `git status` shows there beyond what the plugins and
    `link_shared` place is reported as changed, and so is any experiment driver that differs from the commit. Any
    other file that git ignores is not seen.

    Args:
        target (str | None): `root` to run the main checkout's current state, which cannot be held still and so runs
            in a replay workspace of its snapshot, or the name of a live dev workspace. None when `commit` is given.
        argv (Sequence[str]): The command.
        commit (str | None): Run an existing commit, in its replay workspace.
        root (Path): Any checkout of the repository.
        announce (Callable[[str], None] | None): Called with the commit once it is known and before the command
            starts, so a caller can say what the command will run on.
        now (datetime | None): The time recorded as `last_used` of a dev workspace. None means the current time.

    Returns:
        RunResult: The exit code, the commit, and the paths the command changed in the workspace.

    Raises:
        WorkspaceError: When both or neither of `target` and `commit` are given, or `target` is not `root` and names
            no live workspace, or its directory is missing, or a step before the command starts fails with an
            OSError. Also when a step after the command ran fails, such as recording the run or checking whether the
            workspace held still, and then the message says that the command ran and what it returned. A failure to
            record the run is not raised when the workspace also changed, since the result reports that.
        GitError: When git fails before the command starts.
        PinError: When a file in the workspace is too large for the snapshot before the command starts.
        RegistryError: When the registry cannot be read before the command starts.
        FileNotFoundError: When the command cannot be started.
        PermissionError: When the command cannot be executed.
    """
    if (target is None) == (commit is None):
        raise workspace_store.WorkspaceError("Name exactly one of a workspace and --commit.")
    main = gitwt.main_checkout(root)
    if commit is None and target != registry.ROOT:
        return _run_in_place(main, target, argv, announce, now)
    with _reported("preparing the run"):
        sha = pin.resolve_commit(main, commit) if commit is not None else pin.snap(main)
        tree = workspace_replay.ensure_replay(sha, main)
        if announce is not None:
            announce(sha)
    returncode = pin.launch(tree, sha, argv).returncode
    with _reported("checking whether the workspace held still", returncode):
        shown = workspace_placement.unplaced_paths(tree, workspace_placement.REPLAY_PLACED)
        changed = tuple(sorted({*shown, *pin.overlay_deviations(tree, sha)}))
    return RunResult(returncode, sha, changed)
