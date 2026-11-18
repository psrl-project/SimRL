"""Workspaces: the directories code runs in, and how they are made, listed, run in and removed.

A workspace is a git worktree that holds the code at one commit, the gitignored scripts of its owner, and links
to the data every workspace shares. A dev workspace has a branch and an entry in the registry and is removed only
when a person agrees. A replay workspace is detached at one commit and is removed by age.
"""

from __future__ import annotations

import argparse
import contextlib
import filecmp
import glob
import json
import os
import re
import shlex
import shutil
import socket
import stat
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gitwt  # noqa: E402
import pin  # noqa: E402
import registry  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
REPLAY = "replay"
CARRY = (
    "workflow/validate/experiments/*.py",
    "workflow/analysis/experiments/*.py",
    "workflow/analysis/experiments/probes/*.py",
    "workflow/analysis/experiments/readers/*.py",
    "workflow/analysis/experiments/figures/*.py",
)
"""Gitignored scripts a workspace gets from the checkout it was made from."""
LINKS = ("outputs", "third_party/*", "examples/workload/*.jsonl")
"""Gitignored data every workspace links from the main checkout. Each must be ignored as a symlink."""


class WorkspaceError(RuntimeError):
    """A workspace cannot be made, found or run."""


class WorkspaceLimit(WorkspaceError):
    """The number of live workspaces is at `max_live`, so no new one is made."""


def workspaces_dir(root: Path = ROOT) -> Path:
    """
    Return the gitignored directory of the main checkout that dev workspaces are built in.

    Args:
        root (Path): Any checkout of the repository.

    Returns:
        Path: `registry.WORKSPACES_REL` under the main checkout, the same from every checkout.

    Raises:
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    return gitwt.main_checkout(root) / registry.WORKSPACES_REL


def registry_path(root: Path = ROOT) -> Path:
    """
    Return the registry file of the main checkout, the same file from any checkout of the repository.

    Args:
        root (Path): Any checkout of the repository.

    Returns:
        Path: `WORKSPACES.md` under `workflow/_shared` of the main checkout. The file may not exist yet.

    Raises:
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    return gitwt.main_checkout(root) / "workflow" / "_shared" / "WORKSPACES.md"


def carry(source: Path, dest: Path) -> list[str]:
    """
    Copy the gitignored scripts of `source` that `dest` lacks or holds in another version or with another mode.

    A file is copied only when it matches `CARRY`, is a regular file and not a link, and `dest` does not track it.
    The copy keeps the mode and appears whole or not at all. A copy that fails, or is interrupted, leaves no
    staging file behind, and a staging file in `source` is never carried.

    Args:
        source (Path): The checkout the scripts come from.
        dest (Path): The checkout that gets them.

    Returns:
        list[str]: The relative paths copied, sorted.

    Raises:
        GitError: When git cannot list the files `dest` tracks.
        OSError: When a copy fails, such as on a full disk. Scripts copied before it stay.
    """
    source, dest = Path(source), Path(dest)
    if source.resolve() == dest.resolve():
        return []
    tracked = set(filter(None, gitwt.run_git(dest, ["ls-files", "-z"]).split("\0")))
    wanted = {
        path.relative_to(source).as_posix()
        for pattern in CARRY
        for path in source.glob(pattern)
        if path.is_file() and not path.is_symlink() and not path.name.startswith(pin.STAGED_PREFIX)
    }
    copied = []
    for rel in sorted(wanted - tracked):
        target = dest / rel
        if target.is_file() and _same(source / rel, target):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        staged = target.with_name(f"{pin.STAGED_PREFIX}{os.getpid()}-{target.name}")
        try:
            shutil.copy2(source / rel, staged)
            os.replace(staged, target)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
        copied.append(rel)
    return copied


def _same(left: Path, right: Path) -> bool:
    """Return whether two files hold the same bytes and the same permission bits."""
    if stat.S_IMODE(left.stat().st_mode) != stat.S_IMODE(right.stat().st_mode):
        return False
    return filecmp.cmp(left, right, shallow=False)


def link_shared(source: Path, tree: Path) -> list[str]:
    """
    Link the data every workspace shares from `source` into `tree`, leaving anything already there alone.

    A path that `source` tracks is never linked, since a tree of another commit gets its own copy from git.

    Args:
        source (Path): The checkout the data lives in, the main checkout.
        tree (Path): The workspace that gets the links.

    Returns:
        list[str]: The relative paths linked, sorted.

    Raises:
        GitError: When git cannot list the files `source` tracks.
    """
    source, tree = Path(source), Path(tree)
    tracked = set(filter(None, gitwt.run_git(source, ["ls-files", "-z"]).split("\0")))
    wanted = {path.relative_to(source).as_posix() for pattern in LINKS for path in source.glob(pattern)}
    linked = []
    for rel in sorted(wanted - tracked):
        link = tree / rel
        if link.exists() or link.is_symlink():
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to((source / rel).resolve())
        linked.append(rel)
    return linked


EXIT_CHANGED = 70


def replays_dir(root: Path = ROOT) -> Path:
    """
    Return the directory that replay workspaces are built in, inside `workspaces_dir`.

    Args:
        root (Path): Any checkout of the repository.

    Returns:
        Path: `REPLAY` under `workspaces_dir`, the same from every checkout. It may not exist yet.

    Raises:
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    return workspaces_dir(root) / REPLAY


def _is_own_replay(replays: Path, entry: Path) -> bool:
    """
    Return whether `entry` of the replays directory is a workspace `ensure_replay` built.

    Such a workspace is a real directory named by 12 hex digits, with the lock file `ensure_replay` leaves beside
    it. Anything else in the directory is not ours to remove.
    """
    return (
        re.fullmatch(r"[0-9a-f]{12}", entry.name) is not None
        and not entry.is_symlink()
        and entry.is_dir()
        and (replays / f".lock-{entry.name}").exists()
    )


def _is_placed(rel: str) -> bool:
    """Return whether `rel` is a path that `carry` or `link_shared` places, which is matched segment by segment."""
    path = PurePosixPath(rel)
    patterns = (*CARRY, *LINKS)
    return any(len(path.parts) == len(PurePosixPath(p).parts) and path.match(p) for p in patterns)


def _unplaced_changes(tree: Path) -> list[str]:
    """
    Return the `git status --porcelain` entries of `tree` that no run of `carry` or `link_shared` explains.

    A commit that predates the ignore rules for the carried scripts or the linked data shows what these two place
    as untracked. Only an untracked entry at a path they place is dropped, so a modified tracked file stays in the
    result even when its path matches `CARRY`, and so does any untracked file elsewhere. Every untracked file is
    listed on its own, so a result is named and not hidden in a collapsed directory.

    Args:
        tree (Path): A linked worktree.

    Returns:
        list[str]: One `XY path` entry per change, empty when `tree` holds nothing but what was placed.

    Raises:
        GitError: When git cannot read `tree` as a working tree.
    """
    fields = iter(gitwt.run_git(Path(tree), ["status", "--porcelain", "-z", "--untracked-files=all"]).split("\0"))
    found = []
    for field in fields:
        if not field:
            continue
        status, path = field[:2], field[3:]
        if "R" in status or "C" in status:
            next(fields, None)
        if status == "??" and _is_placed(path):
            continue
        found.append(f"{status} {path}")
    return found


def _holds_changes(main: Path, tree: Path) -> bool:
    """
    Return whether `tree` holds a change that `carry` and `link_shared` do not explain.

    A directory git cannot read as a worktree holds none, and neither does a locked one, which is a build that
    was killed, whose files are all missing.
    """
    if not gitwt.is_linked_worktree(tree) or gitwt.is_locked(main, tree):
        return False
    try:
        return bool(_unplaced_changes(tree))
    except gitwt.GitError:
        return False


def ensure_replay(commit: str, root: Path = ROOT) -> Path:
    """
    Return a clean detached workspace of `commit`, building it when it is missing, at another commit, or left
    locked by a build that was killed.

    The registration of any other worktree is left alone, so a worktree whose directory is missing on this machine
    stays registered. The shared data is linked in and the scratch scripts of the main checkout are refreshed on
    every call. A command only starts after the build finished and git dropped its lock, so a locked workspace
    never holds results.

    Args:
        commit (str): A commit of the repository.
        root (Path): Any checkout of the repository.

    Returns:
        Path: The workspace, `<replays_dir>/<first 12 of the sha>`.

    Raises:
        WorkspaceError: When the workspace holds changes, such as files a command wrote into it. It is kept so that
            nothing a run produced is deleted.
        GitError: When `commit` is unknown or git cannot build the workspace.
    """
    main = gitwt.main_checkout(root)
    commit = pin.resolve_commit(main, commit)
    replays = replays_dir(main)
    replays.mkdir(parents=True, exist_ok=True)
    tree = replays / commit[:12]
    with gitwt.file_lock(replays / f".lock-{commit[:12]}"):
        if (tree.exists() or tree.is_symlink()) and (gitwt.head_of(tree) != commit or gitwt.is_locked(main, tree)):
            gitwt.remove_worktree(main, tree)
        if not tree.exists():
            gitwt.add_worktree(main, tree, commit)
        link_shared(main, tree)
        carry(main, tree)
        changed = _unplaced_changes(tree)
        if changed:
            raise WorkspaceError(
                f"The replay workspace {tree} holds changes: {', '.join(changed[:5])}. "
                "A command run in it wrote there. Write results under outputs/ or to an absolute path "
                f"outside the workspace. If it holds nothing you need, remove it with git worktree remove --force "
                f"{tree}, never git worktree prune."
            )
        (replays / f".used-{commit[:12]}").touch()
    return tree


def _last_use(replays: Path, tree: Path) -> float:
    """Return when a replay workspace was last run, or when it was built if it never was."""
    marker = replays / f".used-{tree.name}"
    return (marker if marker.exists() else tree).stat().st_mtime


def gc_replays(older_than_days: float, root: Path = ROOT) -> list[Path]:
    """
    Delete replay workspaces not run for `older_than_days`. The commits stay reachable through their refs.

    Only entries `ensure_replay` built are considered, see `_is_own_replay`. Every other entry of the directory is
    skipped without a word. A workspace is skipped when another process holds its lock, when it was run again
    before gc held the lock, or when it holds changes that `carry` and `link_shared` do not explain, so a result a
    run wrote there is kept. Output that git ignores is not protected. No registration but the removed workspaces'
    own is touched.

    Args:
        older_than_days (float): The age in days of the last run, or of the build when it never ran, from which a
            workspace is removed. Zero removes every workspace that qualifies.
        root (Path): Any checkout of the repository.

    Returns:
        list[Path]: The workspaces removed.

    Raises:
        GitError: When a workspace that qualified for removal could not be removed. It names that workspace, and
            the ones after it in sorted order are not visited.
    """
    main = gitwt.main_checkout(root)
    replays = replays_dir(main)
    if not replays.is_dir():
        return []
    cutoff = time.time() - older_than_days * 86400
    removed = []
    for tree in sorted(replays.iterdir()):
        if not _is_own_replay(replays, tree) or _last_use(replays, tree) >= cutoff:
            continue
        with gitwt.file_lock(replays / f".lock-{tree.name}", blocking=False) as held:
            if not held or _last_use(replays, tree) >= cutoff or _holds_changes(main, tree):
                continue
            gitwt.remove_worktree(main, tree)
            (replays / f".used-{tree.name}").unlink(missing_ok=True)
            removed.append(tree)
    return removed


@dataclass(frozen=True)
class RunResult:
    """
    How a command ended.

    Attributes:
        returncode (int): The exit code of the command.
        commit (str): The commit the command was pinned to.
        changed (tuple[str, ...]): Paths whose content differs between the commit and the workspace after the
            command, a renamed file under both names, empty when the workspace held still. Held still means the
            content is unchanged, not that its HEAD is: a command that only commits what the workspace held leaves it
            held still. An edit that the same command reverts is not seen.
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
    return workspaces_dir(root) / ".runs"


def _place_marker(main: Path, name: str, commit: str) -> Path:
    """Write a marker saying a command runs in the workspace `name` on `commit`, and return its path."""
    directory = runs_dir(main)
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / f"{name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.json"
    staged = marker.with_name(f"{marker.name}.tmp")
    stamp = {"pid": os.getpid(), "host": socket.gethostname(), "commit": commit, "started": _iso(None)}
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
            raise WorkspaceError(f"{step.capitalize()} failed: {detail}") from error
        raise WorkspaceError(f"The command ran and exited with {returncode}, but {step} failed: {detail}") from error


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


def _run_in_place(
    main: Path, name: str, argv: Sequence[str], announce: Callable[[str], None] | None, now: datetime | None
) -> RunResult:
    """Run `argv` in the dev workspace `name` where it stands, pinned to a snapshot of it taken first."""
    with _reported("preparing the run"):
        entry = registry.get(load(main), name)
        if entry is None or entry.status != "active":
            raise WorkspaceError(f"There is no live workspace named {name!r}.")
        tree = main / entry.path
        if not gitwt.is_linked_worktree(tree):
            raise WorkspaceError(f"The directory of {name!r} is missing: {tree}. Run check.")
        before = pin.snap(tree)
        if announce is not None:
            announce(before)
        marker = _place_marker(main, name, before)
    try:
        returncode = pin.launch(tree, before, argv).returncode
    except BaseException:
        with contextlib.suppress(OSError):
            marker.unlink(missing_ok=True)
        raise
    # A failure to record the run is raised only after the snapshot after the command was taken. When the workspace
    # also changed, that result is returned and the failure is dropped: exit 70 wins over exit 1 because it carries
    # the more useful information.
    recording: WorkspaceError | None = None
    try:
        with _reported("recording the run", returncode):
            try:
                with registry_lock(main):
                    save(registry.touched(load(main), name, _iso(now)), main)
            finally:
                marker.unlink(missing_ok=True)
    except WorkspaceError as error:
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

    A dev workspace runs where it stands, pinned to a snapshot of it taken before the command, with a marker in
    `runs_dir` for the duration. The registry lock is not held while the command runs. A second snapshot after the
    command tells whether the workspace held still, which means its content is unchanged, not that its HEAD is: a
    command that only commits what the workspace held changed nothing, and an edit the command reverts is not seen.
    The main checkout and a commit run in a replay workspace.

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
        RunResult: The exit code, the commit, and for a dev workspace the paths the command changed in it.

    Raises:
        WorkspaceError: When both or neither of `target` and `commit` are given, or `target` is not `root` and names
            no live workspace, or its directory is missing, or a step before the command starts fails with an
            OSError. Also when a step after the command ran fails, such as recording the run or the snapshot after it,
            and then the message says that the command ran and what it returned. A failure to record the run is not
            raised when the workspace also changed, since the result reports that.
        GitError: When git fails before the command starts.
        PinError: When a file in the workspace is too large for the snapshot before the command starts.
        RegistryError: When the registry cannot be read before the command starts.
        FileNotFoundError: When the command cannot be started.
        PermissionError: When the command cannot be executed.
    """
    if (target is None) == (commit is None):
        raise WorkspaceError("Name exactly one of a workspace and --commit.")
    main = gitwt.main_checkout(root)
    if commit is None and target != registry.ROOT:
        return _run_in_place(main, target, argv, announce, now)
    with _reported("preparing the run"):
        sha = pin.resolve_commit(main, commit) if commit is not None else pin.snap(main)
        tree = ensure_replay(sha, main)
        if announce is not None:
            announce(sha)
    return RunResult(pin.launch(tree, sha, argv).returncode, sha)


@contextlib.contextmanager
def registry_lock(root: Path = ROOT) -> Iterator[None]:
    """
    Hold the lock that serializes changes to the registry and to what it lists.

    A caller that loads the registry, changes it and saves it must hold this lock across all three, or another
    process can save between its `load` and its `save` and that change is lost. The lock is not re-entrant, so
    `save` does not take it itself.

    Args:
        root (Path): Any checkout of the repository.

    Yields:
        None: Once the lock is held. It is released when the block ends.

    Raises:
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    path = registry_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gitwt.file_lock(path.with_name(".workspaces.lock")):
        yield


def load(root: Path = ROOT) -> registry.Registry:
    """
    Return the registry, an empty one when the file does not exist yet.

    A caller that goes on to change and save what it loaded must hold `registry_lock` from before this call until
    after `save`.

    Args:
        root (Path): Any checkout of the repository.

    Returns:
        registry.Registry: The registry in `WORKSPACES.md`.

    Raises:
        RegistryError: When the file is not valid UTF-8 or not in the format `registry.render` writes. The message
            names the file and says that `WORKSPACES.md.bak` holds the previous version.
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    path = registry_path(root)
    if not path.exists():
        return registry.Registry()
    try:
        return registry.parse(path.read_text(encoding="utf-8"))
    except (registry.RegistryError, UnicodeDecodeError) as error:
        raise registry.RegistryError(
            f"The registry {path} cannot be read: {str(error).rstrip('.')}. "
            f"The previous version, if there is one, is in {path.name}.bak."
        ) from error


def save(reg: registry.Registry, root: Path = ROOT) -> None:
    """
    Write `reg` as the registry, keeping the previous text beside it as `WORKSPACES.md.bak`.

    A caller that loaded `reg` and changed it must hold `registry_lock` from before `load` until after this call.
    `save` does not take the lock, so without it two processes that load, change and save at once both succeed and
    the one that saves last silently drops the change of the other.

    Args:
        reg (registry.Registry): The registry to write.
        root (Path): Any checkout of the repository.

    Raises:
        RegistryError: When `reg` breaks an invariant. The file is left as it was.
        UnicodeEncodeError: When a text cannot be written as UTF-8, such as a lone surrogate. Nothing is touched.
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    found = registry.problems(reg)
    if found:
        raise registry.RegistryError(" ".join(found))
    data = registry.render(reg).encode("utf-8")
    path = registry_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.copyfile(path, path.with_name(f"{path.name}.bak"))
    staged = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    staged.write_bytes(data)
    os.replace(staged, path)


@dataclass(frozen=True)
class Created:
    """
    A dev workspace that `new_dev` made.

    Attributes:
        path (Path): The workspace directory.
        forked_at (str): The head of the parent it started from.
        warnings (tuple[str, ...]): Things the caller should tell the user, such as changes of root it does not get.
    """

    path: Path
    forked_at: str
    warnings: tuple[str, ...] = ()


def _iso(now: datetime | None) -> str:
    return (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")


def _head(tree: Path) -> str:
    return gitwt.run_git(tree, ["rev-parse", "HEAD"]).strip()


def _idle_days(stamp: str, moment: datetime) -> float | None:
    """Return the days from the ISO time `stamp` to `moment`, None when `stamp` is not a time. No zone means UTC."""
    try:
        then = datetime.fromisoformat(stamp)
    except ValueError:
        return None
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return round((moment - then).total_seconds() / 86400, 2)


def _ws_branches(main: Path) -> set[str]:
    """Return the names of the local branches under `ws/`, such as `ws/alpha`."""
    refs = gitwt.run_git(main, ["for-each-ref", "--format=%(refname)", "refs/heads/ws/"]).splitlines()
    return {ref.removeprefix("refs/heads/") for ref in refs}


def _recovery(path: Path, branch: str) -> str:
    """
    Return how to clear the leftovers of a dev workspace that was never registered, or that is no longer.

    The worktree is removed with `--force` twice, because a worktree that a killed `git worktree add` left locked is
    removed by nothing less.
    """
    return (
        f"To clear it, run git worktree remove --force --force {shlex.quote(str(path))} "
        f"when a worktree is registered there, then git branch -D {branch}. Never run git worktree prune."
    )


def _fork_source(reg: registry.Registry, main: Path, source: str) -> tuple[Path, list[str]]:
    """Return the checkout a new workspace forks from and what to warn about, or raise when it cannot be forked."""
    if source == registry.ROOT:
        dirty = gitwt.changes(main)
        warnings = (
            [f"The main checkout holds {len(dirty)} uncommitted paths that the new workspace does not get."]
            if dirty
            else []
        )
        return main, warnings
    parent = registry.get(reg, source)
    if parent is None or parent.status != "active":
        raise WorkspaceError(f"There is no live workspace named {source!r} to fork from.")
    tree = main / parent.path
    if not gitwt.is_linked_worktree(tree):
        raise WorkspaceError(f"The directory of {source!r} is gone: {tree}. Run check.")
    current = gitwt.run_git(tree, ["branch", "--show-current"]).strip()
    if current != parent.branch:
        has = repr(current) if current else "no branch"
        raise WorkspaceError(
            f"The workspace {source!r} has {has} checked out but is registered on {parent.branch!r}, "
            "so a later merge into its parent would take the wrong commits. "
            f"Check out {parent.branch!r} again."
        )
    dirty = gitwt.changes(tree)
    if dirty:
        raise WorkspaceError(
            f"The workspace {source!r} holds uncommitted changes ({', '.join(dirty[:5])}), "
            "so a child would not get them. Commit or remove them first."
        )
    if parent.frozen_head and _head(tree) != parent.frozen_head:
        raise WorkspaceError(
            f"The workspace {source!r} moved from its frozen head {parent.frozen_head[:12]}. Run check."
        )
    return tree, []


def _undo_new(main: Path, path: Path, branch: str) -> None:
    """Remove the worktree and the branch of a workspace whose creation failed."""
    try:
        gitwt.remove_worktree(main, path)
    finally:
        with contextlib.suppress(gitwt.GitError):
            gitwt.run_git(main, ["branch", "-D", branch])


def new_dev(name: str, *, source: str, why: str, root: Path = ROOT, now: datetime | None = None) -> Created:
    """
    Make a dev workspace on a new branch `ws/<name>` forked from `source`, and register it.

    The new workspace gets the ignored scripts of `source` and links to the shared data. Its parent is frozen at the
    fork point. A branch `ws/<name>` or a directory that is already there is refused before anything is made, so a
    failure while making the workspace removes only what this call made and leaves the registry as it was.

    Args:
        name (str): The new name, unused by any registered workspace, closed ones included.
        source (str): `root` for the main checkout, or the name of a live workspace that is on its registered branch,
            at its frozen head if it has one, and without uncommitted changes.
        why (str): One line saying what this workspace is for.
        root (Path): Any checkout of the repository.
        now (datetime | None): The time to record, now by default.

    Returns:
        Created: Where it is, the commit it forked at, and warnings.

    Raises:
        WorkspaceLimit: When `max_live` workspaces are live.
        WorkspaceError: When the name, the reason or the source is not acceptable, the registry is inconsistent, or
            the branch or the directory of the new workspace is already there.
        RegistryError: When the registry file cannot be read.
        GitError: When git fails.
    """
    main = gitwt.main_checkout(root)
    stamp = _iso(now)
    if not why or not registry.is_line(why):
        raise WorkspaceError(f"The reason {why!r} must be one non-empty line without padding.")
    with registry_lock(main):
        reg = load(main)
        if inconsistent := registry.problems(reg):
            raise WorkspaceError(f"The registry is inconsistent: {' '.join(inconsistent)} Run check and fix it first.")
        if problem := registry.name_problem(name):
            raise WorkspaceError(problem)
        if registry.get(reg, name) is not None:
            raise WorkspaceError(f"A workspace named {name!r} is already registered, closed ones included.")
        living = registry.live(reg)
        if len(living) >= reg.max_live:
            names = ", ".join(entry.name for entry in living)
            raise WorkspaceLimit(
                f"{len(living)} workspaces are live and max_live is {reg.max_live}: {names}. "
                "Merge or discard one first."
            )
        parent_tree, warnings = _fork_source(reg, main, source)
        forked_at = _head(parent_tree)
        path = main / registry.WORKSPACES_REL / name
        branch = f"ws/{name}"
        if branch in _ws_branches(main):
            raise WorkspaceError(f"The branch {branch!r} already exists. {_recovery(path, branch)}")
        if path.exists() or path.is_symlink():
            raise WorkspaceError(f"{path} already exists. {_recovery(path, branch)}")
        try:
            gitwt.add_worktree(main, path, forked_at, branch=branch)
            link_shared(main, path)
            carry(parent_tree, path)
            entry = registry.Entry(
                name=name,
                parent=source,
                branch=branch,
                path=f"{registry.WORKSPACES_REL}/{name}",
                status="active",
                created=stamp,
                last_used=stamp,
                forked_at=forked_at,
                why=why,
            )
            save(registry.adding(reg, entry), main)
        except BaseException:
            _undo_new(main, path, branch)
            raise
    return Created(path, forked_at, tuple(warnings))


def _live_state(entry: registry.Entry, path: Path, moment: datetime) -> dict:
    """Return what `describe` says about the live workspace `entry` at `path`, or a `problem` when it cannot."""
    if not gitwt.is_linked_worktree(path):
        return {"problem": "The directory is missing or is not a worktree."}
    try:
        state = {
            "head": _head(path),
            "clean": not gitwt.changes(path),
            "ahead": int(gitwt.run_git(path, ["rev-list", "--count", f"{entry.forked_at}..HEAD"])),
        }
    except gitwt.GitError as error:
        return {"problem": str(error)}
    if (idle := _idle_days(entry.last_used, moment)) is not None:
        state["idle_days"] = idle
    return state


def describe(root: Path = ROOT, now: datetime | None = None) -> list[dict]:
    """
    Return one JSON-ready row per workspace: root first, then the registered ones, then the replay workspaces.

    A dev row has `parent`, `status`, `frozen`, `why`, `note` (the last one), and for a live one whose directory is
    there also `head`, `clean`, `ahead` (commits since the fork) and `idle_days`, which is left out when `last_used`
    is not a time. A live one whose directory is missing, or that git cannot read, has a `problem` instead.

    Args:
        root (Path): Any checkout of the repository.
        now (datetime | None): The time idleness is measured to, now by default.

    Returns:
        list[dict]: The rows.

    Raises:
        RegistryError: When the registry file cannot be read.
        GitError: When git cannot list the worktrees of `root`.
    """
    main = gitwt.main_checkout(root)
    reg = load(main)
    moment = now or datetime.now(timezone.utc)
    rows: list[dict] = [{"name": registry.ROOT, "kind": "root", "path": str(main)}]
    for entry in reg.entries:
        path = main / entry.path
        row = {
            "name": entry.name,
            "kind": "dev",
            "path": str(path),
            "parent": entry.parent,
            "status": entry.status,
            "frozen": registry.is_frozen(reg, entry.name),
            "why": entry.why,
            "note": entry.notes[-1] if entry.notes else "",
        }
        if entry.status == "active":
            row.update(_live_state(entry, path, moment))
        rows.append(row)
    replays = replays_dir(main)
    if replays.is_dir():
        rows += [
            {"name": tree.name, "kind": "replay", "path": str(tree), "head": gitwt.head_of(tree) or ""}
            for tree in sorted(replays.iterdir())
            if _is_own_replay(replays, tree)
        ]
    return rows


def format_rows(rows: list[dict]) -> str:
    """
    Return `rows` as an aligned text table, one line per workspace under a header.

    Args:
        rows (list[dict]): Rows as `describe` returns them. A column a row lacks shows as `-`.

    Returns:
        str: The table. A value of several lines is joined into one, so a problem never breaks the table.
    """
    columns = ("name", "kind", "parent", "status", "frozen", "clean", "ahead", "idle_days", "why", "problem")

    def cell(value: object) -> str:
        if value is None:
            return "-"
        return ("yes" if value else "no") if isinstance(value, bool) else " ".join(str(value).split()) or "-"

    table = [columns, *[tuple(cell(row.get(column)) for column in columns) for row in rows]]
    widths = [max(len(line[i]) for line in table) for i in range(len(columns))]
    return "\n".join("  ".join(text.ljust(width) for text, width in zip(line, widths)).rstrip() for line in table)


def _live_problems(
    main: Path, entry: registry.Entry, listed: dict[Path, gitwt.Worktree], branches: set[str]
) -> list[str]:
    """Return how the live workspace `entry` differs from what git and the disk hold."""
    found = []
    if entry.branch not in branches:
        found.append(f"The branch {entry.branch!r} of {entry.name!r} does not exist.")
    path = (main / entry.path).resolve()
    if not gitwt.is_linked_worktree(path):
        return [*found, f"The directory of {entry.name!r} is missing or is not a worktree: {path}."]
    git_entry = listed.get(path)
    if git_entry is None:
        found.append(f"{entry.name!r} at {path} is not a worktree git knows.")
    elif git_entry.branch != entry.branch:
        found.append(f"{entry.name!r} has {git_entry.branch!r} checked out, the registry says {entry.branch!r}.")
    moved = gitwt.head_of(path)
    if entry.frozen_head and moved != entry.frozen_head:
        found.append(f"{entry.name!r} is frozen at {entry.frozen_head[:12]} but its head is {(moved or '?')[:12]}.")
    return found


def _stray_problems(
    main: Path, reg: registry.Registry, listed: dict[Path, gitwt.Worktree], branches: set[str]
) -> tuple[list[str], list[Path]]:
    """Return the leftovers no registry entry owns, and the worktrees of the repository that are not workspaces."""
    base = (main / registry.WORKSPACES_REL).resolve()
    owned = {(main / entry.path).resolve() for entry in reg.entries}
    found, foreign = [], []
    for path in listed:
        if path == main.resolve() or path in owned:
            continue
        if path.parent == base:
            found.append(
                f"The worktree {path} is under the workspaces directory but not registered. "
                + _recovery(path, f"ws/{path.name}")
            )
        elif path.parent != base / REPLAY:
            foreign.append(path)
    for branch in sorted(branches - {f"ws/{entry.name}" for entry in reg.entries}):
        found.append(
            f"The branch {branch!r} belongs to no registered workspace. "
            + _recovery(base / branch.removeprefix("ws/"), branch)
        )
    return found, foreign


def check(root: Path = ROOT) -> tuple[list[str], list[Path]]:
    """
    Compare the registry with git and the disk, and report. Nothing is repaired.

    The registry lock is held while it reads, so a workspace that `new_dev` is still building is not reported.

    Args:
        root (Path): Any checkout of the repository.

    Returns:
        tuple[list[str], list[Path]]: The problems found, and the worktrees of the repository that are not
            workspaces, which are never touched.

    Raises:
        RegistryError: When the registry file cannot be read.
        GitError: When git cannot list the worktrees of `root`.
    """
    main = gitwt.main_checkout(root)
    with registry_lock(main):
        reg = load(main)
        listed = {entry.path.resolve(): entry for entry in gitwt.list_worktrees(main)}
        branches = _ws_branches(main)
        found = registry.problems(reg)
        for entry in reg.entries:
            if entry.status == "active":
                found += _live_problems(main, entry, listed, branches)
        stray, foreign = _stray_problems(main, reg, listed, branches)
    return found + stray, foreign


def note(name: str, text: str, *, root: Path = ROOT, now: datetime | None = None) -> None:
    """
    Append a stamped line to what the workspace `name` changed relative to its parent.

    Args:
        name (str): A registered workspace.
        text (str): One non-empty line without padding.
        root (Path): Any checkout of the repository.
        now (datetime | None): The time to stamp the line with, now by default.

    Raises:
        RegistryError: When `name` is not registered or `text` is not one line, or the registry file cannot be read.
        GitError: When git cannot list the worktrees of `root`.
    """
    main = gitwt.main_checkout(root)
    with registry_lock(main):
        save(registry.noted(load(main), name, text, _iso(now)), main)


def _parser() -> argparse.ArgumentParser:
    """Return the parser of the command line, one subparser per command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=ROOT, help="Any checkout of the repository.")
    sub = parser.add_subparsers(dest="command", required=True)
    creator = sub.add_parser("new", help="Make a dev workspace and print its path.")
    creator.add_argument("name")
    creator.add_argument("--from", dest="source", required=True, help="'root' or the name of a live workspace.")
    creator.add_argument(
        "--why",
        required=True,
        help="One line saying what it is for. A value that starts with '-' is given as --why=-x.",
    )
    lister = sub.add_parser("ls", help="List the workspaces.")
    lister.add_argument("--json", action="store_true")
    sub.add_parser("check", help="Compare the registry with git and the disk.")
    noter = sub.add_parser("note", help="Add a line to what a workspace changed relative to its parent.")
    noter.add_argument("name")
    noter.add_argument("text")
    runner = sub.add_parser("run", help="Run the command after -- pinned to a workspace, root, or a commit.")
    runner.add_argument("target", nargs="?", help="'root' for the main checkout's current state.")
    runner.add_argument("--commit", help="Run an existing commit instead.")
    collect = sub.add_parser("gc", help="Delete replay workspaces not run recently.")
    collect.add_argument("--older-than-days", type=float, required=True)
    return parser


def _split_command(raw: list[str]) -> tuple[list[str], list[str]]:
    """
    Cut the command of `run` off at the first `--`, so argparse never sees its options.

    Args:
        raw (list[str]): The arguments after the program name.

    Returns:
        tuple[list[str], list[str]]: The arguments for argparse, and the command. The command is empty, and `raw` is
            returned whole, for every subcommand but `run`, so a `--` there is argparse's own.
    """
    index = 0
    while index < len(raw) and raw[index].startswith("-"):
        index += 2 if raw[index] == "--root" else 1
    if raw[index : index + 1] != ["run"] or "--" not in raw[index:]:
        return raw, []
    cut = raw.index("--", index)
    return raw[:cut], raw[cut + 1 :]


def _run_command(args: argparse.Namespace, command: Sequence[str]) -> int:
    """Run `command` as the `run` subcommand asks and return its exit code, or why it could not start."""
    try:
        result = run(
            args.target,
            command,
            commit=args.commit,
            root=args.root,
            announce=lambda sha: print(f"workspace: running on {sha}", file=sys.stderr),
        )
    except FileNotFoundError as error:
        print(f"Cannot start the command: {error}.", file=sys.stderr)
        return 127
    except OSError as error:
        print(f"Cannot execute the command: {error}.", file=sys.stderr)
        return 126
    if result.changed:
        shown = ", ".join(result.changed[:5])
        more = f", and {len(result.changed) - 5} more" if len(result.changed) > 5 else ""
        print(
            f"The workspace changed while the command ran: {shown}{more}. "
            f"The results are not tied to {result.commit}. Write results under outputs/.",
            file=sys.stderr,
        )
        return EXIT_CHANGED
    return 128 - result.returncode if result.returncode < 0 else result.returncode


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run one subcommand of the command line and return the process exit code.

    Args:
        argv (Sequence[str] | None): The arguments after the program name, with the command of `run` after `--`.
            None means `sys.argv[1:]`.

    Returns:
        int: The exit code of the command for `run`, where a signal `n` gives `128 + n`. It is `EXIT_CHANGED` when the
            command changed the dev workspace it ran in, whatever the command returned, 127 when the command is not
            found, 126 when it cannot be executed, and 1 when a workspace, the registry or git fails, which for a step
            after the command ran is said in the message together with what the command returned. `new` gives 3
            when the limit of live workspaces is reached, `check` gives 1 when it found a problem, and the other
            commands give 0.
    """
    raw, command = _split_command(list(sys.argv[1:] if argv is None else argv))
    parser = _parser()
    args = parser.parse_args(raw)

    try:
        if args.command == "new":
            created = new_dev(args.name, source=args.source, why=args.why, root=args.root)
            for warning in created.warnings:
                print(f"warning: {warning}", file=sys.stderr)
            print(created.path)
            return 0
        if args.command == "ls":
            rows = describe(args.root)
            print(json.dumps(rows, indent=1) if args.json else format_rows(rows))
            return 0
        if args.command == "check":
            problems, foreign = check(args.root)
            print("\n".join(problems) if problems else "No problems.")
            print(f"{len(foreign)} other worktrees of the repository are not workspaces and were not touched.")
            return 1 if problems else 0
        if args.command == "note":
            note(args.name, args.text, root=args.root)
            return 0
        if args.command == "gc":
            for path in gc_replays(args.older_than_days, args.root):
                print(path)
            return 0
        if not command:
            parser.error("run needs a command after --.")
        return _run_command(args, command)
    except WorkspaceLimit as error:
        print(str(error), file=sys.stderr)
        return 3
    except (WorkspaceError, pin.PinError, gitwt.GitError, registry.RegistryError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
