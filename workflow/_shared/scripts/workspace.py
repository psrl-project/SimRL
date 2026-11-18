"""Workspaces: the directories code runs in, and how they are made, listed, run in and removed.

A workspace is a git worktree that holds the code at one commit, the gitignored scripts of its owner, and links
to the data every workspace shares. A dev workspace has a branch and an entry in the registry and is removed only
when a person agrees. A replay workspace is detached at one commit and is removed by age.
"""

from __future__ import annotations

import argparse
import contextlib
import filecmp
import json
import os
import re
import shutil
import stat
import sys
import time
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
        changed (tuple[str, ...]): Paths that differ between the commit and the workspace after the command, empty
            when the workspace held still.
    """

    returncode: int
    commit: str
    changed: tuple[str, ...] = ()


def run(
    target: str | None,
    argv: Sequence[str],
    *,
    commit: str | None = None,
    root: Path = ROOT,
    announce: Callable[[str], None] | None = None,
) -> RunResult:
    """
    Run `argv` pinned to the code of a workspace, of the main checkout, or of a commit.

    Args:
        target (str | None): `root` to run the main checkout's current state, which cannot be held still and so runs
            in a replay workspace of its snapshot. None when `commit` is given.
        argv (Sequence[str]): The command.
        commit (str | None): Run an existing commit, in its replay workspace.
        root (Path): Any checkout of the repository.
        announce (Callable[[str], None] | None): Called with the commit once it is known and before the command
            starts, so a caller can say what the command will run on.

    Returns:
        RunResult: The exit code and the commit.

    Raises:
        WorkspaceError: When both or neither of `target` and `commit` are given, or `target` names no workspace.
        GitError: When git fails.
        FileNotFoundError: When the command cannot be started.
        PermissionError: When the command cannot be executed.
    """
    if (target is None) == (commit is None):
        raise WorkspaceError("Name exactly one of a workspace and --commit.")
    main = gitwt.main_checkout(root)
    if commit is not None:
        sha = pin.resolve_commit(main, commit)
    elif target == registry.ROOT:
        sha = pin.snap(main)
    else:
        raise WorkspaceError(f"No workspace is named {target!r}.")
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
    fork point. A failure after the worktree exists removes it again and leaves the registry as it was.

    Args:
        name (str): The new name, unused by any registered workspace, closed ones included.
        source (str): `root` for the main checkout, or the name of a live workspace without uncommitted changes.
        why (str): One line saying what this workspace is for.
        root (Path): Any checkout of the repository.
        now (datetime | None): The time to record, now by default.

    Returns:
        Created: Where it is, the commit it forked at, and warnings.

    Raises:
        WorkspaceLimit: When `max_live` workspaces are live.
        WorkspaceError: When the name, the reason or the source is not acceptable, or the registry is inconsistent.
        RegistryError: When the registry file cannot be read.
        GitError: When git fails.
    """
    main = gitwt.main_checkout(root)
    stamp = _iso(now)
    if not why or why != why.strip() or "\n" in why:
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
        if path.exists() or path.is_symlink():
            raise WorkspaceError(f"{path} already exists.")
        branch = f"ws/{name}"
        gitwt.add_worktree(main, path, forked_at, branch=branch)
        try:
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


def describe(root: Path = ROOT, now: datetime | None = None) -> list[dict]:
    """
    Return one JSON-ready row per workspace: root first, then the registered ones, then the replay workspaces.

    A dev row has `parent`, `status`, `frozen`, `why`, `note` (the last one), and for a live one whose directory is
    there also `head`, `clean`, `ahead` (commits since the fork) and `idle_days`, which is left out when `last_used`
    is not a time. A directory git cannot read gives a `problem` instead.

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
        if entry.status == "active" and gitwt.is_linked_worktree(path):
            try:
                row["head"] = _head(path)
                row["clean"] = not gitwt.changes(path)
                row["ahead"] = int(gitwt.run_git(path, ["rev-list", "--count", f"{entry.forked_at}..HEAD"]))
                if (idle := _idle_days(entry.last_used, moment)) is not None:
                    row["idle_days"] = idle
            except gitwt.GitError as error:
                row["problem"] = str(error)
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
    """Return `rows` as an aligned text table, one line per workspace under a header."""
    columns = ("name", "kind", "parent", "status", "frozen", "clean", "ahead", "idle_days", "why")

    def cell(value) -> str:
        if value is None:
            return "-"
        return ("yes" if value else "no") if isinstance(value, bool) else str(value)

    table = [columns, *[tuple(cell(row.get(column)) for column in columns) for row in rows]]
    widths = [max(len(line[i]) for line in table) for i in range(len(columns))]
    return "\n".join("  ".join(text.ljust(width) for text, width in zip(line, widths)).rstrip() for line in table)


def check(root: Path = ROOT) -> tuple[list[str], list[Path]]:
    """
    Compare the registry with git and the disk, and report. Nothing is repaired.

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
    reg = load(main)
    found = registry.problems(reg)
    listed = {entry.path.resolve(): entry for entry in gitwt.list_worktrees(main)}
    base = (main / registry.WORKSPACES_REL).resolve()
    registered = set()
    for entry in reg.entries:
        path = (main / entry.path).resolve()
        registered.add(path)
        if entry.status != "active":
            continue
        if not gitwt.is_linked_worktree(path):
            found.append(f"The directory of {entry.name!r} is missing or is not a worktree: {path}.")
            continue
        git_entry = listed.get(path)
        if git_entry is None:
            found.append(f"{entry.name!r} at {path} is not a worktree git knows.")
        elif git_entry.branch != entry.branch:
            found.append(f"{entry.name!r} has {git_entry.branch!r} checked out, the registry says {entry.branch!r}.")
        moved = gitwt.head_of(path)
        if entry.frozen_head and moved != entry.frozen_head:
            found.append(
                f"{entry.name!r} is frozen at {entry.frozen_head[:12]} but its head is {(moved or '?')[:12]}."
            )
    foreign = []
    for path in listed:
        if path == main.resolve() or path in registered:
            continue
        if path.parent == base:
            found.append(f"The worktree {path} is under the workspaces directory but not registered.")
        elif path.parent != base / REPLAY:
            foreign.append(path)
    return found, foreign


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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="Any checkout of the repository.")
    sub = parser.add_subparsers(dest="command", required=True)
    creator = sub.add_parser("new", help="Make a dev workspace and print its path.")
    creator.add_argument("name")
    creator.add_argument("--from", dest="source", required=True, help="'root' or the name of a live workspace.")
    creator.add_argument("--why", required=True, help="One line saying what it is for.")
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
    return 128 - result.returncode if result.returncode < 0 else result.returncode


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run one subcommand of the command line and return the process exit code.

    Args:
        argv (Sequence[str] | None): The arguments after the program name, with the command to run after `--`.
            None means `sys.argv[1:]`.

    Returns:
        int: The exit code of the command for `run`, where a signal `n` gives `128 + n`. It is 127 when the command
            is not found, 126 when it cannot be executed, and 1 when a workspace, the registry or git fails. `new`
            gives 3 when the limit of live workspaces is reached, `check` gives 1 when it found a problem, and the
            other commands give 0.
    """
    # The command after -- is cut off before parsing, so argparse never sees its options.
    raw = list(sys.argv[1:] if argv is None else argv)
    command: list[str] = []
    if "--" in raw:
        cut = raw.index("--")
        raw, command = raw[:cut], raw[cut + 1 :]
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
