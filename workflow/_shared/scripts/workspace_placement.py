"""What a workspace gets from the main checkout, and how to tell it from a change.

`carry` copies the gitignored scripts a workspace does not track yet. `link_shared` links the gitignored data every
workspace shares. `unplaced_changes` and `unplaced_paths` tell a caller which entries of `git status` neither of those
two explains. A dev workspace gets the drivers and the plugins of its parent. A replay workspace is a commit, and the
commit holds its drivers, so it gets the plugins only.
"""

from __future__ import annotations

import filecmp
import os
import shutil
import stat
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gitwt  # noqa: E402
import pin  # noqa: E402

DRIVERS = pin.OVERLAY
"""Gitignored experiment drivers. A snapshot holds them, so they are part of the identity of a commit."""
PLUGINS = (
    "workflow/analysis/experiments/probes/*.py",
    "workflow/analysis/experiments/readers/*.py",
    "workflow/analysis/experiments/figures/*.py",
    "workflow/analysis/experiments/standalone/*.py",
)
"""Gitignored scratch scripts that no snapshot holds, so they are not part of the identity of a commit."""
CARRY = (*DRIVERS, *PLUGINS)
"""Gitignored scripts a dev workspace gets from its parent."""
LINKS = ("outputs", "third_party/*", "examples/workload/*.jsonl")
"""Gitignored data every workspace links from the main checkout. Each must be ignored as a symlink."""
DEV_PLACED = (*CARRY, *LINKS)
"""What `new_dev` places in a dev workspace."""
REPLAY_PLACED = (*PLUGINS, *LINKS)
"""What `ensure_replay` places in a replay workspace. The drivers are not here, since a replay gets them from its
commit alone."""


def carry(source: Path, dest: Path, patterns: Sequence[str] = CARRY) -> list[str]:
    """
    Copy the gitignored scripts of `source` that `dest` lacks or holds in another version or with another mode.

    A file is copied only when it matches `patterns`, is a regular file and not a link, and `dest` does not track it.
    The copy keeps the mode and appears whole or not at all. A copy that fails, or is interrupted, leaves no
    staging file behind, and a staging file in `source` is never carried.

    Args:
        source (Path): The checkout the scripts come from.
        dest (Path): The checkout that gets them.
        patterns (Sequence[str]): The globs, relative to a checkout, of the scripts to copy. `CARRY` copies drivers
            and plugins, as a new dev workspace gets them. `PLUGINS` copies the plugins alone.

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
        for pattern in patterns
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


def is_placed(tree: Path, rel: str, patterns: Sequence[str] = DEV_PLACED) -> bool:
    """
    Return whether `rel` is a path that `carry` or `link_shared` places in `tree`, matched segment by segment.

    A script is placed as a regular file, so a match is enough. A link is placed as a symlink, so a path that
    matches `LINKS` counts only while it still is one in `tree`. A regular file that a command wrote there is a result.

    Args:
        tree (Path): The workspace `rel` lies in.
        rel (str): A path relative to the root of `tree`, with `/` as the separator.
        patterns (Sequence[str]): What the workspace gets, `DEV_PLACED` or `REPLAY_PLACED`.

    Returns:
        bool: Whether `rel` is placed.
    """
    scripts = [pattern for pattern in patterns if pattern not in LINKS]
    if pin.matches(rel, scripts):
        return True
    return pin.matches(rel, [pattern for pattern in patterns if pattern in LINKS]) and (Path(tree) / rel).is_symlink()


def _unplaced(tree: Path, patterns: Sequence[str]) -> list[tuple[str, list[str]]]:
    """
    Return the `git status` entries of `tree` that no run of `carry` or `link_shared` explains, parsed once.

    The status is read without the optional locks, so git does not rewrite the index of `tree` to refresh its stat
    data.

    Args:
        tree (Path): A linked worktree.
        patterns (Sequence[str]): What the workspace gets, see `is_placed`.

    Returns:
        list[tuple[str, list[str]]]: One `(XY, paths)` per entry. `paths` holds the path, and for a rename the path it
            was renamed from after it. A copy lists only the path it was made at, since its source is unchanged.

    Raises:
        GitError: When git cannot read `tree` as a working tree.
    """
    tree = Path(tree)
    fields = iter(
        gitwt.run_git(tree, ["--no-optional-locks", "status", "--porcelain", "-z", "--untracked-files=all"]).split(
            "\0"
        )
    )
    found = []
    for field in fields:
        if not field:
            continue
        status, path = field[:2], field[3:]
        paths = [path]
        if "R" in status or "C" in status:
            origin = next(fields, None)
            if "R" in status and origin:
                paths.append(origin)
        if status == "??" and is_placed(tree, path, patterns):
            continue
        found.append((status, paths))
    return found


def unplaced_changes(tree: Path, patterns: Sequence[str] = DEV_PLACED) -> list[str]:
    """
    Return the `git status --porcelain` entries of `tree` that no run of `carry` or `link_shared` explains.

    A commit that predates the ignore rules for the carried scripts or the linked data shows what these two place
    as untracked. Only an untracked entry at a path they place is dropped, so a modified tracked file stays in the
    result even when its path matches a script glob, and so does any untracked file elsewhere. A link is dropped only
    while it is a symlink. Every untracked file is listed on its own, so a result is named and not hidden in a
    collapsed directory.

    Args:
        tree (Path): A linked worktree.
        patterns (Sequence[str]): What the workspace gets. `REPLAY_PLACED` for a replay workspace, which gets no
            driver, so an untracked driver in it is a change.

    Returns:
        list[str]: One `XY path` entry per change, empty when `tree` holds nothing but what was placed. A rename is
            one entry, under its new path.

    Raises:
        GitError: When git cannot read `tree` as a working tree.
    """
    return [f"{status} {paths[0]}" for status, paths in _unplaced(tree, patterns)]


def unplaced_paths(tree: Path, patterns: Sequence[str] = DEV_PLACED) -> list[str]:
    """
    Return the paths of the changes `unplaced_changes` lists, a renamed file under both its names.

    Args:
        tree (Path): A linked worktree.
        patterns (Sequence[str]): What the workspace gets, see `unplaced_changes`.

    Returns:
        list[str]: The paths in the order of `git status`, the new path of a rename before the old one. Empty when
            `tree` holds nothing but what was placed. A file that git ignores is not shown by git and so is not here.

    Raises:
        GitError: When git cannot read `tree` as a working tree.
    """
    return [path for _, paths in _unplaced(tree, patterns) for path in paths]
