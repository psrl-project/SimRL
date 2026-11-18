"""What a workspace gets from the main checkout, and how to tell it from a change.

`carry` copies the gitignored scripts a workspace does not track yet. `link_shared` links the gitignored data every
workspace shares. `unplaced_changes` and `unplaced_paths` tell a caller which entries of `git status` neither of those
two explains.
"""

from __future__ import annotations

import filecmp
import os
import shutil
import stat
import sys
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gitwt  # noqa: E402
import pin  # noqa: E402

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


def is_placed(rel: str) -> bool:
    """Return whether `rel` is a path that `carry` or `link_shared` places, which is matched segment by segment."""
    path = PurePosixPath(rel)
    patterns = (*CARRY, *LINKS)
    return any(len(path.parts) == len(PurePosixPath(p).parts) and path.match(p) for p in patterns)


def _unplaced(tree: Path) -> list[tuple[str, list[str]]]:
    """
    Return the `git status` entries of `tree` that no run of `carry` or `link_shared` explains, parsed once.

    Args:
        tree (Path): A linked worktree.

    Returns:
        list[tuple[str, list[str]]]: One `(XY, paths)` per entry. `paths` holds the path, and for a rename the path it
            was renamed from after it. A copy lists only the path it was made at, since its source is unchanged.

    Raises:
        GitError: When git cannot read `tree` as a working tree.
    """
    fields = iter(gitwt.run_git(Path(tree), ["status", "--porcelain", "-z", "--untracked-files=all"]).split("\0"))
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
        if status == "??" and is_placed(path):
            continue
        found.append((status, paths))
    return found


def unplaced_changes(tree: Path) -> list[str]:
    """
    Return the `git status --porcelain` entries of `tree` that no run of `carry` or `link_shared` explains.

    A commit that predates the ignore rules for the carried scripts or the linked data shows what these two place
    as untracked. Only an untracked entry at a path they place is dropped, so a modified tracked file stays in the
    result even when its path matches `CARRY`, and so does any untracked file elsewhere. Every untracked file is
    listed on its own, so a result is named and not hidden in a collapsed directory.

    Args:
        tree (Path): A linked worktree.

    Returns:
        list[str]: One `XY path` entry per change, empty when `tree` holds nothing but what was placed. A rename is
            one entry, under its new path.

    Raises:
        GitError: When git cannot read `tree` as a working tree.
    """
    return [f"{status} {paths[0]}" for status, paths in _unplaced(tree)]


def unplaced_paths(tree: Path) -> list[str]:
    """
    Return the paths of the changes `unplaced_changes` lists, a renamed file under both its names.

    Args:
        tree (Path): A linked worktree.

    Returns:
        list[str]: The paths in the order of `git status`, the new path of a rename before the old one. Empty when
            `tree` holds nothing but what was placed. A file that git ignores is not shown by git and so is not here.

    Raises:
        GitError: When git cannot read `tree` as a working tree.
    """
    return [path for _, paths in _unplaced(tree) for path in paths]
