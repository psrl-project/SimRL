"""What may be done to a dev workspace, and where an agent working in one may write.

`fork_blockers` and `merge_blockers` say, from git and the disk, why a child cannot be forked from a workspace and why
a workspace cannot be merged into its parent. `allows` says where an agent whose working directory is `cwd` may write.
All three only read: a call creates, writes and removes nothing, not even a missing directory, and takes no lock. They
answer with reasons, so an empty list means yes, and a reason is a sentence a person can act on.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gitwt  # noqa: E402
import registry  # noqa: E402
import workspace_replay  # noqa: E402
import workspace_run  # noqa: E402
import workspace_store  # noqa: E402
from workspace_store import ROOT  # noqa: E402

NAMED_FILES = 5
"""The most uncommitted files a reason names."""


def _worktree_blockers(entry: registry.Entry, tree: Path, *, wrong_branch: str, dirty: str) -> list[str]:
    """
    Return why the checkout of the live workspace `entry` cannot be used as it stands.

    A symbolic link at the path is checked first, since `gitwt.is_linked_worktree` would otherwise follow it and
    wrongly call the link a normal, present workspace. A missing directory is otherwise the only reason, since git
    cannot be asked about it. Otherwise each of the other reasons is listed on its own: another branch checked out,
    uncommitted changes, and a head that moved from the frozen head `entry` holds, which only a workspace with a
    live child has.

    Args:
        entry (registry.Entry): The workspace.
        tree (Path): Where its directory should be.
        wrong_branch (str): What a wrong branch would cause, worded to follow a comma and end a sentence once a period
            is added.
        dirty (str): What an uncommitted change would cause, worded the same way.

    Returns:
        list[str]: The reasons, empty when the checkout is usable.

    Raises:
        GitError: When git cannot read `tree` as a working tree.
    """
    name = entry.name
    if tree.is_symlink():
        return [f"The directory of {name!r} is a symlink: {tree}. Run check."]
    if not gitwt.is_linked_worktree(tree):
        return [f"The directory of {name!r} is gone: {tree}. Run check."]
    found = []
    current = gitwt.run_git(tree, ["branch", "--show-current"]).strip()
    if current != entry.branch:
        has = repr(current) if current else "no branch"
        found.append(
            f"The workspace {name!r} has {has} checked out but is registered on {entry.branch!r}, {wrong_branch}. "
            f"Check out {entry.branch!r} again."
        )
    if changed := gitwt.changes(tree):
        found.append(
            f"The workspace {name!r} holds uncommitted changes ({', '.join(changed[:NAMED_FILES])}), {dirty}. "
            "Commit or remove them first."
        )
    if entry.frozen_head and gitwt.run_git(tree, ["rev-parse", "HEAD"]).strip() != entry.frozen_head:
        found.append(f"The workspace {name!r} moved from its frozen head {entry.frozen_head[:12]}. Run check.")
    return found


def _run_blockers(main: Path, name: str) -> list[str]:
    """Return the one reason a command running in the workspace `name` gives, or nothing when none runs."""
    running = workspace_run.live_runs(name, main)
    if not running:
        return []
    who = ", ".join(f"{run.get('pid')} on {run.get('host')}" for run in running)
    return [
        f"A command is running in {name!r} (process {who}), so the workspace must not change under it. "
        "Wait for it to end, or run check when it was killed."
    ]


def fork_blockers(main: Path, reg: registry.Registry, entry: registry.Entry) -> list[str]:
    """
    Return why a child cannot be forked from the live dev workspace `entry`, empty when it can.

    A child starts at the head of its parent and gets the files of its checkout, so the parent must be where it is
    registered: its directory present, its own branch checked out, no uncommitted change, and its head at the frozen
    head when it has one. A parent that already has children passes, since several children fork from one head.

    Args:
        main (Path): The main checkout of the repository.
        reg (registry.Registry): The registry `entry` belongs to.
        entry (registry.Entry): An active dev workspace.

    Returns:
        list[str]: One reason for each condition that fails, empty when a child can be forked.

    Raises:
        GitError: When git cannot read the checkout of `entry` as a working tree.
    """
    return _worktree_blockers(
        entry,
        main / entry.path,
        wrong_branch="so a later merge into its parent would take the wrong commits",
        dirty="so a child would not get them",
    )


def _root_blockers(main: Path) -> list[str]:
    """Return why a merge into the main checkout cannot start: no branch to land on, or any uncommitted change."""
    found = []
    if not gitwt.run_git(main, ["branch", "--show-current"]).strip():
        found.append(
            "The main checkout has no branch checked out, so a merge into root has no branch to land on. "
            "Check out a branch there first."
        )
    if changed := gitwt.changes(main):
        found.append(
            f"The main checkout holds uncommitted changes ({', '.join(changed[:NAMED_FILES])}), "
            "and a merge into root needs a clean root. Commit or stash them first."
        )
    return found


def _parent_blockers(main: Path, reg: registry.Registry, entry: registry.Entry) -> list[str]:
    """Return why a merge into the parent of `entry` cannot start."""
    if entry.parent == registry.ROOT:
        return _root_blockers(main)
    parent = registry.get(reg, entry.parent)
    if parent is None or parent.status != "active":
        return [f"There is no live workspace named {entry.parent!r} for {entry.name!r} to merge into."]
    return [
        *_worktree_blockers(
            parent,
            main / parent.path,
            wrong_branch="so a merge into it would land on the wrong branch",
            dirty="so a merge into it would mix with them",
        ),
        *_run_blockers(main, parent.name),
    ]


def merge_blockers(
    main: Path, reg: registry.Registry, entry: registry.Entry, *, check_parent: bool = True
) -> list[str]:
    """
    Return why the live dev workspace `entry` cannot be merged into its parent now, empty when it can.

    The workspace must be a leaf, with its directory present, its own branch checked out, no uncommitted change
    (untracked files included) and no running command. Its parent must be able to take a merge: root needs a branch
    checked out and no uncommitted change at all, a dev workspace needs the same as a child and its head at its frozen
    head. The conflict probe is not run here.

    Args:
        main (Path): The main checkout of the repository.
        reg (registry.Registry): The registry `entry` belongs to.
        entry (registry.Entry): An active dev workspace.
        check_parent (bool): Whether to judge the parent too.

    Returns:
        list[str]: One reason for each condition that fails, those of the workspace first.

    Raises:
        GitError: When git cannot read a checkout as a working tree.
    """
    found = []
    if live := registry.children(reg, entry.name):
        found.append(
            f"The workspace {entry.name!r} has live children ({', '.join(child.name for child in live)}), "
            "so it is not a leaf. Merge or discard them first."
        )
    found += _worktree_blockers(
        entry,
        main / entry.path,
        wrong_branch="so the merge would take the wrong commits",
        dirty="so the merge would not take them",
    )
    found += _run_blockers(main, entry.name)
    if check_parent:
        found += _parent_blockers(main, reg, entry)
    return found


def _owner(main: Path, reg: registry.Registry, here: Path) -> tuple[registry.Entry, Path] | None:
    """
    Return the workspace whose directory holds `here`, with that directory resolved, or None.

    A directory counts only when it is a real linked worktree and not a symbolic link, so a link at the path of a
    workspace never lets a directory of another place count as it. `here` is compared as a path under the resolved
    directory, never as text and never the other way round, because the directory of every workspace lies inside
    root.

    Args:
        main (Path): The main checkout of the repository.
        reg (registry.Registry): The registry.
        here (Path): A resolved directory.

    Returns:
        tuple[registry.Entry, Path] | None: The entry and its resolved directory, or None when `here` is in none.
    """
    for entry in reg.entries:
        tree = main / entry.path
        if tree.is_symlink() or not gitwt.is_linked_worktree(tree):
            continue
        base = tree.resolve()
        if here.is_relative_to(base):
            return entry, base
    return None


def _links_inside(base: Path, info: os.stat_result) -> int:
    """
    Return how many regular files under the workspace directory `base` share the device and inode of `info`.

    `st_nlink > 1` only says that some other hard link to a file exists somewhere in the filesystem; there is no
    portable way to list its names. This instead walks `base` and counts the files that share `info`'s device and
    inode. The walk never follows a symbolic link, so a symlink inside the workspace, even one that points at
    `info`'s file or at a directory outside the workspace, is neither counted nor descended into: only a hard link
    that is itself a plain file inside `base` counts.

    Args:
        base (Path): The resolved directory of the workspace.
        info (os.stat_result): The stat of the hard-linked file in question.

    Returns:
        int: The number of regular files under `base` that share `info`'s device and inode, the file itself
            included when it lies under `base`.
    """
    found = 0
    for dirpath, _dirnames, filenames in os.walk(base, followlinks=False):
        for name in filenames:
            try:
                entry = os.lstat(os.path.join(dirpath, name))
            except OSError:
                continue
            if entry.st_dev == info.st_dev and entry.st_ino == info.st_ino:
                found += 1
    return found


def _unowned(main: Path, here: Path) -> str:
    """Return why a directory in no dev workspace allows nothing, saying whether it is in a replay or in root."""
    if here.is_relative_to(workspace_replay.replays_dir(main).resolve()):
        return f"The directory {here} is in a replay workspace, where no agent writes. Work in a dev workspace."
    if here.is_relative_to(main.resolve()) and not here.is_relative_to(workspace_store.workspaces_dir(main).resolve()):
        return f"The directory {here} is in the main checkout, root, where no agent writes. Work in a dev workspace."
    return f"The directory {here} is in no live dev workspace."


def allows(cwd: Path, paths: Sequence[str | Path], root: Path = ROOT) -> list[str]:
    """
    Return the reasons an agent working in `cwd` may not write `paths`, empty when it may.

    `cwd` must be given as an absolute path. An empty string or a relative path is refused before git or the
    registry is touched, since judging it against this process's own directory would answer for the wrong agent.
    The agent may write when `cwd` lies in an active dev workspace that is a leaf and has no running command, and
    each path resolves, every symbolic link followed, to a place inside that workspace's directory, but not the
    workspace's directory itself. A path that does not exist yet is judged by its deepest existing ancestor. So a
    write through the `outputs` link, which resolves into the main checkout, is refused, and so is anything at or
    under `<workspace>/.git`. A path must also stay inside the workspace when its `..` segments are read as plain
    text before any symbolic link in it is followed, so a lexical escape through a shallow in-workspace symlink is
    refused even though the same path resolves inside the workspace once the link is followed. A path that resolves
    to an existing regular file with more than one hard link is refused when any of those links lies outside the
    workspace, since a write there would also change the other file outside the workspace that shares its inode, but
    is allowed when every link to that file lies inside the workspace too, since a write then only changes files
    already inside it. An empty path, or one that holds only whitespace, is refused without being resolved.
    `cwd` is resolved too, so a link into a workspace counts as that workspace, and a link from a workspace into
    root counts as root. A relative path is relative to `cwd`. A path that cannot be resolved, such as one through
    a symbolic link loop, is refused. Nothing is created, written or removed, and the registry is read without its
    lock.

    Args:
        cwd (Path): The working directory of the agent, given as an absolute path.
        paths (Sequence[str | Path]): What it wants to write.
        root (Path): Any checkout of the repository.

    Returns:
        list[str]: Why not. When `cwd` is not absolute, or the directory or the workspace is the reason, that is
            all, since no path is then allowed. Otherwise one reason per refused path, each naming the path as it
            was given.

    Raises:
        RegistryError: When the registry file cannot be read.
        GitError: When git cannot list the worktrees of `root`.
    """
    if not Path(cwd).is_absolute():
        return [f"The directory {cwd!r} must be given as an absolute path."]
    main = gitwt.main_checkout(root)
    try:
        here = Path(cwd).resolve()
    except (OSError, RuntimeError, ValueError) as error:
        return [f"The directory {cwd} cannot be resolved: {str(error).rstrip('.')}."]
    reg = workspace_store.load(main)
    owner = _owner(main, reg, here)
    if owner is None:
        return [_unowned(main, here)]
    entry, base = owner
    if entry.status != "active":
        return [f"The workspace {entry.name!r} is {entry.status}, so nothing in it is written."]
    found = []
    if live := registry.children(reg, entry.name):
        found.append(
            f"The workspace {entry.name!r} has live children ({', '.join(child.name for child in live)}), "
            "so it is frozen and nothing in it is written."
        )
    found += _run_blockers(main, entry.name)
    if found:
        return found
    for given in paths:
        if str(given).strip() == "":
            found.append("An empty path is not a write target.")
            continue
        try:
            target = (here / given).resolve()
        except (OSError, RuntimeError, ValueError) as error:
            found.append(f"The path {given} cannot be resolved: {str(error).rstrip('.')}.")
            continue
        lexical = Path(os.path.normpath(str(here / given)))
        if not target.is_relative_to(base):
            found.append(f"The path {given} resolves to {target}, outside the workspace {entry.name!r} at {base}.")
        elif target.relative_to(base).parts[:1] == (".git",):
            found.append(f"The path {given} is the git link of the workspace {entry.name!r} or lies under it.")
        elif target == base:
            found.append(f"The path {given} resolves to the workspace {entry.name!r} itself, not a file in it.")
        elif not lexical.is_relative_to(base):
            found.append(
                f"The path {given} resolves to {target} once every symbolic link is followed, but reading its "
                f"'..' segments as plain text first lands at {lexical}, outside the workspace {entry.name!r} "
                f"at {base}."
            )
        elif lexical.relative_to(base).parts[:1] == (".git",):
            found.append(f"The path {given} is the git link of the workspace {entry.name!r} or lies under it.")
        elif target.is_file() and (info := os.stat(target)).st_nlink > 1 and _links_inside(base, info) < info.st_nlink:
            found.append(
                f"The path {given} is a hard link to {target}, so writing it would also change another file "
                f"outside the workspace {entry.name!r} that shares its inode."
            )
    return found
