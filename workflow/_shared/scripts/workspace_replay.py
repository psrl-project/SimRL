"""Replay workspaces: detached checkouts of past commits, built on demand and removed by age.

A replay workspace is exactly the commit it is named after, because a result row records that commit. Its drivers
come from the commit alone. It is refreshed with the shared data and the scratch plugins of the main checkout on every
use. `ensure_replay` builds or reuses one. `gc_replays` removes the ones not run for a while, and their local trace
directory with them, leaving any that hold a result `carry` and `link_shared` do not explain, or a driver that
differs from the commit.
"""

from __future__ import annotations

import re
import shlex
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gitwt  # noqa: E402
import pin  # noqa: E402
import workspace_placement  # noqa: E402
import workspace_store  # noqa: E402
from workspace_store import ROOT  # noqa: E402

REPLAY = "replay"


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
    return workspace_store.workspaces_dir(root) / REPLAY


def is_own_replay(replays: Path, entry: Path) -> bool:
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


def _holds_changes(main: Path, tree: Path) -> bool:
    """
    Return whether `tree` holds a change that `carry` and `link_shared` do not explain, or a driver that differs
    from the commit at its HEAD.

    A directory git cannot read as a worktree holds none, and neither does a locked one, which is a build that
    was killed, whose files are all missing.
    """
    if not gitwt.is_linked_worktree(tree) or gitwt.is_locked(main, tree):
        return False
    try:
        commit = gitwt.head_of(tree)
        if commit is None:
            return False
        unexplained = workspace_placement.unplaced_changes(tree, workspace_placement.REPLAY_PLACED)
        return bool(unexplained or pin.overlay_deviations(tree, commit))
    except gitwt.GitError:
        return False


def ensure_replay(commit: str, root: Path = ROOT) -> Path:
    """
    Return a clean detached workspace of `commit`, building it when it is missing, at another commit, or left
    locked by a build that was killed.

    The registration of any other worktree is left alone, so a worktree whose directory is missing on this machine
    stays registered. The shared data is linked in and the scratch plugins of the main checkout are refreshed on
    every call. The drivers are not: the workspace holds the drivers of `commit` and no others, because a result
    row records that commit. A command only starts after the build finished and git dropped its lock, so a locked
    workspace never holds results.

    Args:
        commit (str): A commit of the repository.
        root (Path): Any checkout of the repository.

    Returns:
        Path: The workspace, `<replays_dir>/<first 12 of the sha>`.

    Raises:
        WorkspaceError: When the workspace holds changes, such as files a command wrote into it, or experiment
            drivers that differ from `commit`, which git does not show because it ignores them. It is kept so that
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
        workspace_placement.link_shared(main, tree)
        workspace_placement.carry(main, tree, workspace_placement.PLUGINS)
        drivers = pin.overlay_deviations(tree, commit)
        if drivers:
            raise workspace_store.WorkspaceError(
                f"The replay workspace {tree} holds experiment drivers that differ from the commit: "
                f"{', '.join(drivers[:5])}. It is not {commit[:12]}, and a result produced in it would be recorded "
                f"against code it did not use. It is kept so that nothing a run wrote is deleted. Remove it with "
                f"git worktree remove --force {shlex.quote(str(tree))}, never git worktree prune, and run again: "
                "it is rebuilt from the commit. Make sure no run is using it first: a replay workspace carries no run "
                "marker."
            )
        changed = workspace_placement.unplaced_changes(tree, workspace_placement.REPLAY_PLACED)
        if changed:
            raise workspace_store.WorkspaceError(
                f"The replay workspace {tree} holds changes: {', '.join(changed[:5])}. "
                "A command run in it wrote there. Write results under outputs/ or to an absolute path "
                f"outside the workspace. If it holds nothing you need, remove it with git worktree remove --force "
                f"{tree}, never git worktree prune. Make sure no run is using it first: a replay workspace carries no "
                "run marker."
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

    Only entries `ensure_replay` built are considered, see `is_own_replay`. Every other entry of the directory is
    skipped without a word. A workspace is skipped when another process holds its lock, when it was run again
    before gc held the lock, or when it holds changes that `carry` and `link_shared` do not explain or a driver that
    differs from its commit, so a result a run wrote there is kept. Other output that git ignores is not protected.
    The local trace directory of a workspace gc removes, `pin.SCRATCH_BASE` joined with its commit's twelve hex
    digits, is removed with it. No registration but the removed workspaces' own is touched.

    Args:
        older_than_days (float): The age in days of the last run, or of the build when it never ran, from which a
            workspace is removed. Zero removes every workspace that qualifies.
        root (Path): Any checkout of the repository.

    Returns:
        list[Path]: The workspaces removed.

    Raises:
        GitError: When a workspace that qualified for removal could not be removed. It names that workspace, and
            the ones after it in sorted order are not visited.
        PinError: When a workspace's trace directory could not be removed.
    """
    main = gitwt.main_checkout(root)
    replays = replays_dir(main)
    if not replays.is_dir():
        return []
    cutoff = time.time() - older_than_days * 86400
    removed = []
    for tree in sorted(replays.iterdir()):
        if not is_own_replay(replays, tree) or _last_use(replays, tree) >= cutoff:
            continue
        with gitwt.file_lock(replays / f".lock-{tree.name}", blocking=False) as held:
            if not held or _last_use(replays, tree) >= cutoff or _holds_changes(main, tree):
                continue
            gitwt.remove_worktree(main, tree)
            pin.remove_scratch(tree.name)
            (replays / f".used-{tree.name}").unlink(missing_ok=True)
            removed.append(tree)
    return removed
