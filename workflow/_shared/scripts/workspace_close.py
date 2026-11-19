"""Closing a dev workspace: merging it into its parent, or discarding it.

`merge` is the one way a dev workspace ends successfully: its branch lands in its direct parent with a merge commit
a person can revert with one command, the registry entry is closed, and the worktree, the branch and the local trace
directory it used are removed. `discard` is the other way it ends: the branch is deleted, keeping unmerged commits
reachable only through a `refs/simrl/code/` snapshot that already contains one. Every refusal changes nothing, and
neither closing changes anything without `yes`, reporting the plan instead.
"""

from __future__ import annotations

import contextlib
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gitwt  # noqa: E402
import pin  # noqa: E402
import registry  # noqa: E402
import workspace_guard  # noqa: E402
import workspace_run  # noqa: E402
import workspace_store  # noqa: E402
import workspace_summary  # noqa: E402
from workspace_store import ROOT  # noqa: E402

_SNAPSHOT_CAP = 500
"""The most commits `discard` passes to `gitwt.for_each_ref_containing` in one call."""


@dataclass(frozen=True)
class MergeResult:
    """
    What `merge` did or would do.

    Attributes:
        plan (str): The plan, computed before anything is changed.
        merged (bool): True only when the registry entry was actually closed.
        commit (str): The merge commit, or the parent's head when the child was already merged by hand. Empty when
            `merged` is False.
    """

    plan: str
    merged: bool
    commit: str = ""


def _head(tree: Path) -> str:
    """Return the commit at HEAD of `tree`, which must be a readable checkout."""
    return gitwt.run_git(tree, ["rev-parse", "HEAD"]).strip()


def _parent_state(
    main: Path, reg: registry.Registry, entry: registry.Entry
) -> tuple[registry.Entry | None, Path, str | None]:
    """
    Return the parent of the live dev workspace `entry`, its directory, and its head.

    A registry with no problems guarantees that the parent of an active entry is `registry.ROOT` or itself active,
    so the parent entry is never unknown or closed here.

    Args:
        main (Path): The main checkout of the repository.
        reg (registry.Registry): The registry `entry` belongs to, with no problems.
        entry (registry.Entry): The live dev workspace to merge.

    Returns:
        tuple[registry.Entry | None, Path, str | None]: None and the main checkout for a root parent, otherwise the
            parent entry and its directory. The head is None when it cannot be read, such as a missing directory.
    """
    if entry.parent == registry.ROOT:
        return None, main, _head(main)
    parent = registry.get(reg, entry.parent)
    parent_dir = main / parent.path
    return parent, parent_dir, gitwt.head_of(parent_dir)


def _parent_label(main: Path, parent: registry.Entry | None) -> tuple[str, str]:
    """Return the name and the checked-out branch of a merge's parent, root or a dev workspace."""
    if parent is None:
        return registry.ROOT, gitwt.run_git(main, ["branch", "--show-current"]).strip()
    return parent.name, parent.branch


def _conflict_message(name: str, branch: str, parent_name: str, paths: list[str]) -> str:
    """Return why the conflicting merge of `branch` into `parent_name` is refused, and how to resolve it by hand."""
    return (
        f"Merging {branch!r} into {parent_name!r} conflicts on {', '.join(paths)}. Resolve it by hand in a "
        f"separate session: run git merge {branch} in {parent_name!r}, resolve the conflict there, commit, "
        f"then run merge {name} again."
    )


def _plan(
    main: Path,
    reg: registry.Registry,
    entry: registry.Entry,
    parent: registry.Entry | None,
    parent_dir: Path,
    parent_head: str,
    child_head: str,
    *,
    done_by_hand: bool,
) -> str:
    """Return the plan `merge` prints, built before anything changes."""
    parent_name, parent_branch = _parent_label(main, parent)
    siblings = [child.name for child in registry.children(reg, entry.parent) if child.name != entry.name]
    trace_size = pin.scratch_size(entry.name)
    tail = (
        f"Siblings of {entry.name!r} that stay frozen: {', '.join(siblings) if siblings else 'none'}. "
        f"{trace_size} bytes of local trace data at {pin.SCRATCH_BASE / entry.name} will be removed."
    )
    if done_by_hand:
        if child_head == entry.forked_at:
            head_line = f"There is nothing to merge: {entry.name!r} has made no commit since the fork."
        else:
            head_line = f"The head of {entry.name!r} is already in {parent_name!r}, so no new merge commit is made."
        return (
            f"{head_line} Running merge {entry.name} --yes closes the record as merged into {parent_name!r} "
            f"({parent_branch!r}) with result {parent_head}. {tail}"
        )
    moved = int(gitwt.run_git(parent_dir, ["rev-list", "--count", f"{entry.forked_at}..{parent_head}"]))
    noun = "commit" if moved == 1 else "commits"
    summarized = workspace_summary.render_auto(workspace_summary.summary(main / entry.path, entry.forked_at))
    return (
        f"Merge {entry.branch!r} into {parent_name!r} ({parent_branch!r}), which moved {moved} {noun} since the "
        f"fork at {entry.forked_at[:7]}. What {entry.name!r} would bring in:\n{summarized}\n{tail}"
    )


def merge(name: str, *, yes: bool = False, root: Path = ROOT, now: datetime | None = None) -> MergeResult:
    """
    Merge the live dev workspace `name` into its direct parent, or report the plan without `yes`.

    Under the registry lock. A refusal, a found conflict, or a plan without `yes` changes nothing. With `yes`, the
    order is: the real merge (skipped when the child's head is already in its parent, merged by hand), one registry
    write that closes the entry and updates the parent's freeze and auto block, then the removal of the child's
    worktree, its branch, and its local trace directory.

    Args:
        name (str): A registered workspace, which must be active, a leaf, with its directory present, on its own
            branch, with no uncommitted change and no running command.
        yes (bool): Whether to do it. False only reports the plan.
        root (Path): Any checkout of the repository.
        now (datetime | None): The time recorded as the closing, now by default.

    Returns:
        MergeResult: The plan, whether it was done, and the resulting commit.

    Raises:
        WorkspaceError: When `name` is not a live workspace, a precondition of `workspace_guard.merge_blockers`
            fails, a conflict is found, or the merge itself fails despite a clean probe.
        RegistryError: When the registry file cannot be read, or the registry is inconsistent.
        GitError: When a git command other than the merge itself fails.
        PinError: When the local trace directory cannot be sized or removed.
    """
    main = gitwt.main_checkout(root)
    when = workspace_store.iso(now)
    with workspace_store.registry_lock(main):
        reg = workspace_store.load(main)
        if inconsistent := registry.problems(reg):
            raise workspace_store.WorkspaceError(
                f"The registry is inconsistent: {' '.join(inconsistent)} Run check and fix it first."
            )
        entry = registry.get(reg, name)
        if entry is None or entry.status != "active":
            raise workspace_store.WorkspaceError(f"There is no live workspace named {name!r} to merge.")
        child_dir = main / entry.path
        child_head = gitwt.head_of(child_dir)
        parent, parent_dir, parent_head = _parent_state(main, reg, entry)
        done_by_hand = (
            child_head is not None
            and parent_head is not None
            and (child_head == entry.forked_at or gitwt.is_ancestor(main, child_head, parent_head))
        )
        blockers = workspace_guard.merge_blockers(main, reg, entry, check_parent=not done_by_hand)
        if blockers:
            raise workspace_store.WorkspaceError(" ".join(blockers))
        parent_name, _ = _parent_label(main, parent)
        if not done_by_hand:
            conflicts = gitwt.merge_conflicts(main, parent_head, child_head)
            if conflicts:
                raise workspace_store.WorkspaceError(_conflict_message(name, entry.branch, parent_name, conflicts))
        plan = _plan(main, reg, entry, parent, parent_dir, parent_head, child_head, done_by_hand=done_by_hand)
        if not yes:
            return MergeResult(plan, False)
        if done_by_hand:
            result = parent_head
        else:
            message = f"Merge {entry.branch}: {entry.why}"
            try:
                gitwt.merge_no_ff(parent_dir, entry.branch, message)
            except gitwt.GitError as error:
                with contextlib.suppress(gitwt.GitError):
                    gitwt.abort_merge(parent_dir)
                raise workspace_store.WorkspaceError(
                    f"Merging {entry.branch!r} into {parent_name!r} failed: {error}."
                ) from error
            result = _head(parent_dir)
        reg = registry.closed(reg, name, "merged", when, result, parent_head=result)
        if parent is not None:
            reg = registry.noted(reg, parent.name, f"merged {name}: {entry.why}", when)
            summarized = workspace_summary.render_auto(workspace_summary.summary(parent_dir, parent.forked_at))
            reg = registry.refreshed(reg, parent.name, summarized)
        workspace_store.save(reg, main)
        gitwt.remove_worktree(main, child_dir)
        gitwt.delete_branch(parent_dir, entry.branch)
        pin.remove_scratch(name)
    return MergeResult(plan, True, result)


@dataclass(frozen=True)
class DiscardResult:
    """
    What `discard` did or would do.

    Attributes:
        plan (str): The plan, computed before anything is changed.
        discarded (bool): True only when the registry entry was actually closed.
        last (str): The full sha the discarded branch pointed at, taken before its removal. Empty when `discarded`
            is False.
    """

    plan: str
    discarded: bool
    last: str = ""


def _stray_worktree(main: Path, tree: Path) -> bool:
    """
    Return whether git still lists `tree` as a worktree although its directory is gone.

    `gitwt.remove_worktree` deregisters the worktree it removes along with its directory, so this never holds for a
    directory discard itself removed, whatever step after that failed: it only holds for a directory that went
    missing some other way, which discard refuses to touch.

    Args:
        main (Path): The main checkout of the repository.
        tree (Path): The directory that is missing.

    Returns:
        bool: True when git still lists a worktree at `tree`.

    Raises:
        GitError: When git cannot list the worktrees of `main`.
    """
    resolved = Path(tree).resolve()
    return any(entry.path.resolve() == resolved for entry in gitwt.list_worktrees(main))


def _branch_sha(main: Path, branch: str) -> str | None:
    """Return the full sha `branch` points at, or None when it does not exist."""
    try:
        return gitwt.run_git(main, ["rev-parse", "--verify", "--end-of-options", branch]).strip()
    except gitwt.GitError:
        return None


def _discard_blockers(main: Path, reg: registry.Registry, entry: registry.Entry, tree: Path) -> list[str]:
    """
    Return why the live dev workspace `entry` cannot be discarded now, empty when it can.

    Discarding asks less than merging: the workspace must still be a leaf with no command running in it, but it may
    hold any uncommitted change and need not be on its own branch. A missing directory blocks discard only when git
    still lists a worktree there, since that is not a state discard itself can leave: `gitwt.remove_worktree`
    deregisters the directory along with the worktree, whichever later step of a discard then fails.

    Args:
        main (Path): The main checkout of the repository.
        reg (registry.Registry): The registry `entry` belongs to.
        entry (registry.Entry): An active dev workspace.
        tree (Path): Where its directory should be.

    Returns:
        list[str]: One reason for each condition that fails, empty when `entry` can be discarded.

    Raises:
        GitError: When git cannot list the worktrees of `main`.
    """
    found = []
    if live := registry.children(reg, entry.name):
        found.append(
            f"The workspace {entry.name!r} has live children ({', '.join(child.name for child in live)}), "
            "so it is not a leaf. Merge or discard them first."
        )
    if not gitwt.is_linked_worktree(tree) and _stray_worktree(main, tree):
        found.append(f"The directory of {entry.name!r} is gone: {tree}. Run check.")
    if running := workspace_run.live_runs(entry.name, main):
        who = ", ".join(f"{run.get('pid')} on {run.get('host')}" for run in running)
        found.append(
            f"A command is running in {entry.name!r} (process {who}), so the workspace must not change under it. "
            "Wait for it to end, or run check when it was killed."
        )
    return found


def _only_commits(main: Path, parent_head: str, child_head: str) -> list[tuple[str, str]]:
    """Return the commits reachable from `child_head` but not `parent_head`, newest first, sha and subject."""
    log = gitwt.run_git(main, ["log", "-z", "--format=%H\x1f%s", f"{parent_head}..{child_head}"])
    commits = []
    for record in filter(None, log.split("\0")):
        sha, _, subject = record.partition("\x1f")
        commits.append((sha, subject))
    return commits


def _discard_plan(main: Path, reg: registry.Registry, entry: registry.Entry, tree: Path, child_head: str) -> str:
    """Return the plan `discard` prints when the workspace directory is present, built before anything changes."""
    uncommitted = gitwt.changes(tree)
    _, _, parent_head = _parent_state(main, reg, entry)
    only = _only_commits(main, parent_head or entry.forked_at, child_head)
    shas = [sha for sha, _ in only]
    capped = shas[:_SNAPSHOT_CAP]
    trace_size = pin.scratch_size(entry.name)
    lines = [
        f"{len(uncommitted)} uncommitted path(s) will be lost: {', '.join(uncommitted)}."
        if uncommitted
        else "No uncommitted changes."
    ]
    if only:
        noun = "commit" if len(only) == 1 else "commits"
        lines.append(f"{len(only)} {noun} exist only on {entry.branch!r}:")
        lines += [f"  {sha[:7]} {subject}" for sha, subject in only]
        refs = gitwt.for_each_ref_containing(main, "refs/simrl/code/", capped)
        qualifier = "At least " if len(shas) > len(capped) else ""
        lines.append(f"{qualifier}{len(refs)} code snapshot(s) under refs/simrl/code/ will keep them reachable.")
    else:
        lines.append(f"No commits exist only on {entry.branch!r}.")
    lines.append(f"{trace_size} bytes of local trace data at {pin.SCRATCH_BASE / entry.name} will be removed.")
    return "\n".join(lines)


def discard(name: str, *, yes: bool = False, root: Path = ROOT, now: datetime | None = None) -> DiscardResult:
    """
    Discard the live dev workspace `name`, or report the plan without `yes`.

    Under the registry lock. A refusal, or a plan without `yes`, changes nothing. With `yes`, the order is: the sha
    the branch points at, the removal of the worktree and of the branch (either already gone when an earlier,
    crashed call did it), the removal of the local trace directory, then one registry write that closes the entry
    and updates the parent's freeze. The registry is written last, the opposite order from `merge`, so a crash
    leaves strays that `check` names and a rerun of `discard` finishes. No `refs/simrl/*` ref is ever touched, so a
    row recorded on a snapshot of this workspace stays replayable, and any commit a snapshot still contains stays
    reachable through it.

    Args:
        name (str): A registered workspace, which must be active, a leaf, and with no running command. It may hold
            any uncommitted change and need not be on its own branch.
        yes (bool): Whether to do it. False only reports the plan.
        root (Path): Any checkout of the repository.
        now (datetime | None): The time recorded as the closing, now by default.

    Returns:
        DiscardResult: The plan, whether it was done, and the sha the branch pointed at.

    Raises:
        WorkspaceError: When `name` is not a live workspace or a precondition of `_discard_blockers` fails.
        RegistryError: When the registry file cannot be read, or the registry is inconsistent.
        GitError: When a git command fails.
        PinError: When the local trace directory cannot be sized or removed.
    """
    main = gitwt.main_checkout(root)
    when = workspace_store.iso(now)
    with workspace_store.registry_lock(main):
        reg = workspace_store.load(main)
        if inconsistent := registry.problems(reg):
            raise workspace_store.WorkspaceError(
                f"The registry is inconsistent: {' '.join(inconsistent)} Run check and fix it first."
            )
        entry = registry.get(reg, name)
        if entry is None or entry.status != "active":
            raise workspace_store.WorkspaceError(f"There is no live workspace named {name!r} to discard.")
        tree = main / entry.path
        blockers = _discard_blockers(main, reg, entry, tree)
        if blockers:
            raise workspace_store.WorkspaceError(" ".join(blockers))
        present = gitwt.is_linked_worktree(tree)
        branch_sha = _branch_sha(main, entry.branch)
        if present:
            last = gitwt.head_of(tree)
            plan = _discard_plan(main, reg, entry, tree, last)
        elif branch_sha is not None:
            last = branch_sha
            plan = (
                f"The directory of {name!r} is already gone, but its branch {entry.branch!r} is still there at "
                f"{last[:7]}. Running discard {name} --yes removes the branch and finishes closing the record."
            )
        else:
            last = entry.forked_at
            plan = (
                f"The directory and the branch of {name!r} are already gone. "
                f"Running discard {name} --yes finishes closing the record."
            )
        if not yes:
            return DiscardResult(plan, False)
        if present:
            gitwt.remove_worktree(main, tree)
        if branch_sha is not None:
            gitwt.delete_branch(main, entry.branch, force=True)
        pin.remove_scratch(name)
        reg = registry.closed(reg, name, "discarded", when, last)
        workspace_store.save(reg, main)
    return DiscardResult(plan, True, last)
