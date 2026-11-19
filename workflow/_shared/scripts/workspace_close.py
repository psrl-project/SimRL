"""Closing a dev workspace: merging it into its parent.

`merge` is the one way a dev workspace ends successfully: its branch lands in its direct parent with a merge commit
a person can revert with one command, the registry entry is closed, and the worktree, the branch and the local trace
directory it used are removed. Every refusal changes nothing, and `merge` without `yes` only reports the plan.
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
import workspace_store  # noqa: E402
import workspace_summary  # noqa: E402
from workspace_store import ROOT  # noqa: E402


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
