"""Dev workspaces: branches a person works on, made, listed, checked and annotated.

A dev workspace has a branch and an entry in the registry, forked from the main checkout or from another live
workspace at its head. `new_dev` makes one, `describe` and `format_rows` list them, `candidates` lists the active
leaves that can be merged or discarded, `check` compares the registry with git and the disk, `note` records what a
workspace changed relative to its parent, and `refresh` recomputes the auto block of one workspace or every active
one.
"""

from __future__ import annotations

import contextlib
import shlex
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gitwt  # noqa: E402
import registry  # noqa: E402
import workspace_guard  # noqa: E402
import workspace_placement  # noqa: E402
import workspace_replay  # noqa: E402
import workspace_run  # noqa: E402
import workspace_store  # noqa: E402
import workspace_summary  # noqa: E402
from workspace_replay import REPLAY  # noqa: E402
from workspace_store import ROOT  # noqa: E402


class WorkspaceLimit(workspace_store.WorkspaceError):
    """The number of live workspaces is at `max_live`, so no new one is made."""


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
    removed by nothing less. A symbolic link at `path` is removed with `rm` alone, because git resolves the link and
    would act on the directory it points to, which is another workspace.

    Args:
        path (Path): Where the workspace directory is or was.
        branch (str): The branch of the workspace, such as `ws/alpha`.

    Returns:
        str: The commands to run, quoted for a shell.
    """
    quoted = shlex.quote(str(path))
    if path.is_symlink():
        return (
            f"The path {path} is a symbolic link, and a git command that removes a worktree there would act on the "
            f"directory the link points to. To clear it, run rm {quoted}, which removes the link and nothing else, "
            f"then git branch -D {branch} when that branch is a leftover. Never run git worktree prune."
        )
    return (
        f"To clear it, run git worktree remove --force --force {quoted} "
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
        raise workspace_store.WorkspaceError(f"There is no live workspace named {source!r} to fork from.")
    if blockers := workspace_guard.fork_blockers(main, reg, parent):
        raise workspace_store.WorkspaceError(blockers[0])
    return main / parent.path, []


def _undo_new(main: Path, path: Path, branch: str) -> None:
    """Remove the worktree and the branch of a workspace whose creation failed. The caller made the branch."""
    try:
        gitwt.remove_worktree(main, path)
    finally:
        with contextlib.suppress(gitwt.GitError):
            gitwt.run_git(main, ["branch", "-D", branch])


def new_dev(name: str, *, source: str, why: str, root: Path = ROOT, now: datetime | None = None) -> Created:
    """
    Make a dev workspace on a new branch `ws/<name>` forked from `source`, and register it.

    The new workspace gets the ignored scripts of `source` and links to the shared data. Its parent is frozen at the
    fork point. A branch `ws/<name>` or a directory that is already there is refused before anything is made, and a
    branch that appears after that check is refused by git, so a failure while making the workspace removes only what
    this call made and leaves the registry as it was.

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
    stamp = workspace_store.iso(now)
    if not why or not registry.is_line(why):
        raise workspace_store.WorkspaceError(f"The reason {why!r} must be one non-empty line without padding.")
    with workspace_store.registry_lock(main):
        reg = workspace_store.load(main)
        if inconsistent := registry.problems(reg):
            raise workspace_store.WorkspaceError(
                f"The registry is inconsistent: {' '.join(inconsistent)} Run check and fix it first."
            )
        if problem := registry.name_problem(name):
            raise workspace_store.WorkspaceError(problem)
        if registry.get(reg, name) is not None:
            raise workspace_store.WorkspaceError(
                f"A workspace named {name!r} is already registered, closed ones included."
            )
        living = registry.live(reg)
        if len(living) >= reg.max_live:
            listed = _candidate_rows(main, reg, now or datetime.now(timezone.utc))
            lines = "\n".join(_candidate_line(row) for row in listed)
            raise WorkspaceLimit(
                f"{len(living)} workspaces are live and max_live is {reg.max_live}:\n{lines}\n"
                "Merge or discard one with the user's agreement (workspace.py candidates lists them), "
                "or raise max_live in WORKSPACES.md."
            )
        parent_tree, warnings = _fork_source(reg, main, source)
        forked_at = _head(parent_tree)
        path = main / registry.WORKSPACES_REL / name
        branch = f"ws/{name}"
        if branch in _ws_branches(main):
            raise workspace_store.WorkspaceError(f"The branch {branch!r} already exists. {_recovery(path, branch)}")
        if path.exists() or path.is_symlink():
            raise workspace_store.WorkspaceError(f"{path} already exists. {_recovery(path, branch)}")
        gitwt.create_branch(main, branch, forked_at)
        try:
            gitwt.add_worktree(main, path, branch, detach=False)
            workspace_placement.link_shared(main, path)
            workspace_placement.carry(parent_tree, path)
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
            text = workspace_summary.render_auto(workspace_summary.summary(path, forked_at))
            workspace_store.save(registry.refreshed(registry.adding(reg, entry), name, text), main)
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


def _verdict(reasons: list[str]) -> dict:
    """Return `reasons` as the `{"ok", "reasons"}` dict `describe` uses to say what may be done to a workspace."""
    return {"ok": not reasons, "reasons": reasons}


def _already_in_parent(main: Path, reg: registry.Registry, entry: registry.Entry, head_sha: str, ahead: int) -> bool:
    """
    Return whether `entry`, at `head_sha` and `ahead` commits past the fork, already sits inside its parent's head.

    A fresh workspace with no commit of its own answers False even though its head equals `forked_at`, which
    trivially sits in a parent that has not moved either: there is nothing to merge, so nothing is reported as
    merged.

    Args:
        main (Path): The main checkout of the repository.
        reg (registry.Registry): The registry `entry` belongs to.
        entry (registry.Entry): An active dev workspace.
        head_sha (str): The commit `entry`'s checkout has at HEAD.
        ahead (int): The commits from `entry.forked_at` to `head_sha`.

    Returns:
        bool: True when `ahead` is at least one and `head_sha` is an ancestor of the parent's head.

    Raises:
        GitError: When git cannot read the parent's head or compare the two commits.
    """
    if ahead == 0:
        return False
    parent = None if entry.parent == registry.ROOT else registry.get(reg, entry.parent)
    parent_head = _head(main) if parent is None else _head(main / parent.path)
    return gitwt.is_ancestor(main, head_sha, parent_head)


def _active_row(main: Path, reg: registry.Registry, entry: registry.Entry, path: Path, moment: datetime) -> dict:
    """Return the fields `describe` adds for the active dev workspace `entry`, or its `problem`."""
    state = _live_state(entry, path, moment)
    if "problem" in state:
        return state
    try:
        already = _already_in_parent(main, reg, entry, state["head"], state["ahead"])
        fields = {
            "summary": workspace_summary.summary(path, entry.forked_at),
            "can_fork": _verdict(workspace_guard.fork_blockers(main, reg, entry)),
            "can_merge": _verdict(workspace_guard.merge_blockers(main, reg, entry, check_parent=not already)),
            "already_in_parent": already,
        }
    except gitwt.GitError as error:
        return {**state, "problem": str(error)}
    return {**state, **fields}


def describe(root: Path = ROOT, now: datetime | None = None) -> list[dict]:
    """
    Return one JSON-ready row per workspace: root first, then the registered ones, then the replay workspaces.

    A dev row has `parent`, `status`, `frozen`, `why`, `note` (the last note), `notes` (every note, oldest first),
    and for a live one whose directory is there also `head`, `clean`, `ahead` (commits since the fork), `idle_days`
    (left out when `last_used` is not a time), `summary` (what `workspace_summary.summary` returns), `can_fork` and
    `can_merge` (each `{"ok", "reasons"}`, the cheap checks `workspace_guard` runs) and `already_in_parent` (whether
    its head already sits in its parent's head). A live one whose directory is missing, or that git cannot read,
    has a `problem` instead, and then lacks `summary`, `can_fork`, `can_merge` and `already_in_parent` too, as a
    closed row always does.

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
    reg = workspace_store.load(main)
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
            "notes": list(entry.notes),
        }
        if entry.status == "active":
            row.update(_active_row(main, reg, entry, path, moment))
        rows.append(row)
    replays = workspace_replay.replays_dir(main)
    if replays.is_dir():
        rows += [
            {"name": tree.name, "kind": "replay", "path": str(tree), "head": gitwt.head_of(tree) or ""}
            for tree in sorted(replays.iterdir())
            if workspace_replay.is_own_replay(replays, tree)
        ]
    return rows


def _candidate_rows(main: Path, reg: registry.Registry, moment: datetime) -> list[dict]:
    """Return the active leaves of `reg` whose directory git can read, most idle first."""
    found = []
    for entry in registry.live(reg):
        if registry.is_frozen(reg, entry.name):
            continue
        state = _live_state(entry, main / entry.path, moment)
        if "problem" in state:
            continue
        found.append(
            {
                "name": entry.name,
                "idle_days": state.get("idle_days"),
                "ahead": state["ahead"],
                "clean": state["clean"],
                "why": entry.why,
                "note": entry.notes[-1] if entry.notes else "",
            }
        )
    found.sort(key=lambda row: -row["idle_days"] if row["idle_days"] is not None else float("inf"))
    return found


def _candidate_line(row: dict) -> str:
    """Return one line describing the candidate `row`, as the message of `WorkspaceLimit` lists them."""
    idle = "unknown" if row["idle_days"] is None else f"{row['idle_days']:g} days"
    clean = "clean" if row["clean"] else "dirty"
    return f"{row['name']}: idle {idle}, {row['ahead']} ahead, {clean}, why: {row['why']}"


def candidates(root: Path = ROOT, now: datetime | None = None) -> list[dict]:
    """
    Return the active leaves that can be merged or discarded, most idle first.

    A workspace with a live child, and a closed one, are never candidates: the first is not a leaf, and the second
    is already gone. A leaf whose directory is missing or that git cannot read is left out too, since there is
    nothing to show about it here. Nothing is changed.

    Args:
        root (Path): Any checkout of the repository.
        now (datetime | None): The time idleness is measured to, now by default.

    Returns:
        list[dict]: One entry per candidate, each with `name`, `idle_days` (None when `last_used` is not a time),
            `ahead` (commits since the fork), `clean`, `why` and `note` (the last note, or the empty string).
            Empty when there is none.

    Raises:
        RegistryError: When the registry file cannot be read.
        GitError: When git cannot list the worktrees of `root`.
    """
    main = gitwt.main_checkout(root)
    reg = workspace_store.load(main)
    moment = now or datetime.now(timezone.utc)
    return _candidate_rows(main, reg, moment)


def _cell(value: object) -> str:
    """Return `value` as one table cell: `-` for None, `yes`/`no` for a bool, its words joined otherwise."""
    if value is None:
        return "-"
    return ("yes" if value else "no") if isinstance(value, bool) else " ".join(str(value).split()) or "-"


def _table(columns: tuple[str, ...], rows: list[dict]) -> str:
    """Return `rows` as an aligned text table under a header naming `columns`, `-` for a column a row lacks."""
    table = [columns, *[tuple(_cell(row.get(column)) for column in columns) for row in rows]]
    widths = [max(len(line[i]) for line in table) for i in range(len(columns))]
    return "\n".join("  ".join(text.ljust(width) for text, width in zip(line, widths)).rstrip() for line in table)


def format_rows(rows: list[dict]) -> str:
    """
    Return `rows` as an aligned text table, one line per workspace under a header.

    Args:
        rows (list[dict]): Rows as `describe` returns them. A column a row lacks shows as `-`.

    Returns:
        str: The table. A value of several lines is joined into one, so a problem never breaks the table.
    """
    columns = ("name", "kind", "parent", "status", "frozen", "clean", "ahead", "idle_days", "why", "problem")
    return _table(columns, rows)


def format_candidates(rows: list[dict]) -> str:
    """
    Return `rows` as an aligned text table, one line per candidate under a header.

    Args:
        rows (list[dict]): Rows as `candidates` returns them.

    Returns:
        str: The table.
    """
    return _table(("name", "idle_days", "ahead", "clean", "why", "note"), rows)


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
    """
    Return the leftovers no live registry entry owns, and the worktrees of the repository that are not workspaces.

    A closed entry owns neither its path nor its branch, since a closed workspace has neither left.
    """
    base = (main / registry.WORKSPACES_REL).resolve()
    live = [entry for entry in reg.entries if entry.status == "active"]
    owned = {(main / entry.path).resolve() for entry in live}
    found, foreign = [], []
    for path, tree in listed.items():
        if path == main.resolve() or path in owned:
            continue
        if path.parent == base:
            found.append(
                f"The worktree {tree.path} is under the workspaces directory but not registered. "
                + _recovery(tree.path, f"ws/{tree.path.name}")
            )
        elif path.parent != base / REPLAY:
            foreign.append(path)
    for branch in sorted(branches - {f"ws/{entry.name}" for entry in live}):
        found.append(
            f"The branch {branch!r} belongs to no registered workspace. "
            + _recovery(base / branch.removeprefix("ws/"), branch)
        )
    return found, foreign


def _merged_problem(main: Path, reg: registry.Registry, entry: registry.Entry) -> list[str]:
    """Return the report that the active workspace `entry` is already in its parent, empty when it is not."""
    tree = main / entry.path
    if not gitwt.is_linked_worktree(tree):
        return []
    try:
        head_sha = _head(tree)
        ahead = int(gitwt.run_git(tree, ["rev-list", "--count", f"{entry.forked_at}..HEAD"]))
        already = _already_in_parent(main, reg, entry, head_sha, ahead)
    except gitwt.GitError:
        return []
    if not already:
        return []
    return [
        f"The head of {entry.name!r} is already in {entry.parent!r}. "
        f"Run workspace.py merge {entry.name} --yes to close its record, after the user agrees."
    ]


def _stale_marker_problems(main: Path) -> list[str]:
    """Return one report per run marker that no longer describes a running command. Nothing is removed."""
    found = []
    for marker, reason in workspace_run.stale_markers(main):
        found.append(
            f"A run marker no longer describes a running command: {marker} ({reason.rstrip('.')}). "
            f"Remove it with rm {shlex.quote(str(marker))} when no command is running there."
        )
    return found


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
    with workspace_store.registry_lock(main):
        reg = workspace_store.load(main)
        listed = {entry.path.resolve(): entry for entry in gitwt.list_worktrees(main)}
        branches = _ws_branches(main)
        found = registry.problems(reg)
        for entry in reg.entries:
            if entry.status == "active":
                found += _live_problems(main, entry, listed, branches)
                found += _merged_problem(main, reg, entry)
        stray, foreign = _stray_problems(main, reg, listed, branches)
        found += _stale_marker_problems(main)
    return found + stray, foreign


def note(name: str, text: str, *, root: Path = ROOT, now: datetime | None = None) -> None:
    """
    Append a stamped line to what the workspace `name` changed relative to its parent.

    The auto block is refreshed in the same registry write when the workspace is active and its directory is a
    worktree, since only then can it be read from git. A closed workspace, or an active one whose directory is
    missing, gets the note with its auto block left as it was.

    Args:
        name (str): A registered workspace.
        text (str): One non-empty line without padding.
        root (Path): Any checkout of the repository.
        now (datetime | None): The time to stamp the line with, now by default.

    Raises:
        RegistryError: When `name` is not registered or `text` is not one line, or the registry file cannot be read.
        GitError: When git fails while refreshing the auto block.
    """
    main = gitwt.main_checkout(root)
    with workspace_store.registry_lock(main):
        reg = workspace_store.load(main)
        entry = registry.get(reg, name)
        reg = registry.noted(reg, name, text, workspace_store.iso(now))
        if entry is not None and entry.status == "active" and gitwt.is_linked_worktree(main / entry.path):
            summarized = workspace_summary.summary(main / entry.path, entry.forked_at)
            reg = registry.refreshed(reg, name, workspace_summary.render_auto(summarized))
        workspace_store.save(reg, main)


def refresh(name: str | None = None, *, root: Path = ROOT) -> list[str]:
    """
    Recompute the auto block of one workspace, or of every active one, and save the result in one registry write.

    A workspace whose directory is missing is skipped silently, since its auto block cannot be read from git. An
    unknown or closed name is refused: there is nothing to read for it, and silently skipping it like a missing
    directory would hide a typo.

    Args:
        name (str | None): The workspace to refresh, or None to refresh every active one.
        root (Path): Any checkout of the repository.

    Returns:
        list[str]: The names actually refreshed, in registry order.

    Raises:
        WorkspaceError: When `name` is given and names no active workspace.
        RegistryError: When the registry file cannot be read.
        GitError: When git fails while reading the auto block of a workspace whose directory is present.
    """
    main = gitwt.main_checkout(root)
    with workspace_store.registry_lock(main):
        reg = workspace_store.load(main)
        if name is None:
            targets = registry.live(reg)
        else:
            entry = registry.get(reg, name)
            if entry is None or entry.status != "active":
                raise workspace_store.WorkspaceError(f"There is no live workspace named {name!r} to refresh.")
            targets = [entry]
        done = []
        for entry in targets:
            tree = main / entry.path
            if not gitwt.is_linked_worktree(tree):
                continue
            text = workspace_summary.render_auto(workspace_summary.summary(tree, entry.forked_at))
            reg = registry.refreshed(reg, entry.name, text)
            done.append(entry.name)
        workspace_store.save(reg, main)
    return done
