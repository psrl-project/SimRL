"""The write guard of the proposal subagent. It decides from the ledger, never from the hook's working directory,
because a subagent's `cd` does not persist between its Bash calls."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from proposal import ledger, runner
from proposal.errors import ProposalError

ALLOWED_APPENDS = (
    "workflow/_shared/lessons.md",
    "workflow/proposal/memory/lessons.md",
)
"""Repository-relative files the agent may append to in the main checkout. `tier_check` holds them to append only."""


def payload(stdin_text: str) -> dict[str, Any]:
    """
    Return the hook payload a `PreToolUse` hook received.

    Raises:
        ProposalError: When it is not a JSON object, so a guard that cannot read its input refuses.
    """
    try:
        found = json.loads(stdin_text)
    except json.JSONDecodeError as error:
        raise ProposalError(f"The hook payload is not JSON: {error}") from error
    if not isinstance(found, dict):
        raise ProposalError("The hook payload is not an object.")
    return found


def target(found: dict[str, Any]) -> Any:
    """
    Return the path a tool call asks to write, as the hook named it, or None when it named none.

    `Edit` and `Write` name it `file_path` and `NotebookEdit` names it `notebook_path`.

    Raises:
        ProposalError: When `tool_input` is not an object, or both fields are present and differ, since the guard
            cannot tell which one the tool would write.
    """
    given = found.get("tool_input")
    if given is None:
        return None
    if not isinstance(given, dict):
        raise ProposalError("The hook payload's tool_input is not an object.")
    named = [given[key] for key in ("file_path", "notebook_path") if key in given]
    if len(named) == 2 and named[0] != named[1]:
        raise ProposalError(f"The tool call names two different paths, {named[0]!r} and {named[1]!r}.")
    return named[0] if named else None


def _links_inside(main: Path, info: os.stat_result) -> int:
    """
    Return how many plain files under `main` share the device and inode of `info`, not looking inside `.git`.

    `st_nlink` only says that other hard links exist somewhere, so the links are counted by walking the checkout, never
    following a symbolic link. This mirrors `_links_inside` in `workflow/_shared/scripts/workspace/guard.py`, which
    applies the same rule to every other path, and the two must stay in step.
    """
    found = 0
    for dirpath, dirnames, filenames in os.walk(main, followlinks=False):
        dirnames[:] = [name for name in dirnames if name != ".git"]
        for name in filenames:
            try:
                entry = os.lstat(os.path.join(dirpath, name))
            except OSError:
                continue
            if entry.st_dev == info.st_dev and entry.st_ino == info.st_ino:
                found += 1
    return found


def _is_plain_append_target(main: Path, candidate: Path) -> bool:
    """
    Return whether `candidate` is one of `ALLOWED_APPENDS` in `main` and writing it changes nothing else.

    It must be that path itself, not reached through a symbolic link, and either absent or a regular file. A regular
    file with several hard links is allowed only when every link lies inside `main`, since a write through the others
    would reach a file outside the checkout.
    """
    for rel in ALLOWED_APPENDS:
        if candidate != main / rel:
            continue
        if candidate.resolve() != main.resolve() / rel or candidate.is_symlink():
            return False
        if not candidate.exists():
            return True
        if not candidate.is_file():
            return False
        info = candidate.stat()
        return info.st_nlink == 1 or _links_inside(main.resolve(), info) >= info.st_nlink
    return False


def implementing(main: Path) -> tuple[str, Path]:
    """
    Return the round being implemented and its workspace directory.

    The pointer is an index. It says which round to look at, and the round's own events say whether that round is still
    being implemented, so a stale pointer refuses rather than permits. The directory it names is not trusted either:
    the workspace its id names is looked up in the registry, and the pointer's path must be that workspace's directory.

    Args:
        main (Path): The main checkout, where the ledger and the pointer live.

    Returns:
        tuple[str, Path]: The round id, and the directory of its workspace as the registry gives it.

    Raises:
        ProposalError: When there is no usable pointer, its round cannot be read or is not intact, its round is not in
            an implementing state, or its path is not the directory of the workspace its id names.
    """
    pointed = ledger.read_pointer(main)
    if pointed is None:
        raise ProposalError(
            "No non-interactive round is being implemented, so nothing may be written. The proposal subagent runs "
            "only while a round is open."
        )
    round_id = pointed["id"]
    workspace, n = ledger.parse_id(round_id)
    directory = ledger.round_dir(main, workspace, n)
    events = ledger.read(directory)
    if not events:
        raise ProposalError(f"The round {round_id} has no events to read, so nothing may be written.")
    kind, broken = ledger.damage(directory)
    if kind != "intact":
        raise ProposalError(f"The ledger of {round_id} is {kind}, so nothing may be written: {broken}")
    state = ledger.state(events)
    if state not in ledger.IMPLEMENTING:
        raise ProposalError(f"The round {round_id} is {state}, not being implemented, so nothing may be written.")
    row = runner.dev_row(main, workspace)
    if row["status"] != "active":
        raise ProposalError(f"The workspace {workspace} is {row['status']}, so nothing may be written.")
    tree = Path(row["path"])
    if Path(pointed["path"]).resolve() != tree.resolve():
        raise ProposalError(
            f"The pointer names {pointed['path']} for {round_id}, and the workspace {workspace} is at {tree}."
        )
    return round_id, tree


def decide_write(root: Path, main: Path, path: str) -> list[str]:
    """
    Return the reasons the agent may not write `path`, empty when it may.

    Args:
        root (Path): Any checkout of the repository.
        main (Path): The main checkout, where the ledger and the pointer live.
        path (str): The path the tool was asked to write, which must be absolute since the hook gives no directory to
            resolve a relative one against.

    Returns:
        list[str]: Why not.
    """
    if not isinstance(path, str) or not path.strip():
        return ["The tool named no path to write."]
    candidate = Path(path)
    if not candidate.is_absolute():
        return [f"The path {path!r} is not absolute, and the hook gives no directory to resolve it against."]
    _, tree = implementing(main)
    if _is_plain_append_target(main, candidate):
        return []
    done = runner.workspace(root, "allows", "--cwd", str(tree), path, check=False)
    if done.returncode == 0:
        return []
    said = (done.stderr or done.stdout).strip()
    return [said or f"workspace allows refused {path} with exit {done.returncode}."]
