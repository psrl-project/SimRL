"""The registry of dev workspaces: parse, render and check `WORKSPACES.md`. It never runs git.

The file is read by people and parsed strictly by tools. A `- key: value` line is data. The free text under
`### Changes relative to the parent` is a list of notes. Everything after `<!-- auto -->` belongs to the tool.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime

ROOT = "root"
RESERVED = frozenset({ROOT, "replay"})
STATUSES = ("active", "merged", "discarded")
DEFAULT_MAX_LIVE = 8
WORKSPACES_REL = "workflow/_shared/workspaces"
KEYS = (
    "parent",
    "branch",
    "path",
    "status",
    "created",
    "last_used",
    "forked_at",
    "frozen_head",
    "closed_at",
    "result",
    "why",
)
_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")
_COMMIT_PREFIX = re.compile(r"[0-9a-f]{12}")
_SHA = re.compile(r"[0-9a-f]{40}")
_FIELD = re.compile(r"- ([a-z_]+):(?: (.*))?")
_MAX_LIVE = re.compile(r"max_live: ([0-9]+)")
_NOTES = "### Changes relative to the parent"
_AUTO = "<!-- auto -->"
_HEADING = "# Workspaces"
# Every boundary that `str.splitlines` knows, and `\r`, which a default text-mode read turns into a newline.
_BREAKS = frozenset("\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")


class RegistryError(ValueError):
    """The registry text is not in the format `render` writes, or a change would break an invariant."""


@dataclass(frozen=True)
class Entry:
    """
    One dev workspace.

    Attributes:
        name (str): Unique among all registered names, closed ones included.
        parent (str): `ROOT` or the name of another entry.
        branch (str): Always `ws/<name>`.
        path (str): Always `<WORKSPACES_REL>/<name>`, relative to the main checkout.
        status (str): One of `STATUSES`.
        created (str): ISO time.
        last_used (str): ISO time of the last `run` or commit the tool saw.
        forked_at (str): Full sha of the parent's head when this entry was made.
        why (str): One line written at creation and never changed.
        frozen_head (str): The sha this entry is frozen at, empty unless it has a live child.
        closed_at (str): ISO time, empty while active.
        result (str): The merge commit or the last sha at discard, empty while active.
        notes (tuple[str, ...]): Free-text changes relative to the parent, one line each.
        auto (str): The block under `<!-- auto -->`, recomputed by the tool.
    """

    name: str
    parent: str
    branch: str
    path: str
    status: str
    created: str
    last_used: str
    forked_at: str
    why: str
    frozen_head: str = ""
    closed_at: str = ""
    result: str = ""
    notes: tuple[str, ...] = ()
    auto: str = ""


@dataclass(frozen=True)
class Registry:
    """The whole file: the limit on live workspaces and the entries in the order they were made."""

    max_live: int = DEFAULT_MAX_LIVE
    entries: tuple[Entry, ...] = ()


def is_line(value: str) -> bool:
    """
    Return whether `value` is one line that `render` writes and `parse` reads back unchanged.

    Args:
        value (str): A name, a field value or a note.

    Returns:
        bool: True when `value` holds no line break of any kind and no padding. The empty string is a line.
    """
    return not _BREAKS.intersection(value) and value == value.strip()


def _unwritable(entry: Entry) -> list[str]:
    """
    Return why `render` could not write `entry` so that `parse` reads it back equal.

    Args:
        entry (Entry): The entry to check.

    Returns:
        list[str]: One message per value that is not one unpadded line, per note that is empty, and per problem in
            the auto block. Empty when the entry can be written.
    """
    who = repr(entry.name)
    found = []
    if not entry.name or not is_line(entry.name):
        found.append(f"The name {entry.name!r} must be one non-empty line without padding.")
    for key in KEYS:
        value = getattr(entry, key)
        if not is_line(value):
            found.append(f"The {key} of {who} is {value!r}, it must be one line without padding.")
    for note in entry.notes:
        if not note or not is_line(note):
            found.append(f"A note of {who} is {note!r}, it must be one non-empty line without padding.")
    if _BREAKS.difference("\n").intersection(entry.auto):
        found.append(f"The auto block of {who} has a line break other than a newline.")
    lines = entry.auto.split("\n")
    if any(line.startswith("## ") or line == _AUTO for line in lines) or entry.auto != entry.auto.strip("\n"):
        found.append(f"The auto block of {who} would be read back as something else.")
    return found


def render(reg: Registry) -> str:
    """
    Return the text of the registry.

    Args:
        reg (Registry): The registry to write.

    Returns:
        str: The text of `WORKSPACES.md`, which `parse` reads back into an equal registry, also after a default
            text-mode read.

    Raises:
        RegistryError: When a value could not be read back, such as one with a line break in it.
    """
    unwritable = [message for entry in reg.entries for message in _unwritable(entry)]
    if unwritable:
        raise RegistryError(" ".join(unwritable))
    lines = [_HEADING, f"max_live: {reg.max_live}"]
    for entry in reg.entries:
        lines += ["", f"## {entry.name}"]
        lines += [f"- {key}: {getattr(entry, key)}".rstrip() for key in KEYS]
        lines += ["", _NOTES]
        lines += [f"- {note}" for note in entry.notes]
        lines.append(_AUTO)
        lines += entry.auto.split("\n") if entry.auto else []
    return "\n".join(lines) + "\n"


def parse(text: str) -> Registry:
    """
    Return the registry in `text`.

    Args:
        text (str): The text of `WORKSPACES.md`.

    Returns:
        Registry: The registry the text describes.

    Raises:
        RegistryError: With the line number when the text is not what `render` writes.
    """
    max_live: int | None = None
    blocks: list[dict] = []
    for number, raw in enumerate(text.split("\n"), 1):
        line = raw.rstrip()
        if line.startswith("## "):
            blocks.append({"name": line[3:].strip(), "fields": {}, "notes": [], "auto": [], "stage": "fields"})
            continue
        if not blocks:
            if not line or line == _HEADING:
                continue
            found = _MAX_LIVE.fullmatch(line)
            if found is None or max_live is not None:
                raise RegistryError(f"Line {number}: expected 'max_live: <n>' once in the header, got {line!r}.")
            max_live = int(found[1])
            continue
        block = blocks[-1]
        if block["stage"] == "auto":
            block["auto"].append(raw)
        elif not line:
            continue
        elif block["stage"] == "fields" and line == _NOTES:
            block["stage"] = "notes"
        elif block["stage"] == "fields":
            found = _FIELD.fullmatch(line)
            if found is None or found[1] not in KEYS:
                raise RegistryError(f"Line {number}: expected '- <key>: <value>' with a known key, got {line!r}.")
            if found[1] in block["fields"]:
                raise RegistryError(f"Line {number}: the key {found[1]!r} appears twice in {block['name']!r}.")
            block["fields"][found[1]] = (found[2] or "").strip()
        elif line == _AUTO:
            block["stage"] = "auto"
        elif line.startswith("- ") and line[2:].strip():
            block["notes"].append(line[2:].strip())
        else:
            raise RegistryError(f"Line {number}: expected a '- <note>' list item or {_AUTO!r}, got {line!r}.")
    if max_live is None:
        raise RegistryError("The header has no 'max_live: <n>' line.")
    return Registry(max_live=max_live, entries=tuple(_entry(block) for block in blocks))


def _entry(block: dict) -> Entry:
    missing = [key for key in KEYS if key not in block["fields"]]
    if missing or block["stage"] != "auto":
        what = f"keys {missing}" if missing else f"the {_AUTO!r} line"
        raise RegistryError(f"The entry {block['name']!r} is missing {what}.")
    return Entry(
        name=block["name"],
        notes=tuple(block["notes"]),
        auto="\n".join(block["auto"]).strip("\n"),
        **block["fields"],
    )


def name_problem(name: str) -> str | None:
    """
    Return why `name` cannot name a dev workspace.

    Args:
        name (str): The candidate name.

    Returns:
        str | None: The reason, or None when `name` is acceptable.
    """
    if name in RESERVED:
        return f"The name {name!r} is reserved."
    if _NAME.fullmatch(name) is None:
        return f"The name {name!r} must be lowercase letters, digits and hyphens, starting with a letter or digit."
    if _COMMIT_PREFIX.fullmatch(name):
        return (
            f"The name {name!r} is reserved for the replay workspaces of commits, "
            f"which are named by 12 hex digits matching {_COMMIT_PREFIX.pattern}."
        )
    return None


def get(reg: Registry, name: str) -> Entry | None:
    """
    Return the entry called `name`.

    Args:
        reg (Registry): The registry to look in.
        name (str): The name of the entry.

    Returns:
        Entry | None: The entry, or None when no entry has that name.
    """
    return next((entry for entry in reg.entries if entry.name == name), None)


def live(reg: Registry) -> list[Entry]:
    """
    Return the active entries.

    Args:
        reg (Registry): The registry to look in.

    Returns:
        list[Entry]: The entries whose status is `active`, in registry order.
    """
    return [entry for entry in reg.entries if entry.status == "active"]


def children(reg: Registry, name: str, *, live_only: bool = True) -> list[Entry]:
    """
    Return the entries whose parent is `name`.

    Args:
        reg (Registry): The registry to look in.
        name (str): The name of the parent, which may be `ROOT`.
        live_only (bool): Whether to leave out the entries that are not active.

    Returns:
        list[Entry]: The children in registry order.
    """
    return [e for e in reg.entries if e.parent == name and (e.status == "active" or not live_only)]


def is_frozen(reg: Registry, name: str) -> bool:
    """
    Return whether `name` has a live child, which freezes it.

    Args:
        reg (Registry): The registry to look in.
        name (str): The name of the entry. `ROOT` is never frozen, whatever hangs under it.

    Returns:
        bool: True when `name` is not `ROOT` and has at least one active child.
    """
    return name != ROOT and bool(children(reg, name))


def problems(reg: Registry) -> list[str]:
    """
    Return every broken invariant of `reg`.

    Args:
        reg (Registry): The registry to check.

    Returns:
        list[str]: One message per broken invariant. When it is empty, `render` accepts `reg` and `parse` reads the
            text back into an equal registry.
    """
    found = []
    if reg.max_live < 1:
        found.append(f"max_live is {reg.max_live}, it must be at least 1.")
    names = [entry.name for entry in reg.entries]
    found += [
        f"The name {name!r} is registered more than once." for name in sorted(set(names)) if names.count(name) > 1
    ]
    for entry in reg.entries:
        found += _entry_problems(reg, entry)
    return found


def _entry_problems(reg: Registry, entry: Entry) -> list[str]:
    who = repr(entry.name)
    found = [problem] if (problem := name_problem(entry.name)) else []
    found += _unwritable(entry)
    if entry.branch != f"ws/{entry.name}":
        found.append(f"The branch of {who} is {entry.branch!r}, it must be 'ws/{entry.name}'.")
    if entry.path != f"{WORKSPACES_REL}/{entry.name}":
        found.append(f"The path of {who} is {entry.path!r}, it must be '{WORKSPACES_REL}/{entry.name}'.")
    if entry.status not in STATUSES:
        found.append(f"The status of {who} is {entry.status!r}, it must be one of {list(STATUSES)}.")
    active = entry.status == "active"
    for key in ("created", "last_used", "closed_at"):
        value = getattr(entry, key)
        if value and not _is_time(value):
            found.append(f"The {key} of {who} is {value!r}, it must be an ISO time.")
    if not _SHA.fullmatch(entry.forked_at):
        found.append(f"The forked_at of {who} is {entry.forked_at!r}, it must be a full sha.")
    for key in ("frozen_head", "result"):
        value = getattr(entry, key)
        if value and not _SHA.fullmatch(value):
            found.append(f"The {key} of {who} is {value!r}, it must be empty or a full sha.")
    if not entry.why:
        found.append(f"The why of {who} is empty.")
    for key in ("created", "last_used"):
        if not getattr(entry, key):
            found.append(f"The {key} of {who} is empty.")
    if active and (entry.closed_at or entry.result):
        found.append(f"{who} is active but has closed_at or result set.")
    if not active and not (entry.closed_at and entry.result):
        found.append(f"{who} is closed but closed_at or result is empty.")
    found += _parent_problems(reg, entry)
    wants_freeze = active and bool(children(reg, entry.name))
    if wants_freeze != bool(entry.frozen_head):
        found.append(
            f"The frozen_head of {who} is {'empty' if wants_freeze else 'set'} but "
            f"it {'has' if wants_freeze else 'has no'} live children."
        )
    return found


def _parent_problems(reg: Registry, entry: Entry) -> list[str]:
    who = repr(entry.name)
    if entry.parent == ROOT:
        return []
    if entry.parent == entry.name:
        return [f"{who} is its own parent."]
    parent = get(reg, entry.parent)
    if parent is None:
        return [f"The parent {entry.parent!r} of {who} is not registered."]
    seen, cursor = {entry.name}, parent
    while cursor.parent != ROOT:
        if cursor.name in seen:
            return [f"The parent chain of {who} loops."]
        seen.add(cursor.name)
        above = get(reg, cursor.parent)
        if above is None:
            break
        cursor = above
    if entry.status == "active" and parent.status != "active":
        return [f"{who} is active under a closed parent {entry.parent!r}."]
    return []


def _is_time(value: str) -> bool:
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def _checked(reg: Registry) -> Registry:
    found = problems(reg)
    if found:
        raise RegistryError(" ".join(found))
    return reg


def _replacing(reg: Registry, name: str, **changes) -> Registry:
    if get(reg, name) is None:
        raise RegistryError(f"No workspace is registered under the name {name!r}.")
    entries = tuple(replace(e, **changes) if e.name == name else e for e in reg.entries)
    return _checked(replace(reg, entries=entries))


def adding(reg: Registry, entry: Entry) -> Registry:
    """
    Return `reg` with `entry` added, freezing its parent at `entry.forked_at` when it was not frozen yet.

    Args:
        reg (Registry): The registry to extend.
        entry (Entry): The new entry, with `frozen_head` empty.

    Returns:
        Registry: A new registry that has no problems.

    Raises:
        RegistryError: When the result would break an invariant, such as a duplicate name or a closed parent.
    """
    parent = get(reg, entry.parent)
    entries = [
        replace(e, frozen_head=entry.forked_at)
        if parent is not None and e.name == parent.name and e.status == "active" and not e.frozen_head
        else e
        for e in reg.entries
    ]
    return _checked(replace(reg, entries=(*entries, entry)))


def touched(reg: Registry, name: str, when: str) -> Registry:
    """
    Return `reg` with the `last_used` of `name` set to `when`.

    Args:
        reg (Registry): The registry to change.
        name (str): The name of the entry to touch.
        when (str): The ISO time of the use.

    Returns:
        Registry: A new registry that has no problems.

    Raises:
        RegistryError: When `name` is not registered or `when` is not an ISO time.
    """
    return _replacing(reg, name, last_used=when)


def noted(reg: Registry, name: str, text: str, when: str) -> Registry:
    """
    Return `reg` with the note `text` stamped `when` appended to `name`.

    Args:
        reg (Registry): The registry to change.
        name (str): The name of the entry to annotate.
        text (str): The note, which must be one non-empty line without padding.
        when (str): The ISO time that starts the note.

    Returns:
        Registry: A new registry that has no problems.

    Raises:
        RegistryError: When `name` is not registered, `when` is not an ISO time, or the note could not be written.
    """
    entry = get(reg, name)
    if entry is None:
        raise RegistryError(f"No workspace is registered under the name {name!r}.")
    if not _is_time(when):
        raise RegistryError(f"The time {when!r} of a note must be an ISO time.")
    return _replacing(reg, name, notes=(*entry.notes, f"{when} {text}"))


def closed(reg: Registry, name: str, status: str, when: str, result: str, *, parent_head: str = "") -> Registry:
    """
    Return `reg` with `name` closed as `status`, and its parent's freeze brought in line.

    Args:
        reg (Registry): The registry to change.
        name (str): The entry to close, which must be active and have no live child.
        status (str): `merged` or `discarded`.
        when (str): The ISO time of the closing.
        result (str): The full sha of the merge commit, or of the last commit of a discarded branch.
        parent_head (str): The head the parent now has. A parent that still has another live child is frozen at it.
            Empty leaves that child's freeze as it was.

    Returns:
        Registry: A new registry that has no problems.

    Raises:
        RegistryError: When the entry is unknown or not active, the status or time or result is invalid, or the result
            would break an invariant.
    """
    entry = get(reg, name)
    if entry is None:
        raise RegistryError(f"No workspace is registered under the name {name!r}.")
    if entry.status != "active":
        raise RegistryError(f"The workspace {name!r} is already {entry.status}.")
    if status not in ("merged", "discarded"):
        raise RegistryError(f"A workspace is closed as 'merged' or 'discarded', not {status!r}.")
    if not _is_time(when):
        raise RegistryError(f"The time {when!r} of a closing must be an ISO time.")
    changed = tuple(
        replace(e, status=status, closed_at=when, result=result, frozen_head="") if e.name == name else e
        for e in reg.entries
    )
    tentative = replace(reg, entries=changed)
    parent = get(tentative, entry.parent)
    if parent is not None and parent.status == "active":
        frozen = (parent_head or parent.frozen_head) if children(tentative, parent.name) else ""
        tentative = replace(
            tentative, entries=tuple(replace(e, frozen_head=frozen) if e.name == parent.name else e for e in changed)
        )
    return _checked(tentative)


def refreshed(reg: Registry, name: str, text: str) -> Registry:
    """
    Return `reg` with the auto block of `name` replaced by `text`.

    Args:
        reg (Registry): The registry to change.
        name (str): The name of the entry whose auto block is recomputed.
        text (str): The new block. The empty string is allowed. Lines are separated by `"\\n"` alone, and the text has
            no leading or trailing newline, no line `## x` and no line `<!-- auto -->`.

    Returns:
        Registry: A new registry that has no problems.

    Raises:
        RegistryError: When `name` is not registered or `text` could not be read back from the file.
    """
    return _replacing(reg, name, auto=text)
