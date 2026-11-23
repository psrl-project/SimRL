"""The ledger of proposal rounds: one directory per round under the main checkout's `outputs/proposal/`, an
append-only event file whose every line carries the hash of the line before, and the state each round is in, derived
from its events and never stored.

The chain detects an edited, removed, reordered or duplicated line, and a last line left without its newline. It does
not detect the removal of trailing lines, nor a chain recomputed as a whole, so it guards against accidents and
careless edits and not against a determined forger. One writer per round is the rule, and `append` holds an exclusive
lock on `LOCK` while it checks and writes, so a second writer waits instead of interleaving."""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from proposal.errors import ProposalError

EVENTS = "events.jsonl"
LOCK = ".events.lock"
RECORD = "record.json"
EVENT_KINDS = (
    "opened", "note", "amend", "dev_run", "implemented", "reviewed", "validated", "contracts", "judged", "analysed",
    "closed",
)
STATES = ("opened", "revising", "implemented", "reviewed", "validated", "contracts", "judged", "analysed", "closed")
RESULTS = ("merged", "discarded", "kept")
_ROUND_NAME = re.compile(r"[1-9][0-9]*", re.ASCII)
_ID = re.compile(r"^([a-z0-9][a-z0-9-]*)/([1-9][0-9]*)$")
_STATE_OF = {
    "opened": "opened", "implemented": "implemented", "validated": "validated", "judged": "judged",
    "analysed": "analysed", "closed": "closed",
}


class LedgerError(ProposalError):
    """A ledger that cannot be read, extended or trusted."""


def ledger_root(main: Path) -> Path:
    """Return the directory every round's ledger lives under, in the main checkout `main`."""
    return Path(main) / "outputs" / "proposal"


def round_dir(main: Path, workspace: str, n: int) -> Path:
    """Return the ledger directory of round `n` of `workspace`."""
    return ledger_root(main) / workspace / str(n)


def parse_id(round_id: str) -> tuple[str, int]:
    """
    Split a round id into its workspace and its number.

    Raises:
        LedgerError: When `round_id` is not `<workspace>/<n>` with `n` a positive integer.
    """
    match = _ID.fullmatch(round_id)
    if match is None:
        raise LedgerError(f"A round id is <workspace>/<n>, not {round_id!r}.")
    return match.group(1), int(match.group(2))


def rounds(main: Path, workspace: str) -> list[int]:
    """
    Return the numbers of the rounds of `workspace` that have an event file, in order.

    Only directories named by a positive integer in ASCII digits without a leading zero count, so
    `round_dir(main, workspace, n)` is always the directory a number came from.
    """
    base = ledger_root(main) / workspace
    if not base.is_dir():
        return []
    return sorted(
        int(path.name) for path in base.iterdir() if _ROUND_NAME.fullmatch(path.name) and (path / EVENTS).is_file()
    )


def all_rounds(main: Path) -> list[tuple[str, int]]:
    """Return every round in the ledger as `(workspace, n)`, ordered by workspace then number."""
    base = ledger_root(main)
    if not base.is_dir():
        return []
    return [(path.name, n) for path in sorted(base.iterdir()) if path.is_dir() for n in rounds(main, path.name)]


def _digest(entry: Mapping[str, Any]) -> str:
    body = {key: entry[key] for key in ("seq", "kind", "at", "data", "prev")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _parse(path: Path, text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise LedgerError(f"{path} line {number} is not JSON: {error}.") from error
        if not isinstance(event, dict):
            raise LedgerError(f"{path} line {number} is not a JSON object.")
        events.append(event)
    return events


def _load(directory: Path) -> tuple[list[dict[str, Any]], str]:
    path = Path(directory) / EVENTS
    text = path.read_text() if path.is_file() else ""
    return _parse(path, text), text


def _problems(events: Sequence[Mapping[str, Any]], text: str) -> list[str]:
    found: list[str] = []
    if text and not text.endswith("\n"):
        found.append("The last line of the event file does not end in a newline.")
    prev = ""
    for index, event in enumerate(events, start=1):
        if set(event) != {"seq", "kind", "at", "data", "prev", "sha"}:
            found.append(f"Event {index} does not have the fields of an event.")
            break
        if event["seq"] != index:
            found.append(f"Event {index} carries the sequence number {event['seq']}.")
        if event["prev"] != prev:
            found.append(f"Event {index} does not point at the event before it.")
        if _digest(event) != event["sha"]:
            found.append(f"Event {index} does not match its own hash.")
        prev = event["sha"]
    if events and events[0].get("kind") != "opened":
        found.append("The first event is not opened.")
    return found


def read(directory: Path) -> list[dict[str, Any]]:
    """
    Return the events of the round at `directory`, oldest first, or an empty list when it has none.

    Raises:
        LedgerError: When a line of the event file is not a JSON object.
    """
    return _load(directory)[0]


def verify(directory: Path) -> list[str]:
    """Return every way the event file at `directory` is not an intact chain starting with `opened`."""
    events, text = _load(directory)
    return _problems(events, text)


def append(directory: Path, kind: str, data: Mapping[str, Any], *, now: datetime | None = None) -> dict[str, Any]:
    """
    Append one event to the round at `directory`.

    Args:
        directory (Path): The round's ledger directory, which exists.
        kind (str): One of `EVENT_KINDS`.
        data (Mapping[str, Any]): What the event records.
        now (datetime | None): The time to stamp, the current time when None.

    Returns:
        dict: The event written.

    Raises:
        LedgerError: When `kind` is unknown, the first event would not be `opened`, `opened` would not be the first
        event, or the chain is broken.
    """
    if kind not in EVENT_KINDS:
        raise LedgerError(f"{kind!r} is not an event kind.")
    with (Path(directory) / LOCK).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        events, text = _load(directory)
        found = _problems(events, text)
        if found:
            raise LedgerError(f"The ledger at {directory} is not intact, so nothing is appended: {found}")
        if not events and kind != "opened":
            raise LedgerError("The first event of a round is opened.")
        if events and kind == "opened":
            raise LedgerError("A round that has events is open already, so opened is not appended again.")
        stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
        entry: dict[str, Any] = {
            "seq": len(events) + 1, "kind": kind, "at": stamp, "data": dict(data),
            "prev": events[-1]["sha"] if events else "",
        }
        entry["sha"] = _digest(entry)
        with (Path(directory) / EVENTS).open("a") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def state(events: Sequence[Mapping[str, Any]]) -> str:
    """Return the state the events put a round in. `note`, `amend` and `dev_run` never move it."""
    current = ""
    for event in events:
        kind = event["kind"]
        if kind == "reviewed":
            current = "reviewed" if event["data"]["verdict"] == "pass" else "revising"
        elif kind == "contracts":
            current = "contracts" if event["data"]["ok"] else "revising"
        elif kind in _STATE_OF:
            current = _STATE_OF[kind]
    return current


def last(events: Sequence[Mapping[str, Any]], kind: str) -> dict[str, Any] | None:
    """Return the latest event of `kind`, or None."""
    return next((dict(event) for event in reversed(events) if event["kind"] == kind), None)


def open_round(main: Path, workspace: str) -> int | None:
    """Return the number of the round of `workspace` that is not closed, or None."""
    for n in rounds(main, workspace):
        if state(read(round_dir(main, workspace, n))) != "closed":
            return n
    return None


def opened_at(events: Sequence[Mapping[str, Any]]) -> float:
    """Return the time the round opened, as a POSIX timestamp."""
    return datetime.fromisoformat(events[0]["at"]).timestamp()
