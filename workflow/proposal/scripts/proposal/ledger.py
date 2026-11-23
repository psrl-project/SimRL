"""The ledger of proposal rounds: one directory per round under the main checkout's `outputs/proposal/`, an
append-only event file whose every line carries the hash of the line before, and the state each round is in, derived
from its events and never stored.

The chain alone detects an edited, reordered or duplicated line, a removed line that is not the last, and a last line
left without its newline. It cannot see the removal of trailing lines, since what is left is a shorter intact chain.
The sidecar `SIDECAR` beside the events holds the count and the hash of the last event, written by `append` under the
same lock. `verify` reports a file that no longer ends where the sidecar says, and a round that has no sidecar. A chain
and a sidecar recomputed together are still not detected, so the ledger guards against accidents and careless edits
and not against a determined forger. The sidecar defends against a file-level edit, not against a change made through
the API of this module. One writer per round is the rule, and `append` holds an exclusive lock on `LOCK`
while it checks and writes, so a second writer waits instead of interleaving."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from proposal.errors import ProposalError

EVENTS = "events.jsonl"
LOCK = ".events.lock"
SIDECAR = ".events.head"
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


def _read_sidecar(directory: Path) -> dict[str, Any] | None:
    """Return the sidecar's `{"count", "sha"}`, None when there is none, and an unusable marker when it is garbled."""
    path = Path(directory) / SIDECAR
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    ok = isinstance(data, dict) and set(data) == {"count", "sha"}
    return data if ok and isinstance(data["count"], int) and isinstance(data["sha"], str) else {}


def _sidecar_problems(directory: Path, events: Sequence[Mapping[str, Any]]) -> list[str]:
    """
    Return how the event file disagrees with the sidecar.

    A sidecar one event behind is what a crash between the two writes leaves, and the next `append` mends it, so it is
    not reported. That holds for the first event too, where `begin` left a sidecar of zero events. A sidecar ahead of
    the file means lines were removed, and a round with events and no sidecar has lost it.
    """
    sidecar = _read_sidecar(directory)
    if sidecar is None:
        return ["The round has no sidecar recording where its events end."] if events else []
    if not sidecar:
        return [f"The sidecar {SIDECAR} cannot be read."]
    count, sha = sidecar["count"], sidecar["sha"]
    tail = [event.get("sha") for event in events]
    if count == len(events) and (not events or tail[-1] == sha):
        return []
    if count == len(events) - 1 and (tail[count - 1] == sha if count else not sha):
        return []
    return [f"The sidecar records {count} events ending {sha[:12]!r}, and the file holds {len(events)}."]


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


def _write_sidecar(directory: Path, count: int, sha: str) -> None:
    path = Path(directory) / SIDECAR
    temporary = path.with_name(SIDECAR + ".tmp")
    temporary.write_text(json.dumps({"count": count, "sha": sha}) + "\n")
    os.replace(temporary, path)


def read(directory: Path) -> list[dict[str, Any]]:
    """
    Return the events of the round at `directory`, oldest first, or an empty list when it has none.

    Raises:
        LedgerError: When a line of the event file is not a JSON object.
    """
    return _load(directory)[0]


def verify(directory: Path) -> list[str]:
    """Return every way the event file at `directory` is not an intact chain that ends where its sidecar says."""
    events, text = _load(directory)
    return _problems(events, text) + _sidecar_problems(directory, events)


def begin(directory: Path) -> None:
    """Write the sidecar of a round that has no events yet, so even its first event is covered by it."""
    _write_sidecar(directory, 0, "")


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
        found = _problems(events, text) + _sidecar_problems(directory, events)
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
        _write_sidecar(directory, entry["seq"], entry["sha"])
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
