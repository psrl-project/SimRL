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
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from proposal.errors import ProposalError

EVENTS = "events.jsonl"
LOCK = ".events.lock"
SIDECAR = ".events.head"
DEV_LOCK = ".dev.lock"
"""Held by one `dev` invocation from its budget check to its append, so two cannot both spend the last run."""
POINTER = ".implementing"
"""Names the one non-interactive round being implemented, so a write guard reads one file instead of every round."""
IMPLEMENTING = ("opened", "revising")
"""The states in which a proposal subagent is writing code."""
_POINTER_KEYS = {"id", "workspace", "path"}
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


def pointer_path(main: Path) -> Path:
    """Return the file naming the non-interactive round being implemented in `main`."""
    return ledger_root(main) / POINTER


def write_pointer(main: Path, round_id: str, workspace: str, path: str | Path) -> None:
    """
    Name `round_id` as the round being implemented, replacing the pointer whole or not at all.

    It is an index for a write guard, never the authority on the round's state.
    """
    target = pointer_path(main)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(POINTER + ".tmp")
    body = {"id": round_id, "workspace": workspace, "path": str(path)}
    temporary.write_text(json.dumps(body, sort_keys=True) + "\n")
    os.replace(temporary, target)


def read_pointer(main: Path) -> dict[str, str] | None:
    """
    Return the pointer of `main`, or None when there is none or it cannot be trusted.

    A pointer that is missing, unreadable, not an object, missing a field, whose workspace is not the id's, or whose
    path is not absolute reads as None, so a caller that refuses on None refuses on a damaged pointer too.
    """
    try:
        found = json.loads(pointer_path(main).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(found, dict) or set(found) != _POINTER_KEYS:
        return None
    if not all(isinstance(found[key], str) and found[key].strip() for key in _POINTER_KEYS):
        return None
    try:
        named, _ = parse_id(found["id"])
    except LedgerError:
        return None
    if named != found["workspace"] or not Path(found["path"]).is_absolute():
        return None
    return found


def clear_pointer(main: Path) -> None:
    """Remove the pointer of `main`, which is already absent without complaint."""
    pointer_path(main).unlink(missing_ok=True)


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


@contextmanager
def _locked(directory: Path) -> Iterator[None]:
    """Hold the exclusive lock of the round at `directory`, so a second writer waits instead of interleaving."""
    with (Path(directory) / LOCK).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def dev_exclusive(directory: Path) -> Iterator[None]:
    """
    Hold the dev lock of the round at `directory`, or refuse at once when another invocation holds it.

    The lock is a different file from `LOCK`, and every holder of it takes `LOCK` only inside `append`, which holds
    nothing else. No code takes `DEV_LOCK` while holding `LOCK`, so the two cannot wait on each other.

    Raises:
        LedgerError: When a dev run of this round is already under way.
    """
    with (Path(directory) / DEV_LOCK).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise LedgerError(f"A dev run of the round at {directory} is already under way.") from error
        yield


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


def damage(directory: Path) -> tuple[str, list[str]]:
    """
    Return what is wrong with the round at `directory`, and the problems that say so.

    The kind is `intact`, `chain` (an edited, reordered or malformed event file, which no command repairs),
    `sidecar_lost` (no sidecar, which `reseal` repairs) or `sidecar_disagrees` (a sidecar that does not match the
    events, which reports removed trailing events and must be shown to a person). A chain problem is reported over a
    sidecar problem, since the sidecar cannot be trusted to seal a chain that is not intact.

    Raises:
        LedgerError: When a line of the event file is not a JSON object.
    """
    events, text = _load(directory)
    chain = _problems(events, text)
    if chain:
        return "chain", chain
    sidecar = _sidecar_problems(directory, events)
    if sidecar:
        return ("sidecar_disagrees" if (Path(directory) / SIDECAR).exists() else "sidecar_lost"), sidecar
    return "intact", []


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
    with _locked(directory):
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


def reseal(directory: Path) -> str:
    """
    Rewrite the lost sidecar of `directory` from its chain, and append a note saying so.

    Only a missing sidecar is resealed. A sidecar that is present is the record of where the events ended, so when it
    disagrees with the chain it reports removed trailing events, and rewriting it would hide exactly that.

    Args:
        directory (Path): The round's ledger directory.

    Returns:
        str: The hash the sidecar was sealed at, the last event's before the note.

    Raises:
        LedgerError: When the round has no events, when its sidecar exists, whether it agrees with the chain or not,
            or when the chain itself is not intact, since there is then nothing trustworthy to seal.
    """
    with _locked(directory):
        events, text = _load(directory)
        if not events:
            raise LedgerError(f"The round at {directory} has no events, so there is nothing to reseal.")
        if (Path(directory) / SIDECAR).exists():
            disagreement = _sidecar_problems(directory, events)
            if not disagreement:
                raise LedgerError(f"The sidecar of {directory} agrees with its events, so it needs no repair.")
            raise LedgerError(
                f"The sidecar of {directory} disagrees with its events, which reports removed trailing events or a "
                f"damaged sidecar. It is left as it is and must be shown to a person: {disagreement}"
            )
        broken = _problems(events, text)
        if broken:
            raise LedgerError(f"The chain at {directory} is not intact, so it cannot be resealed: {broken}")
        sha = events[-1]["sha"]
        _write_sidecar(directory, len(events), sha)
        count = len(events)
    append(directory, "note", {"text": f"The sidecar was lost and resealed at event {count}."})
    return sha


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
    """
    Return the number of the round of `workspace` that is not closed, or None.

    A round whose events cannot be read as events counts as open, since a caller deciding whether a name is free must
    not free it because the thing in the way is damaged.
    """
    for n in rounds(main, workspace):
        try:
            if state(read(round_dir(main, workspace, n))) != "closed":
                return n
        except (KeyError, TypeError):
            return n
    return None


def opened_at(events: Sequence[Mapping[str, Any]]) -> float:
    """Return the time the round opened, as a POSIX timestamp."""
    return datetime.fromisoformat(events[0]["at"]).timestamp()
