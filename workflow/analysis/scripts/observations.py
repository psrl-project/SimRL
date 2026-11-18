"""`observations.json`: what the observer subagent saw, before any hypothesis exists.

Observing and explaining stay separate. An observation names what changed, is missing, or does
not match an expectation, backed by pointers into a brief or a diff. It never says why: that is
the hypothesis tree's job (`hypotheses.py`), and a root question cites one of these by id instead of
restating it in free text, so a tree can never start from an unchecked guess.

Usage:
    python workflow/analysis/scripts/observations.py check --file <observations.json> \\
        --brief <bundle>/brief.json [--ref-brief <ref_bundle>/brief.json] [--diff <out>/diff.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

MAX_OBSERVATIONS = 10  # hypotheses.MAX_ROOTS, duplicated on purpose: these two scripts do not import each other
KINDS = ("anomaly", "gap", "expectation_unmet", "expectation_met")
SOURCES = ("brief", "diff", "figure")
CAUSAL_WORDS = ("because", "due to", "caused", "因为", "由于", "导致")


@dataclass(frozen=True)
class Observation:
    """One thing the observer saw. `source="figure"` may have no `numbers` yet: nothing in the
    streams has confirmed it, so it cannot become a root question until a reader does."""

    id: str
    component: str
    instances: tuple[str, ...]
    windows: tuple[int, ...]
    statement: str
    kind: str
    numbers: tuple[str, ...]
    source: str


def load(path: Path) -> list[Observation]:
    """Read the observations the observer wrote. A missing file is an empty list."""
    if not path.is_file():
        return []
    raw = json.loads(path.read_text())["observations"]
    return [
        Observation(
            id=item["id"],
            component=item["component"],
            instances=tuple(item.get("instances", ())),
            windows=tuple(item.get("windows", ())),
            statement=item["statement"],
            kind=item["kind"],
            numbers=tuple(item.get("numbers", ())),
            source=item["source"],
        )
        for item in raw
    ]


def save(path: Path, observations: list[Observation]) -> Path:
    """Write `observations.json`, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"observations": [asdict(o) for o in observations]}, indent=1))
    return path


def _resolve(doc: Any, pointer: str) -> Any:
    """Resolve an RFC 6901 JSON pointer (no leading `#`) against `doc`.

    Raises:
        ValueError: `pointer` does not start with `/` and is not empty.
        KeyError | IndexError | TypeError: The pointer does not resolve.
    """
    if pointer == "":
        return doc
    if not pointer.startswith("/"):
        raise ValueError(f"A JSON pointer must start with '/', not {pointer!r}.")
    node = doc
    for raw in pointer[1:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        node = node[int(token)] if isinstance(node, list) else node[token]
    return node


def _split_pointer(entry: str) -> tuple[str, str]:
    doc, _, pointer = entry.partition("#")
    return doc, pointer


def check(
    observations: list[Observation],
    *,
    brief: dict | None = None,
    ref_brief: dict | None = None,
    diff: dict | None = None,
) -> list[str]:
    """
    Validate a set of observations against the documents they point into.

    Args:
        observations (list[Observation]): The observer's output.
        brief, ref_brief, diff (dict | None): The documents a `"<doc>#..."` pointer may target.
            None means that document was not part of this session, so any pointer naming it fails.

    Returns:
        list[str]: One message per violation. Empty means the file is valid.
    """
    problems: list[str] = []
    if len(observations) > MAX_OBSERVATIONS:
        problems.append(f"{len(observations)} observations exceeds the limit of {MAX_OBSERVATIONS}.")
    ids = [o.id for o in observations]
    if len(ids) != len(set(ids)):
        problems.append(f"Duplicate observation ids: {sorted({i for i in ids if ids.count(i) > 1})}.")
    docs = {"brief": brief, "ref_brief": ref_brief, "diff": diff}
    for obs in observations:
        if obs.kind not in KINDS:
            problems.append(f"{obs.id}: kind must be one of {KINDS}, not {obs.kind!r}.")
        if obs.source not in SOURCES:
            problems.append(f"{obs.id}: source must be one of {SOURCES}, not {obs.source!r}.")
        lowered = obs.statement.lower()
        hit = next((word for word in CAUSAL_WORDS if word.lower() in lowered), None)
        if hit:
            problems.append(
                f"{obs.id}: statement contains {hit!r}. Observing and explaining stay separate."
            )
        if obs.source == "figure":
            continue
        if not obs.numbers:
            problems.append(f"{obs.id}: source={obs.source!r} needs at least one pointer.")
        for entry in obs.numbers:
            doc_name, pointer = _split_pointer(entry)
            if doc_name not in docs:
                problems.append(f"{obs.id}: {entry!r} names an unknown document {doc_name!r}.")
                continue
            doc = docs[doc_name]
            if doc is None:
                problems.append(f"{obs.id}: {entry!r} points into {doc_name!r}, which was not given to check().")
                continue
            try:
                _resolve(doc, pointer)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                problems.append(f"{obs.id}: {entry!r} does not resolve ({exc}).")
    return problems


def check_evidence(evidence_dir: Path) -> list[str]:
    """Every causal word in the caller's evidence files. Evidence holds numbers and pointers, never a reason.

    Raises:
        FileNotFoundError: `evidence_dir` does not exist. An `rglob` over a missing directory
            yields nothing, which would otherwise read as a clean pass rather than a bad path.
    """
    if not evidence_dir.is_dir():
        raise FileNotFoundError(f"{evidence_dir} does not exist.")
    problems = []
    for path in sorted(evidence_dir.rglob("*.md")):
        lowered = path.read_text().lower()
        problems.extend(f"{path}: contains {word!r}" for word in CAUSAL_WORDS if word.lower() in lowered)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    checker = sub.add_parser("check")
    checker.add_argument("--file", type=Path, required=True)
    checker.add_argument("--brief", type=Path)
    checker.add_argument("--ref-brief", type=Path)
    checker.add_argument("--diff", type=Path)
    evidence = sub.add_parser("check-evidence")
    evidence.add_argument("--dir", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "check-evidence":
        try:
            problems = check_evidence(args.dir)
        except FileNotFoundError as exc:
            print(exc)
            return 1
        for line in problems:
            print(line)
        return 1 if problems else 0
    problems = check(
        load(args.file),
        brief=json.loads(args.brief.read_text()) if args.brief else None,
        ref_brief=json.loads(args.ref_brief.read_text()) if args.ref_brief else None,
        diff=json.loads(args.diff.read_text()) if args.diff else None,
    )
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
