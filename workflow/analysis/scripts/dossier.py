"""The register an analysis excavates before it asks anything: what is established, and what is not.

A fact `F<n>` is something the available artifacts already settle -- a source read, a reading of a
brief or a diff, or a reader over an existing stream -- with the pointer that settles it and the
question it therefore makes unnecessary. A residual `U<n>` is what those artifacts cannot decide,
bounded by the facts around it, with what was already asked of them and what a new observation would
have to be. A question on the hypothesis tree cites one `U` row and takes some `F` rows as settled.

Usage:
    python workflow/analysis/scripts/dossier.py check --file <dossier.md>
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

NEEDS = ("probe", "experiment", "full")
ESTABLISHED = ("source read", "brief/diff reading", "stream reader")

_HEADING = re.compile(r"^##\s+([FU])(\d+)\s*:\s*(.*?)\s*$")
_FIELD = re.compile(r"^-\s+([A-Za-z ]+?)\s*:\s*(.*?)\s*$")
_LINE_SUFFIX = re.compile(r":\d+(?:-\d+)?$")
_HEADINGISH = re.compile(r"^\s*#+\s*[FUfu]\d")

_SINGLETONS = {
    "F": ("Established by", "Pointer", "Rules out"),
    "U": ("Bounded by", "Why undecided", "Would need"),
}


@dataclass(frozen=True)
class Fact:
    """Something the available artifacts settle, and the question it makes unnecessary."""

    id: str
    text: str
    established_by: str
    pointer: str
    rules_out: str


@dataclass(frozen=True)
class Residual:
    """Something they cannot settle, and the class of observation that would."""

    id: str
    text: str
    bounded_by: tuple[str, ...]
    tried: tuple[str, ...]
    absent: tuple[str, ...]
    why_undecided: str
    would_need: str


def _sections(text: str) -> list[tuple[str, str, dict[str, list[str]]]]:
    """Each `## <id>: <text>` heading with its `- Field: value` lines, in file order."""
    out: list[tuple[str, str, dict[str, list[str]]]] = []
    current: dict[str, list[str]] | None = None
    for line in text.splitlines():
        heading = _HEADING.match(line)
        if heading:
            current = {}
            out.append((f"{heading.group(1)}{heading.group(2)}", heading.group(3), current))
            continue
        field = _FIELD.match(line)
        if field and current is not None:
            current.setdefault(field.group(1).strip(), []).append(field.group(2).strip())
    return out


def _strip_ticks(value: str) -> str:
    return value.strip().strip("`").strip()


def parse(path: Path) -> tuple[list[Fact], list[Residual]]:
    """
    Read the facts and residuals of a dossier, in file order.

    Args:
        path (Path): The `dossier.md` to read. A missing file holds nothing.

    Returns:
        tuple[list[Fact], list[Residual]]: The `F` rows and the `U` rows. A field a row does not
            carry is an empty string, or an empty tuple for a repeatable one, so that `check` can
            name what is missing instead of raising here.
    """
    if not path.is_file():
        return [], []
    facts: list[Fact] = []
    residuals: list[Residual] = []
    for row_id, text, fields in _sections(path.read_text()):
        one = {key: values[0] for key, values in fields.items()}
        if row_id.startswith("F"):
            facts.append(
                Fact(
                    id=row_id,
                    text=text,
                    established_by=one.get("Established by", ""),
                    pointer=_strip_ticks(one.get("Pointer", "")),
                    rules_out=one.get("Rules out", ""),
                )
            )
        else:
            bounded = one.get("Bounded by", "")
            residuals.append(
                Residual(
                    id=row_id,
                    text=text,
                    bounded_by=tuple(part.strip() for part in bounded.split(",") if part.strip()),
                    tried=tuple(fields.get("Tried", ())),
                    absent=tuple(fields.get("Absent", ())),
                    why_undecided=one.get("Why undecided", ""),
                    would_need=one.get("Would need", ""),
                )
            )
    return facts, residuals


def ids(path: Path) -> tuple[frozenset[str], frozenset[str]]:
    """
    The fact ids and the residual ids a dossier declares.

    Args:
        path (Path): The `dossier.md` to read.

    Returns:
        tuple[frozenset[str], frozenset[str]]: `(fact ids, residual ids)`. Two empty sets when the
            file does not exist, so a caller can report "no dossier" in its own words.
    """
    facts, residuals = parse(path)
    return frozenset(f.id for f in facts), frozenset(u.id for u in residuals)


def residual(path: Path, residual_id: str) -> Residual | None:
    """
    The residual row a dossier declares under an id.

    Args:
        path (Path): The `dossier.md` to read.
        residual_id (str): The `U<n>` id to find.

    Returns:
        Residual | None: The row, or None when the file or the id is absent. A caller that has
            already checked `ids` can rely on it being found.
    """
    _, residuals = parse(path)
    return next((row for row in residuals if row.id == residual_id), None)


def pointer_file(pointer: str) -> str:
    """
    The file part of a pointer.

    Args:
        pointer (str): `<file>`, `<file>:<line>[-<line>]`, `<file>#<where>`, or any of these
            behind a `<what>::` prefix.

    Returns:
        str: The file path, without ticks, line range or anchor.
    """
    tail = pointer.split("::", 1)[-1]
    name = _strip_ticks(tail).split("#", 1)[0]
    return _LINE_SUFFIX.sub("", name)


def _malformed_headings(text: str) -> list[str]:
    """One message per line that looks like an F or U row heading but does not parse as one."""
    return [
        f"line {number}: {line.strip()!r} looks like an F or U row heading but is not "
        "`## F<n>: <statement>` or `## U<n>: <statement>`, so the row would be dropped."
        for number, line in enumerate(text.splitlines(), start=1)
        if _HEADINGISH.match(line) and not _HEADING.match(line)
    ]


def _repeated_singletons(text: str) -> list[str]:
    """One message per row and per single-valued field that the row states more than once."""
    return [
        f"{row_id}: {name} is stated {len(values)} times, so the row takes exactly one line."
        for row_id, _, fields in _sections(text)
        for name in _SINGLETONS[row_id[0]]
        if len((values := fields.get(name, ()))) > 1
    ]


def _pointer_problem(owner: str, label: str, pointer: str, root: Path) -> str | None:
    name = pointer_file(pointer)
    if not name:
        return f"{owner}: {label} carries no file pointer."
    path = Path(name)
    if not (path if path.is_absolute() else root / path).is_file():
        return f"{owner}: {label} points at {name!r}, which does not exist."
    return None


def check(path: Path, root: Path = ROOT) -> list[str]:
    """
    Every problem with a dossier, as one message each.

    Args:
        path (Path): The `dossier.md` to check.
        root (Path): The directory a relative pointer is resolved against.

    Returns:
        list[str]: One message per problem, empty when the dossier is sound. Checks that ids run
            `F1..Fn` and `U1..Un` in order, that every required line is present and non-empty, that
            `Established by` and `Would need` are in their enums, that every pointer's file exists,
            that each residual carries at least one `Tried` or `Absent` line, that every residual is
            bounded by at least one fact and only by facts the dossier declares, that no
            single-valued line is repeated, and that no heading that looks like a row is malformed.
    """
    if not path.is_file():
        return [f"{path} does not exist, so there is nothing to check."]
    text = path.read_text()
    facts, residuals = parse(path)
    problems = _malformed_headings(text)
    if not facts and not residuals:
        return [*problems, f"{path} declares no F or U row."]
    problems += _repeated_singletons(text)
    for index, fact in enumerate(facts, start=1):
        if fact.id != f"F{index}":
            problems.append(f"{fact.id}: facts must run F1..Fn in order; expected F{index}.")
        if not fact.text:
            problems.append(f"{fact.id}: the heading carries no statement.")
        if not any(
            fact.established_by == kind or fact.established_by.startswith(kind + " ")
            for kind in ESTABLISHED
        ):
            problems.append(
                f"{fact.id}: Established by must be one of {ESTABLISHED}, optionally followed by a "
                "space and a remark, not "
                f"{fact.established_by!r}."
            )
        if not fact.rules_out:
            problems.append(f"{fact.id}: Rules out is missing, so this fact asks nothing to stop.")
        found = _pointer_problem(fact.id, "Pointer", fact.pointer, root)
        if found:
            problems.append(found)
    declared = {fact.id for fact in facts}
    for index, residual in enumerate(residuals, start=1):
        if residual.id != f"U{index}":
            problems.append(f"{residual.id}: residuals must run U1..Un in order; expected U{index}.")
        if not residual.text:
            problems.append(f"{residual.id}: the heading carries no statement.")
        if not residual.bounded_by:
            problems.append(
                f"{residual.id}: Bounded by is missing or empty, so the residual is bounded by at least "
                "one fact."
            )
        if residual.would_need not in NEEDS:
            problems.append(
                f"{residual.id}: Would need must be one of {NEEDS}, not {residual.would_need!r}."
            )
        if not residual.why_undecided:
            problems.append(f"{residual.id}: Why undecided is missing.")
        if not residual.tried and not residual.absent:
            problems.append(
                f"{residual.id}: a residual carries at least one Tried or one Absent line, so that "
                "it records what the available results were actually asked."
            )
        for unknown in sorted(set(residual.bounded_by) - declared):
            problems.append(f"{residual.id}: Bounded by names {unknown}, which this dossier does not declare.")
        for label, entries in (("Tried", residual.tried), ("Absent", residual.absent)):
            for entry in entries:
                found = _pointer_problem(residual.id, label, entry, root)
                if found:
                    problems.append(found)
    return problems


def main(argv: list[str] | None = None) -> int:
    """Check a dossier, printing one line per problem. Exits 1 when any problem was found."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check").add_argument("--file", type=Path, required=True)
    args = parser.parse_args(argv)
    problems = check(args.file)
    for problem in problems:
        print(problem)
    if not problems:
        facts, residuals = parse(args.file)
        print(f"{len(facts)} facts, {len(residuals)} residuals, no problems.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
