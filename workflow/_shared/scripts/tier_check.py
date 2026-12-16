"""Classify what changed in the working tree against the permissions of one workflow unit.

A snapshot records the working tree at the start of a session. A check diffs the tree now against
that snapshot, so files that were already dirty before the session are never charged to the unit.
Snapshot objects go to a separate object directory, so `.git/objects` is not written. Untracked files
matched by `.gitignore` are invisible to both sides.

Exit code is non-zero when any change is outside the unit's permissions. A tier 1 change also
requires the no-op proof described in `workflow/_shared/PERMISSIONS.md`.

Usage:
    python workflow/_shared/scripts/tier_check.py snapshot --state-dir DIR
    python workflow/_shared/scripts/tier_check.py check --unit analysis --state-dir DIR
    python workflow/_shared/scripts/tier_check.py self-test
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from workspace import git, identity  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
PERMISSIONS = ROOT / "workflow" / "_shared" / "permissions.json"
SNAPSHOT_FILE = "snapshot.json"
SCOPE_CLASSES = ("measuring_stick", "engine", "cost", "workload", "behavior", "tests", "docs")
"""The path classes of a proposal round's diff, in the order they are matched. The first match wins."""

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


@dataclass(frozen=True)
class Change:
    """One path that differs between the snapshot and the current tree."""

    path: str
    status: str
    added: int | None
    deleted: int | None


def load_permissions(path: Path = PERMISSIONS) -> dict[str, Any]:
    """Return the parsed permissions file."""
    return json.loads(path.read_text())


def glob_regex(pattern: str) -> re.Pattern[str]:
    """Compile a glob where `*` stays inside a path segment and `**` crosses segments."""
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out))


def matches(path: str, patterns: list[str]) -> bool:
    """Return whether `path` matches any glob in `patterns`."""
    return any(glob_regex(pattern).fullmatch(path) for pattern in patterns)


def _git_env(state_dir: Path, root: Path) -> dict[str, str]:
    """Return an environment that writes git objects and the index under `state_dir`."""
    return git.git_env(root, index_file=state_dir / "index", object_dir=state_dir / "objects")


def write_tree(state_dir: Path, root: Path) -> str:
    """Return the tree hash of the current working tree, keeping tracked files and skipping untracked ignored ones."""
    return identity.working_tree(root, index_file=state_dir / "index", object_dir=state_dir / "objects")


def snapshot(state_dir: Path, root: Path = ROOT) -> dict[str, str]:
    """Record the current working tree as the baseline of a session."""
    tree = write_tree(state_dir, root)
    record = {"tree": tree}
    (state_dir / SNAPSHOT_FILE).write_text(json.dumps(record, indent=2))
    return record


def changes(base_tree: str, current_tree: str, state_dir: Path, root: Path) -> list[Change]:
    """Return every path that differs between two trees."""
    env = _git_env(state_dir, root)
    status = {}
    for line in git.run_git(
        root, ["diff-tree", "-r", "--no-renames", "--name-status", base_tree, current_tree], env
    ).splitlines():
        letter, path = line.split("\t", 1)
        status[path] = letter
    counts = {}
    for line in git.run_git(
        root, ["diff-tree", "-r", "--no-renames", "--numstat", base_tree, current_tree], env
    ).splitlines():
        added, deleted, path = line.split("\t", 2)
        counts[path] = (None if added == "-" else int(added), None if deleted == "-" else int(deleted))
    return [Change(path, letter, *counts.get(path, (None, None))) for path, letter in sorted(status.items())]


def _text_at(tree: str, path: str, state_dir: Path, root: Path) -> str:
    """Return a file's text at `tree`."""
    return git.run_git(root, ["show", f"{tree}:{path}"], _git_env(state_dir, root))


def _added_lines(base_tree: str, current_tree: str, path: str, state_dir: Path, root: Path) -> list[tuple[int, str]]:
    """Return `(line number in the new file, text)` for every added line of `path`."""
    diff = git.run_git(
        root,
        ["diff-tree", "-p", "-U0", "--no-renames", base_tree, current_tree, "--", path],
        _git_env(state_dir, root),
    )
    out: list[tuple[int, str]] = []
    new_line = 0
    for line in diff.splitlines():
        hunk = _HUNK.match(line)
        if hunk:
            new_line = int(hunk.group(1))
        elif line.startswith("+") and not line.startswith("+++"):
            out.append((new_line, line[1:]))
            new_line += 1
    return out


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def check_inserted_line(number: int, text: str, new_lines: list[str], anchor: str, rule: dict[str, Any]) -> str | None:
    """Return why an inserted line is not a pure observation call, or None when it is."""
    stripped = text.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if not any(re.fullmatch(pattern, stripped) for pattern in rule["code_patterns"]):
        return f"Line {number} is not an allowed observation call: {stripped!r}."
    if re.search(rule["forbidden_tokens"], stripped):
        return f"Line {number} contains a control-flow or assignment token: {stripped!r}."
    for above in reversed(new_lines[: number - 1]):
        if anchor in above:
            if _indent(above) != _indent(text):
                return f"Line {number} is not at the indentation of the nearest {anchor!r} line."
            return None
    return f"Line {number} has no {anchor!r} line above it to anchor against."


def classify(
    change: Change,
    unit: dict[str, Any],
    permissions: dict[str, Any],
    base_tree: str,
    current_tree: str,
    state_dir: Path,
    root: Path,
) -> dict[str, Any]:
    """Return the tier and the reason for one change."""
    path = change.path

    def verdict(tier: int, reason: str) -> dict[str, Any]:
        return {"path": path, "status": change.status, "tier": tier, "reason": reason}

    if matches(path, permissions["hard_forbidden"]):
        return verdict(2, "Path is in an area no unit may change.")
    if change.status == "D":
        return verdict(2, "Deleting a file is not permitted.")
    if change.status == "A":
        if matches(path, unit["create"]):
            return verdict(0, "New file inside a create glob.")
        return verdict(2, "New file is outside every create glob.")
    if change.status != "M":
        return verdict(2, f"Change type {change.status!r} is not permitted.")
    if matches(path, unit["append_only"]):
        old = _text_at(base_tree, path, state_dir, root)
        new = _text_at(current_tree, path, state_dir, root)
        if new.startswith(old):
            return verdict(0, "Appended after the last existing line.")
        return verdict(2, "Append-only file changed before its last line.")
    if matches(path, unit["insert_only"]):
        if change.deleted != 0 or change.added is None:
            return verdict(2, "Insert-only file lost or rewrote an existing line.")
        rule = permissions["insert_rule"]
        new_lines = _text_at(current_tree, path, state_dir, root).splitlines()
        for number, text in _added_lines(base_tree, current_tree, path, state_dir, root):
            problem = check_inserted_line(number, text, new_lines, rule["anchors"][path], rule)
            if problem:
                return verdict(2, problem)
        return verdict(1, "Pure observation call inserted. The no-op proof is required.")
    return verdict(2, "Existing file is not editable by this unit.")


def check(unit_name: str, state_dir: Path, root: Path = ROOT, permissions_path: Path = PERMISSIONS) -> dict[str, Any]:
    """Classify every change since the snapshot and return the report."""
    permissions = load_permissions(permissions_path)
    unit = permissions["units"][unit_name]
    base_tree = json.loads((state_dir / SNAPSHOT_FILE).read_text())["tree"]
    current_tree = write_tree(state_dir, root)
    verdicts = [
        classify(change, unit, permissions, base_tree, current_tree, state_dir, root)
        for change in changes(base_tree, current_tree, state_dir, root)
    ]
    violations = [v for v in verdicts if v["tier"] == 2]
    return {
        "unit": unit_name,
        "verdicts": verdicts,
        "blocking": [f"{v['path']}: {v['reason']}" for v in violations],
        "requires_noop_proof": any(v["tier"] == 1 for v in verdicts),
    }


def self_test(root: Path = ROOT, permissions_path: Path = PERMISSIONS) -> list[str]:
    """Return the problems that would make a check silently permissive."""
    permissions = load_permissions(permissions_path)
    problems: list[str] = []
    rule = permissions["insert_rule"]
    for pattern in [*rule["code_patterns"], rule["forbidden_tokens"]]:
        try:
            re.compile(pattern)
        except re.error as error:
            problems.append(f"Pattern {pattern!r} does not compile: {error}.")
    for path in permissions["hard_forbidden"]:
        if "*" not in path and not (root / path).is_file():
            problems.append(f"Hard forbidden path {path!r} is not a file, so renaming it would unprotect it.")
    for name, unit in permissions["units"].items():
        for key in ("create", "append_only", "insert_only"):
            if key not in unit:
                problems.append(f"Unit {name!r} has no {key!r} list.")
        for path in [*unit.get("append_only", []), *unit.get("insert_only", [])]:
            if not (root / path).is_file():
                problems.append(f"Unit {name!r} names {path!r}, which is not a file.")
        for path in unit.get("insert_only", []):
            if path not in rule["anchors"]:
                problems.append(f"Insert-only path {path!r} has no anchor.")
    scope = permissions.get("proposal_scope")
    if scope is None:
        problems.append("The permissions have no proposal_scope.")
    else:
        names = [entry.get("class") for entry in scope]
        if names != list(SCOPE_CLASSES):
            problems.append(f"proposal_scope must list {list(SCOPE_CLASSES)} in that order, not {names}.")
        for entry in scope:
            for pattern in entry.get("globs", []):
                if "*" not in pattern and not (root / pattern).exists():
                    problems.append(
                        f"proposal_scope names {pattern!r}, which does not exist, so renaming it would move it "
                        "out of its class."
                    )
    return problems


def main(argv: list[str] | None = None) -> int:
    """Run one subcommand, print a JSON report, and return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    snap = sub.add_parser("snapshot")
    snap.add_argument("--state-dir", type=Path, required=True)
    chk = sub.add_parser("check")
    chk.add_argument("--unit", required=True)
    chk.add_argument("--state-dir", type=Path, required=True)
    sub.add_parser("self-test")
    args = parser.parse_args(argv)

    if args.command == "snapshot":
        print(json.dumps(snapshot(args.state_dir), indent=2))
        return 0
    if args.command == "self-test":
        problems = self_test()
        print(json.dumps({"blocking": problems}, indent=2))
        return 1 if problems else 0
    report = check(args.unit, args.state_dir)
    print(json.dumps(report, indent=2))
    return 1 if report["blocking"] else 0


if __name__ == "__main__":
    sys.exit(main())
