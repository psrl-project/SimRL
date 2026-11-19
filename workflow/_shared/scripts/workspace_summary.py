"""What a dev workspace changed relative to the commit it was forked at, read from git.

`summary` answers from git alone, never from the registry, so it is true whatever the agents wrote in their notes.
`render_auto` turns that answer into the text under `<!-- auto -->` of a registry entry, which a person reads in
`WORKSPACES.md` and no program parses. Every string in the result has its control, surrogate and line-separator
characters replaced by a space, so the text survives the registry file and a JSON round trip unchanged.
"""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gitwt  # noqa: E402

COMMIT_CAP = 20
"""The most commits `summary` lists."""
FILE_CAP = 40
"""The most changed files `summary` lists."""
UNCOMMITTED_CAP = 10
"""The most uncommitted entries `summary` lists."""
_FLATTENED = frozenset({"Cc", "Cs", "Zl", "Zp"})
_FIELD_SEPARATOR = "\x1f"
_RENAME_OR_COPY = frozenset("RC")


def summary(tree: Path, forked_at: str) -> dict:
    """
    Return what the checkout `tree` changed since `forked_at`, read from git without changing anything in it.

    Every number about commits and files describes the one commit HEAD names when the call starts, so a commit that
    lands meanwhile cannot make them disagree. The uncommitted entries describe the working tree
    when `git status` runs.

    Args:
        tree (Path): The workspace checkout.
        forked_at (str): The full sha the workspace was forked at.

    Returns:
        dict: JSON-ready, with `forked_at`, `commit_count`, `commits` (newest first, at most `COMMIT_CAP`, each
            `{"sha", "subject"}`), `commits_more`, `last_commit_at` (the ISO time of HEAD), `files` (at most
            `FILE_CAP`, each `{"status", "path"}`, in path order, a rename as one `D` and one `A`), `files_more`,
            `uncommitted` (at most `UNCOMMITTED_CAP` entries of the form `XY path`) and `uncommitted_more`.

    Raises:
        GitError: When git fails in `tree`, such as for a `forked_at` it does not know.
    """
    # A commit that lands on the branch while `summary` runs must not reach only some of the git calls below.
    tip = _line(gitwt.run_git(tree, ["rev-parse", "HEAD"]))
    span = f"{forked_at}..{tip}"
    count = int(gitwt.run_git(tree, ["rev-list", "--count", span]))
    log = gitwt.run_git(tree, ["log", "-z", "--format=%H%x1f%s", "-n", str(COMMIT_CAP), span])
    commits = []
    for record in filter(None, log.split("\0")):
        sha, _, subject = record.partition(_FIELD_SEPARATOR)
        commits.append({"sha": sha, "subject": _clean(subject)})
    last = _line(gitwt.run_git(tree, ["log", "-1", "--format=%cI", tip]))
    names = gitwt.run_git(tree, ["diff", "--name-status", "--no-renames", "-z", forked_at, tip]).split("\0")[:-1]
    # `diff --name-status` lists paths in git's tree order, which equals the order of the full path strings: no sort.
    files = [{"status": status, "path": _clean(path)} for status, path in zip(names[0::2], names[1::2])]
    uncommitted = _uncommitted(tree)
    return {
        "forked_at": forked_at,
        "commit_count": count,
        "commits": commits,
        "commits_more": count - len(commits),
        "last_commit_at": _clean(last),
        "files": files[:FILE_CAP],
        "files_more": max(0, len(files) - FILE_CAP),
        "uncommitted": uncommitted[:UNCOMMITTED_CAP],
        "uncommitted_more": max(0, len(uncommitted) - UNCOMMITTED_CAP),
    }


def render_auto(data: dict) -> str:
    """
    Return the text of the auto block of a registry entry for the summary `data`.

    Every line starts with a space, a digit, a status letter or the word `and`, `no` or `uncommitted`, so the registry
    parser cannot take one for a heading or for its own marker line.

    Args:
        data (dict): What `summary` returned.

    Returns:
        str: Lines joined by a newline, with no newline at either end.
    """
    short = data["forked_at"][:7]
    count = data["commit_count"]
    if count == 0:
        lines = [f"no commits since the fork at {short}"]
    else:
        noun = "commit" if count == 1 else "commits"
        lines = [f"{count} {noun} since the fork at {short}, last at {data['last_commit_at']}"]
    lines += [f"  {item['sha'][:7]} {item['subject']}".rstrip() for item in data["commits"]]
    if data["commits_more"]:
        lines.append(f"  and {data['commits_more']} more commits")
    lines += [f"{item['status']} {item['path']}" for item in data["files"]]
    if data["files_more"]:
        lines.append(f"and {data['files_more']} more files")
    if data["uncommitted"]:
        lines.append("uncommitted:")
        lines += [f"  {entry}" for entry in data["uncommitted"]]
        if data["uncommitted_more"]:
            lines.append(f"  and {data['uncommitted_more']} more")
    return "\n".join(lines)


def _uncommitted(tree: Path) -> list[str]:
    """
    Return the entries of `git status` as `XY path`, a rename or copy under its new path only.

    Args:
        tree (Path): The workspace checkout.

    Returns:
        list[str]: One entry per changed or untracked path.

    Raises:
        GitError: When git fails in `tree`.
    """
    # `status` rewrites the index to refresh stale stat data unless told not to.
    out = gitwt.run_git(tree, ["--no-optional-locks", "status", "--porcelain", "-z", "--untracked-files=all"])
    fields = iter(filter(None, out.split("\0")))
    entries = []
    for field in fields:
        marks, path = field[:2], field[3:]
        if _RENAME_OR_COPY.intersection(marks):
            next(fields)
        entries.append(f"{marks} {_clean(path)}")
    return entries


def _line(output: str) -> str:
    """Return the one-line git `output` without the newline git ends it with, which is not part of the data."""
    return output.rstrip("\n")


def _clean(text: str) -> str:
    """Return `text` with each control, surrogate and line-separator character replaced by a space, nothing else."""
    return "".join(" " if unicodedata.category(char) in _FLATTENED else char for char in text)
