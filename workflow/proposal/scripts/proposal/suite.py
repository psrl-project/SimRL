"""The tests of a round, run in its workspace through the workspace command, as a set of failing test ids."""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from proposal import runner
from proposal.errors import ProposalError

# The record's arguments must not be narrowed by the default selection.
PYTEST = (
    sys.executable, "-m", "pytest", "-q", "-rfE", "-p", "no:cacheprovider", "--continue-on-collection-errors",
    "-m", "",
)
CODE_CHANGED = 70
_FAILED = re.compile(r"^(?:FAILED|ERROR) (.+?)(?: - .*)?$")
_SUMMARY = re.compile(
    r"^\s*\d+ (?:failed|passed|errors?|skipped|xfailed|xpassed|deselected)\b.* in [0-9.]+s", re.MULTILINE
)


class SuiteError(ProposalError):
    """The tests did not run to the end, so no set of failures can be read from them."""


def failing(root: Path, workspace: str, args: Sequence[str]) -> set[str]:
    """
    Return the ids of the tests that fail or error in `workspace`.

    Args:
        root (Path): Any checkout of the repository.
        workspace (str): The dev workspace to run in.
        args (Sequence[str]): pytest arguments, the record's `tests`.

    Raises:
        SuiteError: When pytest did not run to the end, collected nothing, the code changed while it ran, the
            workspace command refused, or pytest reported failures of which no id could be read.
    """
    done = runner.workspace(root, "run", workspace, "--", *PYTEST, *args, check=False)
    if done.returncode == CODE_CHANGED:
        raise SuiteError(f"The code of {workspace} changed while its tests ran, so their result is not of one tree.")
    if done.returncode not in (0, 1):
        tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-5:])
        raise SuiteError(f"The tests in {workspace} did not run to the end, exit {done.returncode}: {tail}")
    if done.returncode == 1 and not _SUMMARY.search(done.stdout):
        tail = "\n".join(done.stderr.strip().splitlines()[-5:])
        raise SuiteError(f"The workspace command exited 1 without a pytest summary for {workspace}: {tail}")
    found = {match.group(1) for line in done.stdout.splitlines() if (match := _FAILED.match(line))}
    if done.returncode == 1 and not found:
        raise SuiteError(f"pytest reported failures in {workspace} but no failing test id could be read from them.")
    return found


def new_failures(root: Path, workspace: str, args: Sequence[str], baseline: Iterable[str]) -> list[str]:
    """Return the tests failing now and not at open, each confirmed by a second run of only those tests."""
    new = sorted(failing(root, workspace, args) - set(baseline))
    if not new:
        return []
    return sorted(set(new) & failing(root, workspace, new))
