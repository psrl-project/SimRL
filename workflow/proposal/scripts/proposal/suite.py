"""The tests of a round, run in its workspace through the workspace command, as a set of failing test ids."""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from proposal import runner
from proposal.errors import ProposalError

PYTEST = (sys.executable, "-m", "pytest", "-q", "-rfE", "-p", "no:cacheprovider", "--continue-on-collection-errors")
CODE_CHANGED = 70
_FAILED = re.compile(r"^(?:FAILED|ERROR) (\S+)")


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
        SuiteError: When pytest did not run to the end, collected nothing, or the code changed while it ran.
    """
    done = runner.workspace(root, "run", workspace, "--", *PYTEST, *args, check=False)
    if done.returncode == CODE_CHANGED:
        raise SuiteError(f"The code of {workspace} changed while its tests ran, so their result is not of one tree.")
    if done.returncode not in (0, 1):
        tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-5:])
        raise SuiteError(f"The tests in {workspace} did not run to the end, exit {done.returncode}: {tail}")
    return {match.group(1) for line in done.stdout.splitlines() if (match := _FAILED.match(line))}


def new_failures(root: Path, workspace: str, args: Sequence[str], baseline: Iterable[str]) -> list[str]:
    """Return the tests failing now and not at open, each confirmed by a second run of only those tests."""
    new = sorted(failing(root, workspace, args) - set(baseline))
    if not new:
        return []
    return sorted(set(new) & failing(root, workspace, new))
