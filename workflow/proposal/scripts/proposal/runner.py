"""What a round asks of git and of the workspace command. The command runs as a subprocess with `--root`, so a round
relies only on its documented output and exit codes."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from proposal.errors import ProposalError
from workspace import git as workspace_git
from workspace import identity, registry, store

ROOT = Path(__file__).resolve().parents[4]
WORKSPACE_CLI = ROOT / "workflow" / "_shared" / "scripts" / "workspace"


class WorkspaceProblem(ProposalError):
    """The workspace command or git refused or failed."""


class NotRegistered(WorkspaceProblem):
    """No dev workspace of the asked name is registered."""


def workspace(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    """
    Run the workspace command of this checkout against the repository of `root`.

    Args:
        root (Path): Any checkout of the repository the round belongs to.
        *args (str): The subcommand and its arguments.
        check (bool): Raise when the command exits non-zero.

    Raises:
        WorkspaceProblem: When `check` is set and the command exits non-zero.
    """
    done = subprocess.run(
        [sys.executable, str(WORKSPACE_CLI), "--root", str(root), *args], capture_output=True, text=True, check=False
    )
    if check and done.returncode != 0:
        said = (done.stderr or done.stdout).strip()
        raise WorkspaceProblem(f"workspace {' '.join(args[:2])} exited {done.returncode}: {said}")
    return done


def _rows(root: Path) -> list[dict]:
    out = workspace(root, "ls", "--json").stdout
    try:
        return json.loads(out)
    except json.JSONDecodeError as error:
        raise WorkspaceProblem(f"workspace ls --json did not print JSON: {out[:200]!r}") from error


def main_checkout(root: Path) -> Path:
    """
    Return the main checkout of the repository of `root`, where the ledger lives.

    This is the first worktree git lists, which is also the path of the root row of `workspace ls`. It is read in
    process, since the listing computes the live state of every workspace and a caller that needs only the path
    must not pay for that.

    Raises:
        WorkspaceProblem: When git lists no working tree for `root`.
    """
    try:
        return Path(workspace_git.main_checkout(root))
    except workspace_git.GitError as error:
        raise WorkspaceProblem(f"The main checkout of {root} cannot be found: {error}") from error


def registered(root: Path, name: str) -> dict:
    """
    Return the registry's own record of the dev workspace `name`: its `name`, `path`, `parent` and `status`.

    The record is read from the registry file in process and the path is the registry's relative path under the main
    checkout, so nothing here runs git per workspace. Use `dev_row` for the live state of a workspace.

    Raises:
        NotRegistered: When no dev workspace of that name is registered.
        WorkspaceProblem: When the registry cannot be read or git cannot find the main checkout.
    """
    main = main_checkout(root)
    try:
        entry = registry.get(store.load(main), name)
    except (registry.RegistryError, workspace_git.GitError) as error:
        raise WorkspaceProblem(f"The registry of {main} cannot be read: {error}") from error
    if entry is None:
        raise NotRegistered(f"No dev workspace {name!r} is registered.")
    return {"name": entry.name, "path": str(main / entry.path), "parent": entry.parent, "status": entry.status}


def dev_row(root: Path, name: str) -> dict:
    """
    Return the `ls --json` row of the dev workspace `name`.

    Raises:
        NotRegistered: When no dev workspace of that name is registered.
        WorkspaceProblem: When `workspace ls` fails or does not print JSON.
    """
    for row in _rows(root):
        if row["kind"] == "dev" and row["name"] == name:
            return row
    raise NotRegistered(f"No dev workspace {name!r} is registered.")


def git_bytes(path: Path, *args: str) -> bytes:
    """Run git in `path` and return its raw output. Raises `WorkspaceProblem` on a non-zero exit."""
    done = subprocess.run(["git", "-C", str(path), *args], capture_output=True, check=False)
    if done.returncode != 0:
        raise WorkspaceProblem(f"git {' '.join(args)} in {path} failed: {done.stderr.decode().strip()}")
    return done.stdout


def git(path: Path, *args: str) -> str:
    """Run git in `path` and return its output, stripped."""
    return git_bytes(path, *args).decode().strip()


def is_ancestor(path: Path, ancestor: str, descendant: str) -> bool:
    """Return whether `ancestor` is an ancestor of `descendant` in the repository at `path`."""
    done = subprocess.run(
        ["git", "-C", str(path), "merge-base", "--is-ancestor", ancestor, descendant], capture_output=True, check=False
    )
    if done.returncode not in (0, 1):
        raise WorkspaceProblem(f"git merge-base in {path} failed: {done.stderr.decode().strip()}")
    return done.returncode == 0


def changed_paths(path: Path, base: str) -> list[str]:
    """Return the paths the commits after `base` changed in the repository at `path`, sorted."""
    return sorted(line for line in git(path, "diff", "--name-only", base, "HEAD").splitlines() if line)


def fingerprint(tree: Path) -> str:
    """
    Return the code fingerprint of the worktree `tree`, the value `workspace run` records on every row it produces.

    Raises:
        WorkspaceProblem: When the tree cannot be fingerprinted.
    """
    try:
        return identity.fingerprint(Path(tree))
    except (identity.PinError, identity.git.GitError) as error:
        raise WorkspaceProblem(f"The code of {tree} cannot be fingerprinted: {error}") from error
