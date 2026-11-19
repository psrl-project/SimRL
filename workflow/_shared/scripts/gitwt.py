"""Git worktree mechanics shared by the tools that build, inspect and remove worktrees.

This module is mechanism only. It knows how to add a worktree, remove one, read what git lists and hold a file lock,
and it never decides which worktree may be touched. That decision belongs to the caller: `workspace.py` removes the
replay workspaces it built when they are old, and the registry removes a dev workspace only after its user agreed.

It has no function that runs `git worktree prune`. Prune deregisters every worktree whose directory is missing on the
machine running it, and the worktrees of a repository are shared by every machine that mounts it.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import shutil
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


class GitError(RuntimeError):
    """A git command failed, or git's answer cannot be used."""


@dataclass(frozen=True)
class Worktree:
    """
    One entry of `git worktree list`.

    Attributes:
        path (Path): The worktree directory.
        head (str | None): The commit checked out.
        branch (str | None): The branch checked out, None when detached.
        locked (bool): Whether the worktree is locked, with or without a reason.
        bare (bool): Whether the entry is a bare repository, which has no working tree.
        prunable (str | None): Why git would prune the entry, an empty string when it gives no reason, None when it
            would not. Reading it prunes nothing.
    """

    path: Path
    head: str | None
    branch: str | None
    locked: bool
    bare: bool
    prunable: str | None


def run_git(root: Path, args: Sequence[str], env: Mapping[str, str] | None = None, stdin: str | None = None) -> str:
    """
    Return stdout of a git command run at `root`.

    Both pipes carry bytes that are not UTF-8 as surrogate escapes, so a file name that is not UTF-8 reads and writes
    back unchanged.

    Raises:
        GitError: With git's own message when git fails, and when git cannot be started in `root`.
    """
    try:
        done = subprocess.run(
            ["git", "-c", "core.quotepath=false", *args],
            cwd=root,
            env=None if env is None else dict(env),
            input=stdin,
            capture_output=True,
            text=True,
            errors="surrogateescape",
            check=False,
        )
    except OSError as error:
        raise GitError(f"git {' '.join(args)} could not run in {root}: {error}") from error
    if done.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed in {root}: {done.stderr.strip()}")
    return done.stdout


def git_env(root: Path, *, index_file: Path, object_dir: Path | None = None) -> dict[str, str]:
    """Return an environment that keeps the git index at `index_file` and new objects in `object_dir`."""
    env = {**os.environ, "GIT_INDEX_FILE": str(index_file)}
    if object_dir is not None:
        common = run_git(root, ["rev-parse", "--path-format=absolute", "--git-common-dir"]).strip()
        Path(object_dir).mkdir(parents=True, exist_ok=True)
        env["GIT_OBJECT_DIRECTORY"] = str(object_dir)
        env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = str(Path(common) / "objects")
    return env


@contextlib.contextmanager
def file_lock(path: Path, *, blocking: bool = True) -> Iterator[bool]:
    """
    Hold an exclusive advisory lock on `path` for the duration of the block.

    Args:
        path (Path): The lock file, created when missing. Its directory must exist.
        blocking (bool): Whether to wait for another holder. When false and another process holds the lock,
            nothing is locked.

    Yields:
        bool: Whether the lock is held.
    """
    with open(path, "w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def list_worktrees(root: Path) -> list[Worktree]:
    """Return every worktree of the repository `root` belongs to, the main checkout first."""
    listing = run_git(Path(root), ["worktree", "list", "--porcelain"])
    found = []
    for block in listing.split("\n\n"):
        lines = block.strip().splitlines()
        if not lines or not lines[0].startswith("worktree "):
            continue
        rest = lines[1:]
        head = next((line.removeprefix("HEAD ") for line in rest if line.startswith("HEAD ")), None)
        ref = next((line.removeprefix("branch ") for line in rest if line.startswith("branch ")), None)
        found.append(
            Worktree(
                path=Path(lines[0].removeprefix("worktree ")),
                head=head,
                branch=None if ref is None else ref.removeprefix("refs/heads/"),
                locked=any(line == "locked" or line.startswith("locked ") for line in rest),
                bare="bare" in rest,
                prunable=next(
                    (line.removeprefix("prunable").strip() for line in rest if line.split(" ")[0] == "prunable"), None
                ),
            )
        )
    return found


def main_checkout(root: Path) -> Path:
    """
    Return the main working tree of the repository `root` belongs to, the first one git lists.

    Raises:
        GitError: When git lists nothing, or the repository is bare and so has no working tree.
    """
    listed = list_worktrees(root)
    if not listed:
        raise GitError(f"git lists no working tree for {root}, so there is no main checkout.")
    if listed[0].bare:
        raise GitError(f"{listed[0].path} is a bare repository, so there is no main checkout.")
    return listed[0].path


def is_linked_worktree(path: Path) -> bool:
    """
    Return whether `path` is a linked worktree, whose `.git` is a file.

    A plain directory is not one, and neither is the main checkout, whose `.git` is a directory. A plain directory
    inside a repository answers git commands with the state of the outer repository, so check this first.
    """
    return (Path(path) / ".git").is_file()


def is_locked(root: Path, tree: Path) -> bool:
    """Return whether git lists the worktree at `tree` as locked, which a killed `git worktree add` leaves."""
    wanted = Path(tree).resolve()
    return any(entry.locked for entry in list_worktrees(root) if entry.path.resolve() == wanted)


def head_of(tree: Path) -> str | None:
    """Return the commit checked out in the linked worktree `tree`, or None when it is not one git can read."""
    if not is_linked_worktree(tree):
        return None
    try:
        return run_git(Path(tree), ["rev-parse", "HEAD"]).strip()
    except GitError:
        return None


def changes(tree: Path) -> list[str]:
    """
    Return the `git status --porcelain` lines of `tree`, empty when it is clean.

    Raises:
        GitError: When git cannot read `tree` as a working tree.
    """
    return run_git(Path(tree), ["status", "--porcelain"]).splitlines()


def create_branch(root: Path, branch: str, ref: str) -> None:
    """
    Create the branch `branch` at `ref`, and refuse one that already exists.

    The refusal is atomic, so a caller whose call returned made the branch and owns it, and a caller whose call raised
    for an existing branch changed nothing of it.

    Args:
        root (Path): Any checkout of the repository.
        branch (str): The new branch name.
        ref (str): The commit the branch starts at.

    Raises:
        GitError: When git refuses, for example because `branch` already exists.
    """
    run_git(Path(root), ["branch", branch, ref])


def add_worktree(root: Path, tree: Path, ref: str, *, detach: bool = True) -> None:
    """
    Check `ref` out into a new worktree at `tree`.

    Args:
        root (Path): Any checkout of the repository.
        tree (Path): Where the worktree goes. A registration of `tree` whose directory is missing is overwritten,
            locked or not, so the caller must own the path. A directory that is present is never overwritten.
        ref (str): The commit to check out detached, or the existing branch to check out when `detach` is false.
        detach (bool): Whether to check `ref` out detached. False checks out the branch `ref`, which must exist. The
            double force then also takes a branch that another worktree has checked out, which plain git refuses, so
            the caller must own the branch. `workspace_dev` creates it with `create_branch` immediately before.

    Raises:
        GitError: When git refuses.
    """
    where = ["--detach"] if detach else []
    run_git(Path(root), ["worktree", "add", "-f", "-f", *where, "-q", str(tree), ref])


def remove_worktree(root: Path, tree: Path) -> None:
    """
    Remove the worktree at `tree` and its registration, and no other registration.

    A double force also removes a locked worktree and one that holds changes. It also removes a directory git never
    registered, because a killed `git worktree add` leaves one. A symlink is refused and never followed, since git
    would resolve it and remove the worktree it points to. The caller must own the path and have decided that
    nothing in it is wanted.

    Raises:
        GitError: When `tree` is a symlink, or when the directory, or a symlink that was left in its place, is still
            there afterwards.
    """
    tree = Path(tree)
    if tree.is_symlink():
        raise GitError(f"The worktree {tree} is a symlink, so it could not be removed.")
    try:
        run_git(Path(root), ["worktree", "remove", "-f", "-f", str(tree)])
    except GitError:
        shutil.rmtree(tree, ignore_errors=True)
    if tree.exists() or tree.is_symlink():
        raise GitError(f"The worktree {tree} could not be removed.")
