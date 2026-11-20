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
import re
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


def git_result(
    root: Path, args: Sequence[str], env: Mapping[str, str] | None = None, stdin: str | None = None
) -> tuple[int, str, str]:
    """
    Run a git command at `root` and return its exit code and both output streams.

    Both pipes carry bytes that are not UTF-8 as surrogate escapes, as `run_git` does.

    Args:
        root (Path): The directory to run in.
        args (Sequence[str]): The arguments after `git`.
        env (Mapping[str, str] | None): The environment, the current one by default.
        stdin (str | None): Text to feed to the command.

    Returns:
        tuple[int, str, str]: The exit code, stdout and stderr.

    Raises:
        GitError: When git cannot be started in `root`.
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
    return done.returncode, done.stdout, done.stderr


def run_git(root: Path, args: Sequence[str], env: Mapping[str, str] | None = None, stdin: str | None = None) -> str:
    """
    Return stdout of a git command run at `root`.

    Both pipes carry bytes that are not UTF-8 as surrogate escapes, so a file name that is not UTF-8 reads and writes
    back unchanged.

    Raises:
        GitError: With git's own message when git fails, and when git cannot be started in `root`.
    """
    code, out, err = git_result(root, args, env, stdin)
    if code != 0:
        raise GitError(f"git {' '.join(args)} failed in {root}: {err.strip()}")
    return out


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

    The status is read without the optional locks, so git does not rewrite the index of `tree` to refresh its stat
    data.

    Raises:
        GitError: When git cannot read `tree` as a working tree.
    """
    return run_git(Path(tree), ["--no-optional-locks", "status", "--porcelain"]).splitlines()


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
    run_git(Path(root), ["branch", "--end-of-options", branch, ref])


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


def is_ancestor(root: Path, ancestor: str, descendant: str) -> bool:
    """
    Return whether `ancestor` is reachable from `descendant`, which holds for a commit and itself.

    Args:
        root (Path): Any checkout of the repository.
        ancestor (str): The commit or ref that may be reachable.
        descendant (str): The commit or ref to walk back from.

    Returns:
        bool: True when `ancestor` is `descendant` or one of its ancestors.

    Raises:
        GitError: When either ref is unknown. An exit code above 1 is a failure, never a "no".
    """
    code, _, err = git_result(Path(root), ["merge-base", "--is-ancestor", "--end-of-options", ancestor, descendant])
    if code in (0, 1):
        return code == 0
    raise GitError(f"git merge-base --is-ancestor failed in {root}: {err.strip()}")


def merge_conflicts(root: Path, ours: str, theirs: str) -> list[str]:
    """
    Return the paths that merging `theirs` into `ours` would conflict on, without changing any ref or file.

    The probe writes objects into the object store and nothing else, so it needs no clean tree and leaves none dirty.

    Args:
        root (Path): Any checkout of the repository.
        ours (str): The commit or ref that would receive the merge.
        theirs (str): The commit or ref that would be merged in.

    Returns:
        list[str]: The conflicted paths in git's order, empty when the merge is clean. A path that is not valid
            UTF-8 comes back with its raw bytes as surrogate escapes, as `git_result` returns them.

    Raises:
        GitError: When git cannot merge the two, for example because a ref is unknown or the histories are unrelated.
            Also when git exits 1 with a tree id but names no conflicted path, since that answer cannot be judged.
    """
    code, out, err = git_result(
        Path(root), ["merge-tree", "--write-tree", "--name-only", "-z", "--end-of-options", ours, theirs]
    )
    if code == 0:
        return []
    fields = out.split("\0")
    # A conflict answers with exit code 1 and the tree id of the merge result as the first NUL separated field. A
    # ref git cannot merge also exits with 1, with nothing on stdout, and must not read as a merge that is clean.
    if code != 1 or not re.fullmatch(r"[0-9a-f]{40,64}", fields[0]):
        raise GitError(f"git merge-tree failed in {root}: {err.strip() or out.strip()}")
    names = []
    for field in fields[1:]:
        if not field:
            break
        names.append(field)
    if not names:
        raise GitError(f"git merge-tree in {root} could not be judged: exit 1 named no conflicted path.")
    return names


def merge_no_ff(tree: Path, branch: str, message: str) -> None:
    """
    Merge `branch` into the branch checked out in `tree` with a merge commit, even when a fast-forward is possible.

    On a conflict the merge stays in progress so that the caller can look at it, and `abort_merge` undoes it.

    Args:
        tree (Path): The working tree that receives the merge.
        branch (str): The branch or commit to merge in.
        message (str): The subject of the merge commit.

    Raises:
        GitError: When git refuses or the merge conflicts.
    """
    run_git(Path(tree), ["merge", "--no-ff", "-m", message, "--end-of-options", branch])


def abort_merge(tree: Path) -> None:
    """
    Undo the merge in progress in `tree`, which restores its head and a clean tree.

    Args:
        tree (Path): The working tree with a merge in progress.

    Raises:
        GitError: When there is no merge to abort.
    """
    run_git(Path(tree), ["merge", "--abort"])


def delete_branch(root: Path, branch: str, *, force: bool = False) -> None:
    """
    Delete the branch `branch`.

    Without `force` git deletes it only when it is merged into the HEAD of the worktree at `root`, so a caller that
    merged into a dev workspace passes that workspace's directory as `root`. This holds for a branch with no
    configured upstream, as `create_branch` makes. A branch with an upstream is instead judged against it first.

    Args:
        root (Path): The working tree whose HEAD decides whether the branch counts as merged.
        branch (str): The branch to delete.
        force (bool): Whether to delete the branch whether or not it is merged.

    Raises:
        GitError: When the branch does not exist, is checked out in a worktree, or is not merged and `force` is false.
    """
    run_git(Path(root), ["branch", "-D" if force else "-d", "--end-of-options", branch])


def for_each_ref_containing(root: Path, prefix: str, commits: Sequence[str]) -> list[str]:
    """
    Return the refs under `prefix` that contain at least one of `commits`.

    Args:
        root (Path): Any checkout of the repository.
        prefix (str): The ref namespace to list, for example `refs/simrl/code`.
        commits (Sequence[str]): The commits to look for. None lists nothing, not every ref.

    Returns:
        list[str]: The full ref names, sorted.

    Raises:
        GitError: When git refuses, for example because a commit is unknown.
    """
    if not commits:
        return []
    args = ["for-each-ref", "--format=%(refname)", *[f"--contains={commit}" for commit in commits], prefix]
    return sorted(filter(None, run_git(Path(root), args).split("\n")))
