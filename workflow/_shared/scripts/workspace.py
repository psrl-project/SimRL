"""Workspaces: the directories code runs in, and how they are made, listed, run in and removed.

A workspace is a git worktree that holds the code at one commit, the gitignored scripts of its owner, and links
to the data every workspace shares. A dev workspace has a branch and an entry in the registry and is removed only
when a person agrees. A replay workspace is detached at one commit and is removed by age.
"""

from __future__ import annotations

import contextlib
import filecmp
import os
import shutil
import stat
import sys
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gitwt  # noqa: E402
import registry  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
REPLAY = "replay"
CARRY = (
    "workflow/validate/experiments/*.py",
    "workflow/analysis/experiments/*.py",
    "workflow/analysis/experiments/probes/*.py",
    "workflow/analysis/experiments/readers/*.py",
    "workflow/analysis/experiments/figures/*.py",
)
"""Gitignored scripts a workspace gets from the checkout it was made from."""
LINKS = ("outputs", "third_party/*", "examples/workload/*.jsonl")
"""Gitignored data every workspace links from the main checkout. Each must be ignored as a symlink."""
_STAGED = ".carry-"
"""Prefix of the name a script has while `carry` copies it. It matches `CARRY`, so git ignores it meanwhile."""


class WorkspaceError(RuntimeError):
    """A workspace cannot be made, found or run."""


def workspaces_dir(root: Path = ROOT) -> Path:
    """
    Return the gitignored directory of the main checkout that dev workspaces are built in.

    Args:
        root (Path): Any checkout of the repository.

    Returns:
        Path: `registry.WORKSPACES_REL` under the main checkout, the same from every checkout.

    Raises:
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    return gitwt.main_checkout(root) / registry.WORKSPACES_REL


def registry_path(root: Path = ROOT) -> Path:
    """
    Return the registry file of the main checkout, the same file from any checkout of the repository.

    Args:
        root (Path): Any checkout of the repository.

    Returns:
        Path: `WORKSPACES.md` under `workflow/_shared` of the main checkout. The file may not exist yet.

    Raises:
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    return gitwt.main_checkout(root) / "workflow" / "_shared" / "WORKSPACES.md"


def carry(source: Path, dest: Path) -> list[str]:
    """
    Copy the gitignored scripts of `source` that `dest` lacks or holds in another version or with another mode.

    A file is copied only when it matches `CARRY`, is a regular file and not a link, and `dest` does not track it.
    The copy keeps the mode and appears whole or not at all. A copy that fails, or is interrupted, leaves no
    staging file behind, and a staging file in `source` is never carried.

    Args:
        source (Path): The checkout the scripts come from.
        dest (Path): The checkout that gets them.

    Returns:
        list[str]: The relative paths copied, sorted.

    Raises:
        GitError: When git cannot list the files `dest` tracks.
        OSError: When a copy fails, such as on a full disk. Scripts copied before it stay.
    """
    source, dest = Path(source), Path(dest)
    if source.resolve() == dest.resolve():
        return []
    tracked = set(filter(None, gitwt.run_git(dest, ["ls-files", "-z"]).split("\0")))
    wanted = {
        path.relative_to(source).as_posix()
        for pattern in CARRY
        for path in source.glob(pattern)
        if path.is_file() and not path.is_symlink() and not path.name.startswith(_STAGED)
    }
    copied = []
    for rel in sorted(wanted - tracked):
        target = dest / rel
        if target.is_file() and _same(source / rel, target):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        staged = target.with_name(f"{_STAGED}{os.getpid()}-{target.name}")
        try:
            shutil.copy2(source / rel, staged)
            os.replace(staged, target)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
        copied.append(rel)
    return copied


def _same(left: Path, right: Path) -> bool:
    """Return whether two files hold the same bytes and the same permission bits."""
    if stat.S_IMODE(left.stat().st_mode) != stat.S_IMODE(right.stat().st_mode):
        return False
    return filecmp.cmp(left, right, shallow=False)


def link_shared(source: Path, tree: Path) -> list[str]:
    """
    Link the data every workspace shares from `source` into `tree`, leaving anything already there alone.

    A path that `source` tracks is never linked, since a tree of another commit gets its own copy from git.

    Args:
        source (Path): The checkout the data lives in, the main checkout.
        tree (Path): The workspace that gets the links.

    Returns:
        list[str]: The relative paths linked, sorted.

    Raises:
        GitError: When git cannot list the files `source` tracks.
    """
    source, tree = Path(source), Path(tree)
    tracked = set(filter(None, gitwt.run_git(source, ["ls-files", "-z"]).split("\0")))
    wanted = {path.relative_to(source).as_posix() for pattern in LINKS for path in source.glob(pattern)}
    linked = []
    for rel in sorted(wanted - tracked):
        link = tree / rel
        if link.exists() or link.is_symlink():
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to((source / rel).resolve())
        linked.append(rel)
    return linked


@contextlib.contextmanager
def registry_lock(root: Path = ROOT) -> Iterator[None]:
    """
    Hold the lock that serializes changes to the registry and to what it lists.

    A caller that loads the registry, changes it and saves it must hold this lock across all three, or another
    process can save between its `load` and its `save` and that change is lost. The lock is not re-entrant, so
    `save` does not take it itself.

    Args:
        root (Path): Any checkout of the repository.

    Yields:
        None: Once the lock is held. It is released when the block ends.

    Raises:
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    path = registry_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gitwt.file_lock(path.with_name(".workspaces.lock")):
        yield


def load(root: Path = ROOT) -> registry.Registry:
    """
    Return the registry, an empty one when the file does not exist yet.

    A caller that goes on to change and save what it loaded must hold `registry_lock` from before this call until
    after `save`.

    Args:
        root (Path): Any checkout of the repository.

    Returns:
        registry.Registry: The registry in `WORKSPACES.md`.

    Raises:
        RegistryError: When the file is not valid UTF-8 or not in the format `registry.render` writes. The message
            names the file and says that `WORKSPACES.md.bak` holds the previous version.
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    path = registry_path(root)
    if not path.exists():
        return registry.Registry()
    try:
        return registry.parse(path.read_text(encoding="utf-8"))
    except (registry.RegistryError, UnicodeDecodeError) as error:
        raise registry.RegistryError(
            f"The registry {path} cannot be read: {str(error).rstrip('.')}. "
            f"The previous version, if there is one, is in {path.name}.bak."
        ) from error


def save(reg: registry.Registry, root: Path = ROOT) -> None:
    """
    Write `reg` as the registry, keeping the previous text beside it as `WORKSPACES.md.bak`.

    A caller that loaded `reg` and changed it must hold `registry_lock` from before `load` until after this call.
    `save` does not take the lock, so without it two processes that load, change and save at once both succeed and
    the one that saves last silently drops the change of the other.

    Args:
        reg (registry.Registry): The registry to write.
        root (Path): Any checkout of the repository.

    Raises:
        RegistryError: When `reg` breaks an invariant. The file is left as it was.
        UnicodeEncodeError: When a text cannot be written as UTF-8, such as a lone surrogate. Nothing is touched.
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    found = registry.problems(reg)
    if found:
        raise registry.RegistryError(" ".join(found))
    data = registry.render(reg).encode("utf-8")
    path = registry_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.copyfile(path, path.with_name(f"{path.name}.bak"))
    staged = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    staged.write_bytes(data)
    os.replace(staged, path)
