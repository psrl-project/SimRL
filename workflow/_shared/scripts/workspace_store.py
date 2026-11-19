"""Where workspaces live and how their registry is stored.

A workspace is a git worktree under the gitignored directory this module locates inside the main checkout, the same
from every checkout of the repository. The registry, `WORKSPACES.md`, is read and written here, under a file lock
that serializes every change to it.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import sys
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gitwt  # noqa: E402
import registry  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]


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
        OSError: When the backup or the registry cannot be written, such as on a full disk. A backup that fails to
            copy leaves the previous backup and the registry as they were.
        GitError: When git cannot list the worktrees of `root`, or the repository has no main checkout.
    """
    found = registry.problems(reg)
    if found:
        raise registry.RegistryError(" ".join(found))
    data = registry.render(reg).encode("utf-8")
    path = registry_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _keep_backup(path)
    staged = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    staged.write_bytes(data)
    os.replace(staged, path)


def _keep_backup(path: Path) -> None:
    """
    Make `<path>.bak` a copy of `path` that appears whole or not at all.

    Args:
        path (Path): The registry file, which exists.

    Raises:
        OSError: When the copy fails, such as on a full disk. The previous backup is left as it was and no staging
            file stays behind.
    """
    backup = path.with_name(f"{path.name}.bak")
    staged = path.with_name(f"{backup.name}.{os.getpid()}.tmp")
    try:
        shutil.copyfile(path, staged)
        os.replace(staged, backup)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def iso(now: datetime | None) -> str:
    return (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
