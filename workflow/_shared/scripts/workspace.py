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


class WorkspaceError(RuntimeError):
    """A workspace cannot be made, found or run."""


def workspaces_dir(root: Path = ROOT) -> Path:
    """Return the gitignored directory of the main checkout that dev workspaces are built in."""
    return gitwt.main_checkout(root) / registry.WORKSPACES_REL


def registry_path(root: Path = ROOT) -> Path:
    """Return the registry file of the main checkout, the same file from any checkout of the repository."""
    return gitwt.main_checkout(root) / "workflow" / "_shared" / "WORKSPACES.md"


def carry(source: Path, dest: Path) -> list[str]:
    """
    Copy the gitignored scripts of `source` that `dest` lacks or holds in another version.

    A file is copied only when it matches `CARRY`, is a regular file and not a link, and `dest` does not track it.
    The copy keeps the mode and appears whole or not at all.

    Args:
        source (Path): The checkout the scripts come from.
        dest (Path): The checkout that gets them.

    Returns:
        list[str]: The relative paths copied, sorted.
    """
    source, dest = Path(source), Path(dest)
    if source.resolve() == dest.resolve():
        return []
    tracked = set(filter(None, gitwt.run_git(dest, ["ls-files", "-z"]).split("\0")))
    wanted = {
        path.relative_to(source).as_posix()
        for pattern in CARRY
        for path in source.glob(pattern)
        if path.is_file() and not path.is_symlink()
    }
    copied = []
    for rel in sorted(wanted - tracked):
        target = dest / rel
        if target.is_file() and filecmp.cmp(source / rel, target, shallow=False):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        staged = target.with_name(f".carry-{os.getpid()}-{target.name}")
        shutil.copy2(source / rel, staged)
        os.replace(staged, target)
        copied.append(rel)
    return copied


def link_shared(source: Path, tree: Path) -> list[str]:
    """
    Link the data every workspace shares from `source` into `tree`, leaving anything already there alone.

    Args:
        source (Path): The checkout the data lives in, the main checkout.
        tree (Path): The workspace that gets the links.

    Returns:
        list[str]: The relative paths linked, sorted.
    """
    linked = []
    for rel in sorted({path.relative_to(source).as_posix() for pattern in LINKS for path in source.glob(pattern)}):
        link = Path(tree) / rel
        if link.exists() or link.is_symlink():
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to((Path(source) / rel).resolve())
        linked.append(rel)
    return linked


@contextlib.contextmanager
def registry_lock(root: Path = ROOT) -> Iterator[None]:
    """Hold the lock that serializes changes to the registry and to what it lists."""
    path = registry_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gitwt.file_lock(path.with_name(".workspaces.lock")):
        yield


def load(root: Path = ROOT) -> registry.Registry:
    """Return the registry, an empty one when the file does not exist yet."""
    path = registry_path(root)
    return registry.parse(path.read_text(encoding="utf-8")) if path.exists() else registry.Registry()


def save(reg: registry.Registry, root: Path = ROOT) -> None:
    """
    Write `reg` as the registry, keeping the previous text beside it as `WORKSPACES.md.bak`.

    Args:
        reg (registry.Registry): The registry to write.
        root (Path): Any checkout of the repository.

    Raises:
        RegistryError: When `reg` breaks an invariant. The file is left as it was.
        UnicodeEncodeError: When a text cannot be written as UTF-8, such as a lone surrogate. Nothing is touched.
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
