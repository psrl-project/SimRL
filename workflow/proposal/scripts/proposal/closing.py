"""What a round leaves in the ledger when it closes: the patch of its change, and its specs and plans."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Sequence
from pathlib import Path

from proposal import runner

DOC_DIRS = ("specs", "plans")


def write_patch(tree: Path, base: str, target: Path) -> str:
    """
    Write the round's change as a patch and return its sha256.

    The patch is `git diff --binary <base>` of the working tree, so uncommitted changes to tracked files are in it.
    Untracked files are not.

    Args:
        tree (Path): The workspace directory.
        base (str): The commit the round opened at.
        target (Path): The file to write.

    Returns:
        str: The sha256 of the patch.
    """
    patch = runner.git_bytes(tree, "diff", "--binary", base)
    Path(target).write_bytes(patch)
    return hashlib.sha256(patch).hexdigest()


def _inside(path: Path, tree: Path) -> bool:
    return path.resolve().is_relative_to(tree)


def copy_docs(tree: Path, target: Path, *, since: float, extra: Sequence[str] = ()) -> dict[str, list[str]]:
    """
    Copy the specs and plans of the workspace into the ledger, since `docs/superpowers/` goes with the workspace.

    Only files that resolve to a place inside the workspace are copied, so a path that points out of it, by `..`, by
    an absolute path or by a symlink, is skipped. An extra file that sits in neither `specs` nor `plans` is filed under
    `specs`, unless a file written since `since` has that name already, in which case it is skipped and listed.

    Args:
        tree (Path): The workspace directory.
        target (Path): The ledger's `docs` directory.
        since (float): Copy every spec and plan modified at or after this POSIX time.
        extra (Sequence[str]): Paths relative to `tree` copied whatever their time, the record's spec among them.

    Returns:
        dict[str, list[str]]: `copied`, the copied paths relative to `target`, and `skipped`, the paths of the extra
        files left out because their name was taken.
    """
    inside = Path(tree).resolve()
    chosen: dict[str, Path] = {}
    skipped: list[str] = []
    for sub in DOC_DIRS:
        folder = Path(tree) / "docs" / "superpowers" / sub
        if folder.is_dir():
            for path in sorted(folder.glob("*.md")):
                if path.stat().st_mtime >= since and _inside(path, inside):
                    chosen[f"{sub}/{path.name}"] = path
    for rel in extra:
        path = Path(tree) / rel
        if not path.is_file() or not _inside(path, inside):
            continue
        if path.parent.name in DOC_DIRS:
            chosen[f"{path.parent.name}/{path.name}"] = path
        elif f"specs/{path.name}" in chosen:
            skipped.append(f"specs/{path.name}")
        else:
            chosen[f"specs/{path.name}"] = path
    for rel, path in chosen.items():
        (Path(target) / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, Path(target) / rel)
    return {"copied": sorted(chosen), "skipped": skipped}
