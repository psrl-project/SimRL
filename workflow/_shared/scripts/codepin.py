"""Pin a run to the code it ran on, and say which code that was.

The conda environment's editable install maps `srl` to one fixed directory, so a script started outside
the repository root imports that directory whatever checkout the caller is in. Two runs are comparable
only when they imported the same `srl`. This module snapshots the working tree into a commit, builds a
clean tree for that commit, starts a process there with the tree first on `PYTHONPATH`, and reports the
identity of the `srl` a process imported.

Usage:
    python workflow/_shared/scripts/codepin.py snap
    python workflow/_shared/scripts/codepin.py run --snap -- <command>
    python workflow/_shared/scripts/codepin.py run --commit <sha> -- <command>
    python workflow/_shared/scripts/codepin.py materialize <sha>
    python workflow/_shared/scripts/codepin.py identity
    python workflow/_shared/scripts/codepin.py gc --older-than-days 7
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REF_PREFIX = "refs/simrl/code/"
OVERLAY = (
    "workflow/validate/experiments/*.py",
    "workflow/analysis/experiments/*.py",
    "workflow/analysis/experiments/readers/*.py",
    "workflow/analysis/experiments/probes/*.py",
    "workflow/analysis/experiments/figures/*.py",
)
"""Gitignored drivers and scratch plugins that a pinned tree must still hold."""
MAX_UNTRACKED_BYTES = 20_000_000
_AUTHOR = "simrl-codepin"
_AUTHOR_EMAIL = "codepin@simrl.invalid"


class CodePinError(RuntimeError):
    """A run cannot be tied to the code it used."""


class CodeMismatch(CodePinError):
    """A recorded run and the process reading it imported different `srl` sources."""


def _git(root: Path, args: Sequence[str], env: Mapping[str, str] | None = None, stdin: str | None = None) -> str:
    """Return stdout of a git command run at `root`, raising `CodePinError` with git's own message."""
    done = subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=root,
        env=None if env is None else dict(env),
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise CodePinError(f"git {' '.join(args)} failed in {root}: {done.stderr.strip()}")
    return done.stdout


def git_env(root: Path, *, index_file: Path, object_dir: Path | None = None) -> dict[str, str]:
    """Return an environment that keeps the git index at `index_file` and new objects in `object_dir`."""
    env = {**os.environ, "GIT_INDEX_FILE": str(index_file)}
    if object_dir is not None:
        common = _git(root, ["rev-parse", "--path-format=absolute", "--git-common-dir"]).strip()
        Path(object_dir).mkdir(parents=True, exist_ok=True)
        env["GIT_OBJECT_DIRECTORY"] = str(object_dir)
        env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = str(Path(common) / "objects")
    return env


def _overlay_paths(root: Path, patterns: Sequence[str]) -> list[str]:
    """Return the files under `root` that match any of `patterns`, relative and sorted."""
    paths = (path for pattern in patterns for path in root.glob(pattern) if path.is_file())
    return sorted({path.relative_to(root).as_posix() for path in paths})


def working_tree(
    root: Path,
    *,
    index_file: Path | None = None,
    object_dir: Path | None = None,
    overlay: Sequence[str] = (),
) -> str:
    """
    Return the tree hash of the working tree at `root`: tracked files plus untracked files that are not ignored.

    Args:
        root (Path): Repository root.
        index_file (Path | None): The temporary index to build in, rebuilt from `HEAD` on every call.
            None means a throwaway one.
        object_dir (Path | None): Where new objects go, so the repository's own object store is left alone.
            None writes into the store.
        overlay (Sequence[str]): Globs of ignored files to include anyway, relative to `root`.

    Returns:
        str: The tree hash.
    """
    root = Path(root)
    with contextlib.ExitStack() as stack:
        if index_file is None:
            index_file = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="codepin-index-"))) / "index"
        index_file = Path(index_file)
        index_file.unlink(missing_ok=True)
        env = git_env(root, index_file=index_file, object_dir=object_dir)
        # An empty index would drop a tracked file that also matches `.gitignore`.
        _git(root, ["read-tree", "HEAD"], env)
        _git(root, ["add", "-A"], env)
        forced = _overlay_paths(root, overlay)
        if forced:
            names = "\0".join(forced) + "\0"
            _git(root, ["add", "-f", "--pathspec-from-file=-", "--pathspec-file-nul"], env, names)
        return _git(root, ["write-tree"], env).strip()


def _refuse_large_untracked(root: Path) -> None:
    """Raise when an untracked file is too big to belong in a code snapshot."""
    names = _git(root, ["ls-files", "--others", "--exclude-standard", "-z"]).split("\0")
    big = []
    for name in filter(None, names):
        path = root / name
        if path.is_symlink() or not path.is_file():
            continue
        size = path.stat().st_size
        if size > MAX_UNTRACKED_BYTES:
            big.append(f"{name} ({size} bytes)")
    if big:
        raise CodePinError(f"Untracked files too large for a code snapshot: {', '.join(big)}. Move or ignore them.")


def snap(root: Path = ROOT, overlay: Sequence[str] = OVERLAY) -> str:
    """
    Commit the working tree at `root` and keep the commit alive under `refs/simrl/code/<sha>`.

    The commit has `HEAD` as its parent and a fixed author and date, so equal content gives an equal sha.
    A working tree identical to `HEAD` returns `HEAD` itself.

    Args:
        root (Path): Repository root.
        overlay (Sequence[str]): Globs of ignored files to include, by default the experiment drivers and
            scratch plugins.

    Returns:
        str: The full commit sha.

    Raises:
        CodePinError: When an untracked file is larger than `MAX_UNTRACKED_BYTES`, or git fails.
    """
    root = Path(root)
    _refuse_large_untracked(root)
    tree = working_tree(root, overlay=overlay)
    head = _git(root, ["rev-parse", "HEAD"]).strip()
    if tree == _git(root, ["rev-parse", "HEAD^{tree}"]).strip():
        commit = head
    else:
        stamp = _git(root, ["log", "-1", "--format=%ct", "HEAD"]).strip()
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": _AUTHOR,
            "GIT_AUTHOR_EMAIL": _AUTHOR_EMAIL,
            "GIT_AUTHOR_DATE": f"{stamp} +0000",
            "GIT_COMMITTER_NAME": _AUTHOR,
            "GIT_COMMITTER_EMAIL": _AUTHOR_EMAIL,
            "GIT_COMMITTER_DATE": f"{stamp} +0000",
        }
        commit = _git(root, ["commit-tree", "--no-gpg-sign", "-p", head, "-m", "codepin snapshot", tree], env).strip()
    _git(root, ["update-ref", f"{REF_PREFIX}{commit}", commit])
    return commit
