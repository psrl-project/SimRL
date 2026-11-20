"""Pin a run to the code it ran on, and say which code that was.

The conda environment's editable install maps `srl` to one fixed directory, so a script started outside the
repository root imports that directory whatever checkout the caller is in. Two runs are comparable only when they
imported the same `srl`. This module snapshots a working tree into a commit, starts a process in a tree with that
tree first on `PYTHONPATH`, and reports the identity of the `srl` a process imported. `workspace.py` decides which
tree a run starts in.

Usage:
    python workflow/_shared/scripts/pin.py snap
    python workflow/_shared/scripts/pin.py identity
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gitwt  # noqa: E402
import registry  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
REF_PREFIX = "refs/simrl/code/"
OVERLAY = (
    "workflow/validate/experiments/*.py",
    "workflow/analysis/experiments/*.py",
)
"""Gitignored drivers that a snapshot must still hold. They define the run, unlike scratch plugins."""
STAGED_PREFIX = ".carry-"
"""Prefix of the name a script has while `workspace_placement.carry` copies it. It matches the driver globs, so a
snapshot must skip it."""
_KINDS = {stat.S_IFREG: "file", stat.S_IFLNK: "link", stat.S_IFDIR: "dir", 0o160000: "gitlink"}
"""Kind of an entry by the file type bits of its mode. `0o160000` is the mode git gives a submodule."""
_GIT_EXEC_BIT = 0o100
"""The only permission bit git records for a regular file, `100755` against `100644`."""
_HASH_BATCH = 256
"""Files per `git hash-object` call, so that its command line stays short."""
MAX_UNTRACKED_BYTES = 20_000_000
FINGERPRINT_EXCLUDE = ("docs", "notes", "tests", "*.md")
"""Paths a fingerprint drops. None of them can change what a run does, and the main checkout is shared, so a note
another session writes during a run must not invalidate it. A git pathspec wildcard crosses `/`, so `*.md` covers
every markdown file at any depth."""
ENV_FINGERPRINT = "SIMRL_CODE_FINGERPRINT"
ENV_COMMIT = "SIMRL_CODE_COMMIT"
ENV_ROOT = "SIMRL_CODE_ROOT"
SCRATCH_BASE = Path("/tmp/simrl_analysis")
"""Local-disk directory that holds one scratch directory per code root."""
_JOIN_HINT = "To replay an earlier run use workspace.py run --commit <sha>, where <sha> is the commit its rows record."
_AUTHOR = "simrl-pin"
_AUTHOR_EMAIL = "pin@simrl.invalid"


class PinError(RuntimeError):
    """A run cannot be tied to the code it used."""


class CodeMismatch(PinError):
    """A recorded run and the process reading it are pinned to different commits."""


def matches(rel: str, patterns: Sequence[str]) -> bool:
    """
    Return whether the relative path `rel` matches any of `patterns` as a whole.

    A pattern matches level by level, as `Path.glob` does: `*` never crosses a `/`, a hidden name matches `*`, and a
    path with more or fewer levels than the pattern does not match.

    Args:
        rel (str): A path relative to the root of a checkout, with `/` as the separator.
        patterns (Sequence[str]): Globs relative to the root of a checkout.

    Returns:
        bool: Whether any pattern matches.
    """
    path = PurePosixPath(rel)
    return any(len(path.parts) == len(PurePosixPath(p).parts) and path.match(p) for p in patterns)


def _overlay_entries(root: Path, patterns: Sequence[str]) -> list[Path]:
    """Return every entry under `root` that matches any of `patterns`, whatever its kind, but a staging leftover.

    A file whose name starts with `STAGED_PREFIX` is skipped. `workspace_placement.carry` stages a copy under that
    name and removes it on every failure it can see, but a `kill -9` leaves it, and it matches `patterns`, so
    without this it would change the snapshot hash of the checkout it sits in.
    """
    return [path for pattern in patterns for path in root.glob(pattern) if not path.name.startswith(STAGED_PREFIX)]


def _overlay_paths(root: Path, patterns: Sequence[str]) -> list[str]:
    """Return the files under `root` that match any of `patterns`, relative and sorted, but a staging leftover."""
    return sorted({path.relative_to(root).as_posix() for path in _overlay_entries(root, patterns) if path.is_file()})


def _add_ignored(root: Path, paths: Sequence[str], env: Mapping[str, str]) -> None:
    """Add the ignored files `paths` of the checkout `root` to the index in `env`."""
    if paths:
        args = ["add", "-f", "--pathspec-from-file=-", "--pathspec-file-nul"]
        gitwt.run_git(root, args, env, "\0".join(paths) + "\0")


def working_tree(
    root: Path,
    *,
    index_file: Path | None = None,
    object_dir: Path | None = None,
    overlay: Sequence[str] = (),
    exclude: Sequence[str] = (),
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
        exclude (Sequence[str]): Git pathspecs dropped from the tree whether or not git tracks them, so the hash
            cannot change when one of them does.

    Returns:
        str: The tree hash.
    """
    root = Path(root)
    with contextlib.ExitStack() as stack:
        if index_file is None:
            index_file = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="pin-index-"))) / "index"
        index_file = Path(index_file)
        index_file.unlink(missing_ok=True)
        env = gitwt.git_env(root, index_file=index_file, object_dir=object_dir)
        # An empty index would drop a tracked file that also matches `.gitignore`.
        gitwt.run_git(root, ["read-tree", "HEAD"], env)
        gitwt.run_git(root, ["add", "-A"], env)
        _add_ignored(root, _overlay_paths(root, overlay), env)
        if exclude:
            # After `add -A`, so a path is dropped whether it came from HEAD or from the working tree.
            gitwt.run_git(root, ["rm", "--cached", "-r", "-q", "--ignore-unmatch", "--", *exclude], env)
        return gitwt.run_git(root, ["write-tree"], env).strip()


def _refuse_large_untracked(root: Path) -> None:
    """Raise when an untracked file is too big to belong in a code snapshot."""
    names = gitwt.run_git(root, ["ls-files", "--others", "--exclude-standard", "-z"]).split("\0")
    big = []
    for name in filter(None, names):
        path = root / name
        if path.is_symlink() or not path.is_file():
            continue
        size = path.stat().st_size
        if size > MAX_UNTRACKED_BYTES:
            big.append(f"{name} ({size} bytes)")
    if big:
        raise PinError(f"Untracked files too large for a code fingerprint: {', '.join(big)}. Move or ignore them.")


def fingerprint(root: Path = ROOT) -> str:
    """
    Return the hash of the code at `root`, excluding `FINGERPRINT_EXCLUDE`.

    It is a git tree hash and nothing else: no commit is made, no ref is written, and the index, the branches and
    `HEAD` of `root` are untouched. Equal content gives an equal hash, so two runs are comparable exactly when
    their fingerprints match, and two of them can be handed to `git diff` to name the files that moved between
    them.

    Args:
        root (Path): A checkout of the repository.

    Returns:
        str: The tree hash.

    Raises:
        PinError: When an untracked file is larger than `MAX_UNTRACKED_BYTES`, which would make every run slow.
        GitError: When git fails.
    """
    root = Path(root)
    _refuse_large_untracked(root)
    return working_tree(root, exclude=FINGERPRINT_EXCLUDE)


def snap(root: Path = ROOT, overlay: Sequence[str] = OVERLAY) -> str:
    """
    Commit the working tree at `root` and keep the commit alive under `refs/simrl/code/<sha>`.

    The commit has `HEAD` as its parent and a fixed author and date, so equal content gives an equal sha.
    A working tree identical to `HEAD` returns `HEAD` itself.

    Args:
        root (Path): Repository root.
        overlay (Sequence[str]): Globs of ignored files to include, by default the experiment drivers.

    Returns:
        str: The full commit sha.

    Raises:
        PinError: When an untracked file is larger than `MAX_UNTRACKED_BYTES`.
        GitError: When git fails.
    """
    root = Path(root)
    _refuse_large_untracked(root)
    tree = working_tree(root, overlay=overlay)
    head = gitwt.run_git(root, ["rev-parse", "HEAD"]).strip()
    if tree == gitwt.run_git(root, ["rev-parse", "HEAD^{tree}"]).strip():
        commit = head
    else:
        stamp = gitwt.run_git(root, ["log", "-1", "--format=%ct", "HEAD"]).strip()
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": _AUTHOR,
            "GIT_AUTHOR_EMAIL": _AUTHOR_EMAIL,
            "GIT_AUTHOR_DATE": f"{stamp} +0000",
            "GIT_COMMITTER_NAME": _AUTHOR,
            "GIT_COMMITTER_EMAIL": _AUTHOR_EMAIL,
            "GIT_COMMITTER_DATE": f"{stamp} +0000",
        }
        commit = gitwt.run_git(
            root, ["commit-tree", "--no-gpg-sign", "-p", head, "-m", "pin snapshot", tree], env
        ).strip()
    gitwt.run_git(root, ["update-ref", f"{REF_PREFIX}{commit}", commit])
    return commit


def _kind(mode: int) -> str:
    """Return the kind of the entry with file mode `mode`: file, link, dir, gitlink or other."""
    return _KINDS.get(stat.S_IFMT(mode), "other")


def _commit_overlay(tree: Path, commit: str, overlay: Sequence[str]) -> dict[str, tuple[int, str]]:
    """Return the entries of `commit` that match `overlay` as relative path to file mode and blob sha.

    A name that starts with `STAGED_PREFIX` is skipped, as on the working-tree side.
    """
    listing = gitwt.run_git(tree, ["ls-tree", "-r", "-z", "--full-tree", commit])
    entries = {}
    for line in filter(None, listing.split("\0")):
        meta, _, rel = line.partition("\t")
        mode, _, sha = meta.split(" ")
        if matches(rel, overlay) and not PurePosixPath(rel).name.startswith(STAGED_PREFIX):
            entries[rel] = (int(mode, 8), sha)
    return entries


def _blob_shas(tree: Path, rels: Sequence[str]) -> dict[str, str]:
    """Return the blob sha of each file `rels` under `tree` as it lies on disk, without writing an object.

    Raises:
        GitError: When git cannot hash the files, or answers with another number of shas than files.
    """
    shas: dict[str, str] = {}
    for start in range(0, len(rels), _HASH_BATCH):
        batch = rels[start : start + _HASH_BATCH]
        answer = gitwt.run_git(tree, ["hash-object", "--no-filters", "--", *batch]).split()
        if len(answer) != len(batch):
            raise gitwt.GitError(f"git hash-object gave {len(answer)} shas for {len(batch)} files in {tree}.")
        shas.update(zip(batch, answer, strict=True))
    return shas


def overlay_deviations(tree: Path, commit: str, overlay: Sequence[str] = OVERLAY) -> list[str]:
    """
    Return where the working tree `tree` and `commit` disagree about the files that match `overlay`.

    The drivers are ignored by git, so `git status` never shows them, yet `snap` puts them into a commit and so they
    are part of its identity. A checkout is the commit only when this returns an empty list. Every kind of entry
    counts on the working-tree side, so a directory or a dangling link where the commit has a driver, or none, is a
    deviation. A name that starts with `STAGED_PREFIX` is ignored on both sides. Nothing in the repository changes.

    A path deviates when one side lacks it, when the kinds differ (file, link, directory), when two files differ in
    content or in the executable bit that git records, or when two links point elsewhere.

    Args:
        tree (Path): The root of the checkout to compare.
        commit (str): The commit that the checkout is meant to be.
        overlay (Sequence[str]): Globs of the files to compare, relative to the root of a checkout.

    Returns:
        list[str]: The repository paths that deviate, separated by `/` and sorted. A name that is not UTF-8 keeps
            its surrogate escapes, as `gitwt.run_git` carries it.

    Raises:
        GitError: When git cannot read `tree` or `commit`.
    """
    tree = Path(tree)
    committed = _commit_overlay(tree, commit, overlay)
    working = {path.relative_to(tree).as_posix(): os.lstat(path).st_mode for path in _overlay_entries(tree, overlay)}
    deviations = set(working.keys() ^ committed.keys())
    to_hash = []
    for rel in working.keys() & committed.keys():
        mode, (commit_mode, sha) = working[rel], committed[rel]
        kind = _kind(mode)
        if kind != _kind(commit_mode) or kind not in ("file", "link"):
            deviations.add(rel)
        elif kind == "link":
            if os.readlink(tree / rel) != gitwt.run_git(tree, ["cat-file", "blob", sha]):
                deviations.add(rel)
        elif bool(mode & _GIT_EXEC_BIT) != bool(commit_mode & _GIT_EXEC_BIT):
            deviations.add(rel)
        else:
            to_hash.append(rel)
    on_disk = _blob_shas(tree, sorted(to_hash))
    deviations.update(rel for rel, sha in on_disk.items() if sha != committed[rel][1])
    return sorted(deviations)


def resolve_commit(root: Path, ref: str) -> str:
    """
    Return the full sha of `ref`, which must name a commit.

    Raises:
        GitError: When `ref` names no commit.
    """
    return gitwt.run_git(Path(root), ["rev-parse", "--verify", f"{ref}^{{commit}}"]).strip()


def launch(tree: Path, fingerprint: str, argv: Sequence[str], **run_kwargs) -> subprocess.CompletedProcess:
    """
    Run `argv` with `tree` as its working directory and first on `PYTHONPATH`, pinned to `fingerprint`.

    Args:
        tree (Path): The checkout the code comes from, recorded as `SIMRL_CODE_ROOT`.
        fingerprint (str): The fingerprint of `tree`, recorded as `SIMRL_CODE_FINGERPRINT`.
        argv (Sequence[str]): The command.
        **run_kwargs: Passed to `subprocess.run`. An `env` mapping is merged over the parent's environment.

    Returns:
        subprocess.CompletedProcess: The finished process. `check` is never set.
    """
    tree = Path(tree).resolve()
    env = {**os.environ, **(run_kwargs.pop("env", None) or {})}
    env["PYTHONPATH"] = os.pathsep.join([str(tree), *filter(None, [env.get("PYTHONPATH")])])
    env[ENV_FINGERPRINT] = fingerprint
    env[ENV_ROOT] = str(tree)
    return subprocess.run(list(argv), cwd=tree, env=env, check=False, **run_kwargs)


def _engine_file() -> str | None:
    """Return the compiled engine extension `srl` would import, or None when there is none."""
    spec = importlib.util.find_spec("srl._engine_cpp")
    return str(Path(spec.origin).resolve()) if spec is not None and spec.origin else None


def _srl_file() -> str:
    """Return the file of the `srl` package this process imported."""
    import srl

    return str(Path(srl.__file__).resolve())


def identity() -> dict[str, str | None]:
    """Return the commit this process is pinned to, if any, and the `srl` file it imported."""
    from srl.telemetry.manifest import code_state

    return {**code_state(), "srl_file": _srl_file()}


def _checkouts(tree: Path) -> list[Path]:
    """Return the working trees of the repository `tree` belongs to.

    Raises:
        PinError: When the checkouts cannot be listed from `tree`.
    """
    try:
        return [entry.path.resolve() for entry in gitwt.list_worktrees(tree) if not entry.bare]
    except gitwt.GitError as error:
        raise PinError(f"The checkouts of the repository cannot be listed from {tree}: {error}") from error


def launched_identity() -> dict[str, str | None]:
    """
    Return `identity()` after checking that `pin` started this process and its code came from the pinned tree.

    The code checked is `srl`, its engine, this file, `gitwt`, and the main script when it lies in another
    checkout of the repository. A main script of no checkout, such as an installed `pytest`, and a process with
    no main file are fine.

    Raises:
        PinError: When the process was not started by `launch`, or any of that code came from outside the
            pinned tree.
    """
    root, commit = os.environ.get(ENV_ROOT), os.environ.get(ENV_COMMIT)
    if not root or not commit:
        raise PinError(
            "This process was not started by pin, so its code is not pinned. "
            "Start it with python workflow/_shared/scripts/workspace.py run <workspace> -- <command>. " + _JOIN_HINT
        )
    tree = Path(root).resolve()
    loaded = [_srl_file(), _engine_file(), str(Path(__file__).resolve()), str(Path(gitwt.__file__).resolve())]
    outside = [path for path in loaded if path and not Path(path).is_relative_to(tree)]
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if not outside and main_file:
        main = Path(main_file).resolve()
        if not main.is_relative_to(tree) and any(main.is_relative_to(checkout) for checkout in _checkouts(tree)):
            outside.append(str(main))
    if outside:
        raise PinError(
            f"Code was loaded from {outside}, outside the pinned tree {tree}. "
            "Use paths relative to the tree, never an absolute path into another checkout."
        )
    return identity()


def code_root(default: Path) -> Path:
    """Return the pinned tree this process runs in when `pin` started it, otherwise `default`."""
    value = os.environ.get(ENV_ROOT)
    return Path(value) if value else Path(default)


def scratch_root() -> Path:
    """
    Return the local-disk directory this process writes analysis replay traces to.

    It is named after the code root, so two workspaces replaying the same row never overwrite each other. A dev
    workspace gives its name, a replay workspace the 12 hex digits of its commit, and a process not started by `pin`
    the name of the checkout it runs in.

    Returns:
        Path: `SCRATCH_BASE` joined with the directory name of the resolved code root.

    Raises:
        PinError: When the code root has no directory name, such as `/`, so its scratch directory would be
            `SCRATCH_BASE` itself and shared by every code root.
    """
    root = code_root(ROOT)
    name = root.resolve().name
    if not name:
        raise PinError(
            f"The code root {str(root)!r} has no directory name, so it has no scratch directory of its own. "
            f"{ENV_ROOT} is {os.environ.get(ENV_ROOT)!r}."
        )
    return SCRATCH_BASE / name


_REPLAY_NAME = re.compile(r"[0-9a-f]{12}")


def _scratch_path(name: str) -> Path:
    """Return `SCRATCH_BASE / name`, after checking that `name` may own a scratch directory there.

    Raises:
        PinError: When `name` is not a registry name or twelve hex digits, or resolves outside `SCRATCH_BASE`.
    """
    if registry.name_problem(name) is not None and not _REPLAY_NAME.fullmatch(name):
        raise PinError(
            f"The name {name!r} is neither a registered workspace name nor twelve hex digits of a replay "
            "commit, so it has no scratch directory of its own."
        )
    candidate = SCRATCH_BASE / name
    # Read lexically, never resolving a symlink, so a link at the path is reported by the caller as a link, not
    # folded into this check by following it to wherever it points.
    if Path(os.path.normpath(candidate)).parent != Path(os.path.normpath(SCRATCH_BASE)):
        raise PinError(f"The name {name!r} resolves the scratch directory {candidate} outside {SCRATCH_BASE}.")
    return candidate


def scratch_size(name: str) -> int:
    """
    Return the bytes of the files under the scratch directory of `name`, 0 when it is absent.

    No symbolic link is followed, either at the path itself or for a subdirectory inside it.

    Args:
        name (str): A registered workspace name, or the twelve hex digits of a replay workspace's commit.

    Returns:
        int: The total size in bytes of every regular file under `SCRATCH_BASE / name`.

    Raises:
        PinError: When `name` cannot own a scratch directory, or the path is itself a symbolic link.
    """
    path = _scratch_path(name)
    if path.is_symlink():
        raise PinError(f"The scratch directory {path} is a symbolic link, so it is left and nothing is sized.")
    if not path.is_dir():
        return 0
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path, followlinks=False):
        for filename in filenames:
            entry = Path(dirpath, filename)
            if not entry.is_symlink():
                total += entry.stat().st_size
    return total


def remove_scratch(name: str) -> int:
    """
    Remove the scratch directory of `name` and return the bytes it held.

    Args:
        name (str): A registered workspace name, or the twelve hex digits of a replay workspace's commit.

    Returns:
        int: What `scratch_size` reported before removal, 0 when the directory was already absent.

    Raises:
        PinError: When `name` cannot own a scratch directory, or the path is a symbolic link, which is left.
    """
    path = _scratch_path(name)
    size = scratch_size(name)
    if path.is_dir():
        shutil.rmtree(path)
    return size


def require_same_code(recorded: Mapping[str, object] | None, what: str) -> None:
    """
    Raise unless this process is pinned to the commit that `recorded` was produced on.

    A process that `pin` started must also have imported `srl` and its engine from the pinned tree.

    Args:
        recorded (Mapping | None): The `code` field of a row or manifest.
        what (str): What is being checked, for the message, such as `Row p/arm`.

    Raises:
        CodeMismatch: When `recorded` has no commit, or this process is pinned to a different one or to none.
        PinError: When this process is pinned to the commit but imported `srl` from outside the pinned tree.
    """
    if not recorded or not recorded.get("commit"):
        raise CodeMismatch(
            f"{what} carries no code identity, so it cannot be checked against the code that produced it. "
            "Rerun it to record one."
        )
    pinned = os.environ.get(ENV_COMMIT)
    if pinned == recorded["commit"]:
        if os.environ.get(ENV_ROOT):
            launched_identity()
        return
    now = f"pinned to {pinned[:12]}" if pinned else "not pinned to a commit"
    raise CodeMismatch(
        f"{what} was recorded on commit {str(recorded['commit'])[:12]} but this process is {now}. Run it with "
        f"python workflow/_shared/scripts/workspace.py run --commit {recorded['commit']} -- <command>."
    )


def import_report() -> dict[str, str | None]:
    """Return where `srl` was imported from, and the directory the environment's editable install maps it to."""
    import srl

    target = None
    for finder in sys.meta_path:
        mapping = getattr(sys.modules.get(getattr(finder, "__module__", "")), "MAPPING", None)
        if isinstance(mapping, dict) and "srl" in mapping:
            target = mapping["srl"]
            break
    return {"srl_file": str(Path(srl.__file__).resolve()), "editable_target": target}


def check_import_root(root: Path, imported: Mapping[str, str | None] | None = None) -> str | None:
    """Return why `srl` was not imported from the `srl` directory of `root`, or None when it was."""
    found = imported or import_report()
    expected = Path(root).resolve() / "srl"
    if Path(str(found["srl_file"])).resolve().parent == expected:
        return None
    target = found["editable_target"]
    via = f" The environment's editable install maps srl to {target}." if target else ""
    return (
        f"srl was imported from {found['srl_file']}, which is outside this tree's srl {expected}.{via} "
        "Start the command with python workflow/_shared/scripts/workspace.py run <workspace> -- <command>. "
        + _JOIN_HINT
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run one subcommand and return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=ROOT, help="Any checkout of the repository.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("snap", help="Snapshot the working tree and print the commit.")
    sub.add_parser("identity", help="Print the identity of this process's srl. Only valid under a pinned run.")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))

    try:
        if args.command == "snap":
            print(snap(args.root))
        else:
            print(json.dumps(launched_identity(), indent=1))
    except (PinError, gitwt.GitError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
