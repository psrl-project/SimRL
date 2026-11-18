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

import argparse
import contextlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gitwt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
REF_PREFIX = "refs/simrl/code/"
OVERLAY = (
    "workflow/validate/experiments/*.py",
    "workflow/analysis/experiments/*.py",
)
"""Gitignored drivers that a pinned tree must still hold. They define the run, unlike scratch plugins."""
MAX_UNTRACKED_BYTES = 20_000_000
ENV_COMMIT = "SIMRL_CODE_COMMIT"
ENV_ROOT = "SIMRL_CODE_ROOT"
ENV_TOOLS = "SIMRL_TOOL_ROOT"
ENV_SOURCE = "SIMRL_CODE_SOURCE"
"""The checkout whose code was pinned, which `launch` records so that a main script started from it is noticed."""
_JOIN_HINT = "To join an earlier snapshot use run --commit <sha>, where codepin.py snap prints the sha."
_AUTHOR = "simrl-codepin"
_AUTHOR_EMAIL = "codepin@simrl.invalid"


class CodePinError(RuntimeError):
    """A run cannot be tied to the code it used."""


class CodeMismatch(CodePinError):
    """A recorded run and the process reading it are pinned to different commits."""


def _overlay_paths(root: Path, patterns: Sequence[str]) -> list[str]:
    """Return the files under `root` that match any of `patterns`, relative and sorted."""
    paths = (path for pattern in patterns for path in root.glob(pattern) if path.is_file())
    return sorted({path.relative_to(root).as_posix() for path in paths})


def _tools_dir(root: Path, tools: Path | None) -> Path:
    """
    Return the checkout that supplies the drivers and scratch plugins, as an absolute path.

    `root` itself is not checked, since the first git command run there says what is wrong with it.

    Raises:
        CodePinError: When `tools` is given and is not a directory, since a missing one would drop the drivers
            without a word.
    """
    if tools is None:
        return Path(root).resolve()
    chosen = Path(tools).resolve()
    if not chosen.is_dir():
        raise CodePinError(
            f"The tools directory {chosen} is not a directory, "
            "so the drivers and scratch plugins it should supply are missing."
        )
    return chosen


def _force_add(root: Path, source: Path, paths: Sequence[str], env: Mapping[str, str]) -> None:
    """Add the ignored files `paths` of the checkout `source` to the index in `env` of the repository at `root`."""
    if not paths:
        return
    args = ["add", "-f", "--pathspec-from-file=-", "--pathspec-file-nul"]
    if source.resolve() != root.resolve():
        # Git runs in `root`, which may lie inside `source`, so a plain path would be read from the directory it
        # runs in. The top of the explicit work tree anchors each path wherever the two checkouts are.
        args = ["--work-tree", str(source.resolve()), *args]
        paths = [f":(top,literal){path}" for path in paths]
    gitwt.run_git(root, args, env, "\0".join(paths) + "\0")


def _tracked(root: Path, env: Mapping[str, str]) -> set[str]:
    """Return the paths the index in `env` holds."""
    return set(filter(None, gitwt.run_git(root, ["ls-files", "-z"], env).split("\0")))


def _borrowable(paths: Sequence[str], taken: set[str]) -> list[str]:
    """
    Return the `paths` that a borrowed file may take without displacing anything in `taken`.

    A path is refused when it is taken itself, which lets the code root win and keeps a deletion in it a deletion.
    It is refused when a taken path lies under it, since a file would replace that directory, and when a parent of
    it is a taken file, since a directory would replace that file.
    """
    directories = {parent.as_posix() for path in taken for parent in PurePosixPath(path).parents} - {"."}
    return [
        path
        for path in paths
        if path not in taken
        and path not in directories
        and not any(parent.as_posix() in taken for parent in PurePosixPath(path).parents)
    ]


def working_tree(
    root: Path,
    *,
    index_file: Path | None = None,
    object_dir: Path | None = None,
    overlay: Sequence[str] = (),
    tools: Path | None = None,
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
        tools (Path | None): A second checkout to take overlay files from. A file is taken only when it displaces
            nothing of `root`: `root` has no file at that path, its index holds neither that path nor anything under
            it, and no parent of it is a file there. The index holds what `HEAD` tracks, what `add -A` stages and the
            overlay files of `root`. None means `root`, so nothing is borrowed.

    Returns:
        str: The tree hash.

    Raises:
        CodePinError: When `tools` is not a directory.
    """
    root = Path(root)
    tools = _tools_dir(root, tools)
    with contextlib.ExitStack() as stack:
        if index_file is None:
            index_file = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="codepin-index-"))) / "index"
        index_file = Path(index_file)
        index_file.unlink(missing_ok=True)
        env = gitwt.git_env(root, index_file=index_file, object_dir=object_dir)
        # An empty index would drop a tracked file that also matches `.gitignore`.
        gitwt.run_git(root, ["read-tree", "HEAD"], env)
        borrowing = tools != root.resolve()
        # What `HEAD` tracks is listed before `add -A` drops a file the working tree deleted, which stays deleted.
        committed = _tracked(root, env) if borrowing else set()
        gitwt.run_git(root, ["add", "-A"], env)
        _force_add(root, root, _overlay_paths(root, overlay), env)
        if borrowing:
            _force_add(root, tools, _borrowable(_overlay_paths(tools, overlay), committed | _tracked(root, env)), env)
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
        raise CodePinError(f"Untracked files too large for a code snapshot: {', '.join(big)}. Move or ignore them.")


def snap(root: Path = ROOT, overlay: Sequence[str] = OVERLAY, tools: Path | None = None) -> str:
    """
    Commit the working tree at `root` and keep the commit alive under `refs/simrl/code/<sha>`.

    The commit has `HEAD` as its parent and a fixed author and date, so equal content gives an equal sha.
    A working tree identical to `HEAD` returns `HEAD` itself.

    Args:
        root (Path): Repository root.
        overlay (Sequence[str]): Globs of ignored files to include, by default the experiment drivers.
        tools (Path | None): The checkout the overlay files are taken from when `root` has none at that path, see
            `working_tree`. None means `root`.

    Returns:
        str: The full commit sha.

    Raises:
        CodePinError: When an untracked file is larger than `MAX_UNTRACKED_BYTES`, or `tools` is not a directory.
        GitError: When git fails.
    """
    root = Path(root)
    _refuse_large_untracked(root)
    tree = working_tree(root, overlay=overlay, tools=tools)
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
            root, ["commit-tree", "--no-gpg-sign", "-p", head, "-m", "codepin snapshot", tree], env
        ).strip()
    gitwt.run_git(root, ["update-ref", f"{REF_PREFIX}{commit}", commit])
    return commit


def trees_root(root: Path = ROOT) -> Path:
    """Return the gitignored directory of the main checkout that pinned trees are built in."""
    return gitwt.main_checkout(root) / "workflow" / "_shared" / "trees"


def resolve_commit(root: Path, ref: str) -> str:
    """
    Return the full sha of `ref`, which must name a commit.

    Raises:
        GitError: When `ref` names no commit.
    """
    return gitwt.run_git(Path(root), ["rev-parse", "--verify", f"{ref}^{{commit}}"]).strip()


def _is_own_tree(trees: Path, entry: Path) -> bool:
    """
    Return whether `entry` of the trees directory is a tree `materialize` built.

    Such a tree is a real directory named by 12 hex digits, with the lock file `materialize` leaves beside it.
    Anything else in the directory is not codepin's to remove.
    """
    return (
        re.fullmatch(r"[0-9a-f]{12}", entry.name) is not None
        and not entry.is_symlink()
        and entry.is_dir()
        and (trees / f".lock-{entry.name}").exists()
    )


def _holds_changes(root: Path, tree: Path) -> bool:
    """
    Return whether git sees a change in `tree`.

    A directory git cannot read as a worktree holds none, and neither does a locked one, which is a build that
    was killed, whose files are all missing.
    """
    if not gitwt.is_linked_worktree(tree) or gitwt.is_locked(root, tree):
        return False
    try:
        return bool(gitwt.changes(tree))
    except gitwt.GitError:
        return False


def _link_shared(root: Path, tree: Path) -> None:
    """Link the untracked directories every tree shares with `root`: run outputs and third-party checkouts."""
    pairs = [(root / "outputs", tree / "outputs")]
    third_party = root / "third_party"
    if third_party.is_dir():
        pairs += [(child, tree / "third_party" / child.name) for child in third_party.iterdir()]
    for source, link in pairs:
        if source.exists() and not link.exists() and not link.is_symlink():
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(source.resolve())


def _trees_dir(root: Path, trees: Path | None) -> Path:
    """Return the absolute directory trees are built in, `trees` when given and the main checkout's otherwise."""
    return Path(trees).resolve() if trees is not None else trees_root(root)


def materialize(commit: str, root: Path = ROOT, trees: Path | None = None) -> Path:
    """
    Return a clean detached worktree of `commit`, building it when it is missing, at another commit, or left
    locked by a build that was killed.

    The registration of any other worktree of the repository is left alone, so a worktree whose directory is
    missing on this machine stays registered. A command only starts after the build finished and git dropped
    its lock, so a locked tree never holds results.

    Args:
        commit (str): A commit of the repository at `root`.
        root (Path): Repository root.
        trees (Path | None): Directory the trees are built in. None means `trees_root(root)`.

    Returns:
        Path: The tree, `<trees>/<first 12 of the sha>`, with `outputs/` and third-party checkouts linked in.

    Raises:
        CodePinError: When the tree holds changes, such as files a command wrote into it. The tree is kept so that
            nothing a run produced is deleted.
        GitError: When `commit` is unknown or git cannot build the tree.
    """
    root = Path(root)
    trees = _trees_dir(root, trees)
    commit = resolve_commit(root, commit)
    trees.mkdir(parents=True, exist_ok=True)
    tree = trees / commit[:12]
    with gitwt.file_lock(trees / f".lock-{commit[:12]}"):
        if (tree.exists() or tree.is_symlink()) and (gitwt.head_of(tree) != commit or gitwt.is_locked(root, tree)):
            gitwt.remove_worktree(root, tree)
        if not tree.exists():
            gitwt.add_worktree(root, tree, commit)
        _link_shared(gitwt.main_checkout(root), tree)
        changed = gitwt.changes(tree)
        if changed:
            raise CodePinError(
                f"The pinned tree {tree} holds changes: {', '.join(changed[:5])}. "
                "A command run in it wrote there. Write results under outputs/ or to an absolute path "
                f"outside the tree. If it holds nothing you need, remove it with git worktree remove --force {tree}, "
                "never git worktree prune."
            )
        (trees / f".used-{commit[:12]}").touch()
    return tree


def launch(
    commit: str,
    argv: Sequence[str],
    *,
    root: Path = ROOT,
    trees: Path | None = None,
    tools: Path | None = None,
    **run_kwargs,
) -> subprocess.CompletedProcess:
    """
    Run `argv` with the tree of `commit` as its working directory and first on `PYTHONPATH`.

    Args:
        commit (str): A commit of the repository at `root`.
        argv (Sequence[str]): The command.
        root (Path): Repository root, the checkout whose code is pinned, recorded as SIMRL_CODE_SOURCE.
        trees (Path | None): Directory the trees are built in. None means `trees_root(root)`.
        tools (Path | None): The checkout that holds the scratch plugins of the analysis unit, recorded as
            SIMRL_TOOL_ROOT. None means root.
        **run_kwargs: Passed to `subprocess.run`. An `env` mapping is merged over the parent's environment.

    Returns:
        subprocess.CompletedProcess: The finished process. `check` is never set.
    """
    root = Path(root)
    trees = _trees_dir(root, trees)
    tools = _tools_dir(root, tools)
    commit = resolve_commit(root, commit)
    tree = materialize(commit, root, trees)
    env = {**os.environ, **(run_kwargs.pop("env", None) or {})}
    env["PYTHONPATH"] = os.pathsep.join([str(tree), *filter(None, [env.get("PYTHONPATH")])])
    env[ENV_COMMIT] = commit
    env[ENV_ROOT] = str(tree)
    env[ENV_TOOLS] = str(tools)
    env[ENV_SOURCE] = str(root.resolve())
    return subprocess.run(list(argv), cwd=tree, env=env, check=False, **run_kwargs)


def _last_use(trees: Path, tree: Path) -> float:
    """Return when a tree was last launched, or when it was built if it never was."""
    marker = trees / f".used-{tree.name}"
    return (marker if marker.exists() else tree).stat().st_mtime


def gc(older_than_days: float, root: Path = ROOT, trees: Path | None = None) -> list[Path]:
    """
    Delete trees not launched for `older_than_days`. The commits stay reachable through their refs.

    Only entries `materialize` built are considered, see `_is_own_tree`. Every other entry of the directory is
    skipped without a word, whatever it holds. A tree is skipped when another process holds its lock, when it was
    launched again before gc held the lock, or when git sees changes in it, so a result a run wrote there is
    kept. Output that git ignores is not protected. No registration but the removed trees' own is touched.

    Returns:
        list[Path]: The trees removed.

    Raises:
        GitError: When a tree that qualified for removal could not be removed. It names that tree, and the trees after
            it in sorted order are not visited.
    """
    trees = _trees_dir(root, trees)
    if not trees.is_dir():
        return []
    cutoff = time.time() - older_than_days * 86400
    removed = []
    for tree in sorted(trees.iterdir()):
        if not _is_own_tree(trees, tree) or _last_use(trees, tree) >= cutoff:
            continue
        with gitwt.file_lock(trees / f".lock-{tree.name}", blocking=False) as held:
            if not held or _last_use(trees, tree) >= cutoff or _holds_changes(Path(root), tree):
                continue
            gitwt.remove_worktree(Path(root), tree)
            (trees / f".used-{tree.name}").unlink(missing_ok=True)
            removed.append(tree)
    return removed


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


def launched_identity() -> dict[str, str | None]:
    """
    Return `identity()` after checking that `codepin` started this process and its code came from the pinned tree.

    The code checked is `srl`, its engine, this file, `gitwt`, and the main script when that is a file of the tool
    root or of the source checkout. A main script of neither, such as an installed `pytest`, and a process with no
    main file are fine. A process whose environment records no source checkout watches the tool root only.

    Raises:
        CodePinError: When the process was not started by `launch`, or any of that code came from outside the
            pinned tree.
    """
    root, commit = os.environ.get(ENV_ROOT), os.environ.get(ENV_COMMIT)
    if not root or not commit:
        raise CodePinError(
            "This process was not started by codepin, so its code is not pinned. "
            "Start it with python workflow/_shared/scripts/codepin.py run --snap -- <command>. " + _JOIN_HINT
        )
    tree = Path(root).resolve()
    loaded = [_srl_file(), _engine_file(), str(Path(__file__).resolve()), str(Path(gitwt.__file__).resolve())]
    outside = [path for path in loaded if path and not Path(path).is_relative_to(tree)]
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if main_file:
        main = Path(main_file).resolve()
        source = os.environ.get(ENV_SOURCE)
        watched = [tool_root().resolve(), *([Path(source).resolve()] if source else [])]
        if any(main.is_relative_to(checkout) for checkout in watched) and not main.is_relative_to(tree):
            outside.append(str(main))
    if outside:
        raise CodePinError(
            f"Code was loaded from {outside}, outside the pinned tree {tree}. "
            "Use paths relative to the tree, never an absolute path into another checkout."
        )
    return identity()


def code_root(default: Path) -> Path:
    """Return the pinned tree this process runs in when `codepin` started it, otherwise `default`."""
    value = os.environ.get(ENV_ROOT)
    return Path(value) if value else Path(default)


def tool_root() -> Path:
    """
    Return the checkout that holds the scratch plugins of the analysis unit.

    `launch` records it as `SIMRL_TOOL_ROOT`. A process that `codepin` did not start has no `SIMRL_TOOL_ROOT`, so it
    gets the checkout holding `codepin.py`.
    """
    value = os.environ.get(ENV_TOOLS)
    return Path(value) if value else ROOT


def require_same_code(recorded: Mapping[str, object] | None, what: str) -> None:
    """
    Raise unless this process is pinned to the commit that `recorded` was produced on.

    A process that `codepin` started must also have imported `srl` and its engine from the pinned tree.

    Args:
        recorded (Mapping | None): The `code` field of a row or manifest.
        what (str): What is being checked, for the message, such as `Row p/arm`.

    Raises:
        CodeMismatch: When `recorded` has no commit, or this process is pinned to a different one or to none.
        CodePinError: When this process is pinned to the commit but imported `srl` from outside the pinned tree.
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
        f"python workflow/_shared/scripts/codepin.py run --commit {recorded['commit']} -- <command>."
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
        "Start the command with python workflow/_shared/scripts/codepin.py run --snap -- <command>. " + _JOIN_HINT
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run one subcommand and return the process exit code."""
    # The command after -- is cut off before parsing, so argparse never sees its options.
    raw = list(sys.argv[1:] if argv is None else argv)
    command: list[str] = []
    if "--" in raw:
        cut = raw.index("--")
        raw, command = raw[:cut], raw[cut + 1 :]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="Repository whose code is snapshotted and whose trees are built."
    )
    parser.add_argument("--trees", type=Path, default=None, help="Directory the pinned trees are built in.")
    parser.add_argument(
        "--tools",
        type=Path,
        default=None,
        help="Checkout that supplies the ignored experiment drivers and the scratch plugins. Default: --root.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("snap", help="Snapshot the working tree and print the commit.")
    run = sub.add_parser("run", help="Run the command after -- on a pinned tree.")
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--snap", action="store_true", help="Pin the current working tree.")
    which.add_argument("--commit", help="Pin an existing commit.")
    mat = sub.add_parser("materialize", help="Build the tree of a commit and print its path.")
    mat.add_argument("commit")
    sub.add_parser("identity", help="Print the identity of this process's srl. Only valid under run.")
    collect = sub.add_parser("gc", help="Delete trees not launched recently.")
    collect.add_argument("--older-than-days", type=float, required=True)
    args = parser.parse_args(raw)

    try:
        if args.command == "snap":
            print(snap(args.root, tools=args.tools))
        elif args.command == "materialize":
            print(materialize(args.commit, args.root, args.trees))
        elif args.command == "identity":
            print(json.dumps(launched_identity(), indent=1))
        elif args.command == "gc":
            for path in gc(args.older_than_days, args.root, args.trees):
                print(path)
        else:
            if not command:
                parser.error("run needs a command after --.")
            commit = snap(args.root, tools=args.tools) if args.snap else resolve_commit(args.root, args.commit)
            print(f"codepin: running on {commit}", file=sys.stderr)
            try:
                code = launch(commit, command, root=args.root, trees=args.trees, tools=args.tools).returncode
            except FileNotFoundError as error:
                print(f"Cannot start the command: {error}.", file=sys.stderr)
                return 127
            return 128 - code if code < 0 else code
    except (CodePinError, gitwt.GitError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
