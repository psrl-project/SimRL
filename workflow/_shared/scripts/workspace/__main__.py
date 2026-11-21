"""Workspaces: the directories code runs in, and how they are made, listed, run in and removed.

A workspace is a git worktree that holds the code at one commit, the gitignored scripts of its owner, and links
to the data every workspace shares. A dev workspace has a branch and an entry in the registry and is removed only
when a person agrees.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

# `python workflow/_shared/scripts/workspace` puts this directory on `sys.path[0]`, not its parent, so the package
# would not be importable. The directory itself must leave the path too: its `git.py` and `run.py` would shadow
# top-level modules of those names.
_PACKAGE_DIR = Path(__file__).resolve().parent
sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != _PACKAGE_DIR]
sys.path.insert(0, str(_PACKAGE_DIR.parent))

from workspace import close as workspace_close  # noqa: E402
from workspace import dev as workspace_dev  # noqa: E402
from workspace import git as gitwt  # noqa: E402
from workspace import guard as workspace_guard  # noqa: E402
from workspace import identity as pin  # noqa: E402
from workspace import registry  # noqa: E402
from workspace import run as workspace_run  # noqa: E402
from workspace.dev import WorkspaceLimit  # noqa: E402
from workspace.store import ROOT, WorkspaceError  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    """Return the parser of the command line, one subparser per command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=ROOT, help="Any checkout of the repository.")
    sub = parser.add_subparsers(dest="command", required=True)
    creator = sub.add_parser("new", help="Make a dev workspace and print its path.")
    creator.add_argument("name")
    creator.add_argument("--from", dest="source", required=True, help="'root' or the name of a live workspace.")
    creator.add_argument(
        "--why",
        required=True,
        help="One line saying what it is for. A value that starts with '-' is given as --why=-x.",
    )
    lister = sub.add_parser("ls", help="List the workspaces.")
    lister.add_argument("--json", action="store_true")
    sub.add_parser("check", help="Compare the registry with git and the disk.")
    candidate_lister = sub.add_parser("candidates", help="List the active leaves that can be merged or discarded.")
    candidate_lister.add_argument("--json", action="store_true")
    noter = sub.add_parser("note", help="Add a line to what a workspace changed relative to its parent.")
    noter.add_argument("name")
    noter.add_argument("text")
    runner = sub.add_parser("run", help="Run the command after -- pinned to a workspace or to root.")
    runner.add_argument("target", help="'root' for the main checkout.")
    merger = sub.add_parser("merge", help="Merge a dev workspace into its parent, or print the plan.")
    merger.add_argument("name")
    merger.add_argument("--yes", action="store_true", help="Also do it, after the user agreed to the plan.")
    discarder = sub.add_parser("discard", help="Discard a dev workspace, or print the plan.")
    discarder.add_argument("name")
    discarder.add_argument("--yes", action="store_true", help="Also do it, after the user agreed to the plan.")
    guard = sub.add_parser(
        "allows", help="Say whether an agent working in a directory may write the paths.", allow_abbrev=False
    )
    guard.add_argument("--cwd", type=Path, required=True, help="The working directory of the agent.")
    guard.add_argument("paths", nargs="+", metavar="PATH", help="A path relative to --cwd, or an absolute one.")
    return parser


def _split_command(raw: list[str]) -> tuple[list[str], list[str]]:
    """
    Cut the command of `run` off at the first `--`, so argparse never sees its options.

    Args:
        raw (list[str]): The arguments after the program name.

    Returns:
        tuple[list[str], list[str]]: The arguments for argparse, and the command. The command is empty, and `raw` is
            returned whole, for every subcommand but `run`, so a `--` there is argparse's own.
    """
    index = 0
    while index < len(raw) and raw[index].startswith("-"):
        index += 2 if raw[index] == "--root" else 1
    if raw[index : index + 1] != ["run"] or "--" not in raw[index:]:
        return raw, []
    cut = raw.index("--", index)
    return raw[:cut], raw[cut + 1 :]


def _run_command(args: argparse.Namespace, command: Sequence[str]) -> int:
    """Run `command` as the `run` subcommand asks and return its exit code, or why it could not start."""
    try:
        result = workspace_run.run(
            args.target,
            command,
            root=args.root,
            announce=lambda fingerprint: print(f"workspace: running on {fingerprint}", file=sys.stderr),
        )
    except FileNotFoundError as error:
        print(f"Cannot start the command: {error}.", file=sys.stderr)
        return 127
    except OSError as error:
        print(f"Cannot execute the command: {error}.", file=sys.stderr)
        return 126
    if result.changed:
        shown = ", ".join(result.changed[:5])
        more = f", and {len(result.changed) - 5} more" if len(result.changed) > 5 else ""
        print(
            f"The code changed while the command ran: {shown}{more}. "
            f"The results are not tied to {result.fingerprint}: either the command wrote into the tree (write results "
            "under outputs/) or another session edited the code while it ran (run a comparison in a dev workspace).",
            file=sys.stderr,
        )
        return workspace_run.EXIT_CHANGED
    return 128 - result.returncode if result.returncode < 0 else result.returncode


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run one subcommand of the command line and return the process exit code.

    Args:
        argv (Sequence[str] | None): The arguments after the program name, with the command of `run` after `--`.
            None means `sys.argv[1:]`.

    Returns:
        int: The exit code of the command for `run`, where a signal `n` gives `128 + n`. It is `EXIT_CHANGED` when the
            command changed the code it ran on, whatever the command returned, 127 when the command is not
            found, 126 when it cannot be executed, and 1 when a workspace, the registry or git fails, which for a step
            after the command ran is said in the message together with what the command returned. `new` gives 3
            when the limit of live workspaces is reached, `check` gives 1 when it found a problem, `allows` gives 0
            only when `workspace_guard.allows` found no reason to refuse and 2 otherwise, for a real refusal and for
            any exception it could not decide through alike, `merge` and `discard` give 0 for the plan and for doing
            it and 1 on any refusal, `merge` also on a conflict, and the other commands give 0.
    """
    raw, command = _split_command(list(sys.argv[1:] if argv is None else argv))
    parser = _parser()
    args = parser.parse_args(raw)

    if args.command == "allows":
        try:
            reasons = workspace_guard.allows(args.cwd, args.paths, args.root)
        except Exception as error:
            try:
                print(f"allows could not decide, so it refuses: {type(error).__name__}: {error}", file=sys.stderr)
            except OSError:
                with contextlib.suppress(Exception):
                    sys.stderr.close()
            return 2
        code = 2 if reasons else 0
        try:
            for reason in reasons:
                print(reason, file=sys.stderr)
        except OSError:
            with contextlib.suppress(Exception):
                sys.stderr.close()
        return code

    try:
        if args.command == "new":
            created = workspace_dev.new_dev(args.name, source=args.source, why=args.why, root=args.root)
            for warning in created.warnings:
                print(f"warning: {warning}", file=sys.stderr)
            print(created.path)
            return 0
        if args.command == "ls":
            rows = workspace_dev.describe(args.root)
            print(json.dumps(rows, indent=1) if args.json else workspace_dev.format_rows(rows))
            return 0
        if args.command == "check":
            problems, foreign = workspace_dev.check(args.root)
            print("\n".join(problems) if problems else "No problems.")
            print(f"{len(foreign)} other worktrees of the repository are not workspaces and were not touched.")
            return 1 if problems else 0
        if args.command == "candidates":
            rows = workspace_dev.candidates(args.root)
            print(json.dumps(rows, indent=1) if args.json else workspace_dev.format_candidates(rows))
            return 0
        if args.command == "note":
            workspace_dev.note(args.name, args.text, root=args.root)
            return 0
        if args.command == "merge":
            result = workspace_close.merge(args.name, yes=args.yes, root=args.root)
            print(result.plan)
            return 0
        if args.command == "discard":
            result = workspace_close.discard(args.name, yes=args.yes, root=args.root)
            print(result.plan)
            return 0
        if not command:
            parser.error("run needs a command after --.")
        return _run_command(args, command)
    except WorkspaceLimit as error:
        print(str(error), file=sys.stderr)
        return 3
    except (WorkspaceError, pin.PinError, gitwt.GitError, registry.RegistryError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
