"""Workspaces: the directories code runs in, and how they are made, listed, run in and removed.

A workspace is a git worktree that holds the code at one commit, the gitignored scripts of its owner, and links
to the data every workspace shares. A dev workspace has a branch and an entry in the registry and is removed only
when a person agrees. A replay workspace is detached at one commit and is removed by age.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gitwt  # noqa: E402
import pin  # noqa: E402
import registry  # noqa: E402
import workspace_close  # noqa: E402
import workspace_dev  # noqa: E402
import workspace_guard  # noqa: E402
import workspace_replay  # noqa: E402
import workspace_run  # noqa: E402
from workspace_dev import WorkspaceLimit  # noqa: E402
from workspace_store import ROOT, WorkspaceError  # noqa: E402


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
    refresher = sub.add_parser("refresh", help="Recompute the auto block of a workspace, or of every active one.")
    refresher.add_argument("name", nargs="?", help="A live workspace, or every active one when left out.")
    runner = sub.add_parser("run", help="Run the command after -- pinned to a workspace, root, or a commit.")
    runner.add_argument("target", nargs="?", help="'root' for the main checkout's current state.")
    runner.add_argument("--commit", help="Run an existing commit instead.")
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
    collect = sub.add_parser("gc", help="Delete replay workspaces not run recently.")
    collect.add_argument("--older-than-days", type=float, required=True)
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
            commit=args.commit,
            root=args.root,
            announce=lambda sha: print(f"workspace: running on {sha}", file=sys.stderr),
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
            f"The workspace changed while the command ran: {shown}{more}. "
            f"The results are not tied to {result.commit}. Write results under outputs/.",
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
            command changed the workspace it ran in, whatever the command returned, 127 when the command is not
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
        if args.command == "refresh":
            for refreshed_name in workspace_dev.refresh(args.name, root=args.root):
                print(refreshed_name)
            return 0
        if args.command == "merge":
            result = workspace_close.merge(args.name, yes=args.yes, root=args.root)
            print(result.plan)
            return 0
        if args.command == "discard":
            result = workspace_close.discard(args.name, yes=args.yes, root=args.root)
            print(result.plan)
            return 0
        if args.command == "gc":
            for path in workspace_replay.gc_replays(args.older_than_days, args.root):
                print(path)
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
