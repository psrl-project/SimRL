"""The guards of the proposal subagent. They decide from the ledger, never from the hook's working directory,
because a subagent's `cd` does not persist between its Bash calls.

Neither guard is a sandbox. The write guard refuses the edit tools outside the workspace. The command guard refuses
the irreversible accidents and the main session's own commands, in the spellings it can read. It does not confine
writes, because Bash can redirect anywhere and any script the agent writes can run. What catches a write to the main
tree is `tier_check snapshot` before the dispatch and `tier_check check --unit proposal` after it.

The command guard cannot read a renamed or copied binary, a wrapper script the agent wrote, an alias, code
handed to any interpreter or to a shell (`python -c`, `python -` reading a pipe, `awk`, `perl -e` and the same shape
in any language), or anything behind a construct it refuses to read rather than guess at: `$(...)`, a backtick, a
heredoc, and a process substitution. The agent runs `git`, `python` and the two commands under their own names, and
the guard says so when it refuses the rest."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from typing import Any

from proposal import ledger, runner
from proposal.errors import ProposalError

ALLOWED_APPENDS = (
    "workflow/_shared/lessons.md",
    "workflow/proposal/memory/lessons.md",
)
"""Repository-relative files the agent may append to in the main checkout. `tier_check` holds them to append only."""


def payload(stdin_text: str) -> dict[str, Any]:
    """
    Return the hook payload a `PreToolUse` hook received.

    Raises:
        ProposalError: When it is not a JSON object, so a guard that cannot read its input refuses.
    """
    try:
        found = json.loads(stdin_text)
    except json.JSONDecodeError as error:
        raise ProposalError(f"The hook payload is not JSON: {error}") from error
    if not isinstance(found, dict):
        raise ProposalError("The hook payload is not an object.")
    return found


def target(found: dict[str, Any]) -> Any:
    """
    Return the path a tool call asks to write, as the hook named it, or None when it named none.

    `Edit` and `Write` name it `file_path` and `NotebookEdit` names it `notebook_path`.

    Raises:
        ProposalError: When `tool_input` is not an object, or both fields are present and differ, since the guard
            cannot tell which one the tool would write.
    """
    given = found.get("tool_input")
    if given is None:
        return None
    if not isinstance(given, dict):
        raise ProposalError("The hook payload's tool_input is not an object.")
    named = [given[key] for key in ("file_path", "notebook_path") if key in given]
    if len(named) == 2 and named[0] != named[1]:
        raise ProposalError(f"The tool call names two different paths, {named[0]!r} and {named[1]!r}.")
    return named[0] if named else None


def _append_verdict(main: Path, candidate: Path) -> list[str] | None:
    """
    Judge a write to one of `ALLOWED_APPENDS` in `main`.

    These two files are append-only, and an edit tool cannot append: `Write` truncates and `Edit` replaces interior
    text, so either would rewrite a file that exists to grow by one line at a time. An append goes through a Bash
    `>>`, which `tier_check` holds to the append rule. A write through a link at the path is refused for the same
    reason it is refused everywhere else.

    Returns:
        list[str] | None: None when `candidate` is not one of them, otherwise why not.
    """
    for rel in ALLOWED_APPENDS:
        if candidate != main / rel:
            continue
        if candidate.resolve() != main.resolve() / rel or candidate.is_symlink():
            return [f"{candidate} is reached through a symbolic link, so it is not written."]
        return [f"{candidate} is append-only, so an edit tool does not write it: append with `>>` in a Bash call."]
    return None


def implementing(main: Path) -> tuple[str, Path]:
    """
    Return the round being implemented and its workspace directory.

    The pointer is an index. It says which round to look at, and the round's own events say whether that round is still
    being implemented, so a stale pointer refuses rather than permits. The directory it names is not trusted either:
    the workspace its id names is looked up in the registry file, and the pointer's path must be that workspace's
    directory. Nothing here lists the workspaces or runs git per workspace, since the guard runs before every edit.

    Args:
        main (Path): The main checkout, where the ledger and the pointer live.

    Returns:
        tuple[str, Path]: The round id, and the directory of its workspace as the registry gives it.

    Raises:
        ProposalError: When there is no usable pointer, its round cannot be read or is not intact, its round is not in
            an implementing state, or its path is not the directory of the workspace its id names.
    """
    pointed = ledger.read_pointer(main)
    if pointed is None:
        raise ProposalError(
            "No non-interactive round is being implemented, so nothing may be written. The proposal subagent runs "
            "only while a round is open."
        )
    round_id = pointed["id"]
    workspace, n = ledger.parse_id(round_id)
    directory = ledger.round_dir(main, workspace, n)
    events = ledger.read(directory)
    if not events:
        raise ProposalError(f"The round {round_id} has no events to read, so nothing may be written.")
    kind, broken = ledger.damage(directory)
    if kind != "intact":
        raise ProposalError(f"The ledger of {round_id} is {kind}, so nothing may be written: {broken}")
    state = ledger.state(events)
    if state not in ledger.IMPLEMENTING:
        raise ProposalError(f"The round {round_id} is {state}, not being implemented, so nothing may be written.")
    row = runner.registered(main, workspace)
    if row["status"] != "active":
        raise ProposalError(f"The workspace {workspace} is {row['status']}, so nothing may be written.")
    tree = Path(row["path"])
    if Path(pointed["path"]).resolve() != tree.resolve():
        raise ProposalError(
            f"The pointer names {pointed['path']} for {round_id}, and the workspace {workspace} is at {tree}."
        )
    return round_id, tree


def decide_write(root: Path, main: Path, path: str) -> list[str]:
    """
    Return the reasons the agent may not write `path`, empty when it may.

    Args:
        root (Path): Any checkout of the repository.
        main (Path): The main checkout, where the ledger and the pointer live.
        path (str): The path the tool was asked to write, which must be absolute since the hook gives no directory to
            resolve a relative one against.

    Returns:
        list[str]: Why not.
    """
    if not isinstance(path, str) or not path.strip():
        return ["The tool named no path to write."]
    candidate = Path(path)
    if not candidate.is_absolute():
        return [f"The path {path!r} is not absolute, and the hook gives no directory to resolve it against."]
    _, tree = implementing(main)
    verdict = _append_verdict(main, candidate)
    if verdict is not None:
        return verdict
    done = runner.workspace(root, "allows", "--cwd", str(tree), path, check=False)
    if done.returncode == 0:
        return []
    said = (done.stderr or done.stdout).strip()
    return [said or f"workspace allows refused {path} with exit {done.returncode}."]


_PIP = re.compile(r"pip[0-9.]*")
_INSTALLERS = frozenset({"conda", "mamba", "micromamba"})
_INSTALL_WORDS = frozenset({"install", "uninstall"})
"""Words that make `pip` and the conda family change the environment every session shares."""
_GIT_READS = frozenset({
    "status", "diff", "log", "show", "rev-parse", "rev-list", "merge-base", "cat-file", "ls-files", "describe",
    "blame", "shortlog", "for-each-ref", "name-rev",
})
"""git subcommands that only read. Everything else counts as a write and needs `-C <this workspace>`."""
_GIT_NEVER = frozenset({
    "gc", "prune", "update-ref", "push", "tag", "notes", "replace", "maintenance", "repack", "reflog", "remote",
    "submodule", "fetch",
})
"""git subcommands that reach beyond one workspace or cannot be undone, refused even with `-C <this workspace>`."""
_GIT_FLAGS = frozenset({
    "--no-pager", "-P", "--paginate", "-p", "--no-optional-locks", "--literal-pathspecs", "--glob-pathspecs",
    "--noglob-pathspecs", "--icase-pathspecs", "--no-replace-objects", "--version", "--help", "-h",
})
"""The options git reads before its subcommand that change nothing about where or how it runs."""
_GIT_SENSITIVE_CONFIG = frozenset({"--global", "--system", "--file", "-f", "--blob", "--local", "--worktree"})
_WORKSPACE_REFUSED = frozenset({"new", "merge", "discard"})
_PROPOSAL_REFUSED = frozenset({"open", "close", "judge", "reseal", "repoint", "reviewed", "validated", "analysed"})
_UNREADABLE = frozenset({"eval", "xargs", "sudo", "su", "doas", "pkexec", "source"})
"""Words that reach a shell or run text the guard cannot see, wherever they sit in a command. A bare `.` is the same
as `source` only as the command word, so `_command_reasons` judges it there and nowhere else."""
_SHELLS = frozenset({"bash", "sh", "zsh", "dash"})
_SHELL_COMMAND = re.compile(r"-[A-Za-z]*c[A-Za-z]*")
_LAUNCHERS = frozenset({
    "env", "nohup", "time", "command", "builtin", "exec", "timeout", "nice", "stdbuf", "setsid", "ionice", "taskset",
})
"""Words that run the command after them. The guard looks past these for a word in `_UNREADABLE`."""
_RESERVED = frozenset({"{", "}", "!", "if", "then", "else", "elif", "do"})
"""Shell keywords that put a command after them. A command there is not in the position the guard reads, so they are
refused, and with them every `if`, `for` and `while` block, each of which needs one of these."""
_EXPANDING = frozenset("$*?[]{}")
_UNREADABLE_WHY = "The guard cannot read what this command would run, so run it directly."
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\+?=")
_GIT_ENVIRONMENT = re.compile(r"GIT_[A-Za-z0-9_]*\+?=")
_TOOL_WORD = re.compile(r"(proposal|workspace)(\.commands|\.__main__)?")
_REDIRECT_LEAD = re.compile(r"^[0-9]?[<>]")
"""A redirection in front of a command, which the shell consumes before it runs anything."""
_SEPARATORS = frozenset({"&&", "||", ";", "|", "&"})
"""The tokens shlex gives a separator of its own when it stands alone, which split one line into commands."""
_HIDES = ("$(", "`", "<<", "<(", ">(")
"""Constructs whose contents this guard does not read: a substitution, a backtick, a heredoc. A command
holding one is refused rather than cleared."""


def _tool_name(word: str) -> str:
    """
    Return the tool a word names, or an empty string when it names none the guard judges.

    The directory is dropped, `__main__.py` stands for the directory that holds it, and `-mNAME` stands for NAME so
    that `python -mpip` reads as `pip`.
    """
    if word.startswith("-m") and len(word) > 2 and not word.startswith("--"):
        word = word[2:]
    elif word.startswith("-"):
        return ""
    path = Path(word)
    name = path.parent.name if path.name == "__main__.py" else path.name
    found = _TOOL_WORD.fullmatch(name)
    return found.group(1) if found else name


def _subcommand(args: list[str]) -> tuple[str, list[str]]:
    """Return the subcommand of `proposal` or `workspace` and the words after it, skipping the `--root` option."""
    i = 0
    while i < len(args):
        word = args[i]
        if word == "--root":
            i += 2
        elif word.startswith("-"):
            i += 1
        else:
            return word, args[i + 1:]
    return "", []


def _git_config_reasons(rest: list[str]) -> list[str]:
    """Judge `git config`, which in a linked worktree writes a file every worktree shares, unless it is a user key."""
    if any(word.split("=", 1)[0] in _GIT_SENSITIVE_CONFIG for word in rest):
        return ["git config may not name another config file or scope, since the shared one reaches every workspace."]
    keys = [word for word in rest if not word.startswith("-")]
    if keys and not keys[0].lower().startswith("user."):
        return [f"git config writes a file every workspace shares, so only `user.` keys are set: {keys[0]}"]
    return []


def _git_reasons(tree: Path, args: list[str]) -> list[str]:
    """
    Judge the words after `git`.

    The options git reads before its subcommand are checked against a short list of harmless ones, since `-C`, `-c`,
    `--git-dir` and the like decide where git runs and what it executes. A write must be `git -C <this workspace>`
    with exactly one `-C`.
    """
    where, directories, i = None, 0, 0
    found: list[str] = []
    while i < len(args):
        word = args[i]
        if word == "-C" and i + 1 < len(args):
            where, directories, i = args[i + 1], directories + 1, i + 2
        elif word == "-c" and i + 1 < len(args):
            if not args[i + 1].lower().startswith("user."):
                found.append(f"git -c {args[i + 1]} could run a command or move the repository: only `user.` keys.")
            i += 2
        elif word in ("--config-env",) and i + 1 < len(args) or word.startswith("--config-env="):
            value = args[i + 1] if word == "--config-env" else word.split("=", 1)[1]
            if not value.lower().startswith("user."):
                found.append(f"git --config-env {value} could run a command or move the repository: only `user.`.")
            i += 2 if word == "--config-env" else 1
        elif word in _GIT_FLAGS:
            i += 1
        elif word.startswith("-"):
            found.append(f"git is given {word} before its subcommand, which the guard cannot judge.")
            i += 1
        else:
            break
    if directories > 1:
        found.append("git is given more than one -C, so it is not clear where it runs.")
    subcommand, rest = (args[i], args[i + 1:]) if i < len(args) else ("", [])
    if any(word.split("=", 1)[0] in ("--output", "--outpu", "--outp", "--out") for word in rest):
        found.append(f"git {subcommand} would write its output to a file of its own choosing.")
    if subcommand in _GIT_NEVER:
        found.append(f"git {subcommand} reaches beyond one workspace or cannot be undone, so it is not run.")
    elif subcommand == "worktree":
        if rest[:1] != ["list"]:
            found.append("git worktree changes the registration of workspaces, so only `git worktree list` is run.")
    elif subcommand and subcommand not in _GIT_READS:
        if subcommand == "config":
            found.extend(_git_config_reasons(rest))
        if where is None or not Path(where).is_absolute() or Path(where).resolve() != tree.resolve():
            found.append(f"a git write runs as `git -C {tree}`.")
    return found


def _scan(tree: Path, words: list[str]) -> list[str]:
    """Judge every word of one command that names a tool the guard knows, whatever its position."""
    found: list[str] = []
    for i, word in enumerate(words):
        name, after = _tool_name(word), words[i + 1:]
        bare = Path(word).name or word
        if bare in _UNREADABLE:
            found.append(f"{_UNREADABLE_WHY} It runs {bare!r}.")
        if name == "git":
            found.extend(_git_reasons(tree, after))
        elif name in ("workspace", "proposal"):
            subcommand, rest = _subcommand(after)
            refused = _WORKSPACE_REFUSED if name == "workspace" else _PROPOSAL_REFUSED
            if subcommand in refused:
                found.append(f"only the main session runs {name} {subcommand}.")
            if name == "proposal" and subcommand == "amend" and any(
                token.lower() == "person" or token.lower().endswith("=person") for token in rest
            ):
                found.append("an agent amends only as --by agent.")
        elif (_PIP.fullmatch(name) or name in _INSTALLERS) and _INSTALL_WORDS & set(after):
            found.append(f"{name} would change the environment every session shares.")
        elif name == "setup.py" and {"develop", "install"} & set(after):
            found.append("setup.py would change the environment every session shares.")
        if name in _SHELLS and any(_SHELL_COMMAND.fullmatch(token) for token in after):
            found.append(f"{_UNREADABLE_WHY} It is a shell given -c.")
    return found


def _command_reasons(words: list[str], start: int) -> list[str]:
    """
    Judge the command word of one command, which is `words[start]`, and a launcher's own flags.

    A word in `_UNREADABLE` is judged in `_scan` instead, since it reaches a shell wherever it sits in the command.
    A bare `.` is judged here only, since it is the `source` builtin only as the command word and is otherwise a path
    or a filter.
    """
    found: list[str] = []
    while start < len(words) and _REDIRECT_LEAD.match(words[start]):
        start += 1
    if start >= len(words):
        return found
    command = words[start]
    if command in _RESERVED:
        return [f"{_UNREADABLE_WHY} It starts with the shell keyword {command!r}."]
    if command not in ("[", "[[") and _EXPANDING & set(command):
        found.append(f"{_UNREADABLE_WHY} Its command word {command!r} is a name the shell would expand.")
    i = start
    while i < len(words) and Path(words[i]).name in _LAUNCHERS:
        i += 1
        while i < len(words) and (words[i].startswith("-") or _ASSIGNMENT.match(words[i]) or words[i].isdigit()):
            if words[i].startswith(("-S", "--split-string")):
                found.append(f"{_UNREADABLE_WHY} It splits a string into a command.")
            i += 1
    if i < len(words):
        name = Path(words[i]).name or words[i]
        if words[i] == ".":
            found.append(f"{_UNREADABLE_WHY} It runs the `.` builtin.")
        if name in _SHELLS:
            positional = [token for token in words[i + 1:] if not token.startswith(("-", "+"))]
            if "<" in words[i + 1:] or not positional or positional[0].startswith("/dev/"):
                found.append(f"{_UNREADABLE_WHY} It is a shell reading its commands from input.")
    return found


def decide_bash(main: Path, command: str) -> list[str]:
    """
    Return the reasons the agent may not run `command`, empty when it may.

    This is a deny list, not a sandbox. It finds the tools it knows by scanning every word of the command, so a
    launcher, a redirection or a second command after `&&` does not hide one. It refuses the constructs it cannot
    read, since guessing would be worse than refusing: `$(...)`, a backtick and a heredoc. It does not model quoting
    the way the shell does, so a command built to slip past it can. What catches a change to the main tree is
    `tier_check` around the dispatch, not this.

    Args:
        main (Path): The main checkout, where the ledger and the pointer live.
        command (str): The command line the Bash tool was asked to run.

    Returns:
        list[str]: Why not.

    Raises:
        ProposalError: When there is no round being implemented, or the command cannot be tokenised.
    """
    if not isinstance(command, str) or not command.strip():
        return ["The tool named no command to run."]
    _, tree = implementing(main)
    return _judge(tree, command)


def _judge(tree: Path, command: str) -> list[str]:
    """
    Return the reasons `command` is refused, given the workspace it would run in.

    Raises:
        ProposalError: When the command holds a construct this guard does not read, or cannot be tokenised.
    """
    for construct in _HIDES:
        if construct in command:
            raise ProposalError(f"{_UNREADABLE_WHY} It holds {construct!r}.")
    try:
        words = shlex.split(command, comments=False)
    except ValueError as error:
        raise ProposalError(f"{_UNREADABLE_WHY} It cannot be tokenised: {error}.") from error
    found: list[str] = []
    for segment in _segments(words):
        if any(_GIT_ENVIRONMENT.match(word) for word in segment):
            found.append("A GIT_ variable can move git to another repository or make it run a command.")
        start = next((i for i, word in enumerate(segment) if not _ASSIGNMENT.match(word)), None)
        if start is not None:
            found.extend(_command_reasons(segment, start))
        found.extend(_scan(tree, segment))
    return found


def _segments(words: list[str]) -> list[list[str]]:
    """Split a tokenised command at the separators the shell joins commands with, dropping empty segments."""
    found: list[list[str]] = [[]]
    for word in words:
        if word in _SEPARATORS:
            found.append([])
        else:
            found[-1].append(word)
    return [segment for segment in found if segment]
