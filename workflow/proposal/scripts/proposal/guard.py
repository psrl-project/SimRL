"""The write guard of the proposal subagent. It decides from the ledger, never from the hook's working directory,
because a subagent's `cd` does not persist between its Bash calls."""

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

    The file must be that path itself, not reached through a symbolic link, and either absent or a regular file with a
    single hard link. These are single-purpose append-only files, so a second hard link is refused outright, since a
    write through it would also reach whatever else shares the file.

    Returns:
        list[str] | None: None when `candidate` is not one of them, empty when the write is allowed, otherwise why not.
    """
    for rel in ALLOWED_APPENDS:
        if candidate != main / rel:
            continue
        if candidate.resolve() != main.resolve() / rel or candidate.is_symlink():
            return [f"{candidate} is reached through a symbolic link, so it is not written."]
        if not candidate.exists():
            return []
        if not candidate.is_file():
            return [f"{candidate} is not a regular file, so it is not written."]
        links = candidate.stat().st_nlink
        if links > 1:
            return [f"{candidate} has {links} hard links and an append file has one, so it is not written."]
        return []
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


_INSTALLERS = (("pip", "install"), ("conda", "install"), ("setup.py", "develop"))
"""Pairs whose presence in one command means it would repoint the editable install for every session."""
_GIT_READS = frozenset({
    "status", "diff", "log", "show", "rev-parse", "rev-list", "merge-base", "cat-file", "ls-files", "describe",
    "blame", "shortlog", "symbolic-ref", "for-each-ref", "name-rev",
})
"""git subcommands that only read. Everything else counts as a write and needs `-C <this workspace>`."""
_WORKSPACE_REFUSED = frozenset({"new", "merge", "discard"})
_PROPOSAL_REFUSED = frozenset({"open", "close", "judge", "reseal"})
_UNREADABLE = frozenset({"eval", "xargs", "sudo", "su", "source", "."})
"""Command words that run text or a command the guard cannot see."""
_SHELLS = frozenset({"bash", "sh", "zsh", "dash"})
"""Shells, refused only when given `-c`, since that is what hands them text to run."""
_SHELL_COMMAND = re.compile(r"-[A-Za-z]*c[A-Za-z]*")
_SEPARATORS = frozenset("&|;()<>\n")
"""The characters that end one command and start another, newline included."""
_SUBSTITUTED = "$SUBSTITUTED"
"""What stands in the outer command for a command substitution that was lifted out to be judged on its own."""
_UNREADABLE_WHY = "The guard cannot read what this command would run, so run it directly."
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


def _closing(text: str, start: int) -> int:
    """
    Return the index of the `)` that closes a substitution whose body starts at `start`.

    Parentheses are counted outside single quotes only. A `)` inside double quotes can therefore close the body early,
    which leaves the rest of the body in the outer command, where it is judged too, so an error here refuses more and
    never less.

    Raises:
        ProposalError: When the body is never closed.
    """
    depth, quoted, i = 1, False, start
    while i < len(text):
        char = text[i]
        if char == "\\" and not quoted:
            i += 2
            continue
        if char == "'":
            quoted = not quoted
        elif not quoted and char == "(":
            depth += 1
        elif not quoted and char == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ProposalError(f"A command substitution is never closed, so the command cannot be read: {text[start:]!r}")


def _lift_substitutions(command: str) -> tuple[str, list[str]]:
    """
    Cut every command substitution out of `command`, leaving a placeholder word in its place.

    A substitution runs a command of its own, so `echo $(git push)` runs `git push` however the outer words read. The
    forms taken are `$(...)`, backticks, and the process substitutions `<(...)` and `>(...)`. Single quotes hide a
    substitution from the shell and double quotes do not, so only the former are skipped.

    Returns:
        tuple[str, list[str]]: The outer command with each substitution replaced, and the text of each substitution,
            each of which may hold substitutions of its own.

    Raises:
        ProposalError: When a quote, a backtick or a parenthesis is left open.
    """
    outer: list[str] = []
    inner: list[str] = []
    quote = ""
    i = 0
    while i < len(command):
        char = command[i]
        if quote == "'":
            quote = "" if char == "'" else quote
            outer.append(char)
            i += 1
        elif char == "\\":
            outer.append(command[i:i + 2])
            i += 2
        elif char in "'\"":
            quote = char if not quote else ("" if quote == char else quote)
            outer.append(char)
            i += 1
        elif char == "`":
            end = i + 1
            while end < len(command) and command[end] != "`":
                end += 2 if command[end] == "\\" else 1
            if end >= len(command):
                raise ProposalError(f"A backtick is never closed, so the command cannot be read: {command!r}")
            inner.append(command[i + 1:end].replace("\\`", "`"))
            outer.append(_SUBSTITUTED)
            i = end + 1
        elif command.startswith("$(", i) or (not quote and char in "<>" and command.startswith("(", i + 1)):
            end = _closing(command, i + 2)
            inner.append(command[i + 2:end])
            outer.append(_SUBSTITUTED)
            i = end + 1
        else:
            outer.append(char)
            i += 1
    if quote:
        raise ProposalError(f"A quote is never closed, so the command cannot be read: {command!r}")
    return "".join(outer), inner


def _segments(command: str) -> list[list[str]]:
    """
    Split a shell command into the token lists of its separate commands.

    `punctuation_chars` makes the lexer yield `;`, `&&`, `||` and `|` as tokens of their own, so an operator written
    against a word, as in `ok; git push`, still separates two commands. A newline separates them too, and no `#`
    starts a comment, since the shell reads one only at the start of a word and a comment the guard skipped could hold
    a command it should have judged.

    Raises:
        ProposalError: When it cannot be tokenised, since a command the guard cannot read is not one it can clear.
    """
    lexer = shlex.shlex(command, posix=True, punctuation_chars="();<>|&\n")
    lexer.whitespace_split = True
    lexer.whitespace = " \t\r"
    lexer.commenters = ""
    try:
        tokens = list(lexer)
    except ValueError as error:
        raise ProposalError(f"The command cannot be read as shell tokens: {error}") from error
    if any(token.startswith("<<") for token in tokens):
        raise ProposalError(f"{_UNREADABLE_WHY} A here-document or here-string hides text from it: {command!r}")
    found: list[list[str]] = [[]]
    for token in tokens:
        if set(token) <= _SEPARATORS:
            found.append([])
        else:
            found[-1].append(token)
    return [segment for segment in found if segment]


def _tool(segment: list[str]) -> tuple[str, list[str]]:
    """
    Return the name of the tool a segment runs and the arguments after it.

    An interpreter, a wrapper such as `env`, a leading `NAME=value` assignment and a global `--root <path>` option are
    skipped, so what is judged is the command that actually runs.
    """
    rest = list(segment)
    while rest and (rest[0] in ("python", "python3", "env", "nohup", "time") or rest[0].endswith("/python")
                    or rest[0].endswith("/python3") or _ASSIGNMENT.match(rest[0])):
        rest = rest[1:]
        while rest and rest[0] in ("-m", "-u", "-I"):
            rest = rest[1:]
    if not rest:
        return "", []
    name, args = Path(rest[0]).name or rest[0], rest[1:]
    while args and (args[0] == "--root" or args[0].startswith("--root=")):
        args = args[2:] if args[0] == "--root" else args[1:]
    return name, args


def _runs_text(name: str, rest: list[str]) -> bool:
    """Whether the command word runs text the guard cannot read: a shell given `-c`, or a word in `_UNREADABLE`."""
    if name in _SHELLS:
        return any(_SHELL_COMMAND.fullmatch(token) for token in rest)
    return name in _UNREADABLE or name.startswith("-")


def _git_verdict(tree: Path, segment: list[str], rest: list[str]) -> list[str]:
    """Judge one `git` segment, whose arguments after `git` are `rest`."""
    if "worktree" in rest and "prune" in rest:
        return [f"git worktree prune deregisters other machines' worktrees: {segment}"]
    if any(token.startswith(("--git-dir", "--work-tree")) for token in rest):
        return [f"git is pointed at another repository or tree, so `-C {tree}` does not say where it runs: {segment}"]
    where = rest[rest.index("-C") + 1] if "-C" in rest and len(rest) > rest.index("-C") + 1 else None
    subcommand = next((token for token in rest if not token.startswith("-") and token != where), "")
    if subcommand in _GIT_READS:
        return []
    if where is None or not Path(where).is_absolute() or Path(where).resolve() != tree.resolve():
        return [f"a git write runs as `git -C {tree}`, not {segment}"]
    return []


def _judge(tree: Path, command: str) -> list[str]:
    """Return the reasons any command inside `command` is refused, looking inside every substitution too."""
    outer, inner = _lift_substitutions(command)
    found: list[str] = []
    for segment in _segments(outer):
        name, rest = _tool(segment)
        if _runs_text(name, rest):
            found.append(f"{_UNREADABLE_WHY} {segment}")
        if name.startswith("$"):
            found.append(f"a command named by a substitution or a variable cannot be read: {segment}")
        words = [name, *rest]
        for first, second in _INSTALLERS:
            if first in words and second in words:
                found.append(f"{first} {second} would change the environment every session shares: {segment}")
        if name == "git":
            found.extend(_git_verdict(tree, segment, rest))
        if name == "workspace" and rest and rest[0] in _WORKSPACE_REFUSED:
            found.append(f"only the main session runs workspace {rest[0]}: {segment}")
        if name == "proposal":
            sub = next((token for token in rest if not token.startswith("-")), "")
            if sub in _PROPOSAL_REFUSED:
                found.append(f"only the main session runs proposal {sub}: {segment}")
            if sub == "amend" and ("person" in rest or "--by=person" in rest):
                found.append(f"an agent amends only as --by agent: {segment}")
    for text in inner:
        found.extend(_judge(tree, text))
    return found


def decide_bash(main: Path, command: str) -> list[str]:
    """
    Return the reasons the agent may not run `command`, empty when it may.

    Every segment of the command is judged, so a refused command cannot be hidden after a `&&`, a pipe or a newline,
    and so is the body of every command substitution. A command that cannot be read, including one whose substitution
    is never closed, raises rather than passes.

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
