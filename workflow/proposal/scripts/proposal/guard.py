"""The guards of the proposal subagent. They decide from the ledger, never from the hook's working directory,
because a subagent's `cd` does not persist between its Bash calls.

Neither guard is a sandbox. The write guard refuses the edit tools outside the workspace. The command guard refuses
the irreversible accidents and the main session's own commands, in the spellings it can read. It does not confine
writes, because Bash can redirect anywhere and any script the agent writes can run. What catches a write to the main
tree is `tier_check snapshot` before the dispatch and `tier_check check --unit proposal` after it.

The command guard cannot read a renamed or copied binary, a wrapper script the agent wrote, an alias, code
handed to any interpreter or to a shell (`python -c`, `python -` reading a pipe, `awk`, `perl -e` and the same shape
in any language), or anything behind a construct it refuses to read. The agent runs `git`, `python` and the two
commands under their own names, and the guard says so when it refuses the rest."""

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


_PIP = re.compile(r"pip[0-9.]*")
_INSTALLERS = frozenset({"conda", "mamba", "micromamba"})
_INSTALL_WORDS = frozenset({"install", "uninstall"})
"""Words that make `pip` and the conda family change the environment every session shares."""
_GIT_READS = frozenset({
    "status", "diff", "log", "show", "rev-parse", "rev-list", "merge-base", "cat-file", "ls-files", "describe",
    "blame", "shortlog", "for-each-ref", "name-rev",
})
"""git subcommands that only read. Everything else counts as a write and needs `-C <this workspace>`."""
_GIT_NEVER = frozenset({"gc", "prune", "update-ref", "push", "tag", "notes", "replace"})
"""git subcommands that reach beyond one workspace or cannot be undone, refused even with `-C <this workspace>`."""
_GIT_FLAGS = frozenset({
    "--no-pager", "-P", "--paginate", "-p", "--no-optional-locks", "--literal-pathspecs", "--glob-pathspecs",
    "--noglob-pathspecs", "--icase-pathspecs", "--no-replace-objects", "--version", "--help", "-h",
})
"""The options git reads before its subcommand that change nothing about where or how it runs."""
_GIT_SENSITIVE_CONFIG = frozenset({"--global", "--system", "--file", "-f", "--blob", "--local", "--worktree"})
_WORKSPACE_REFUSED = frozenset({"new", "merge", "discard"})
_PROPOSAL_REFUSED = frozenset({"open", "close", "judge", "reseal"})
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
_PLACEHOLDER = "$SUBSTITUTED"
"""What stands in a word for a command substitution that was lifted out to be judged on its own."""
_BLANKS = " \t\r\x0b\x0c"
_HERE_DOCUMENTS = ("<<<", "<<-", "<<")
_REDIRECTS = ("&>>", "&>", ">>", ">&", ">|", "<>", "<&", ">", "<")
_SEPARATORS = (";;&", "&&", "||", "|&", ";;", ";&", "|", "&", ";", "(", ")")
_OPERATORS = tuple(sorted((*_HERE_DOCUMENTS, *_REDIRECTS, *_SEPARATORS), key=len, reverse=True))
_ANSI_ESCAPE = re.compile(r"\\(x[0-9a-fA-F]{1,2}|[0-7]{1,3}|u[0-9a-fA-F]{1,4}|U[0-9a-fA-F]{1,8}|.)", re.DOTALL)
_ANSI_SIMPLE = {"a": "\a", "b": "\b", "e": "\x1b", "E": "\x1b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v"}


def _unclosed(what: str, text: str) -> ProposalError:
    """Return the error for a quote, backtick or substitution that is never closed."""
    return ProposalError(f"{what} is never closed, so the command cannot be read: {text!r}")


def _skip_single(text: str, at: int) -> int:
    """Return the index just past the single quoted string that starts at `at`."""
    end = text.find("'", at + 1)
    if end < 0:
        raise _unclosed("A single quote", text[at:])
    return end + 1


def _skip_ansi(text: str, at: int) -> int:
    """Return the index just past the `$'...'` string that starts at `at`."""
    i = at + 2
    while i < len(text):
        if text[i] == "\\":
            i += 2
        elif text[i] == "'":
            return i + 1
        else:
            i += 1
    raise _unclosed("A $'...' string", text[at:])


def _skip_backtick(text: str, at: int) -> int:
    """Return the index just past the backtick substitution that starts at `at`."""
    i = at + 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
        elif text[i] == "`":
            return i + 1
        else:
            i += 1
    raise _unclosed("A backtick", text[at:])


def _skip_double(text: str, at: int) -> int:
    """Return the index just past the double quoted string that starts at `at`, nested substitutions included."""
    i = at + 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
        elif text[i] == '"':
            return i + 1
        elif text.startswith("$(", i):
            i = _close_of(text, i + 2) + 1
        elif text[i] == "`":
            i = _skip_backtick(text, i)
        else:
            i += 1
    raise _unclosed("A double quote", text[at:])


def _close_of(text: str, start: int) -> int:
    """
    Return the index of the `)` that closes a substitution whose body starts at `start`.

    Quotes, backticks and nested substitutions are skipped as units, so a `)` inside any of them does not close the
    body. A `)` that belongs to a `case` pattern still would, which is why a body holding `case` is refused whole.

    Raises:
        ProposalError: When the body is never closed.
    """
    depth, i = 0, start
    while i < len(text):
        char = text[i]
        if char == "\\":
            i += 2
        elif char == "'":
            i = _skip_single(text, i)
        elif char == '"':
            i = _skip_double(text, i)
        elif char == "`":
            i = _skip_backtick(text, i)
        elif text.startswith("$'", i):
            i = _skip_ansi(text, i)
        elif text.startswith(("$(", "<(", ">("), i):
            i = _close_of(text, i + 2) + 1
        elif char == "(":
            depth, i = depth + 1, i + 1
        elif char == ")":
            if depth == 0:
                return i
            depth, i = depth - 1, i + 1
        else:
            i += 1
    raise _unclosed("A command substitution", text[start:])


def _decode_ansi(raw: str) -> str:
    """Return the text a `$'...'` string stands for."""

    def one(match: re.Match[str]) -> str:
        code = match.group(1)
        if code[0] == "x" and len(code) > 1 or code[0] in "uU" and len(code) > 1:
            return chr(int(code[1:], 16))
        if code[0] in "01234567":
            return chr(int(code, 8) % 256)
        return _ANSI_SIMPLE.get(code, code)

    return _ANSI_ESCAPE.sub(one, raw)


class _Reader:
    """
    Reads one shell command into the word lists of its separate commands and the bodies of its substitutions.

    This is not a shell. It resolves quoting and escapes the way a shell does, splits at the operators that end a
    command, drops each redirection with its target, and lifts every substitution out for the caller to judge on its
    own. A construct it cannot place raises rather than guesses.
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self.at = 0
        self.segments: list[list[str]] = []
        self.bodies: list[str] = []
        self._words: list[str] = []
        self._part: list[str] = []
        self._open = False
        self._quoted = False
        self._target = False

    def read(self) -> tuple[list[list[str]], list[str]]:
        """Return the word list of each command and the body of each substitution, in the order they appear."""
        text = self.text
        while self.at < len(text):
            char = text[self.at]
            if char == "\\":
                self._escape()
            elif char == "'":
                end = _skip_single(text, self.at)
                self._add(text[self.at + 1:end - 1], quoted=True)
                self.at = end
            elif char == '"':
                self._double()
            elif text.startswith("$'", self.at):
                end = _skip_ansi(text, self.at)
                self._add(_decode_ansi(text[self.at + 2:end - 1]), quoted=True)
                self.at = end
            elif text.startswith("$(", self.at) or (char in "<>" and text.startswith("(", self.at + 1)):
                self.at = self._substitution(self.at)
            elif char == "`":
                self.at = self._backtick(self.at)
            elif char in _BLANKS:
                self._end_word()
                self.at += 1
            elif char == "\n":
                self._end_segment()
                self.at += 1
            elif not self._operator():
                self._add(char)
                self.at += 1
        self._end_segment()
        return self.segments, self.bodies

    def _add(self, chunk: str, quoted: bool = False) -> None:
        self._part.append(chunk)
        self._open = True
        self._quoted = self._quoted or quoted

    def _end_word(self) -> None:
        if not self._open:
            return
        word = "".join(self._part)
        self._part, self._open, self._quoted = [], False, False
        if self._target:
            self._target = False
        else:
            self._words.append(word)

    def _end_segment(self) -> None:
        self._end_word()
        if self._words:
            self.segments.append(self._words)
        self._words, self._target = [], False

    def _escape(self) -> None:
        if self.at + 1 >= len(self.text):
            raise _unclosed("A trailing backslash", self.text[self.at:])
        following = self.text[self.at + 1]
        if following != "\n":
            self._add(following, quoted=True)
        self.at += 2

    def _double(self) -> None:
        text = self.text
        self._add("", quoted=True)
        i = self.at + 1
        while i < len(text):
            char = text[i]
            if char == '"':
                self.at = i + 1
                return
            if char == "\\":
                if i + 1 >= len(text):
                    break
                following = text[i + 1]
                if following == "\n":
                    pass
                elif following in '$`"\\':
                    self._add(following, quoted=True)
                else:
                    self._add(char + following, quoted=True)
                i += 2
            elif text.startswith("$(", i):
                i = self._substitution(i)
            elif char == "`":
                i = self._backtick(i)
            else:
                self._add(char, quoted=True)
                i += 1
        raise _unclosed("A double quote", text[self.at:])

    def _substitution(self, at: int) -> int:
        end = _close_of(self.text, at + 2)
        self.bodies.append(self.text[at + 2:end])
        self._add(_PLACEHOLDER)
        return end + 1

    def _backtick(self, at: int) -> int:
        end = _skip_backtick(self.text, at)
        self.bodies.append(re.sub(r"\\([`$\\])", r"\1", self.text[at + 1:end - 1]))
        self._add(_PLACEHOLDER)
        return end

    def _operator(self) -> bool:
        for operator in _OPERATORS:
            if not self.text.startswith(operator, self.at):
                continue
            if operator in _HERE_DOCUMENTS:
                raise ProposalError(f"{_UNREADABLE_WHY} A here-document or here-string hides text from it.")
            if operator in _REDIRECTS:
                if self._open and not self._quoted and "".join(self._part).isdigit():
                    self._part, self._open = [], False
                self._end_word()
                self._target = True
            else:
                self._end_segment()
            self.at += len(operator)
            return True
        return False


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
            if not positional or positional[0].startswith("/dev/"):
                found.append(f"{_UNREADABLE_WHY} It is a shell reading its commands from input.")
    return found


def _judge(tree: Path, command: str, *, nested: bool = False) -> list[str]:
    """
    Return the reasons any command inside `command` is refused, looking inside every substitution too.

    Args:
        tree (Path): The workspace of the round being implemented.
        command (str): A shell command line, or the body of a substitution found in one.
        nested (bool): Whether `command` is the body of a substitution, where `case` is refused.

    Raises:
        ProposalError: When the command cannot be read, so it is refused rather than cleared.
    """
    segments, bodies = _Reader(command).read()
    found: list[str] = []
    for words in segments:
        shown = shlex.join(words)
        reasons: list[str] = []
        if nested and "case" in words:
            reasons.append(f"{_UNREADABLE_WHY} A case inside a substitution ends the substitution early.")
        if any(_GIT_ENVIRONMENT.match(word) for word in words):
            reasons.append("A GIT_ variable can move git to another repository or make it run a command.")
        start = next((i for i, word in enumerate(words) if not _ASSIGNMENT.match(word)), None)
        if start is not None:
            reasons.extend(_command_reasons(words, start))
        reasons.extend(_scan(tree, words))
        found.extend(f"{reason} In: {shown}" for reason in reasons)
    for body in bodies:
        found.extend(_judge(tree, body, nested=True))
    return found


def decide_bash(main: Path, command: str) -> list[str]:
    """
    Return the reasons the agent may not run `command`, empty when it may.

    Every command of the line is judged, so a refused command cannot be hidden after a `&&`, a pipe or a newline, and
    so is the body of every command substitution. The tools it knows are found by scanning every word of a command,
    not only the first, so a redirection, a launcher or a keyword in front does not hide one. A command that cannot be
    read, including one whose substitution is never closed, raises rather than passes.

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
