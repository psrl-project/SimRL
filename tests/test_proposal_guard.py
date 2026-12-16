"""The write guard of the proposal subagent: what it refuses, and that it refuses when it cannot decide."""

from __future__ import annotations

import io
import json
import os

import pytest
from git_fixtures import write
from proposal_fixtures import given_record, make_repo, new_workspace, workspace_cli

from proposal import commands, guard, ledger
from proposal.errors import ProposalError

BUDGET = {"dev_runs": 2, "wall_hours": 2.0}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    path = make_repo(tmp_path)
    monkeypatch.setattr(commands.runner, "ROOT", path)
    return path


def _cli(repo, *args):
    return commands.main(["--root", str(repo), *args])


def _open(repo, tmp_path, **changes):
    path = tmp_path / "record.json"
    path.write_text(json.dumps(given_record(mode="noninteractive", budget=BUDGET, **changes)))
    assert _cli(repo, "open", "--record", str(path)) == 0


def _hook(path, tool="Write", field="file_path"):
    return json.dumps({"hook_event_name": "PreToolUse", "tool_name": tool, "cwd": "/somewhere/else",
                       "tool_input": {field: str(path)}})


def test_a_path_in_the_workspace_is_allowed(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    code, said = commands.cmd_guard(repo, _hook(tree / "srl" / "policy" / "new.py"))
    assert code == 0, said


def test_a_path_outside_the_workspace_is_refused(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    code, said = commands.cmd_guard(repo, _hook(repo / "srl" / "policy" / "new.py"))
    assert code == 2 and said.strip(), said


def test_a_write_through_the_outputs_link_is_refused(repo, tmp_path):
    write(repo, "outputs/keep.txt", "shared\n")
    tree = new_workspace(repo, "ws-a")
    assert (tree / "outputs").is_symlink(), "The fixture did not link outputs."
    _open(repo, tmp_path)
    code, _ = commands.cmd_guard(repo, _hook(tree / "outputs" / "proposal" / "forged.json"))
    assert code == 2


def test_an_edit_tool_does_not_write_an_append_only_lessons_file(repo, tmp_path):
    """`Write` truncates and `Edit` replaces interior text, so neither appends. The append goes through Bash `>>`."""
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    for rel in guard.ALLOWED_APPENDS:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("# Lessons\n")
        code, said = commands.cmd_guard(repo, _hook(repo / rel))
        assert code == 2 and ">>" in said, f"{rel}: {said}"


def test_no_pointer_refuses(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    code, said = commands.cmd_guard(repo, _hook(tree / "srl" / "policy" / "new.py"))
    assert code == 2 and "implement" in said.lower(), said


def test_a_pointer_whose_round_is_no_longer_implementing_refuses(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    directory = ledger.round_dir(repo, "ws-a", 1)
    ledger.append(directory, "implemented", {"head": "a" * 40, "classes": {}, "fingerprint": "b" * 40})
    code, said = commands.cmd_guard(repo, _hook(tree / "srl" / "policy" / "new.py"))
    assert code == 2 and "implemented" in said, said


def test_a_malformed_payload_refuses(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    for text in ("", "{not json", "[]", json.dumps({"tool_input": {}}),
                 json.dumps({"tool_input": {"file_path": ""}})):
        code, said = commands.cmd_guard(repo, text)
        assert code == 2, f"{text!r} was allowed: {said}"


def test_the_guard_ignores_the_hooks_cwd(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    payload = json.loads(_hook(tree / "srl" / "policy" / "new.py"))
    payload["cwd"] = str(repo)
    code, said = commands.cmd_guard(repo, json.dumps(payload))
    assert code == 0, said
    payload["cwd"] = "/nonexistent/place"
    assert commands.cmd_guard(repo, json.dumps(payload))[0] == 0


def test_the_cli_reads_stdin_and_exits_two(repo, tmp_path, monkeypatch, capsys):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(_hook(repo / "srl" / "x.py")))
    assert commands.main(["--root", str(repo), "guard"]) == 2
    assert capsys.readouterr().err.strip()


def test_a_relative_path_is_refused(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    code, said = commands.cmd_guard(repo, _hook("srl/policy/new.py"))
    assert code == 2 and "absolute" in said, said


def test_a_pointer_aimed_at_another_workspace_is_refused(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    other = new_workspace(repo, "ws-b")
    _open(repo, tmp_path)
    ledger.write_pointer(repo, "ws-a/1", "ws-a", other)
    for where in (other, tree):
        code, said = commands.cmd_guard(repo, _hook(where / "srl" / "policy" / "new.py"))
        assert code == 2 and "ws-a" in said and "pointer" in said, f"{where}: {said}"


def test_a_damaged_pointer_refuses(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    ledger.pointer_path(repo).write_text("{not json")
    code, said = commands.cmd_guard(repo, _hook(tree / "srl" / "policy" / "new.py"))
    assert code == 2 and "implement" in said.lower(), said


def test_a_pointed_round_moved_aside_refuses(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    directory = ledger.round_dir(repo, "ws-a", 1)
    directory.rename(directory.with_name("moved"))
    code, said = commands.cmd_guard(repo, _hook(tree / "srl" / "policy" / "new.py"))
    assert code == 2 and "ws-a/1" in said, said


def test_a_pointed_round_with_a_broken_chain_refuses(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    events = ledger.round_dir(repo, "ws-a", 1) / ledger.EVENTS
    events.write_text(events.read_text().replace('"opened"', '"opened "', 1))
    code, said = commands.cmd_guard(repo, _hook(tree / "srl" / "policy" / "new.py"))
    assert code == 2 and "chain" in said, said


def test_the_command_refuses_with_two_when_anything_unexpected_fails(repo, tmp_path, monkeypatch, capsys):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)

    def broken(root):
        raise RuntimeError("boom")

    monkeypatch.setattr(commands, "_require_main_copy", broken)
    assert commands.main(["--root", str(repo), "guard"]) == 2
    assert "boom" in capsys.readouterr().err


def test_an_unreadable_stdin_refuses_with_two(repo, tmp_path, monkeypatch):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)

    class Unreadable:
        def read(self):
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr("sys.stdin", Unreadable())
    assert commands.main(["--root", str(repo), "guard"]) == 2


def test_only_the_guard_lets_an_unexpected_failure_escape_as_a_refusal(repo, tmp_path, monkeypatch):
    new_workspace(repo, "ws-a")

    def broken(root):
        raise RuntimeError("boom")

    monkeypatch.setattr(commands, "_require_main_copy", broken)
    with pytest.raises(RuntimeError):
        commands.main(["--root", str(repo), "ls"])


def test_a_notebook_inside_the_workspace_is_allowed(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    hook = _hook(tree / "tests" / "probe.ipynb", "NotebookEdit", "notebook_path")
    code, said = commands.cmd_guard(repo, hook)
    assert code == 0, said


def test_a_notebook_outside_the_workspace_is_refused_for_its_path(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    code, said = commands.cmd_guard(repo, _hook(repo / "probe.ipynb", "NotebookEdit", "notebook_path"))
    assert code == 2 and "no path" not in said, said


def test_two_different_paths_in_one_call_are_refused(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    inside = str(tree / "tests" / "probe.ipynb")
    both = {"tool_input": {"file_path": inside, "notebook_path": str(repo / "probe.ipynb")}}
    code, said = commands.cmd_guard(repo, json.dumps(both))
    assert code == 2 and "two different paths" in said, said
    same = {"tool_input": {"file_path": inside, "notebook_path": inside}}
    assert commands.cmd_guard(repo, json.dumps(same))[0] == 0


def test_a_link_planted_at_an_allowed_append_is_refused(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    elsewhere = tmp_path / "elsewhere.md"
    elsewhere.write_text("# Lessons\n")
    planted = repo / guard.ALLOWED_APPENDS[1]
    planted.parent.mkdir(parents=True, exist_ok=True)
    planted.symlink_to(elsewhere)
    code, said = commands.cmd_guard(repo, _hook(planted))
    assert code == 2, said


def _append_target(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    target = repo / guard.ALLOWED_APPENDS[1]
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def test_a_hard_link_to_a_file_outside_the_checkout_is_refused(repo, tmp_path):
    target = _append_target(repo, tmp_path)
    elsewhere = tmp_path / "elsewhere.md"
    elsewhere.write_text("# Lessons\n")
    os.link(elsewhere, target)
    code, said = commands.cmd_guard(repo, _hook(target))
    assert code == 2, said


def test_a_hard_link_inside_the_checkout_is_refused_too(repo, tmp_path):
    target = _append_target(repo, tmp_path)
    target.write_text("# Lessons\n")
    os.link(target, repo / "workflow" / "twin.md")
    code, said = commands.cmd_guard(repo, _hook(target))
    assert code == 2, said


def test_a_plain_regular_file_at_an_allowed_append_is_refused_like_any_other(repo, tmp_path):
    target = _append_target(repo, tmp_path)
    target.write_text("# Lessons\n")
    code, said = commands.cmd_guard(repo, _hook(target))
    assert code == 2 and ">>" in said, said


def test_an_absent_allowed_append_is_refused_too(repo, tmp_path):
    target = _append_target(repo, tmp_path)
    assert not target.exists()
    code, said = commands.cmd_guard(repo, _hook(target))
    assert code == 2 and ">>" in said, said


def test_a_workspace_that_is_no_longer_active_refuses(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    done = workspace_cli(repo, "discard", "ws-a", "--yes")
    assert done.returncode == 0, done.stderr
    code, said = commands.cmd_guard(repo, _hook(tree / "srl" / "policy" / "new.py"))
    assert code == 2 and "discarded" in said and "nothing may be written" in said, said


def test_a_decision_runs_only_the_allows_subprocess(repo, tmp_path, monkeypatch):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    real, asked = commands.runner.workspace, []

    def recording(root, *args, **kwargs):
        asked.append(args[0])
        return real(root, *args, **kwargs)

    monkeypatch.setattr(commands.runner, "workspace", recording)
    monkeypatch.setattr("sys.stdin", io.StringIO(_hook(tree / "srl" / "policy" / "new.py")))
    assert commands.main(["--root", str(repo), "guard"]) == 0
    assert asked == ["allows"], asked


def _bash(command):
    return json.dumps({"hook_event_name": "PreToolUse", "tool_name": "Bash", "cwd": "/elsewhere",
                       "tool_input": {"command": command}})


REFUSED = [
    "pip install -e .",
    "python -m pip install ruff",
    "conda install numpy",
    "python setup.py develop",
    "git worktree prune",
    "git commit -m x",
    "git -C /other/place commit -m x",
    "git push origin main",
    "python workflow/_shared/scripts/workspace new w --from root --why x",
    "python workflow/_shared/scripts/workspace merge ws-a --yes",
    "python workflow/_shared/scripts/workspace discard ws-a --yes",
    "python workflow/proposal/scripts/proposal open --record /tmp/r.json",
    "python workflow/proposal/scripts/proposal close ws-a/1 --as kept --yes",
    "python workflow/proposal/scripts/proposal judge ws-a/1",
    "python workflow/proposal/scripts/proposal amend ws-a/1 prediction --value {} --by person",
    "echo ok && pip install ruff",
    "echo ok; git push",
    "echo ok | git commit -m x",
]


@pytest.mark.parametrize("command", REFUSED)
def test_the_command_guard_refuses(repo, tmp_path, command):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    code, said = commands.cmd_guard_bash(repo, _bash(command))
    assert code == 2 and said.strip(), f"{command!r} was allowed"


ALLOWED = [
    "python -m pytest tests/test_x.py -q",
    "git -C /WS status --porcelain",
    "git -C /WS diff HEAD",
    "git -C /WS commit -m 'x' -- srl/policy/router.py",
    "python workflow/_shared/scripts/workspace run ws-a -- python -m pytest -q",
    "python workflow/_shared/scripts/workspace ls --json",
    "python workflow/proposal/scripts/proposal check ws-a/1 --dry-run",
    "python workflow/proposal/scripts/proposal dev ws-a/1 --point /tmp/p.json "
    "--script workflow/validate/experiments/d.py",
    "python workflow/proposal/scripts/proposal note ws-a/1 'tried it'",
    "python workflow/proposal/scripts/proposal amend ws-a/1 risks --value '[]' --by agent",
    "ls -la",
    "python -c 'print(1)'",
    "python -W error -m pytest -q",
    "git -C /WS -c user.name=x commit -m y",
    "git -C /WS worktree list",
]


@pytest.mark.parametrize("command", ALLOWED)
def test_the_command_guard_allows(repo, tmp_path, command):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    code, said = commands.cmd_guard_bash(repo, _bash(command.replace("/WS", str(tree))))
    assert code == 0, f"{command!r} was refused: {said}"


def test_a_command_that_cannot_be_tokenised_is_refused(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    code, said = commands.cmd_guard_bash(repo, _bash('git -C "unterminated'))
    assert code == 2 and said.strip(), said


def test_a_command_the_lexer_alone_rejects_is_refused(repo, tmp_path):
    code, said = _decided(repo, tmp_path, "ls \\")
    assert code == 2 and ("cannot be read" in said or "tokenised" in said), said


def test_the_command_guard_refuses_without_a_round(repo, tmp_path):
    new_workspace(repo, "ws-a")
    assert commands.cmd_guard_bash(repo, _bash("ls"))[0] == 2


def test_a_git_write_in_another_workspace_is_refused(repo, tmp_path):
    new_workspace(repo, "ws-a")
    other = new_workspace(repo, "ws-b")
    _open(repo, tmp_path)
    code, said = commands.cmd_guard_bash(repo, _bash(f"git -C {other} commit -m x"))
    assert code == 2, said


def _decided(repo, tmp_path, command):
    """Open a round in `ws-a` and return the guard's verdict on `command`, with `/WS` filled in as its path."""
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    return commands.cmd_guard_bash(repo, _bash(command.replace("/WS", str(tree))))


HIDDEN = [
    "echo $(git push)",
    "echo `git push`",
    'echo "$(git push)"',
    'echo "`git push`"',
    "echo $(echo $(git commit -m x))",
    "echo $(echo `pip install ruff`)",
    "cat <(git push)",
    "tee >(git push) < /dev/null",
    "git -C /WS status $(git push)",
    "ls\ngit push",
    "ls\r\ngit push",
    "echo ok #\ngit push",
    "echo a#b; git push",
    "echo $(ls\ngit push)",
    "$(echo git) push",
    "G=git; $G push",
    "GIT_PAGER=cat git push",
    "env X=1 git push",
]


@pytest.mark.parametrize("command", HIDDEN)
def test_a_refusal_cannot_be_hidden_in_a_substitution_or_after_a_newline(repo, tmp_path, command):
    code, said = _decided(repo, tmp_path, command)
    assert code == 2 and said.strip(), f"{command!r} was allowed"


VISIBLE = [
    "echo '$(git push)'",
    "echo '`git push`'",
    'echo "$(git -C /WS status)"',
    "echo $(ls) `pwd`",
    "ls\npwd",
    "git -C /WS commit -m \"$(date)\"",
]


@pytest.mark.parametrize("command", [
    "echo '$(git push)'", "echo '`git push`'", 'echo "$(git -C /WS status)"', "echo $(ls) `pwd`",
    'git -C /WS commit -m "$(date)"', "echo $(git push", "echo `git push", "echo $(echo ')'", 'echo "$(ls"',
    "diff <(sort a) <(sort b)",
])
def test_a_substitution_is_refused_whether_or_not_it_is_harmless(repo, tmp_path, command):
    """The guard does not read a substitution, so it refuses one rather than guess what it holds."""
    code, said = _decided(repo, tmp_path, command)
    assert code == 2 and "cannot read" in said, said


def test_git_c_through_a_symlink_to_the_workspace_is_accepted(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    link = tmp_path / "here"
    link.symlink_to(tree)
    code, said = commands.cmd_guard_bash(repo, _bash(f"git -C {link} commit -m x"))
    assert code == 0, said


def test_git_c_through_a_symlink_to_anywhere_else_is_refused(repo, tmp_path):
    new_workspace(repo, "ws-a")
    other = new_workspace(repo, "ws-b")
    _open(repo, tmp_path)
    link = tmp_path / "there"
    link.symlink_to(other)
    code, said = commands.cmd_guard_bash(repo, _bash(f"git -C {link} commit -m x"))
    assert code == 2, said
    assert commands.cmd_guard_bash(repo, _bash(f"git -C {repo} commit -m x"))[0] == 2


def test_a_relative_git_c_is_refused_since_the_hook_has_no_directory(repo, tmp_path, monkeypatch):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    monkeypatch.chdir(tree)
    code, said = commands.cmd_guard_bash(repo, _bash("git -C . commit -m x"))
    assert code == 2, said


def test_a_git_write_cannot_be_redirected_with_a_git_dir(repo, tmp_path):
    code, said = _decided(repo, tmp_path, f"git -C /WS --git-dir={repo}/.git commit -m x")
    assert code == 2, said


@pytest.mark.parametrize("command", [
    "python workflow/proposal/scripts/proposal --root /r open --record /tmp/r.json",
    "python workflow/_shared/scripts/workspace --root /r merge ws-a --yes",
    "python workflow/proposal/scripts/proposal amend ws-a/1 risks --value [] --by=person",
])
def test_a_main_session_command_is_refused_after_a_root_option_or_with_an_equals(repo, tmp_path, command):
    code, said = _decided(repo, tmp_path, command)
    assert code == 2, said


def test_the_real_invocation_forms_with_a_root_option_are_allowed(repo, tmp_path):
    code, said = _decided(
        repo, tmp_path, "python workflow/proposal/scripts/proposal --root /r check ws-a/1 --dry-run"
    )
    assert code == 0, said


def test_a_bash_decision_never_runs_the_workspace_command(repo, tmp_path, monkeypatch):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    asked = []
    monkeypatch.setattr(commands.runner, "workspace", lambda *args, **kwargs: asked.append(args))
    monkeypatch.setattr("sys.stdin", io.StringIO(_bash(f"git -C {tree} status && echo ok")))
    assert commands.main(["--root", str(repo), "guard-bash"]) == 0
    assert asked == []


UNREADABLE = [
    'bash -c "git push"',
    "sh -c 'git push'",
    "zsh -c 'git push'",
    "dash -c 'git push'",
    "/bin/bash -lc 'git push'",
    "echo git push | xargs sh -c",
    "echo git push | xargs",
    "eval 'git push'",
    "eval git push",
    "sudo git push",
    "sudo -u root git push",
    "su -c 'git push'",
    "source ./x.sh",
    ". ./x.sh",
    "ls && . ./x.sh",
    "nohup eval ls",
    "cat <<EOF\ngit push\nEOF",
    "cat <<-EOF\ngit push\nEOF",
    "bash <<< 'git push'",
    "bash <<'EOF'\ngit push\nEOF",
    "echo $(cat <<EOF\nhi\nEOF\n)",
]


@pytest.mark.parametrize("command", UNREADABLE)
def test_a_command_that_hides_what_it_runs_is_refused(repo, tmp_path, command):
    code, said = _decided(repo, tmp_path, command)
    assert code == 2 and "cannot read" in said and "run it directly" in said, f"{command!r}: {said}"


@pytest.mark.parametrize("command", [
    "bash script.sh",
    "git -C /WS commit -m 'fix the eval path'",
])
def test_a_shell_without_dash_c_and_a_word_that_merely_appears_are_allowed(repo, tmp_path, command):
    code, said = _decided(repo, tmp_path, command)
    assert code == 0, f"{command!r} was refused: {said}"


def test_git_config_is_a_write_and_needs_dash_c(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    assert commands.cmd_guard_bash(repo, _bash("git config user.email x"))[0] == 2
    code, said = commands.cmd_guard_bash(repo, _bash(f"git -C {tree} config user.email x"))
    assert code == 0, said


@pytest.fixture
def tree(tmp_path):
    path = tmp_path / "ws"
    path.mkdir()
    return path


def _reasons(tree, command):
    """What the guard says about `command` with `/WS` as the workspace, a refusal to read it counting as one."""
    try:
        return guard._judge(tree, command.replace("/WS", str(tree)))
    except ProposalError as error:
        return [str(error)]


SPELLINGS = [
    ">/tmp/o git push", "2>/dev/null git push", "2>&1 git push", "git push 2>&1", "< /dev/null git push",
    "{ git push; }", "if true; then git push; fi", "while true; do git push; done", "! git push",
    "command git push", "exec git push", "timeout 5 git push", "nice -n 5 git push", "stdbuf -o0 git push",
    "env -u X git push", "env -i git push", "env -i -- git push", "nohup git push &", "/usr/bin/git push",
    "'git' push", '"git" push',
    "g'i't push", "g\\it push", 'g""it push', "\\git push", "git \\\n push", "git\rpush",
]


@pytest.mark.parametrize("command", SPELLINGS)
def test_a_git_write_is_refused_in_every_spelling_of_the_command(tree, command):
    assert _reasons(tree, command), f"{command!r} was allowed"


EXPANDED = [
    "g${x}it push", "git${IFS}push", "{git,push}", "gi? push", "g* push", "[g]it push", "g$'\\x69't push",
    "$G push", "$(echo git) push", "`echo git` push", "$'git' push",
]


@pytest.mark.parametrize("command", EXPANDED)
def test_a_command_word_that_the_shell_would_expand_is_refused(tree, command):
    reasons = _reasons(tree, command)
    assert reasons, f"{command!r} was allowed"


RESERVED = ["{ eval x; }", "then eval x", "do eval x", "else xargs", "! sudo x", "if true; then eval x; fi", "} ; ls"]


@pytest.mark.parametrize("command", RESERVED)
def test_a_reserved_word_cannot_hide_the_command_after_it(tree, command):
    assert _reasons(tree, command), f"{command!r} was allowed"


INSTALLERS = [
    "pip3 install x", "pip3.12 install x", "pip uninstall x", "python3.12 -m pip install x", "python -mpip install x",
    "python -m  pip install -e .", "python -m pip -q install x", "python -m pip --quiet install x",
    "uv pip install x", "conda install x", "mamba install x", "micromamba install x", "python3.12 setup.py develop",
    "python setup.py build develop", "./setup.py develop", "python setup.py install",
    "python -W ignore -m pip install x", "/usr/bin/python3.12 -m pip install x",
]


@pytest.mark.parametrize("command", INSTALLERS)
def test_an_installer_is_refused_in_every_spelling(tree, command):
    assert _reasons(tree, command), f"{command!r} was allowed"


MAIN_SESSION = [
    "python workflow/proposal/scripts/proposal/__main__.py open --record x",
    "python workflow/proposal/scripts/proposal/ open", "python -m proposal open", "python -m proposal.commands open",
    "python -m proposal --root /r open", "python -m workspace merge x",
    "python workflow/_shared/scripts/workspace/__main__.py merge x", "workspace --root /r --json merge x",
    "workspace --root run merge x", "proposal --root /r --root /s open", "proposal -q open",
    "proposal amend x y --by  person", "proposal amend x y --by=person", "proposal amend x y --by p''erson",
    "proposal amend x y --b person", "proposal amend --by person ws/1 y", "proposal amend x y --by PERSON",
    "workspace m''erge x", "./workspace discard x", "FOO=1 proposal close x",
]


@pytest.mark.parametrize("command", MAIN_SESSION)
def test_a_main_session_command_is_refused_in_every_spelling(tree, command):
    assert _reasons(tree, command), f"{command!r} was allowed"


ESCAPES = [
    "GIT_DIR=/x git -C /WS commit -m x", "env GIT_DIR=/x git -C /WS commit -m x",
    "export GIT_DIR=/x; git -C /WS commit -m x", "GIT_WORK_TREE=/x git -C /WS commit -m x",
    "GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=alias.x GIT_CONFIG_VALUE_0='!sh' git -C /WS x",
    "git -C /WS -C /else commit -m x", "git -C /else -C /WS commit -m x",
    "git -C /WS -c alias.x=!sh x", "git -C /WS -c core.pager=x log", "git -C /WS -c core.sshCommand=x fetch",
    "git -C /WS --config-env=alias.x=EVIL x", "git -C /WS --config-env alias.x=EVIL x", "git -C /WS -c",
    "git -C /WS -Cx commit", "git -C /WS --exec-path=/x commit", "git -C /WS --bare commit",
    "git -C /WS --git-d=/x commit", "git -C", "git -C /WS --work-tree /x commit",
]


@pytest.mark.parametrize("command", ESCAPES)
def test_a_git_write_cannot_be_pointed_away_from_the_workspace(tree, command):
    assert _reasons(tree, command), f"{command!r} was allowed"


GIT_NEVER = [
    "git worktree add x", "git -C /WS worktree add x", "git -C /WS worktree remove x", "git -C /WS worktree prune",
    "git -C /WS worktree", "git -C /WS gc", "git -C /WS prune", "git -C /WS update-ref -d refs/heads/x",
    "git -C /WS push", "git -C /WS push origin main", "git symbolic-ref HEAD refs/heads/x",
    "git -C /WS log --output=/tmp/x", "git -C /WS diff --output /tmp/x", "git show --output=/x HEAD",
    "git diff --output=/x", "git -C /WS config --global user.name x", "git -C /WS config core.hooksPath /x",
    "git -C /WS config --file /tmp/x user.name y", "git config user.email x",
]


@pytest.mark.parametrize("command", GIT_NEVER)
def test_a_git_command_that_reaches_beyond_the_workspace_is_refused(tree, command):
    assert _reasons(tree, command), f"{command!r} was allowed"


CASES = [
    "echo $(case x in x) git push;; esac)", "echo $(case x in x) ls;; esac)", 'echo "$(case x in x) ls;; esac)"',
    "echo `case x in x) ls;; esac`", "echo $(echo ')' ; git push)", 'echo $(echo ")" ; git push)',
    "echo $(echo '(' ; git push)", "echo $(echo \\( ; git push)", "echo $( (git push) )",
    "echo \\\\$(git push)", "echo ${x:-$(git push)}", "echo ${x:-`git push`}", 'echo "${x:-$(git push)}"',
    "echo a>(git push)", "echo a<(git push)", "cat <$(git push)", "echo $'\\'' $(git push) $'\\''",
    'echo "$(git push)" \'', "echo $(# comment )\ngit push)", "echo $((git push))",
]


@pytest.mark.parametrize("command", CASES)
def test_a_refusal_survives_every_quoting_trick_inside_a_substitution(tree, command):
    assert _reasons(tree, command), f"{command!r} was allowed"


@pytest.mark.parametrize("command", ["echo $(echo case x in x)", "echo `echo case`", 'echo "$(ls case)"'])
def test_a_case_anywhere_inside_a_substitution_is_refused_for_being_a_case(tree, command):
    reasons = _reasons(tree, command)
    assert reasons and any("cannot read" in reason or "ends the substitution early" in reason for reason in reasons)


def test_a_case_outside_a_substitution_is_only_a_word(tree):
    assert _reasons(tree, "echo case") == []


UNREADABLE_SHAPES = [
    # A construct this guard does not read is refused rather than cleared, so these are refused by design.
    "$(git push)", "echo $(git push)", "echo `git push`", "X=$(pwd) python x.py", "echo $((1+1))",
    "wc -l $(git ls-files)", "git diff --name-only $(git merge-base HEAD main)", "git -C /WS commit -m \"$(date)\"",
    "echo \"<<\"", "echo '<<'", "grep '<<' f", "echo $'<<'", "diff <(sort a) <(sort b)",
    "env xargs x", "nohup eval ls", "time . x", "FOO=1 eval x", "FOO=1 source x", "env bash -c x",
    "env FOO=1 bash -c x", "env -S 'bash -c x'", "/usr/bin/env bash -c x", "workspace run x -- bash -c y",
    "find . -exec sh -c x {} +", "bash -ec x", "bash -O extglob -c x", "zsh -fc x", "echo 'git push' | bash",
    "echo x | sh", "echo x | bash -s", "bash -s", "bash /dev/stdin", "bash < script", "doas git push",
    "pkexec git push", ">/tmp/o eval x", "2>/dev/null xargs x", "2>&1 sudo x", "<in source x", ">o 2>&1 . x",
    ">/tmp/o g${x}it push", "2>&1 bash -c x",
]


@pytest.mark.parametrize("command", UNREADABLE_SHAPES)
def test_a_shape_that_hands_text_to_an_interpreter_is_refused(tree, command):
    assert _reasons(tree, command), f"{command!r} was allowed"


LEGIT = [
    "python -c 'import srl; print(srl.__file__)'", "python -W error -m pytest -q", "python -X dev -m pytest",
    "python -B -m pytest", "python -O x.py", "python -E x.py", "python -I x.py",
    "python -m pytest -q 2>&1 | tail -30", "cd /tmp && python x.py", "FOO=1 python x.py", "PYTHONPATH=. python x.py",
    "timeout 600 python -m pytest -q", "nohup python x.py > o 2>&1 &",
    "[ -f x ]", "[[ -f x ]]", "test -f x && echo ok", "export X=1 && python -m pytest",
    "git -C /WS log --format='%h %s' -5", "git -C /WS commit -F msg.txt", "git -C /WS commit -C HEAD",
    "git -C /WS stash && python -m pytest && git -C /WS stash pop", "git -C /WS symbolic-ref HEAD",
    "cat srl/x.py", "grep -rn foo srl/ | head -20", "git --no-pager log -3", "git -P log", "git -c user.name=x log",
    "git -C /WS -c user.name=x commit -m y", "git -C /WS --config-env=user.name=NAME commit -m y",
    "git worktree list", "git -C /WS worktree list --porcelain", "git -C /WS config user.email x",
    "git -C /WS config --list", "git status --porcelain && git log -1",
    "echo $HOME $PATH", "echo $?", "workspace run ws-a -- python -m pytest",
    "env FOO=1 python -m pytest", "env -i PATH=$PATH python x.py", "time python x.py", "conda activate x",
    "bash script.sh", "sh script.sh -x",
    "git -C /WS commit -m 'fix pip install'", "echo 'git push'",
    "git -C /WS add -p", "git -C /WS diff --stat | tail", "git diff HEAD~1 -- srl/", "git -C . status",
    "ruff check .", "jq . f.json", "ls .",
    "python workflow/proposal/scripts/proposal --root /r note ws-a/1 x", "proposal amend x y --by agent",
]


@pytest.mark.parametrize("command", LEGIT)
def test_a_legitimate_command_is_allowed(tree, command):
    assert _reasons(tree, command) == [], f"{command!r} was refused: {_reasons(tree, command)}"


HEREDOCS = ["cat <<EOF\nx\nEOF", "bash <<< 'git push'", "cat <<-EOF\nx\nEOF", "cat 0<<EOF\nx\nEOF", "ls <<x"]


@pytest.mark.parametrize("command", HEREDOCS)
def test_a_here_document_or_here_string_is_refused_as_unreadable(tree, command):
    reasons = _reasons(tree, command)
    assert reasons and "cannot read" in reasons[0] and "run it directly" in reasons[0], reasons


NEWLINES = [
    "ls\ngit push", "ls\r\ngit push", "echo ok #\ngit push", "echo a#b; git push", "ls\neval x", "x=1\ngit push",
]


@pytest.mark.parametrize("command", NEWLINES)
def test_a_newline_or_a_hash_does_not_hide_the_next_command(tree, command):
    assert _reasons(tree, command), f"{command!r} was allowed"


GIT_NEVER_ROUND3 = [
    "git -C /WS tag -f relA HEAD", "git -C /WS tag -d relA", "git -C /WS notes add -m x", "git -C /WS replace A B",
    "git -C /WS replace -d A",
]


@pytest.mark.parametrize("command", GIT_NEVER_ROUND3)
def test_tag_notes_and_replace_are_refused_even_with_the_right_dash_c(tree, command):
    assert _reasons(tree, command), f"{command!r} was allowed"


UNREADABLE_ANY_POSITION = [
    "find . -maxdepth 0 -exec sudo echo hi {} +",
    "find . -maxdepth 0 -exec doas echo hi {} +",
    "unshare -r sudo -n echo hi",
]


@pytest.mark.parametrize("command", UNREADABLE_ANY_POSITION)
def test_an_unreadable_word_is_refused_at_any_position_not_only_after_a_launcher(tree, command):
    reasons = _reasons(tree, command)
    assert reasons and "cannot read" in reasons[0] and "run it directly" in reasons[0], reasons


DOT_AS_A_PATH = ["ruff check .", "git -C . status", "jq . f.json", "ls .", "find . -name x", "cp a ."]
DOT_AS_COMMAND = [
    ". x.sh", "source x.sh", "ls && . x.sh", "env . x.sh", "FOO=1 . x.sh", "nohup . x.sh", "echo $(. x.sh)",
]


@pytest.mark.parametrize("command", DOT_AS_A_PATH)
def test_a_bare_dot_that_is_a_path_or_a_filter_is_allowed(tree, command):
    assert _reasons(tree, command) == [], f"{command!r} was refused: {_reasons(tree, command)}"


@pytest.mark.parametrize("command", DOT_AS_COMMAND)
def test_a_bare_dot_as_the_command_word_is_refused_like_source(tree, command):
    reasons = _reasons(tree, command)
    assert reasons and "cannot read" in reasons[0], reasons


def test_sudo_after_env_is_still_refused(tree):
    reasons = _reasons(tree, "env sudo git push")
    assert reasons and "cannot read" in reasons[0], reasons


UNREADABLE_AS_MERE_WORDS = ["python -m pytest -k source", "echo eval xargs sudo"]


@pytest.mark.parametrize("command", UNREADABLE_AS_MERE_WORDS)
def test_a_mere_word_matching_an_unreadable_name_is_also_a_deliberate_false_refusal(tree, command):
    """Those names are refused at any position, so a mere argument that equals one is refused too.

    They reach a shell wherever they appear, and telling an argument from an invocation would need the position
    that the per-word scan exists to avoid. The bare `.` is the exception, see the next test.
    """
    reasons = _reasons(tree, command)
    assert reasons, f"{command!r} was allowed"


def test_a_git_variable_as_a_mere_text_argument_is_a_deliberate_false_refusal(tree):
    """`echo GIT_DIR=/tmp/example` only prints text, but the guard refuses it anyway.

    Narrowing the check to a true leading assignment would also have to special-case `env GIT_DIR=x git push`, where
    the word is an argument to env rather than a leading assignment and still sets the variable. The safer choice is
    to keep matching the word anywhere in the segment, so this known, accepted false refusal is tested here rather
    than fixed.
    """
    reasons = _reasons(tree, "echo GIT_DIR=/tmp/example")
    assert reasons and "GIT_" in reasons[0], reasons
