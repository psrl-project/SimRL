"""The write guard of the proposal subagent: what it refuses, and that it refuses when it cannot decide."""

from __future__ import annotations

import io
import json
import os

import pytest
from git_fixtures import write
from proposal_fixtures import given_record, make_repo, new_workspace, workspace_cli

from proposal import commands, guard, ledger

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


def test_the_two_lessons_files_are_allowed_in_the_main_checkout(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    for rel in guard.ALLOWED_APPENDS:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("# Lessons\n")
        code, said = commands.cmd_guard(repo, _hook(repo / rel))
        assert code == 0, f"{rel}: {said}"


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
    assert code == 2 and "2 hard links" in said, said


def test_a_hard_link_inside_the_checkout_is_refused_too(repo, tmp_path):
    target = _append_target(repo, tmp_path)
    target.write_text("# Lessons\n")
    os.link(target, repo / "workflow" / "twin.md")
    code, said = commands.cmd_guard(repo, _hook(target))
    assert code == 2 and "2 hard links" in said, said


def test_a_plain_regular_file_at_an_allowed_append_is_allowed(repo, tmp_path):
    target = _append_target(repo, tmp_path)
    target.write_text("# Lessons\n")
    code, said = commands.cmd_guard(repo, _hook(target))
    assert code == 0, said


def test_an_absent_allowed_append_is_allowed_for_its_first_append(repo, tmp_path):
    target = _append_target(repo, tmp_path)
    assert not target.exists()
    code, said = commands.cmd_guard(repo, _hook(target))
    assert code == 0, said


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
