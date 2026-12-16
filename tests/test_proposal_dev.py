"""`proposal dev`: the only way a proposal subagent runs a point, and the budget it counts against."""

from __future__ import annotations

import json

import pytest
from proposal_fixtures import commit_file, given_record, make_repo, new_workspace

from proposal import commands, ledger

BUDGET = {"dev_runs": 2, "wall_hours": 2.0}
DRIVER = '''
import json, sys
spec = json.loads(open(sys.argv[sys.argv.index("--point") + 1]).read())
print(json.dumps({"span": 100.0 + spec["cap"], "consumed_groups": 8, "versions_done": 2}))
'''
FAILING_DRIVER = 'import sys\nsys.exit(3)\n'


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


def _driver(tree, text=DRIVER, name="driver.py"):
    rel = f"workflow/validate/experiments/{name}"
    (tree / rel).parent.mkdir(parents=True, exist_ok=True)
    (tree / rel).write_text(text)
    return rel


def _point(tmp_path, cap=24):
    path = tmp_path / "point.json"
    path.write_text(json.dumps({"name": "p1", "cap": cap}))
    return path


def _dev_events(repo):
    return [e for e in ledger.read(ledger.round_dir(repo, "ws-a", 1)) if e["kind"] == "dev_run"]


def test_a_dev_run_records_its_spec_and_measurements(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    rel = _driver(tree)
    assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", rel) == 0
    events = ledger.read(ledger.round_dir(repo, "ws-a", 1))
    run = ledger.last(events, "dev_run")["data"]
    assert run["n"] == 1 and run["span"] == 124.0 and run["returncode"] == 0, run
    assert run["gated"]["consumed_groups"] == 8
    stored = json.loads((ledger.round_dir(repo, "ws-a", 1) / "dev" / "1.json").read_text())
    assert stored["spec"] == {"name": "p1", "cap": 24}


def test_the_budget_refuses_the_run_after_the_last_one(repo, tmp_path, capsys):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    rel = _driver(tree)
    for cap in (24, 32):
        assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path, cap)), "--script", rel) == 0
    assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path, 40)), "--script", rel) == 2
    assert "budget" in capsys.readouterr().err
    assert len(_dev_events(repo)) == 2, "A refused run must append nothing."


def test_a_failed_run_still_counts_against_the_budget(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    rel = _driver(tree, FAILING_DRIVER, "bad.py")
    assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", rel) == 1
    events = ledger.read(ledger.round_dir(repo, "ws-a", 1))
    run = ledger.last(events, "dev_run")["data"]
    assert run["returncode"] == 3 and run["span"] is None and run["n"] == 1, run


def test_the_wall_clock_budget_refuses_a_late_run(repo, tmp_path, monkeypatch):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    rel = _driver(tree)
    monkeypatch.setattr(commands.time, "time", lambda: ledger.opened_at(
        ledger.read(ledger.round_dir(repo, "ws-a", 1))) + 2.0 * 3600 + 1.0)
    assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", rel) == 2
    assert not _dev_events(repo), "A refused run must append nothing."


def test_an_interactive_round_has_no_dev_runs(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    path = tmp_path / "interactive.json"
    path.write_text(json.dumps(given_record()))
    assert _cli(repo, "open", "--record", str(path)) == 0
    assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", _driver(tree)) == 2
    assert not _dev_events(repo), "A refused run must append nothing."


def test_dev_refuses_the_wrong_state_and_a_script_outside_the_workspace(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", "/etc/hostname") == 2
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", _driver(tree)) == 2
    assert not _dev_events(repo), "A refused run must append nothing."


@pytest.mark.parametrize("text", ["this is not json", "[1, 2, 3]", '"a string"', ""])
def test_a_point_that_is_not_a_json_object_is_refused_and_appends_nothing(repo, tmp_path, text):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    rel = _driver(tree)
    point = tmp_path / "bad_point.json"
    point.write_text(text)
    assert _cli(repo, "dev", "ws-a/1", "--point", str(point), "--script", rel) == 2
    assert not _dev_events(repo), "A refused run must append nothing."
    assert not (ledger.round_dir(repo, "ws-a", 1) / "dev").exists(), "A refused run must leave nothing in dev/."


def test_a_missing_point_file_is_refused_and_appends_nothing(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    rel = _driver(tree)
    assert _cli(repo, "dev", "ws-a/1", "--point", str(tmp_path / "nowhere.json"), "--script", rel) == 2
    assert not _dev_events(repo), "A refused run must append nothing."


def test_a_script_that_exists_only_in_the_main_checkout_is_refused(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    rel = _driver(repo, name="main_only.py")
    assert (repo / rel).is_file()
    assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", rel) == 2
    assert not _dev_events(repo), "A refused run must append nothing."


def test_a_script_that_climbs_out_of_the_workspace_is_refused(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    outside = tmp_path / "outside.py"
    outside.write_text(DRIVER)
    (tree / "link.py").symlink_to(outside)
    for script in ("../outside.py", "link.py"):
        assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", script) == 2, script
    assert not _dev_events(repo), "A refused run must append nothing."


OBJECT = {"span": 124.0, "consumed_groups": 8, "nested": {"a": [1, {"b": 2}]}}


@pytest.mark.parametrize("stdout", [
    json.dumps(OBJECT) + "\n",
    json.dumps(OBJECT, indent=1) + "\n",
    json.dumps(OBJECT, indent=2) + "\n",
    "loading the table\nstep 3 of 3\n" + json.dumps(OBJECT, indent=1) + "\n",
    json.dumps(OBJECT, indent=2) + "\ndone in 3.2s\n",
    json.dumps(OBJECT) + "\ndone in 3.2s\n",
    "{not json\n" + json.dumps(OBJECT, indent=1) + "\n",
    json.dumps({"span": 1.0}) + "\n" + json.dumps(OBJECT, indent=1) + "\n",
], ids=["one-line", "indent-1", "indent-2", "log-before", "log-after-indented", "log-after-one-line",
        "broken-brace-before", "last-object-wins"])
def test_the_last_json_object_is_found_however_it_is_formatted(stdout):
    found, span, problem = commands._measured(stdout)
    assert found == OBJECT and span == 124.0 and problem is None


@pytest.mark.parametrize("stdout", [
    "", "no json here\n", "[1, 2, 3]\n", '[{"span": 5.0}]\n', json.dumps([{"span": 5.0}], indent=1) + "\n", "5\n",
    '"span"\n', "null\n", "  " + json.dumps({"span": 5.0}) + "\n", "{broken\n",
])
def test_output_without_a_json_object_gives_no_measurement(stdout):
    assert commands._measured(stdout) == ({}, None, None)


@pytest.mark.parametrize("span", ["-1.0", "NaN", "Infinity", "-Infinity", "true", '"fast"'])
def test_a_span_that_is_no_measurement_is_refused_with_a_reason(span):
    found, value, problem = commands._measured('{"span": ' + span + ', "consumed_groups": 8}\n')
    assert found["consumed_groups"] == 8 and value is None and "span" in problem


def test_an_indented_driver_output_is_measured_end_to_end(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    text = DRIVER.replace("print(json.dumps(", "print('warming up'); print(json.dumps(").replace(
        '"versions_done": 2})', '"versions_done": 2}, indent=1)')
    rel = _driver(tree, text, "pretty.py")
    assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", rel) == 0
    run = ledger.last(ledger.read(ledger.round_dir(repo, "ws-a", 1)), "dev_run")["data"]
    assert run["span"] == 124.0 and run["gated"]["versions_done"] == 2, run


def test_json_on_stderr_alone_is_no_measurement(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    text = 'import json, sys\nprint(json.dumps({"span": 5.0}), file=sys.stderr)\n'
    rel = _driver(tree, text, "stderr.py")
    assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", rel) == 0
    run = ledger.last(ledger.read(ledger.round_dir(repo, "ws-a", 1)), "dev_run")["data"]
    assert run["span"] is None and run["gated"] == {} and run["n"] == 1, run


def test_a_negative_span_is_recorded_as_a_run_with_no_measurement(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    rel = _driver(tree, 'import json\nprint(json.dumps({"span": -3.0, "consumed_groups": 8}))\n', "negative.py")
    assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", rel) == 0
    directory = ledger.round_dir(repo, "ws-a", 1)
    run = ledger.last(ledger.read(directory), "dev_run")["data"]
    assert run["returncode"] == 0 and run["span"] is None and run["n"] == 1, run
    stored = json.loads((directory / "dev" / "1.json").read_text())
    assert stored["span"] is None and "-3.0" in stored["span_problem"]


def test_a_second_dev_is_refused_while_one_is_under_way_and_the_lock_is_released(repo, tmp_path, capsys):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    rel = _driver(tree)
    directory = ledger.round_dir(repo, "ws-a", 1)
    with ledger.dev_exclusive(directory):
        assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", rel) == 2
        assert "already under way" in capsys.readouterr().err
        assert not _dev_events(repo), "A refused run must append nothing."
    bad = tmp_path / "bad.json"
    bad.write_text("[]")
    assert _cli(repo, "dev", "ws-a/1", "--point", str(bad), "--script", rel) == 2
    assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", rel) == 0
    assert len(_dev_events(repo)) == 1


def test_an_indent_zero_summary_is_not_read_through_its_nested_objects():
    summary = {"span": 124.0, "arms": [{"name": "a", "span": 9.0}, {"name": "b", "span": 7.0}]}
    found, span, problem = commands._measured(json.dumps(summary, indent=0) + "\n")
    assert found == summary and span == 124.0 and problem is None


def test_two_separate_top_level_summaries_give_the_later_one():
    first, second = {"span": 1.0, "tag": "a"}, {"span": 2.0, "tag": "b"}
    text = json.dumps(first, indent=0) + "\nbetween\n" + json.dumps(second, indent=0) + "\n"
    assert commands._measured(text)[:2] == (second, 2.0)


@pytest.mark.parametrize("log", ['{"level": "info"}', json.dumps({"level": "info", "ok": True}, indent=1)])
def test_a_log_object_after_the_summary_means_no_span_and_says_so(log):
    found, span, problem = commands._measured(json.dumps(OBJECT, indent=1) + "\n" + log + "\n")
    assert found == json.loads(log) and span is None and "carried no span" in problem


def test_an_earlier_objects_span_is_never_reported_for_the_last_object():
    text = '{"step": 1, "span": 55.0}\n{"step": 2, "span": 50.0}\n{"final": true}\n'
    found, span, problem = commands._measured(text)
    assert found == {"final": True} and span is None and "carried no span" in problem


def test_objects_without_a_span_give_the_latest_object_and_no_measurement():
    found, span, problem = commands._measured('{"a": 1}\n{"b": 2}\n')
    assert found == {"b": 2} and span is None and "carried no span" in problem


def test_a_span_nested_in_a_spanless_summary_is_not_a_measurement():
    found, span, problem = commands._measured(json.dumps({"arms": [{"span": 7.0}]}, indent=0) + "\n")
    assert found == {"arms": [{"span": 7.0}]} and span is None and "carried no span" in problem


def test_text_that_breaks_the_json_decoder_is_skipped_not_raised():
    assert commands._measured("{" + '"a": [' * 20000 + "\n") == ({}, None, None)
    assert commands._measured('{"span": 1' + "0" * 5000 + "}\n") == ({}, None, None)
    found, span, problem = commands._measured('{"span": 1' + "0" * 400 + "}\n")
    assert span is None and "span" in problem and "span" in found


@pytest.mark.parametrize("line", [
    "'{\"a\": ' + '[' * 100000 + ']' * 100000 + '}'",
    "'{\"a\": ' + '[' * 100000",
    "'{\"span\": 1' + '0' * 5000 + '}'",
], ids=["deeply-nested", "unterminated-nesting", "huge-integer"])
def test_a_run_whose_output_breaks_the_decoder_still_consumes_its_slot(repo, tmp_path, line):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    rel = _driver(tree, f"print({line})\n", "hostile.py")
    assert _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", rel) == 0
    events = _dev_events(repo)
    assert len(events) == 1 and events[0]["data"]["span"] is None and events[0]["data"]["returncode"] == 0


def test_a_failure_to_write_the_artifact_leaves_the_run_counted(repo, tmp_path, monkeypatch):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    rel = _driver(tree)
    real = commands.Path.write_text

    def failing(self, *args, **kwargs):
        if self.name == "1.json":
            raise OSError(122, "Disk quota exceeded")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(commands.Path, "write_text", failing)
    with pytest.raises(OSError):
        _cli(repo, "dev", "ws-a/1", "--point", str(_point(tmp_path)), "--script", rel)
    assert [e["data"]["n"] for e in _dev_events(repo)] == [1]
