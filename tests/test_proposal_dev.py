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
