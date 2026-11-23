"""The command line of a round, from open to judge, against a throwaway repository."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from proposal_fixtures import commit_file, given_record, make_repo, new_workspace

from proposal import commands, ledger

hypotheses = commands._hypotheses()


@pytest.fixture
def repo(tmp_path):
    return make_repo(tmp_path)


def _cli(repo, *args):
    return commands.main(["--root", str(repo), *args])


def _open(repo, tmp_path, **changes):
    path = tmp_path / "record.json"
    path.write_text(json.dumps(given_record(**changes)))
    assert _cli(repo, "open", "--record", str(path)) == 0
    return "ws-a/1"


def _events(repo, round_id="ws-a/1"):
    workspace, n = ledger.parse_id(round_id)
    return ledger.read(ledger.round_dir(repo, workspace, n))


def _review_files(tmp_path, verdict="pass"):
    items = {item: {"verdict": "pass", "where": "", "note": "ok"} for item in ("R1", "R2", "R3", "R4", "R5", "R6",
                                                                                "R7", "R8")}
    if verdict == "revise":
        items["R7"] = {"verdict": "fail", "where": "srl/policy/router.py:1", "note": "a fallback"}
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    (scratch / "review.json").write_text(json.dumps({"items": items, "verdict": verdict}))
    contracts = [
        {"id": "c0", "kind": "default_path", "surface": "flag off", "reason": "untouched", "rule": "identical",
         "fields": ["span"], "points": ["p1"],
         "sides": [{"arm": "base", "workspace": "root"}, {"arm": "head_off", "workspace": "ws-a"}]},
        {"id": "c1", "kind": "wired", "surface": "flag on", "reason": "alters the run", "rule": "differs",
         "fields": ["span"], "points": ["p1"],
         "sides": [{"arm": "head_off", "workspace": "ws-a"}, {"arm": "head_on", "workspace": "ws-a"}]},
    ]
    (scratch / "contracts.json").write_text(json.dumps({"contracts": contracts}))
    return scratch


def _summary_file(tmp_path, head_on_p1=150.0):
    def row(point, arm, span):
        return {"row_id": f"{point}/{arm}", "point": point, "arm": arm, "span": span}

    rows = [row("p1", "base", 200.0), row("p1", "head_off", 200.0), row("p1", "head_on", head_on_p1),
            row("p2", "base", 200.0), row("p2", "head_on", 200.0)]
    sides = {"base": {"name": "root", "path": "/r"}, "head_off": {"name": "ws-a", "path": "/w"},
             "head_on": {"name": "ws-a", "path": "/w"}}
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"rows": rows, "summary": {}, "workspaces": sides, "ok": True, "control_failures": {},
                                "gates": {"same_code": {"ok": True}, "same_driver": {"ok": True}}}))
    return path


def test_open_freezes_the_record_and_takes_the_test_baseline(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    round_id = _open(repo, tmp_path)
    directory = ledger.round_dir(repo, "ws-a", 1)
    saved = json.loads((directory / "record.json").read_text())
    assert saved["id"] == round_id and saved["base"] == "root"
    assert saved["head_at_open"] == commands.runner.git(tree, "rev-parse", "HEAD")
    assert json.loads((directory / "tests_at_open.json").read_text()) == []
    assert (directory / "expect.txt").read_text().startswith("Fewer admissions")
    opened = _events(repo)[0]
    assert opened["kind"] == "opened" and opened["data"]["record_sha256"] == commands.record.sha256(saved)


def test_open_refuses_a_bad_record_a_dirty_workspace_and_a_second_open_round(repo, tmp_path, capsys):
    tree = new_workspace(repo, "ws-a")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(given_record(kind="speed")))
    assert _cli(repo, "open", "--record", str(bad)) == 2
    (tree / "srl" / "policy" / "router.py").write_text("STRATEGY = 'dirty'\n")
    good = tmp_path / "good.json"
    good.write_text(json.dumps(given_record()))
    assert _cli(repo, "open", "--record", str(good)) == 2
    (tree / "srl" / "policy" / "router.py").write_text("STRATEGY = 'base'\n")
    assert _cli(repo, "open", "--record", str(good)) == 0
    assert _cli(repo, "open", "--record", str(good)) == 2
    assert "not closed" in capsys.readouterr().err


def test_open_takes_only_a_confirmed_hypothesis(repo, tmp_path):
    new_workspace(repo, "ws-a")
    tree_file = tmp_path / "hypotheses.json"
    question = hypotheses.Question(id="Q1", text="why", motivation="m", observation="O1")
    weak = hypotheses.Hypothesis(id="H1", parent="Q1", claim="c", prediction="p", refutes_if="r", mechanism="m",
                                 tests=(), status="confirmed", confidence=0.5)
    hypotheses.save(tree_file, [question, weak])
    source = {"hypotheses": str(tree_file), "node": "H1"}
    path = tmp_path / "record.json"
    path.write_text(json.dumps(given_record(source=source)))
    assert _cli(repo, "open", "--record", str(path)) == 2
    strong = hypotheses.Hypothesis(id="H1", parent="Q1", claim="c", prediction="p", refutes_if="r", mechanism="m",
                                   tests=(), status="confirmed", confidence=0.9)
    hypotheses.save(tree_file, [question, strong])
    assert _cli(repo, "open", "--record", str(path)) == 0
    saved = json.loads((ledger.round_dir(repo, "ws-a", 1) / "record.json").read_text())
    assert saved["source"]["observation"] == "O1"


def test_check_passes_a_clean_change_and_records_it(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1", "--dry-run") == 0
    assert ledger.state(_events(repo)) == "opened"
    assert _cli(repo, "check", "ws-a/1") == 0
    implemented = ledger.last(_events(repo), "implemented")["data"]
    assert implemented["scope"]["paths"] == {"srl/policy/router.py": "behavior"}


def test_check_fails_on_no_commit_and_on_a_new_test_failure(repo, tmp_path, capsys):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    assert _cli(repo, "check", "ws-a/1") == 1
    commit_file(tree, "tests/test_new.py", "def test_new():\n    assert False\n")
    assert _cli(repo, "check", "ws-a/1") == 1
    assert "tests/test_new.py::test_new" in capsys.readouterr().out
    assert ledger.state(_events(repo)) == "opened"


def test_the_review_half_from_check_to_judge(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(_review_files(tmp_path))) == 0
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(_summary_file(tmp_path))) == 0
    assert ledger.state(_events(repo)) == "contracts"
    assert _cli(repo, "judge", "ws-a/1") == 0
    verdict = json.loads((ledger.round_dir(repo, "ws-a", 1) / "verdict.json").read_text())
    assert verdict["verdict"] == "supported", verdict
    assert ledger.state(_events(repo)) == "judged"


def test_a_revise_review_and_failing_contracts_send_the_round_back(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(_review_files(tmp_path, "revise"))) == 0
    assert ledger.state(_events(repo)) == "revising"
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(_review_files(tmp_path))) == 0
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(_summary_file(tmp_path, head_on_p1=200.0))) == 1
    assert ledger.state(_events(repo)) == "revising"
    assert (ledger.round_dir(repo, "ws-a", 1) / "review" / "2" / "contracts.json").is_file()


def test_commands_refuse_the_wrong_state(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(_review_files(tmp_path))) == 2
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(_summary_file(tmp_path))) == 2
    assert _cli(repo, "judge", "ws-a/1") == 2
    assert [e["kind"] for e in _events(repo)] == ["opened"]


def test_a_malformed_summary_is_refused_before_anything_is_recorded(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    _cli(repo, "check", "ws-a/1")
    _cli(repo, "reviewed", "ws-a/1", "--from", str(_review_files(tmp_path)))
    path = _summary_file(tmp_path)
    broken = json.loads(path.read_text())
    broken["gates"] = {}
    path.write_text(json.dumps(broken))
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(path)) == 2
    assert ledger.state(_events(repo)) == "reviewed"
    assert not (ledger.round_dir(repo, "ws-a", 1) / "validate").exists()


def test_judge_refuses_a_tampered_record(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    _cli(repo, "check", "ws-a/1")
    _cli(repo, "reviewed", "ws-a/1", "--from", str(_review_files(tmp_path)))
    _cli(repo, "validated", "ws-a/1", "--summary", str(_summary_file(tmp_path)))
    path = ledger.round_dir(repo, "ws-a", 1) / "record.json"
    path.write_text(path.read_text().replace("skips the fullest", "skips any"))
    assert _cli(repo, "judge", "ws-a/1") == 2


def test_amend_by_an_agent_is_limited_and_marked_by_judge(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    assert _cli(repo, "amend", "ws-a/1", "risks", "--value", '["a new risk"]', "--by", "agent") == 0
    prediction = json.dumps({**given_record()["prediction"], "min_relative_change": 0.001})
    assert _cli(repo, "amend", "ws-a/1", "prediction", "--value", prediction, "--by", "agent") == 2
    assert _cli(repo, "amend", "ws-a/1", "prediction", "--value", prediction, "--by", "person") == 0
    assert [e["data"]["field"] for e in _events(repo) if e["kind"] == "amend"] == ["risks", "prediction"]


def test_status_and_ls(repo, tmp_path, capsys):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    capsys.readouterr()
    assert _cli(repo, "status", "ws-a/1") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["state"] == "opened" and status["next"] == commands.NEXT["opened"]
    assert _cli(repo, "ls", "--json") == 0
    listed = json.loads(capsys.readouterr().out)
    assert [item["id"] for item in listed] == ["ws-a/1"] and listed[0]["state"] == "opened"


def test_open_reuses_a_round_directory_a_crash_left_without_events(repo, tmp_path):
    new_workspace(repo, "ws-a")
    stray = ledger.round_dir(repo, "ws-a", 1)
    stray.mkdir(parents=True)
    (stray / "record.json").write_text("{}")
    assert _open(repo, tmp_path) == "ws-a/1"
    assert json.loads((stray / "record.json").read_text())["id"] == "ws-a/1"
    assert _events(repo)[0]["kind"] == "opened"


def _reach_reviewed(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(_review_files(tmp_path))) == 0
    return tree


def test_reviewed_retries_after_a_crash_left_its_directory(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    (ledger.round_dir(repo, "ws-a", 1) / "review" / "1").mkdir(parents=True)
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(_review_files(tmp_path))) == 0
    assert ledger.state(_events(repo)) == "reviewed"


def test_validated_stores_the_bytes_it_hashes(repo, tmp_path, monkeypatch):
    _reach_reviewed(repo, tmp_path)
    path = _summary_file(tmp_path)
    given = path.read_bytes()
    original = commands._read_bytes

    def read_then_change(target):
        data = original(target)
        Path(target).write_bytes(data + b"\n")
        return data

    monkeypatch.setattr(commands, "_read_bytes", read_then_change)
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(path)) == 0
    stored = (ledger.round_dir(repo, "ws-a", 1) / "validate" / "1" / "summary.json").read_bytes()
    assert stored == given
    assert ledger.last(_events(repo), "validated")["data"]["summary_sha256"] == hashlib.sha256(stored).hexdigest()


def test_validated_recovers_from_a_crash_between_its_two_appends(repo, tmp_path):
    _reach_reviewed(repo, tmp_path)
    directory = ledger.round_dir(repo, "ws-a", 1)
    ledger.append(directory, "validated", {"round": 1, "summary": "x", "summary_sha256": "x"})
    assert ledger.state(_events(repo)) == "validated"
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(_summary_file(tmp_path))) == 0
    assert ledger.state(_events(repo)) == "contracts"


def test_judge_after_a_revise_loop_reads_the_second_implemented(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(_review_files(tmp_path, "revise"))) == 0
    commit_file(tree, "srl/simulator/measure.py", "X = 1\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(_review_files(tmp_path))) == 0
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(_summary_file(tmp_path))) == 0
    assert _cli(repo, "judge", "ws-a/1") == 0
    verdict = json.loads((ledger.round_dir(repo, "ws-a", 1) / "verdict.json").read_text())
    assert verdict["measuring_stick"] is True and verdict["verdict"] == "needs_human", verdict


def _concluded_tree(tmp_path, with_conclusion=True):
    question = hypotheses.Question(id="Q1", text="why", motivation="m", observation="O1")
    node = hypotheses.Hypothesis(id="H1", parent="Q1", claim="c", prediction="p", refutes_if="r", mechanism="m",
                                 tests=(), status="confirmed", confidence=0.9)
    conclusion = hypotheses.Conclusion(summary="queues form behind the fullest instance", answers=(),
                                       rests_on=("H1",), unresolved=(), confidence=0.9) if with_conclusion else None
    path = tmp_path / "analysis.json"
    hypotheses.save(path, [question, node], conclusion)
    return path


def test_analysed_records_the_conclusion_and_judge_carries_it(repo, tmp_path):
    _reach_reviewed(repo, tmp_path)
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(_summary_file(tmp_path))) == 0
    assert _cli(repo, "judge", "ws-a/1") == 0
    assert _cli(repo, "analysed", "ws-a/1", "--hypotheses", str(_concluded_tree(tmp_path))) == 0
    assert ledger.state(_events(repo)) == "analysed"
    assert _cli(repo, "judge", "ws-a/1") == 0
    verdict = json.loads((ledger.round_dir(repo, "ws-a", 1) / "verdict.json").read_text())
    assert verdict["analysis"]["summary"] == "queues form behind the fullest instance"
    assert verdict["analysis"]["confidence"] == 0.9


def test_analysed_refuses_a_tree_without_a_conclusion_and_the_wrong_state(repo, tmp_path):
    _reach_reviewed(repo, tmp_path)
    assert _cli(repo, "analysed", "ws-a/1", "--hypotheses", str(_concluded_tree(tmp_path))) == 2
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(_summary_file(tmp_path))) == 0
    assert _cli(repo, "judge", "ws-a/1") == 0
    assert _cli(repo, "analysed", "ws-a/1", "--hypotheses", str(_concluded_tree(tmp_path, False))) == 2
    assert ledger.state(_events(repo)) == "judged"
