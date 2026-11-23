"""The command line of a round, from open to judge, against a throwaway repository."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from proposal_fixtures import (
    commit_file,
    given_record,
    make_repo,
    new_workspace,
    review_files,
    summary_file,
)

from proposal import commands, ledger

REVIEW_CLI = Path(__file__).resolve().parents[1] / "workflow" / "proposal" / "reviewer" / "scripts" / "review.py"

hypotheses = commands._hypotheses()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    path = make_repo(tmp_path)
    monkeypatch.setattr(commands.runner, "ROOT", path)
    return path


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
    assert implemented["classes"]["paths"] == {"srl/policy/router.py": "behavior"}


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
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 0
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path))) == 0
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
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path, "revise"))) == 0
    assert ledger.state(_events(repo)) == "revising"
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full2'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 0
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path, head_on_p1=200.0))) == 1
    assert ledger.state(_events(repo)) == "revising"
    assert (ledger.round_dir(repo, "ws-a", 1) / "review" / "2" / "contracts.json").is_file()


def test_commands_refuse_the_wrong_state(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 2
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path))) == 2
    assert _cli(repo, "judge", "ws-a/1") == 2
    assert [e["kind"] for e in _events(repo)] == ["opened"]


def test_a_malformed_summary_is_refused_before_anything_is_recorded(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    _cli(repo, "check", "ws-a/1")
    _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path)))
    path = summary_file(tmp_path)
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
    _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path)))
    _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path)))
    path = ledger.round_dir(repo, "ws-a", 1) / "record.json"
    path.write_text(path.read_text().replace("skips the fullest", "skips any"))
    assert _cli(repo, "judge", "ws-a/1") == 2


def test_amend_by_an_agent_is_limited_and_marked_by_judge(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    assert _cli(repo, "amend", "ws-a/1", "risks", "--value", '["a new risk"]', "--by", "agent") == 0
    prediction = json.dumps({**given_record()["prediction"], "min_relative_change": 0.05})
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


def test_record_prints_the_effective_record_that_review_accepts_after_points_were_amended(repo, tmp_path, capsys):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    assert _cli(repo, "amend", "ws-a/1", "points", "--value", '["p1", "p2", "p3"]', "--by", "person") == 0
    capsys.readouterr()
    assert _cli(repo, "record", "ws-a/1") == 0
    printed = json.loads(capsys.readouterr().out)
    frozen = json.loads((ledger.round_dir(repo, "ws-a", 1) / "record.json").read_text())
    assert printed["points"] == ["p1", "p2", "p3"] and frozen["points"] == ["p1", "p2"]
    assert printed == commands.record.effective(frozen, [{"field": "points", "value": ["p1", "p2", "p3"]}])
    document = json.loads((review_files(tmp_path) / "contracts.json").read_text())
    document["contracts"][1]["points"] = ["p3"]
    contracts_path = tmp_path / "contracts.json"
    contracts_path.write_text(json.dumps(document))
    printed_path = tmp_path / "effective.json"
    printed_path.write_text(json.dumps(printed))
    review = [sys.executable, str(REVIEW_CLI), "check", "--contracts", str(contracts_path), "--record"]
    assert subprocess.run([*review, str(printed_path)], capture_output=True).returncode == 0
    assert subprocess.run([*review, str(ledger.round_dir(repo, "ws-a", 1) / "record.json")],
                          capture_output=True).returncode == 2


def test_record_reads_a_round_in_any_state_and_refuses_an_unknown_round(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    assert _cli(repo, "record", "ws-a/1") == 0
    assert _cli(repo, "record", "ws-a/2") == 2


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
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 0
    return tree


def test_reviewed_retries_after_a_crash_left_its_directory(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    (ledger.round_dir(repo, "ws-a", 1) / "review" / "1").mkdir(parents=True)
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 0
    assert ledger.state(_events(repo)) == "reviewed"


def test_validated_stores_the_bytes_it_hashes(repo, tmp_path, monkeypatch):
    _reach_reviewed(repo, tmp_path)
    path = summary_file(tmp_path)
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
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path))) == 0
    assert ledger.state(_events(repo)) == "contracts"


def test_judge_after_a_revise_loop_reads_the_second_implemented(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path, "revise"))) == 0
    commit_file(tree, "srl/simulator/measure.py", "X = 1\n")
    widened = '["srl/policy/**", "srl/simulator/**"]'
    assert _cli(repo, "amend", "ws-a/1", "scope", "--value", widened, "--by", "agent") == 0
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 0
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path))) == 0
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
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path))) == 0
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
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path))) == 0
    assert _cli(repo, "judge", "ws-a/1") == 0
    assert _cli(repo, "analysed", "ws-a/1", "--hypotheses", str(_concluded_tree(tmp_path, False))) == 2
    assert ledger.state(_events(repo)) == "judged"


def _verdict_of(repo):
    return json.loads((ledger.round_dir(repo, "ws-a", 1) / "verdict.json").read_text())


def _moved_default_path_summary(tmp_path):
    """Return a summary in which the default path moved, so the default-path contract fails."""
    bad = summary_file(tmp_path)
    doc = json.loads(bad.read_text())
    for row in doc["rows"]:
        if row["row_id"] == "p1/head_off":
            row["span"] = 180.0
    bad.write_text(json.dumps(doc))
    return bad


def _reach_failed_contracts(repo, tmp_path):
    """Take a round to `revising` through a failing default-path contract, and return its workspace and summary."""
    tree = _reach_reviewed(repo, tmp_path)
    bad = _moved_default_path_summary(tmp_path)
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(bad)) == 1
    assert ledger.state(_events(repo)) == "revising"
    return tree, bad


def test_judge_refuses_a_stored_summary_that_no_longer_matches_its_recorded_hash(repo, tmp_path, capsys):
    """Pins C1: editing a span in the stored summary used to flip the verdict with the chain intact."""
    _reach_reviewed(repo, tmp_path)
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path, 199.0))) == 0
    assert _cli(repo, "judge", "ws-a/1") == 0
    assert _verdict_of(repo)["verdict"] == "not_supported"
    directory = ledger.round_dir(repo, "ws-a", 1)
    stored = directory / "validate" / "1" / "summary.json"
    doc = json.loads(stored.read_text())
    for row in doc["rows"]:
        if row["row_id"] == "p1/head_on":
            row["span"] = 150.0
    stored.write_text(json.dumps(doc))
    capsys.readouterr()
    assert _cli(repo, "judge", "ws-a/1") == 2
    assert "summary.json no longer matches" in capsys.readouterr().err
    assert _verdict_of(repo)["verdict"] == "not_supported"
    assert ledger.verify(directory) == []


def test_a_rewritten_contracts_file_is_refused_where_it_is_read_back(repo, tmp_path, capsys):
    """Pins C2: rewriting the stored contracts used to make failing contracts hold."""
    tree, _ = _reach_failed_contracts(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full2'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    scratch = review_files(tmp_path)
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(scratch)) == 0
    stored = ledger.round_dir(repo, "ws-a", 1) / "review" / "2" / "contracts.json"
    weak = json.loads(stored.read_text())
    for contract in weak["contracts"]:
        contract["fields"] = ["point" if contract["kind"] == "default_path" else "arm"]
    stored.write_text(json.dumps(weak))
    # Built after the second check, so its rows carry the recorded fingerprint and only the hash is wrong.
    summary = _moved_default_path_summary(tmp_path)
    capsys.readouterr()
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary)) == 2
    assert "contracts.json no longer matches" in capsys.readouterr().err
    assert ledger.state(_events(repo)) == "reviewed"


def test_judge_refuses_contracts_or_a_review_changed_after_validated(repo, tmp_path, capsys):
    """Pins C2 at judge: both of the reviewer's files are checked against the recorded hashes."""
    _reach_reviewed(repo, tmp_path)
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path))) == 0
    reviewed = ledger.last(_events(repo), "reviewed")["data"]
    assert set(reviewed) == {"round", "verdict", "review_sha256", "contracts_sha256"}
    directory = ledger.round_dir(repo, "ws-a", 1) / "review" / "1"
    for name in ("contracts.json", "review.json"):
        original = (directory / name).read_bytes()
        (directory / name).write_bytes(original + b"\n")
        capsys.readouterr()
        assert _cli(repo, "judge", "ws-a/1") == 2, name
        assert f"{name} no longer matches" in capsys.readouterr().err
        (directory / name).write_bytes(original)
    assert _cli(repo, "judge", "ws-a/1") == 0


def test_validated_refuses_a_tree_that_moved_after_the_review(repo, tmp_path):
    """Pins C3 head: a change reverted after a passing check and review used to still be judged supported."""
    tree = _reach_reviewed(repo, tmp_path)
    reviewed_head = ledger.last(_events(repo), "implemented")["data"]["head"]
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'base'\n", "revert it")
    assert commands.runner.git(tree, "rev-parse", "HEAD") != reviewed_head
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path))) == 2
    assert ledger.state(_events(repo)) == "reviewed"
    assert not (ledger.round_dir(repo, "ws-a", 1) / "validate").exists()


def test_reviewed_and_validated_refuse_a_dirty_or_vanished_workspace(repo, tmp_path):
    """Pins C3 clean and gone: a workspace that cannot be checked is a refusal."""
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    (tree / "srl" / "policy" / "router.py").write_text("STRATEGY = 'dirty'\n")
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 2
    (tree / "srl" / "policy" / "router.py").write_text("STRATEGY = 'skip_full'\n")
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 0
    summary = summary_file(tmp_path)
    (tree / "untracked.py").write_text("x = 1\n")
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary)) == 2
    (tree / "untracked.py").unlink()
    shutil.rmtree(tree)
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary)) == 2
    assert ledger.state(_events(repo)) == "reviewed"


def test_check_records_the_fingerprint_beside_the_head(repo, tmp_path):
    """Pins C3 fingerprint: `check` records the code identity the measured rows must carry."""
    tree = _reach_reviewed(repo, tmp_path)
    implemented = ledger.last(_events(repo), "implemented")["data"]
    assert implemented["fingerprint"] == commands.runner.fingerprint(tree)
    assert implemented["head"] == commands.runner.git(tree, "rev-parse", "HEAD")


def test_validated_refuses_rows_of_the_rounds_workspace_on_other_code(repo, tmp_path, capsys):
    """Pins C3 rows: rows of an arm that ran in the round's workspace carry the recorded fingerprint."""
    _reach_reviewed(repo, tmp_path)
    capsys.readouterr()
    other = summary_file(tmp_path, fingerprint="0" * 40)
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(other)) == 2
    error = capsys.readouterr().err
    assert "p1/head_on" in error and "p1/head_off" in error and "p1/base" not in error
    bare = json.loads(summary_file(tmp_path).read_text())
    del bare["rows"][2]["code"]
    other.write_text(json.dumps(bare))
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(other)) == 2
    assert ledger.state(_events(repo)) == "reviewed"


def test_check_in_revising_needs_a_new_head(repo, tmp_path):
    """Pins C3 revise: a revise cannot be cleared by running check on an unchanged tree."""
    tree, _ = _reach_failed_contracts(repo, tmp_path)
    assert _cli(repo, "check", "ws-a/1") == 1
    assert ledger.state(_events(repo)) == "revising"
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full2'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert ledger.state(_events(repo)) == "implemented"


def test_dropping_the_last_event_line_cannot_reopen_a_failed_contract_check(repo, tmp_path):
    """Pins I6: removed trailing lines used to leave an intact chain and a state that skipped `revising`."""
    _reach_failed_contracts(repo, tmp_path)
    directory = ledger.round_dir(repo, "ws-a", 1)
    path = directory / "events.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:-1]))
    assert ledger.verify(directory), "The removed last line passed verification."
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path))) == 2
    assert _cli(repo, "judge", "ws-a/1") == 2


def test_check_lists_paths_outside_the_records_scope(repo, tmp_path, capsys):
    """Pins I5: the record's scope globs bind the diff, and the event field says it holds path classes."""
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    commit_file(tree, "srl/simulator/measure.py", "X = 1\n")
    capsys.readouterr()
    assert _cli(repo, "check", "ws-a/1") == 1
    printed = json.loads(capsys.readouterr().out)
    assert any("srl/simulator/measure.py" in p and "scope" in p for p in printed["problems"]), printed
    assert not any("srl/policy/router.py" in p for p in printed["problems"]), printed
    assert ledger.state(_events(repo)) == "opened"


def test_tests_and_docs_are_always_inside_the_scope_and_other_code_is_not(repo, tmp_path, capsys):
    """Pins the scope exemption: a round's own tests and docs never need to be listed in `scope`."""
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path, scope=["srl/simulator/report.py"])
    commit_file(tree, "srl/simulator/report.py", "X = 1\n")
    commit_file(tree, "tests/test_report.py", "def test_report():\n    assert True\n")
    commit_file(tree, "docs/report.txt", "notes\n")
    commit_file(tree, "docs/overview.md", "# notes\n")
    capsys.readouterr()
    assert _cli(repo, "check", "ws-a/1", "--dry-run") == 0, capsys.readouterr().out
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    capsys.readouterr()
    assert _cli(repo, "check", "ws-a/1", "--dry-run") == 1
    problems = json.loads(capsys.readouterr().out)["problems"]
    assert len(problems) == 1 and "srl/policy/router.py" in problems[0], problems
    assert "tests/test_report.py" not in problems[0] and "docs/" not in problems[0], problems


def test_the_implemented_event_names_its_path_classes_classes(repo, tmp_path):
    """Pins I5: `scope` stays the record's globs, so the report is `classes`."""
    _reach_reviewed(repo, tmp_path)
    implemented = ledger.last(_events(repo), "implemented")["data"]
    assert set(implemented) == {"head", "fingerprint", "classes"}


def test_the_verdict_carries_the_rerun_specs_of_the_compared_arms(repo, tmp_path):
    """Pins I4: the contracts event and verdict.json say how each compared arm was configured."""
    _reach_reviewed(repo, tmp_path)
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path))) == 0
    arms = ledger.last(_events(repo), "contracts")["data"]["arms"]
    assert set(arms) == {"base", "head_off", "head_on"}
    assert arms["head_on"]["workspace"] == "ws-a" and arms["base"]["workspace"] == "root"
    assert arms["head_on"]["specs"]["p1/head_on"] == {"arm": "head_on", "point": "p1"}
    assert set(arms["head_on"]["specs"]) == {"p1/head_on", "p2/head_on"}
    assert _cli(repo, "judge", "ws-a/1") == 0
    assert _verdict_of(repo)["arms"] == arms


def test_a_round_runs_only_the_main_checkouts_copy(repo, tmp_path, monkeypatch, capsys):
    """Pins I10: a workspace's own copy of proposal would decide its own path classes and verdict."""
    new_workspace(repo, "ws-a")
    monkeypatch.setattr(commands.runner, "ROOT", tmp_path / "elsewhere")
    capsys.readouterr()
    assert _cli(repo, "ls") == 2
    assert "main checkout's copy" in capsys.readouterr().err
    path = tmp_path / "record.json"
    path.write_text(json.dumps(given_record()))
    assert _cli(repo, "open", "--record", str(path)) == 2
    assert ledger.all_rounds(repo) == []


def test_every_subcommand_has_a_handler():
    """Pins the dispatch: an unhandled subcommand must not fall through to another one."""
    parser = commands._parser()
    choices = next(action.choices for action in parser._actions if hasattr(action, "choices") and action.choices)
    assert set(choices) == set(commands.HANDLERS)


def test_ls_verifies_each_chain_and_reports_a_broken_one_as_broken(repo, tmp_path, capsys):
    _reach_failed_contracts(repo, tmp_path)
    path = ledger.round_dir(repo, "ws-a", 1) / "events.jsonl"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
    capsys.readouterr()
    assert _cli(repo, "ls", "--json") == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["state"] == "broken" and "not intact" in row["problems"]


def _contracts_without_the_treatment(tmp_path):
    """Return reviewer files whose contracts never name the prediction's treatment arm `head_on`."""
    scratch = review_files(tmp_path)
    side = [{"arm": "base", "workspace": "root"}, {"arm": "head_off", "workspace": "ws-a"}]
    default, wired = (json.loads((scratch / "contracts.json").read_text())["contracts"])
    wired = {**wired, "fields": ["consumed_groups"], "sides": side}
    (scratch / "contracts.json").write_text(json.dumps({"contracts": [default, wired]}))
    return scratch


def _summary_with(tmp_path, change):
    """Return the path of the summary file, its `consumed_groups` set so the wired contract holds, `change` applied."""
    path = summary_file(tmp_path)
    doc = json.loads(path.read_text())
    for row in doc["rows"]:
        row["consumed_groups"] = 11 if row["arm"] == "head_off" else 10
    change(doc)
    path.write_text(json.dumps(doc))
    return path


def _reach_reviewed_without_the_treatment(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(_contracts_without_the_treatment(tmp_path))) == 0


def _foreign_treatment(doc):
    doc["workspaces"]["head_on"] = {"name": "ws-other", "path": "/elsewhere"}
    for row in doc["rows"]:
        if row["arm"] == "head_on":
            row["code"] = {"fingerprint": "dead" * 10, "root": "/elsewhere"}


def _foreign_control(doc):
    doc["workspaces"]["base"] = {"name": "ws-other", "path": "/elsewhere"}


def _undeclared_treatment(doc):
    del doc["workspaces"]["head_on"]


def _treatment_rows_on_other_code(doc):
    for row in doc["rows"]:
        if row["arm"] == "head_on":
            row["code"] = {"fingerprint": "dead" * 10, "root": "/w"}


def test_validated_accepts_a_summary_whose_prediction_arms_are_pinned_where_the_record_says(repo, tmp_path):
    """The positive control of the N1 tests: with nothing changed the same setup is accepted and judged."""
    _reach_reviewed_without_the_treatment(repo, tmp_path)
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(_summary_with(tmp_path, lambda doc: None))) == 0
    assert _cli(repo, "judge", "ws-a/1") == 0
    assert _verdict_of(repo)["verdict"] == "supported"


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (_foreign_treatment, "treatment arm 'head_on' must run in ws-a"),
        (_foreign_control, "control arm 'base' must run in root"),
        (_undeclared_treatment, "treatment arm 'head_on' must run in ws-a"),
        (_treatment_rows_on_other_code, "p1/head_on"),
    ],
)
def test_validated_refuses_a_prediction_arm_measured_elsewhere(repo, tmp_path, capsys, change, said):
    """Pins N1: the treatment and control are pinned from the record, not from what the summary declares."""
    _reach_reviewed_without_the_treatment(repo, tmp_path)
    summary = _summary_with(tmp_path, change)
    capsys.readouterr()
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary)) == 2
    assert said in capsys.readouterr().err
    assert ledger.state(_events(repo)) == "reviewed"


def test_a_tree_that_moves_after_a_passing_check_goes_back_through_check_and_review(repo, tmp_path, capsys):
    """Pins N2: check is allowed from implemented and from reviewed, and each pass sends the round to a new review."""
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'  # a typo fix\n")
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 2
    assert _cli(repo, "check", "ws-a/1") == 0
    assert ledger.state(_events(repo)) == "implemented"
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 0
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'  # another\n")
    summary = summary_file(tmp_path)
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary)) == 2
    assert _cli(repo, "check", "ws-a/1") == 0
    assert ledger.state(_events(repo)) == "implemented"
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary)) == 2
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 0
    assert ledger.last(_events(repo), "reviewed")["data"]["round"] == 2
    assert [e["kind"] for e in _events(repo)].count("implemented") == 3


def test_check_at_an_unchanged_head_is_allowed_once_an_untracked_file_is_gone(repo, tmp_path):
    """Pins N2: only revising needs a new head, so cleaning the workspace and re-checking works."""
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    (tree / "note_to_self.txt").write_text("remember\n")
    assert _cli(repo, "check", "ws-a/1") == 1
    (tree / "note_to_self.txt").unlink()
    assert _cli(repo, "check", "ws-a/1") == 0


def test_status_names_check_as_the_way_back_for_a_moved_tree():
    assert "check again" in commands.NEXT["implemented"] and "check again" in commands.NEXT["reviewed"]


def test_a_crash_before_the_first_sidecar_write_does_not_brick_the_round(repo, tmp_path):
    """Pins N3: `open` writes a zero-event sidecar first, so a crash after the first event leaves a one-behind one."""
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    directory = ledger.round_dir(repo, "ws-a", 1)
    (directory / ledger.SIDECAR).write_text(json.dumps({"count": 0, "sha": ""}))
    assert ledger.verify(directory) == []
    assert _cli(repo, "status", "ws-a/1") == 0
    assert _cli(repo, "note", "ws-a/1", "after the crash") == 0
    assert (directory / ledger.SIDECAR).is_file() and ledger.verify(directory) == []


def test_ls_shows_a_broken_round_and_still_lists_the_others(repo, tmp_path, capsys):
    """Pins N4: one unreadable round must not take down the command that finds the others."""
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "close", "ws-a/1", "--as", "kept", "--yes") == 0
    new_workspace(repo, "ws-b")
    other = tmp_path / "second.json"
    other.write_text(json.dumps(given_record("ws-b")))
    assert _cli(repo, "open", "--record", str(other)) == 0
    (ledger.round_dir(repo, "ws-a", 1) / ledger.SIDECAR).unlink()
    capsys.readouterr()
    assert _cli(repo, "ls", "--json") == 0
    rows = {row["id"]: row for row in json.loads(capsys.readouterr().out)}
    assert rows["ws-a/1"]["state"] == "broken" and "sidecar" in rows["ws-a/1"]["problems"]
    assert rows["ws-b/1"]["state"] == "opened"
    assert _cli(repo, "status", "ws-a/1") == 2


def test_a_merge_plan_names_the_commits_the_verdict_never_saw(repo, tmp_path, capsys):
    """Pins N5: what lands beyond the judged head is named, not refused."""
    tree = _reach_reviewed(repo, tmp_path)
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path))) == 0
    assert _cli(repo, "judge", "ws-a/1") == 0
    judged = ledger.last(_events(repo), "implemented")["data"]["head"]
    capsys.readouterr()
    assert _cli(repo, "close", "ws-a/1", "--as", "merged") == 0
    assert "WARNING" not in capsys.readouterr().out
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'anything_at_all'\n", "after the verdict")
    assert _cli(repo, "close", "ws-a/1", "--as", "merged") == 0
    plan = capsys.readouterr().out
    assert "WARNING" in plan and judged[:12] in plan and "after the verdict" in plan, plan
    assert _cli(repo, "close", "ws-a/1", "--as", "kept") == 0
    assert "WARNING" not in capsys.readouterr().out


def test_check_from_reviewed_needs_a_new_head_but_from_implemented_does_not(repo, tmp_path, capsys):
    """Pins R1: a passing review cannot be discarded and re-rolled by checking again at the same head."""
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 0
    capsys.readouterr()
    assert _cli(repo, "check", "ws-a/1") == 1
    assert "nothing was changed to justify a new review" in capsys.readouterr().out
    assert ledger.state(_events(repo)) == "reviewed"
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'  # moved\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert ledger.state(_events(repo)) == "implemented"


def test_a_summary_that_cannot_be_compared_keeps_the_review(repo, tmp_path, capsys):
    """Pins R2: a missing row, a side in the wrong workspace or a failed set gate is refused, not a failed contract."""
    _reach_reviewed(repo, tmp_path)

    def missing_row(doc):
        doc["rows"] = [r for r in doc["rows"] if r["row_id"] != "p1/head_off"]

    def wrong_workspace(doc):
        doc["workspaces"]["head_off"] = {"name": "ws-b", "path": "/w"}

    def set_gate(doc):
        doc["gates"]["same_code"] = {"ok": False}

    for change in (missing_row, wrong_workspace, set_gate):
        summary = _summary_with(tmp_path, change)
        capsys.readouterr()
        assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary)) == 2, change.__name__
        assert "review is kept" in capsys.readouterr().err, change.__name__
        assert ledger.state(_events(repo)) == "reviewed", change.__name__
    assert [e["kind"] for e in _events(repo)] == ["opened", "implemented", "reviewed"]
    moved = _moved_default_path_summary(tmp_path)
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(moved)) == 1
    assert ledger.state(_events(repo)) == "revising"


def test_the_prediction_arms_are_pinned_whatever_the_kind_when_it_names_points(repo, tmp_path, capsys):
    """Pins R3: a fidelity round's published prediction is computed from the same pinned arms."""
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path, kind="fidelity")
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 0
    summary = summary_file(tmp_path)
    doc = json.loads(summary.read_text())
    doc["workspaces"]["base"] = {"name": "ws-other", "path": "/elsewhere"}
    summary.write_text(json.dumps(doc))
    capsys.readouterr()
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary)) == 2
    assert "control arm 'base' must run in root" in capsys.readouterr().err


def test_a_round_cut_back_to_its_first_event_without_its_sidecar_is_caught(repo, tmp_path):
    """Pins R4: with a sidecar from `open` on, a missing one is a problem for any round that has events."""
    _reach_failed_contracts(repo, tmp_path)
    directory = ledger.round_dir(repo, "ws-a", 1)
    lines = (directory / "events.jsonl").read_text().splitlines(keepends=True)
    (directory / "events.jsonl").write_text(lines[0])
    (directory / ledger.SIDECAR).unlink()
    assert ledger.verify(directory)
    assert _cli(repo, "status", "ws-a/1") == 2
    new_workspace(repo, "ws-b")
    other = tmp_path / "second.json"
    other.write_text(json.dumps(given_record("ws-b")))
    assert _cli(repo, "open", "--record", str(other)) == 0
    assert json.loads((ledger.round_dir(repo, "ws-b", 1) / ledger.SIDECAR).read_text())["count"] == 1


def test_open_covers_its_first_event_by_a_sidecar_even_when_it_crashes_after_it(repo, tmp_path, monkeypatch):
    """Pins R4: `open` begins the sidecar before the first append, so that crash leaves a verifiable round."""
    new_workspace(repo, "ws-a")
    real = ledger._write_sidecar

    def crash_after_the_first_event(directory, count, sha):
        if count > 0:
            raise RuntimeError("crash")
        real(directory, count, sha)

    monkeypatch.setattr(ledger, "_write_sidecar", crash_after_the_first_event)
    path = tmp_path / "record.json"
    path.write_text(json.dumps(given_record()))
    with pytest.raises(RuntimeError):
        _cli(repo, "open", "--record", str(path))
    monkeypatch.setattr(ledger, "_write_sidecar", real)
    directory = ledger.round_dir(repo, "ws-a", 1)
    assert len(ledger.read(directory)) == 1 and ledger.verify(directory) == []
    assert _cli(repo, "status", "ws-a/1") == 0


def test_check_refuses_a_new_head_that_changes_no_file(repo, tmp_path, capsys):
    """Pins S1: an empty commit must not pay for a new review or clear a revise."""
    tree = _reach_reviewed(repo, tmp_path)
    commands.runner.git(tree, "commit", "--allow-empty", "-q", "-m", "empty")
    capsys.readouterr()
    assert _cli(repo, "check", "ws-a/1") == 1
    assert "change no file" in capsys.readouterr().out
    assert ledger.state(_events(repo)) == "reviewed"
    commit_file(tree, "tests/test_report.py", "def test_report():\n    assert True\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert ledger.state(_events(repo)) == "implemented"


def test_a_failed_set_gate_is_always_refused_and_records_nothing(repo, tmp_path, capsys):
    """Pins the gate refusal: no row can be compared, so even a failing contract does not consume the review."""
    _reach_reviewed(repo, tmp_path)
    for gate in ("same_code", "same_driver"):
        def shut(doc, gate=gate):
            doc["gates"][gate] = {"ok": False}
            for row in doc["rows"]:
                if row["row_id"] == "p1/head_off":
                    row["span"] = 180.0

        capsys.readouterr()
        assert _cli(repo, "validated", "ws-a/1", "--summary", str(_summary_with(tmp_path, shut))) == 2
        assert gate in capsys.readouterr().err
        assert ledger.state(_events(repo)) == "reviewed"


def test_the_verdict_names_a_second_review(repo, tmp_path):
    """Pins S1 disclosure end to end: the verdict file and reasons show the re-review."""
    tree = _reach_reviewed(repo, tmp_path)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'  # again\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert _cli(repo, "reviewed", "ws-a/1", "--from", str(review_files(tmp_path))) == 0
    assert _cli(repo, "validated", "ws-a/1", "--summary", str(summary_file(tmp_path))) == 0
    assert _cli(repo, "judge", "ws-a/1") == 0
    verdict = _verdict_of(repo)
    assert verdict["reviews"] == 2 and verdict["review_round"] == 2
    assert any("2 reviews" in r for r in verdict["reasons"]), verdict


def test_open_writes_the_pointer_only_for_a_noninteractive_round(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    assert ledger.read_pointer(repo) is None, "An interactive round has no implementing pointer."


def test_a_noninteractive_round_points_at_itself_and_close_clears_it(repo, tmp_path):
    tree = new_workspace(repo, "ws-a")
    _open(repo, tmp_path, mode="noninteractive", budget={"dev_runs": 4, "wall_hours": 2.0})
    pointer = ledger.read_pointer(repo)
    assert pointer == {"id": "ws-a/1", "workspace": "ws-a", "path": str(tree)}, pointer
    assert _cli(repo, "close", "ws-a/1", "--as", "kept", "--yes") == 0
    assert ledger.read_pointer(repo) is None


def test_reseal_from_the_cli_and_its_refusals(repo, tmp_path, capsys):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path)
    directory = ledger.round_dir(repo, "ws-a", 1)
    (directory / ledger.SIDECAR).unlink()
    assert _cli(repo, "status", "ws-a/1") == 2
    capsys.readouterr()
    assert _cli(repo, "reseal", "ws-a/1") == 0
    assert _cli(repo, "status", "ws-a/1") == 0
    assert _cli(repo, "reseal", "ws-z/1") == 2


def test_a_second_noninteractive_round_waits_for_the_first_across_workspaces(repo, tmp_path, capsys):
    new_workspace(repo, "ws-a")
    new_workspace(repo, "ws-b")
    budget = {"dev_runs": 4, "wall_hours": 2.0}
    _open(repo, tmp_path, mode="noninteractive", budget=budget)
    second = tmp_path / "second.json"
    second.write_text(json.dumps(given_record("ws-b", mode="noninteractive", budget=budget)))
    capsys.readouterr()
    assert _cli(repo, "open", "--record", str(second)) == 2
    assert "ws-a/1" in capsys.readouterr().err
    assert ledger.rounds(repo, "ws-b") == []
    assert ledger.read_pointer(repo)["id"] == "ws-a/1"
    assert _cli(repo, "close", "ws-a/1", "--as", "kept", "--yes") == 0
    assert _cli(repo, "open", "--record", str(second)) == 0
    assert ledger.read_pointer(repo)["id"] == "ws-b/1"


def test_a_noninteractive_round_whose_pointer_is_lost_reads_as_unpointed(repo, tmp_path):
    new_workspace(repo, "ws-a")
    _open(repo, tmp_path, mode="noninteractive", budget={"dev_runs": 4, "wall_hours": 2.0})
    assert ledger.read_pointer(repo) is not None, "The round should have been pointed at first."
    ledger.pointer_path(repo).unlink()
    assert ledger.read_pointer(repo) is None, "A guard that refuses on None refuses on a lost pointer."
    assert ledger.state(_events(repo)) == "opened", "The round is still being implemented, only unpointed."


NONINTERACTIVE = {"mode": "noninteractive", "budget": {"dev_runs": 4, "wall_hours": 2.0}}


def _open_in(repo, tmp_path, workspace, **changes):
    path = tmp_path / f"{workspace}.json"
    path.write_text(json.dumps(given_record(workspace, **changes)))
    return _cli(repo, "open", "--record", str(path))


def test_a_lost_or_damaged_pointer_does_not_let_a_second_noninteractive_round_open(repo, tmp_path, capsys):
    new_workspace(repo, "ws-a")
    new_workspace(repo, "ws-b")
    _open(repo, tmp_path, **NONINTERACTIVE)
    for damage in (lambda: ledger.pointer_path(repo).unlink(), lambda: ledger.pointer_path(repo).write_text("{no")):
        damage()
        capsys.readouterr()
        assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 2
        assert "ws-a/1" in capsys.readouterr().err
    assert ledger.rounds(repo, "ws-b") == []


def test_a_noninteractive_round_that_cannot_be_read_counts_as_not_closed(repo, tmp_path, capsys):
    new_workspace(repo, "ws-a")
    new_workspace(repo, "ws-b")
    _open(repo, tmp_path, **NONINTERACTIVE)
    directory = ledger.round_dir(repo, "ws-a", 1)
    (directory / ledger.RECORD).write_text("{not json")
    capsys.readouterr()
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 2
    assert "ws-a/1" in capsys.readouterr().err
    (directory / ledger.RECORD).write_text("[]")
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 2


def test_a_round_with_no_events_counts_as_not_closed(repo, tmp_path, capsys):
    new_workspace(repo, "ws-a")
    new_workspace(repo, "ws-b")
    _open(repo, tmp_path, **NONINTERACTIVE)
    (ledger.round_dir(repo, "ws-a", 1) / ledger.EVENTS).write_text("")
    capsys.readouterr()
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 2
    assert "ws-a/1" in capsys.readouterr().err


def test_an_implemented_noninteractive_round_still_holds_the_one_slot(repo, tmp_path, capsys):
    tree = new_workspace(repo, "ws-a")
    new_workspace(repo, "ws-b")
    _open(repo, tmp_path, **NONINTERACTIVE)
    commit_file(tree, "srl/policy/router.py", "STRATEGY = 'skip_full'\n")
    assert _cli(repo, "check", "ws-a/1") == 0
    assert ledger.state(_events(repo)) == "implemented"
    capsys.readouterr()
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 2
    assert "ws-a/1" in capsys.readouterr().err
    assert ledger.rounds(repo, "ws-b") == []


def test_an_open_interactive_round_does_not_hold_the_noninteractive_slot(repo, tmp_path):
    new_workspace(repo, "ws-a")
    new_workspace(repo, "ws-b")
    _open(repo, tmp_path)
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 0


def test_the_refusal_of_an_unreadable_round_names_what_is_wrong_and_both_exits(repo, tmp_path, capsys):
    new_workspace(repo, "ws-a")
    new_workspace(repo, "ws-b")
    _open(repo, tmp_path, **NONINTERACTIVE)
    (ledger.round_dir(repo, "ws-a", 1) / ledger.SIDECAR).unlink()
    capsys.readouterr()
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 2
    err = capsys.readouterr().err
    assert "ws-a/1" in err and "has no sidecar" in err, err
    assert "proposal reseal ws-a/1" in err and "proposal close ws-a/1 --as kept|discarded" in err, err
    assert _cli(repo, "reseal", "ws-a/1") == 0
    capsys.readouterr()
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 2
    err = capsys.readouterr().err
    assert "is opened" in err and "proposal close ws-a/1 --as kept|discarded" in err, err
    assert "reseal" not in err, "A readable round needs no reseal."
    assert _cli(repo, "close", "ws-a/1", "--as", "kept", "--yes") == 0
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 0


def _two_workspaces(repo, tmp_path):
    new_workspace(repo, "ws-a")
    new_workspace(repo, "ws-b")
    _open(repo, tmp_path, **NONINTERACTIVE)
    return ledger.round_dir(repo, "ws-a", 1)


def test_a_closed_round_never_holds_the_slot_whatever_its_sidecar_or_record_says(repo, tmp_path):
    directory = _two_workspaces(repo, tmp_path)
    assert _cli(repo, "close", "ws-a/1", "--as", "kept", "--yes") == 0
    (directory / ledger.SIDECAR).unlink()
    (directory / ledger.RECORD).write_text("{not json")
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 0


def test_the_refusal_for_a_forged_chain_promises_no_close(repo, tmp_path, capsys):
    directory = _two_workspaces(repo, tmp_path)
    lines = (directory / ledger.EVENTS).read_text().splitlines()
    edited = json.loads(lines[0])
    edited["data"] = {"record_sha256": "forged", "failing_at_open": 0}
    (directory / ledger.EVENTS).write_text(json.dumps(edited, sort_keys=True) + "\n")
    capsys.readouterr()
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 2
    err = capsys.readouterr().err
    assert "ws-a/1" in err and "No command repairs this" in err, err
    assert "proposal close" not in err and "proposal reseal" not in err, err


def test_the_refusal_for_a_disagreeing_sidecar_says_to_show_it_to_a_person(repo, tmp_path, capsys):
    directory = _two_workspaces(repo, tmp_path)
    assert _cli(repo, "note", "ws-a/1", "later") == 0
    lines = (directory / ledger.EVENTS).read_text().splitlines()
    (directory / ledger.EVENTS).write_text(lines[0] + "\n")
    capsys.readouterr()
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 2
    err = capsys.readouterr().err
    assert "show it to a person" in err and "delete the sidecar" in err, err
    assert "proposal reseal ws-a/1" in err and "proposal close ws-a/1" in err, err


def test_editing_a_round_to_interactive_does_not_free_the_slot(repo, tmp_path, capsys):
    directory = _two_workspaces(repo, tmp_path)
    saved = json.loads((directory / ledger.RECORD).read_text())
    saved["mode"] = "interactive"
    (directory / ledger.RECORD).write_text(json.dumps(saved, indent=1, sort_keys=True) + "\n")
    capsys.readouterr()
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 2
    err = capsys.readouterr().err
    assert "ws-a/1" in err and "not the one it was opened with" in err, err


def test_a_round_whose_events_cannot_be_opened_holds_the_slot_instead_of_crashing(repo, tmp_path, monkeypatch, capsys):
    _two_workspaces(repo, tmp_path)
    real = commands.ledger.read

    def read(directory):
        if "ws-a" in str(directory):
            raise PermissionError("denied")
        return real(directory)

    monkeypatch.setattr(commands.ledger, "read", read)
    capsys.readouterr()
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 2
    assert "ws-a/1" in capsys.readouterr().err


def test_editing_the_record_and_its_hash_in_the_opened_event_does_not_free_the_slot(repo, tmp_path, capsys):
    directory = _two_workspaces(repo, tmp_path)
    saved = json.loads((directory / ledger.RECORD).read_text())
    saved["mode"] = "interactive"
    (directory / ledger.RECORD).write_text(json.dumps(saved, indent=1, sort_keys=True) + "\n")
    first = json.loads((directory / ledger.EVENTS).read_text().splitlines()[0])
    first["data"]["record_sha256"] = commands.record.sha256(saved)
    (directory / ledger.EVENTS).write_text(json.dumps(first, sort_keys=True) + "\n")
    capsys.readouterr()
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 2
    err = capsys.readouterr().err
    assert "ws-a/1" in err and "No command repairs this" in err, err


def test_an_interactive_round_with_a_lost_sidecar_does_not_hold_the_slot(repo, tmp_path):
    new_workspace(repo, "ws-a")
    new_workspace(repo, "ws-b")
    _open(repo, tmp_path)
    (ledger.round_dir(repo, "ws-a", 1) / ledger.SIDECAR).unlink()
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 0


def test_an_opened_event_without_its_record_hash_holds_the_slot(repo, tmp_path, capsys):
    directory = _two_workspaces(repo, tmp_path)
    saved = json.loads((directory / ledger.RECORD).read_text())
    saved["mode"] = "interactive"
    (directory / ledger.RECORD).write_text(json.dumps(saved, indent=1, sort_keys=True) + "\n")
    first = json.loads((directory / ledger.EVENTS).read_text().splitlines()[0])
    first["data"] = {"failing_at_open": 0}
    first["sha"] = ledger._digest(first)
    (directory / ledger.EVENTS).write_text(json.dumps(first, sort_keys=True) + "\n")
    (directory / ledger.SIDECAR).write_text(json.dumps({"count": 1, "sha": first["sha"]}) + "\n")
    assert ledger.damage(directory)[0] == "intact"
    capsys.readouterr()
    assert _open_in(repo, tmp_path, "ws-b", **NONINTERACTIVE) == 2
    assert "ws-a/1" in capsys.readouterr().err
