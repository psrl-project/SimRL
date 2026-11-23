"""Contracts are written before anything runs and judged only from validate's rows. The code review document."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from proposal_fixtures import ROOT, given_record

from proposal import codereview, contracts
from proposal.errors import ProposalError

REVIEW_CLI = ROOT / "workflow" / "proposal" / "reviewer" / "scripts" / "review.py"


def _opened_record(**changes):
    """Return a record as `open` would leave it, the shape `review.py` always reads."""
    return {**given_record(**changes), "id": "ws-a/1", "head_at_open": "a" * 40,
            "created": "2026-11-23T10:00:00+00:00", "base": "root"}


def _contract(**changes):
    contract = {
        "id": "c1", "kind": "wired", "surface": "the flag on", "reason": "the change must alter the run",
        "rule": "differs", "fields": ["span"], "points": ["p1"],
        "sides": [{"arm": "head_off", "workspace": "ws-a"}, {"arm": "head_on", "workspace": "ws-a"}],
    }
    contract.update(changes)
    return contract


def _default():
    return _contract(id="c0", kind="default_path", surface="flag off", reason="untouched default", rule="identical",
                     fields=["span", "consumed_tokens"],
                     sides=[{"arm": "base", "workspace": "root"}, {"arm": "head_off", "workspace": "ws-a"}])


def _document(*items):
    return {"contracts": list(items) or [_default(), _contract()]}


def _row(point, arm, span, tokens=100):
    return {"row_id": f"{point}/{arm}", "point": point, "arm": arm, "span": span, "consumed_tokens": tokens}


def _summary(rows, workspaces=None, same_code=True, same_driver=True):
    workspaces = workspaces or {"base": {"name": "root", "path": "/r"}, "head_off": {"name": "ws-a", "path": "/w"},
                                "head_on": {"name": "ws-a", "path": "/w"}}
    return {"rows": rows, "summary": {}, "workspaces": workspaces, "ok": True, "control_failures": {},
            "gates": {"same_code": {"ok": same_code}, "same_driver": {"ok": same_driver}}}


ROWS = [_row("p1", "base", 200.0), _row("p1", "head_off", 200.0), _row("p1", "head_on", 150.0)]


def test_a_well_formed_document_has_no_problem():
    assert contracts.problems(_document(), given_record()) == []


def test_a_flag_without_a_default_path_contract_is_refused():
    assert any("default_path" in p for p in contracts.problems(_document(_contract()), given_record()))


def test_a_performance_round_without_a_wired_differs_contract_is_refused():
    assert any("wired" in p for p in contracts.problems(_document(_default()), given_record()))


def test_a_refactor_needs_every_contract_identical_and_no_wired_one():
    refactor = given_record(kind="refactor", flag=None)
    same = _contract(id="c2", kind="other", rule="identical",
                     sides=[{"arm": "base", "workspace": "root"}, {"arm": "head_off", "workspace": "ws-a"}])
    assert contracts.problems(_document(same), refactor) == []
    assert any("identical" in p for p in contracts.problems(_document(same, _contract()), refactor))


def test_a_within_rule_needs_a_tolerance_and_others_have_none():
    assert any("tolerance" in p for p in contracts.problems(_document(_default(), _contract(rule="within")),
                                                            given_record()))
    assert any("tolerance" in p for p in contracts.problems(_document(_default(), _contract(tolerance=0.1)),
                                                            given_record()))


def test_contract_points_must_be_record_points():
    assert any("p9" in p for p in contracts.problems(_document(_default(), _contract(points=["p9"])), given_record()))


def test_contracts_are_judged_from_the_rows():
    outcome = contracts.check(_document(), _summary(ROWS))
    assert outcome["ok"] and all(result["holds"] for result in outcome["results"]), outcome


def test_an_unwired_change_fails_its_differs_contract():
    rows = [_row("p1", "base", 200.0), _row("p1", "head_off", 200.0), _row("p1", "head_on", 200.0)]
    outcome = contracts.check(_document(), _summary(rows))
    assert not outcome["ok"] and [r["holds"] for r in outcome["results"]] == [True, False], outcome


def test_an_identical_contract_on_a_field_no_row_has_does_not_hold_vacuously():
    misspelled = _default()
    misspelled["fields"] = ["spann"]
    outcome = contracts.check(_document(misspelled, _contract()), _summary(ROWS))
    assert not outcome["ok"] and outcome["results"][0]["holds"] is False
    assert any("c0" in p and "p1" in p and "spann" in p for p in outcome["problems"]), outcome


def test_a_differs_contract_on_a_field_only_one_side_has_does_not_hold():
    rows = [_row("p1", "base", 200.0), _row("p1", "head_off", 200.0),
            {**_row("p1", "head_on", 150.0), "preemptions": 3}]
    outcome = contracts.check(_document(_default(), _contract(fields=["preemptions"])), _summary(rows))
    assert not outcome["ok"] and outcome["results"][1]["holds"] is False
    assert any("c1" in p and "preemptions" in p and "p1/head_off" in p for p in outcome["problems"]), outcome


def test_a_touched_default_path_fails_its_identical_contract():
    rows = [_row("p1", "base", 200.0), _row("p1", "head_off", 201.0), _row("p1", "head_on", 150.0)]
    assert not contracts.check(_document(), _summary(rows))["ok"]


def test_within_accepts_a_relative_difference_up_to_its_tolerance():
    near = _contract(id="c3", kind="other", rule="within", tolerance=0.01, fields=["span"],
                     sides=[{"arm": "base", "workspace": "root"}, {"arm": "head_off", "workspace": "ws-a"}])
    rows = [_row("p1", "base", 200.0), _row("p1", "head_off", 201.0), _row("p1", "head_on", 150.0)]
    assert contracts.check(_document(near), _summary(rows))["ok"]
    rows[1] = _row("p1", "head_off", 210.0)
    assert not contracts.check(_document(near), _summary(rows))["ok"]


def test_an_arm_that_ran_in_another_workspace_fails():
    workspaces = {"base": {"name": "root", "path": "/r"}, "head_off": {"name": "root", "path": "/r"},
                  "head_on": {"name": "ws-a", "path": "/w"}}
    outcome = contracts.check(_document(), _summary(ROWS, workspaces=workspaces))
    assert not outcome["ok"] and any("head_off" in p for p in outcome["problems"]), outcome


def test_a_missing_row_fails():
    outcome = contracts.check(_document(), _summary(ROWS[:2]))
    assert not outcome["ok"] and any("p1/head_on" in p for p in outcome["problems"]), outcome


def test_failed_set_level_gates_fail_every_contract():
    assert not contracts.check(_document(), _summary(ROWS, same_code=False))["ok"]
    assert not contracts.check(_document(), _summary(ROWS, same_driver=False))["ok"]


def _review(**items):
    review = {"items": {item: {"verdict": "pass", "where": "", "note": "ok"} for item in codereview.ITEMS},
              "verdict": "pass"}
    review["items"].update(items)
    return review


def test_a_review_names_all_eight_items():
    assert codereview.problems(_review()) == []
    broken = _review()
    del broken["items"]["R8"]
    assert any("R8" in p for p in codereview.problems(broken))


def test_a_failed_item_needs_a_location_and_makes_the_verdict_revise():
    failed = _review(R4={"verdict": "fail", "where": "srl/policy/router.py:12", "note": "special case"})
    assert any("revise" in p for p in codereview.problems(failed))
    failed["verdict"] = "revise"
    assert codereview.problems(failed) == []
    failed["items"]["R4"]["where"] = ""
    assert any("R4" in p for p in codereview.problems(failed))


def test_review_cli_checks_a_document_and_its_outcome(tmp_path):
    record_path, contracts_path, summary_path = tmp_path / "r.json", tmp_path / "c.json", tmp_path / "s.json"
    record_path.write_text(json.dumps(_opened_record()))
    contracts_path.write_text(json.dumps(_document()))
    summary_path.write_text(json.dumps(_summary(ROWS)))
    base = [sys.executable, str(REVIEW_CLI), "check", "--record", str(record_path), "--contracts", str(contracts_path)]
    assert subprocess.run(base, capture_output=True).returncode == 0
    assert subprocess.run([*base, "--summary", str(summary_path)], capture_output=True).returncode == 0
    summary_path.write_text(json.dumps(_summary(ROWS[:2])))
    assert subprocess.run([*base, "--summary", str(summary_path)], capture_output=True).returncode == 1
    contracts_path.write_text(json.dumps({"contracts": []}))
    assert subprocess.run(base, capture_output=True).returncode == 2

def test_within_on_a_field_that_is_not_a_number_fails_rather_than_raising():
    near = _contract(id="c3", kind="other", rule="within", tolerance=0.5, fields=["label"],
                     sides=[{"arm": "base", "workspace": "root"}, {"arm": "head_off", "workspace": "ws-a"}])
    rows = [dict(_row("p1", "base", 200.0), label="a"), dict(_row("p1", "head_off", 200.0), label="b"),
            _row("p1", "head_on", 150.0)]
    outcome = contracts.check(_document(near), _summary(rows))
    assert not outcome["ok"] and outcome["results"][0]["points"] == {"p1": "fails"}, outcome


def test_a_summary_without_a_gate_or_with_odd_workspaces_raises_a_proposal_error():
    good = _summary(ROWS)
    no_code = {**good, "gates": {"same_driver": {"ok": True}}}
    no_driver = {**good, "gates": {"same_code": {"ok": True}}}
    no_gates = {key: value for key, value in good.items() if key != "gates"}
    listed = {**good, "workspaces": []}
    for broken in (no_code, no_driver, no_gates, listed, [], {**good, "rows": None}):
        with pytest.raises(ProposalError):
            contracts.check(_document(), broken)


def test_review_cli_maps_an_unreadable_or_non_json_file_to_exit_two(tmp_path):
    record_path, contracts_path = tmp_path / "r.json", tmp_path / "c.json"
    record_path.write_text(json.dumps(_opened_record()))
    contracts_path.write_text(json.dumps(_document()))
    base = [sys.executable, str(REVIEW_CLI), "check", "--record", str(record_path), "--contracts", str(contracts_path)]
    assert subprocess.run([*base, "--summary", str(tmp_path / "absent.json")], capture_output=True).returncode == 2
    contracts_path.write_text("{not json")
    assert subprocess.run(base, capture_output=True).returncode == 2
    contracts_path.write_bytes(b"\xff\xfe\x00")
    assert subprocess.run(base, capture_output=True).returncode == 2


def test_review_cli_maps_a_malformed_summary_to_exit_two(tmp_path):
    record_path, contracts_path, summary_path = tmp_path / "r.json", tmp_path / "c.json", tmp_path / "s.json"
    record_path.write_text(json.dumps(_opened_record()))
    contracts_path.write_text(json.dumps(_document()))
    summary_path.write_text(json.dumps({"rows": [], "gates": {}, "workspaces": {}}))
    command = [sys.executable, str(REVIEW_CLI), "check", "--record", str(record_path), "--contracts",
               str(contracts_path), "--summary", str(summary_path)]
    assert subprocess.run(command, capture_output=True).returncode == 2


def test_review_cli_maps_a_malformed_record_to_exit_two(tmp_path):
    record_path, contracts_path = tmp_path / "r.json", tmp_path / "c.json"
    record_path.write_text(json.dumps({}))
    contracts_path.write_text(json.dumps(_document()))
    command = [sys.executable, str(REVIEW_CLI), "check", "--record", str(record_path), "--contracts",
               str(contracts_path)]
    result = subprocess.run(command, capture_output=True)
    assert result.returncode == 2 and result.stderr



def test_differs_holds_when_any_one_field_differs_and_not_only_when_all_do():
    wired = _contract(fields=["span", "consumed_tokens"])
    rows = [_row("p1", "base", 200.0), _row("p1", "head_off", 200.0), _row("p1", "head_on", 150.0)]
    assert contracts.check(_document(_default(), wired), _summary(rows))["ok"]
    rows[2] = _row("p1", "head_on", 200.0)
    assert not contracts.check(_document(_default(), wired), _summary(rows))["ok"]


@pytest.mark.parametrize("label", ["point", "arm", "row_id", "speedup", "rerun", "code"])
def test_a_contract_may_not_compare_a_label_of_a_row(label):
    """Pins I11: a differs contract on a label always holds, so it measured nothing."""
    found = contracts.problems(_document(_default(), _contract(fields=[label])), given_record())
    assert any("c1" in problem and label in problem for problem in found), found


def test_a_contract_may_only_compare_measured_fields():
    found = contracts.problems(_document(_default(), _contract(fields=["spann"])), given_record())
    assert any("spann" in problem for problem in found), found
    assert contracts.problems(_document(_default(), _contract(fields=["span", "preemptions"])), given_record()) == []


def test_the_measured_fields_are_the_ones_validate_and_the_simulator_measure():
    """Pins I11: the constant in `contracts` is the union the gates, the simulator and `collect.measure` define."""
    import inspect
    import sys

    sys.path.insert(0, str(ROOT / "workflow" / "validate" / "scripts"))
    try:
        import collect
        import gates
    finally:
        sys.path.pop(0)
    from srl.simulator import measure

    assert set(contracts.MEASURED_FIELDS) == set(gates.MEASURED_KEYS) | set(measure.GATED_KEYS) | {"livelocked"}
    assert '"livelocked"' in inspect.getsource(collect.measure)



@pytest.mark.parametrize("rule", ["identical", "differs"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_field_that_is_not_finite_is_a_problem_whatever_the_rule(rule, bad):
    """Pins I12: NaN used to count as differing, so a field never measured satisfied a differs contract."""
    rows = [_row("p1", "base", 200.0), _row("p1", "head_off", 200.0), _row("p1", "head_on", bad)]
    wired = _contract(rule=rule)
    outcome = contracts.check(_document(_default(), wired), _summary(rows))
    assert not outcome["ok"] and outcome["results"][1]["holds"] is False, outcome
    assert any("c1" in p and "span" in p and "p1/head_on" in p for p in outcome["problems"]), outcome


def test_livelocked_is_a_measured_field_a_contract_may_compare():
    wired = _contract(id="c2", kind="other", rule="identical", fields=["livelocked"],
                      sides=[{"arm": "base", "workspace": "root"}, {"arm": "head_off", "workspace": "ws-a"}])
    assert contracts.problems(_document(_default(), _contract(), wired), given_record()) == []
    rows = [dict(_row("p1", "base", 200.0), livelocked=False), dict(_row("p1", "head_off", 200.0), livelocked=True),
            _row("p1", "head_on", 150.0)]
    assert not contracts.check(_document(wired), _summary(rows))["ok"]


def test_a_document_must_compare_at_least_one_side_in_the_rounds_own_workspace():
    """Pins S2: a round with no predicted points must not be judged entirely from foreign rows."""
    refactor = given_record(kind="refactor", flag=None)
    foreign = _contract(id="c1", kind="other", rule="identical", fields=["span"],
                        sides=[{"arm": "a", "workspace": "ws-other"}, {"arm": "b", "workspace": "ws-third"}])
    found = contracts.problems(_document(foreign), refactor)
    assert any("ws-a" in problem and "own workspace" in problem for problem in found), found
    own = _contract(id="c1", kind="other", rule="identical", fields=["span"],
                    sides=[{"arm": "a", "workspace": "ws-other"}, {"arm": "b", "workspace": "ws-a"}])
    assert contracts.problems(_document(own), refactor) == []
