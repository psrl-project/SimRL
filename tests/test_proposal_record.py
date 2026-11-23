"""The record of a proposal round: what may be opened, how it is frozen, and who may amend what."""

from __future__ import annotations

import pytest
from proposal_fixtures import given_record

from proposal import record


def _opened(**changes):
    filled = {**given_record(), "id": "ws-a/1", "head_at_open": "a" * 40, "created": "2026-11-23T10:00:00+00:00",
              "base": "root"}
    filled.update(changes)
    return filled


def test_a_complete_record_has_no_problem():
    assert record.problems(given_record()) == []


def test_a_missing_field_is_named():
    given = given_record()
    del given["refutes_if"]
    assert any("refutes_if" in problem for problem in record.problems(given))


def test_a_field_open_sets_is_refused_in_a_given_record():
    assert any("id" in problem for problem in record.problems(given_record(id="ws-a/1")))


def test_an_unknown_kind_and_mode_are_named():
    found = record.problems(given_record(kind="speed", mode="auto"))
    assert any("kind" in problem for problem in found) and any("mode" in problem for problem in found), found


def test_a_flag_whose_off_equals_on_is_refused():
    found = record.problems(given_record(flag={"key": "k", "off": 1, "on": 1}))
    assert any("flag" in problem for problem in found), found


def test_prediction_points_must_be_record_points():
    prediction = {**given_record()["prediction"], "points": ["p9"]}
    found = record.problems(given_record(prediction=prediction))
    assert any("p9" in problem and "not in points" in problem for problem in found), found


def test_a_point_cannot_be_both_changing_and_unchanged():
    prediction = {**given_record()["prediction"], "points": ["p1"], "unchanged": ["p1"]}
    found = record.problems(given_record(prediction=prediction))
    assert any("both as changing and as unchanged" in problem for problem in found), found


def test_prediction_arms_must_differ():
    prediction = {**given_record()["prediction"], "treatment": "base"}
    assert any("treatment" in problem for problem in record.problems(given_record(prediction=prediction)))


def test_a_non_positive_change_threshold_is_refused():
    prediction = {**given_record()["prediction"], "min_relative_change": 0}
    assert any("min_relative_change" in problem for problem in record.problems(given_record(prediction=prediction)))


@pytest.mark.parametrize("metric", ["arm", "row_id", "speedup", "spann", "livelocked_x"])
def test_the_prediction_metric_must_be_a_measured_field(metric):
    prediction = {**given_record()["prediction"], "metric": metric}
    assert any("prediction.metric" in problem for problem in record.problems(given_record(prediction=prediction)))
    prediction["metric"] = "consumed_tokens"
    assert record.problems(given_record(prediction=prediction)) == []


def test_a_hypothesis_source_needs_a_node():
    found = record.problems(given_record(source={"hypotheses": "outputs/h.json"}))
    assert any("source" in problem for problem in found), found


def test_a_given_source_cannot_carry_the_observation_open_derives():
    source = {"hypotheses": "outputs/h.json", "node": "H1", "observation": "O1"}
    assert any("observation" in problem for problem in record.problems(given_record(source=source)))


def test_a_noninteractive_record_needs_a_budget_and_an_interactive_one_has_none():
    assert any("budget" in p for p in record.problems(given_record(mode="noninteractive")))
    budget = {"dev_runs": 4, "wall_hours": 2.0}
    assert record.problems(given_record(mode="noninteractive", budget=budget)) == []
    assert any("budget" in p for p in record.problems(given_record(budget=budget)))
    assert any("budget" in p for p in record.problems(given_record(budget=None)))


def test_an_opened_record_needs_what_open_sets():
    assert record.problems(_opened(), opened=True) == []
    filled = _opened()
    del filled["head_at_open"]
    assert any("head_at_open" in problem for problem in record.problems(filled, opened=True))


def test_the_sha_ignores_key_order_and_sees_any_value():
    a = _opened()
    b = dict(reversed(list(a.items())))
    assert record.sha256(a) == record.sha256(b)
    assert record.sha256(a) != record.sha256(_opened(change="Another change."))


def test_effective_applies_amendments_in_order():
    rec = _opened()
    out = record.effective(rec, [{"field": "risks", "value": ["one"]}, {"field": "risks", "value": ["two"]}])
    assert out["risks"] == ["two"] and rec["risks"] == ["A cold instance takes too much work."]


def test_an_agent_may_amend_only_scope_risks_and_complexity():
    rec = _opened()
    assert record.amend_problem(rec, "risks", ["x"], "agent") is None
    assert record.amend_problem(rec, "prediction", rec["prediction"], "agent") is not None
    assert record.amend_problem(rec, "prediction", rec["prediction"], "person") is None


def test_frozen_fields_are_never_amended():
    valid_other = {
        "mode": "noninteractive", "kind": "fidelity", "workspace": "ws-b", "source": {"user": "other words"},
        "id": "ws-a/2", "head_at_open": "b" * 40, "created": "2026-11-24T10:00:00+00:00",
    }
    for field, value in valid_other.items():
        reason = record.amend_problem(_opened(), field, value, "person")
        assert reason is not None and "frozen" in reason, (field, reason)


def test_a_signature_whose_windows_is_not_a_list_is_a_problem_not_a_crash():
    for windows in (5, None):
        signature = {"text": "Fewer admissions wait.", "windows": windows}
        found = record.problems(given_record(mechanism_signature=signature))
        assert any("windows" in problem for problem in found), (windows, found)


def test_a_non_finite_number_is_refused():
    nan = float("nan")
    prediction = {**given_record()["prediction"], "min_relative_change": nan}
    assert any("min_relative_change" in p for p in record.problems(given_record(prediction=prediction)))
    prediction = {**given_record()["prediction"], "unchanged_tolerance": float("inf")}
    assert any("unchanged_tolerance" in p for p in record.problems(given_record(prediction=prediction)))
    budget = {"dev_runs": 4, "wall_hours": float("inf")}
    assert any("budget" in p for p in record.problems(given_record(mode="noninteractive", budget=budget)))
    signature = {"text": "Fewer admissions wait.", "windows": [[0, nan]]}
    assert any("windows" in p for p in record.problems(given_record(mechanism_signature=signature)))


def test_an_amendment_that_breaks_the_record_is_refused():
    assert record.amend_problem(_opened(), "scope", [], "person") is not None


@pytest.mark.parametrize("floor", [0.001, 1e-9, 0.0099])
def test_a_change_threshold_below_the_gate_tolerance_is_refused(floor):
    """Pins I13: a threshold under the repository's own gate tolerance holds at no change."""
    prediction = {**given_record()["prediction"], "min_relative_change": floor}
    assert any("min_relative_change" in problem for problem in record.problems(given_record(prediction=prediction)))
    prediction["min_relative_change"] = record.MIN_RELATIVE_CHANGE
    assert record.problems(given_record(prediction=prediction)) == []


def test_base_is_given_or_filled_in_and_always_present_once_opened():
    assert "base" not in record.OPTIONAL and "base" in record.DEFAULTED
    assert record.problems(given_record()) == []
    assert record.problems(given_record(base="root")) == []
    opened = _opened()
    del opened["base"]
    assert any("base" in problem for problem in record.problems(opened, opened=True))
