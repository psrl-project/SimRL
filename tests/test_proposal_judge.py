"""The verdict a round's kind calls for. It advises. A person decides."""

from __future__ import annotations

import pytest
from proposal_fixtures import given_record

from proposal import judge, record
from proposal.errors import ProposalError

CLASSES = {"paths": {}, "classes": ["behavior"], "measuring_stick": False, "problems": []}


ARMS = {"base": {"workspace": "root", "specs": {}}}


def _row(point, arm, span):
    return {"row_id": f"{point}/{arm}", "point": point, "arm": arm, "span": span}


def _summary(p1_head=150.0, p2_head=200.0, ok=True):
    rows = [_row("p1", "base", 200.0), _row("p1", "head_on", p1_head), _row("p2", "base", 200.0),
            _row("p2", "head_on", p2_head)]
    return {"rows": rows, "ok": ok, "gates": {}, "workspaces": {}, "summary": {}, "control_failures": {}}


def _verdict(
    record=None, *, summary=None, contracts_ok=True, rules=("identical", "differs"), classes=CLASSES, amended=()
):
    record = record or {**given_record(), "id": "ws-a/1"}
    doc = {"contracts": [{"id": f"c{i}", "rule": rule} for i, rule in enumerate(rules)]}
    return judge.verdict(record, implemented={"head": "h", "classes": classes}, contracts_doc=doc,
                         contracts_outcome={"ok": contracts_ok, "problems": [], "results": [], "arms": ARMS},
                         summary=summary or _summary(), amended=list(amended), analysis=None)


def test_a_prediction_that_holds():
    outcome = judge.prediction_outcome(given_record(), _summary())
    assert outcome["holds"] and outcome["points"]["p1"]["relative_change"] == -0.25, outcome


def test_a_prediction_too_small_or_wrong_way_does_not_hold():
    assert not judge.prediction_outcome(given_record(), _summary(p1_head=199.0))["holds"]
    assert not judge.prediction_outcome(given_record(), _summary(p1_head=250.0))["holds"]


def test_a_moved_unchanged_point_breaks_the_prediction():
    assert not judge.prediction_outcome(given_record(), _summary(p2_head=190.0))["holds"]


def test_a_missing_row_is_a_problem_not_a_pass():
    summary = _summary()
    summary["rows"] = summary["rows"][:1]
    outcome = judge.prediction_outcome(given_record(), summary)
    assert not outcome["holds"] and outcome["problems"], outcome


def test_performance_needs_contracts_gates_and_prediction():
    assert _verdict()["verdict"] == "supported"
    assert _verdict(contracts_ok=False)["verdict"] == "not_supported"
    assert _verdict(summary=_summary(ok=False))["verdict"] == "not_supported"
    assert _verdict(summary=_summary(p1_head=199.0))["verdict"] == "not_supported"


def test_fidelity_and_tooling_go_to_a_person():
    assert _verdict({**given_record(kind="fidelity"), "id": "ws-a/1"})["verdict"] == "needs_human"
    assert _verdict({**given_record(kind="tooling"), "id": "ws-a/1"})["verdict"] == "needs_human"
    fidelity = {**given_record(kind="fidelity"), "id": "ws-a/1"}
    assert _verdict(fidelity, contracts_ok=False)["verdict"] == "not_supported"


def test_a_refactor_is_supported_by_identical_contracts_alone():
    record = {**given_record(kind="refactor", flag=None), "id": "ws-a/1"}
    assert _verdict(record, rules=("identical",), summary=_summary(ok=False))["verdict"] == "supported"
    assert _verdict(record, rules=("identical",), contracts_ok=False)["verdict"] == "not_supported"


def test_a_measuring_stick_change_always_goes_to_a_person():
    classes = {**CLASSES, "measuring_stick": True}
    verdict = _verdict(classes=classes)
    assert verdict["verdict"] == "needs_human" and any("measuring" in r for r in verdict["reasons"]), verdict


def test_an_amended_prediction_is_marked():
    verdict = _verdict(amended=["prediction"])
    assert verdict["amended"] == ["prediction"] and any("amended" in r for r in verdict["reasons"]), verdict


def _with_value(arm, point, value):
    summary = _summary()
    for row in summary["rows"]:
        if row["row_id"] == f"{point}/{arm}":
            row["span"] = value
    return summary


@pytest.mark.parametrize("bad", ["fast", None, float("nan"), float("inf"), True])
@pytest.mark.parametrize("arm", ["base", "head_on"])
@pytest.mark.parametrize("point", ["p1", "p2"])
def test_a_metric_that_is_not_a_finite_number_is_a_problem(point, arm, bad):
    outcome = judge.prediction_outcome(given_record(), _with_value(arm, point, bad))
    assert not outcome["holds"] and outcome["problems"], outcome


def test_a_bad_metric_never_supports_a_performance_round():
    verdict = _verdict(summary=_with_value("head_on", "p1", None))
    assert verdict["verdict"] == "not_supported" and verdict["prediction"]["problems"], verdict


def test_a_refactor_ignores_the_prediction_but_not_the_contracts():
    base = given_record(kind="refactor", flag=None)
    empty = {**base, "prediction": {**base["prediction"], "points": [], "unchanged": []}, "id": "ws-a/1"}
    broken = {**base, "id": "ws-a/1"}
    for record in (empty, broken):
        assert _verdict(record, rules=("identical",), summary=_summary(p1_head=250.0))["verdict"] == "supported"
        broken_summary = _with_value("head_on", "p1", None)
        assert _verdict(record, rules=("identical",), summary=broken_summary)["verdict"] == "supported"
        assert _verdict(record, rules=("identical",), contracts_ok=False)["verdict"] == "not_supported"


def test_a_performance_prediction_without_points_is_never_supported():
    base = given_record()
    record = {**base, "prediction": {**base["prediction"], "points": []}, "id": "ws-a/1"}
    verdict = _verdict(record)
    assert verdict["verdict"] == "not_supported" and any("point" in r for r in verdict["reasons"]), verdict
    assert not judge.prediction_outcome(record, _summary())["holds"]


def _two_points(p1_control, p1_head, p2_control=200.0, p2_head=200.0):
    rows = [_row("p1", "base", p1_control), _row("p1", "head_on", p1_head), _row("p2", "base", p2_control),
            _row("p2", "head_on", p2_head)]
    return {"rows": rows, "ok": True, "gates": {}, "workspaces": {}, "summary": {}, "control_failures": {}}


def test_a_change_exactly_at_the_threshold_holds():
    assert judge.prediction_outcome(given_record(), _two_points(2.3, 2.254))["holds"]


def test_an_unchanged_point_exactly_at_the_tolerance_holds():
    assert judge.prediction_outcome(given_record(), _two_points(200.0, 150.0, 0.1, 0.101))["holds"]


def test_the_increase_direction_holds_on_a_rise_and_not_on_a_fall():
    base = given_record()
    record = {**base, "prediction": {**base["prediction"], "direction": "increase"}}
    assert judge.prediction_outcome(record, _summary(p1_head=250.0))["holds"]
    assert not judge.prediction_outcome(record, _summary(p1_head=150.0))["holds"]


def test_a_negative_control_does_not_invert_the_direction():
    outcome = judge.prediction_outcome(given_record(), _two_points(-200.0, -250.0))
    assert outcome["points"]["p1"]["relative_change"] == -0.25 and outcome["holds"], outcome


def test_the_problems_of_a_prediction_that_does_not_hold_are_reasons():
    verdict = _verdict(summary=_with_value("head_on", "p1", None))
    assert any("finite" in r for r in verdict["reasons"]), verdict


def test_a_measuring_stick_change_with_failing_contracts_is_still_a_persons_and_says_so():
    verdict = _verdict(contracts_ok=False, classes={**CLASSES, "measuring_stick": True})
    assert verdict["verdict"] == "needs_human" and "A contract does not hold." in verdict["reasons"], verdict


def test_no_change_never_satisfies_the_smallest_threshold():
    """Pins I13: the slack is relative to the threshold, so a change of zero cannot hold."""
    base = given_record()
    smallest = {**base, "prediction": {**base["prediction"], "min_relative_change": record.MIN_RELATIVE_CHANGE}}
    assert not judge.prediction_outcome(smallest, _summary(p1_head=200.0))["holds"]
    tiny = {**base, "prediction": {**base["prediction"], "min_relative_change": 1e-9}}
    assert not judge.prediction_outcome(tiny, _summary(p1_head=200.0))["holds"]
    assert judge.prediction_outcome(smallest, _summary(p1_head=198.0))["holds"]
    assert not judge.prediction_outcome(smallest, _summary(p1_head=198.1))["holds"]


def test_the_verdict_shows_how_every_compared_arm_was_configured():
    """Pins I4: the person sees the rerun specs of the arms the contracts compared."""
    assert _verdict()["arms"] == ARMS


def test_a_refactor_that_is_supported_with_failed_gates_says_why():
    record = {**given_record(kind="refactor", flag=None), "id": "ws-a/1"}
    verdict = _verdict(record, rules=("identical",), summary=_summary(ok=False))
    assert verdict["verdict"] == "supported" and any("gates" in r for r in verdict["reasons"]), verdict
    assert not _verdict(record, rules=("identical",))["reasons"]


@pytest.mark.parametrize("stale", ["implemented", "contracts"])
def test_a_ledger_from_an_earlier_version_is_a_message_not_a_traceback(stale):
    """Pins N6: a missing `classes` or `arms` names the stale event."""
    record_ = {**given_record(), "id": "ws-a/1"}
    implemented = {"head": "h"} if stale == "implemented" else {"head": "h", "classes": CLASSES}
    outcome = {"ok": True, "problems": [], "results": []}
    if stale == "implemented":
        outcome["arms"] = ARMS
    with pytest.raises(ProposalError, match=stale):
        judge.verdict(record_, implemented=implemented, contracts_doc={"contracts": []}, contracts_outcome=outcome,
                      summary=_summary(), amended=[], analysis=None)


def test_a_round_that_took_several_reviews_says_so_in_its_verdict():
    """Pins S1 disclosure: a re-review is visible where the person decides."""
    once = _verdict()
    assert once["reviews"] == 1 and once["review_round"] == 1 and not any("reviews" in r for r in once["reasons"])
    record_ = {**given_record(), "id": "ws-a/1"}
    doc = {"contracts": [{"id": f"c{i}", "rule": rule} for i, rule in enumerate(("identical", "differs"))]}
    twice = judge.verdict(record_, implemented={"head": "h", "classes": CLASSES}, contracts_doc=doc,
                          contracts_outcome={"ok": True, "problems": [], "results": [], "arms": ARMS},
                          summary=_summary(), amended=[], analysis=None, review_round=3, reviews=3)
    assert twice["reviews"] == 3 and twice["review_round"] == 3
    assert any("3 reviews" in r and "review 3" in r for r in twice["reasons"]), twice
