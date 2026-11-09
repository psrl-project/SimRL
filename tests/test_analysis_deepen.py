"""Whether the analysis agent may deepen again must be arithmetic on the history, not a judgment."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "workflow" / "analysis" / "scripts" / "deepen.py"
    spec = importlib.util.spec_from_file_location("deepen", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["deepen"] = module
    spec.loader.exec_module(module)
    return module


deepen = _load()


def _round(share: float, *, ok: bool = True, probes: int = 0) -> dict:
    return {"unexplained_share": share, "fidelity_ok": ok, "new_probes": probes}


def _diagnosis(steps: list[tuple[float, str, int | None]]) -> dict:
    """Steps as `(idle, wait_cause, binding_rid)`. A binding request counts as attributed unless None."""
    return {
        "steps": [{"idle": idle, "wait_cause": cause, "binding_rid": rid} for idle, cause, rid in steps],
        "binding_decompositions": {str(rid): {} for _, _, rid in steps if rid is not None},
    }


# --- the share ---


def test_a_fully_explained_run_has_no_unexplained_share():
    assert deepen.unexplained_share(_diagnosis([(2.0, "completion", 1), (3.0, "completion", 2)])) == 0.0


def test_an_unexplained_wait_counts_by_its_idle_seconds():
    assert deepen.unexplained_share(_diagnosis([(1.0, "unexplained", 1), (3.0, "completion", 2)])) == pytest.approx(
        0.25
    )


def test_a_step_with_no_binding_request_is_unresolved():
    assert deepen.unexplained_share(_diagnosis([(1.0, "completion", None), (1.0, "completion", 2)])) == pytest.approx(
        0.5
    )


def test_a_step_that_is_both_unexplained_and_unattributed_is_counted_once():
    assert deepen.unexplained_share(_diagnosis([(2.0, "unexplained", None), (2.0, "completion", 2)])) == pytest.approx(
        0.5
    )


def test_a_run_with_no_idle_time_has_nothing_unexplained():
    assert deepen.unexplained_share(_diagnosis([(0.0, "no_wait", 1)])) == 0.0
    assert deepen.unexplained_share(_diagnosis([])) == 0.0


def test_a_step_with_no_wait_is_never_unresolved_even_without_a_binding_request():
    assert deepen.unexplained_share(_diagnosis([(0.0, "no_wait", None), (4.0, "completion", 2)])) == 0.0


# --- the decision ---


def test_the_first_round_is_always_allowed():
    decision = deepen.decide([])
    assert decision.proceed and decision.kind == "continue", f"Unexpected decision: {decision!r}."


def test_a_failed_fidelity_gate_stops_everything_and_says_the_numbers_are_invalid():
    decision = deepen.decide([_round(0.8), _round(0.2, ok=False)])
    assert not decision.proceed and decision.kind == "invalid", f"Unexpected decision: {decision!r}."


def test_a_fidelity_failure_outranks_a_cap():
    decision = deepen.decide([_round(0.9), _round(0.6), _round(0.3, ok=False)])
    assert decision.kind == "invalid", f"A failed replay was reported as {decision.kind!r}."


def test_the_round_cap_is_a_cap_not_a_progress_judgment():
    history = [_round(0.9), _round(0.6), _round(0.3)]
    decision = deepen.decide(history)
    assert not decision.proceed and decision.kind == "cap", f"Unexpected decision: {decision!r}."


def test_the_probe_cap_stops_even_when_progress_was_good():
    decision = deepen.decide([_round(0.9, probes=1), _round(0.4, probes=1)])
    assert not decision.proceed and decision.kind == "cap", f"Unexpected decision: {decision!r}."


def test_a_round_that_barely_helped_is_a_progress_stop():
    decision = deepen.decide([_round(0.50), _round(0.47)])
    assert not decision.proceed and decision.kind == "progress", f"Unexpected decision: {decision!r}."


def test_a_round_that_helped_enough_continues():
    decision = deepen.decide([_round(0.50), _round(0.30)])
    assert decision.proceed and decision.kind == "continue", f"Unexpected decision: {decision!r}."


def test_the_threshold_is_inclusive_on_the_continue_side():
    just_enough = deepen.decide([_round(0.50), _round(0.50 - deepen.MIN_DROP)])
    assert just_enough.proceed, f"A drop of exactly the threshold was refused: {just_enough!r}."


def test_a_share_that_rose_is_a_progress_stop():
    decision = deepen.decide([_round(0.30), _round(0.45)])
    assert not decision.proceed and decision.kind == "progress", f"Unexpected decision: {decision!r}."


def test_nothing_left_to_explain_ends_the_loop_as_progress():
    decision = deepen.decide([_round(0.0)])
    assert not decision.proceed and decision.kind == "progress", f"Unexpected decision: {decision!r}."


def test_one_round_with_something_unexplained_may_continue():
    assert deepen.decide([_round(0.6)]).proceed, "The first round cannot yet have failed to make progress."


# --- the command line ---


def test_the_command_exits_nonzero_exactly_when_it_says_stop(tmp_path, capsys):
    history = tmp_path / "deepen.json"
    history.write_text(json.dumps([_round(0.5), _round(0.49)]))
    assert deepen.main(["decide", "--history", str(history)]) == 1, "A stop decision exited 0."
    assert json.loads(capsys.readouterr().out)["kind"] == "progress", "The printed kind is wrong."
    history.write_text(json.dumps([_round(0.5), _round(0.2)]))
    assert deepen.main(["decide", "--history", str(history)]) == 0, "A continue decision exited non-zero."


def test_a_missing_history_file_means_no_round_has_run(tmp_path):
    assert deepen.main(["decide", "--history", str(tmp_path / "absent.json")]) == 0, "A fresh start was refused."
