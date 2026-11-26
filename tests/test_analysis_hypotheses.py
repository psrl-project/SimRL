"""hypotheses: a tree of questions and competing hypotheses, and when it may stop."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "hypotheses_under_test", ROOT / "workflow" / "analysis" / "scripts" / "hypotheses.py"
)
hyp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = hyp
_spec.loader.exec_module(hyp)

OBS = [{"id": "O1", "source": "brief"}, {"id": "O2", "source": "figure"}, {"id": "O3", "source": "diff"}]

DOSSIER = """## F1: the gate opens two buffers at once

- Established by: source read
- Pointer: `mechanisms.md#admission`
- Rules out: a separate warmup knob

## F2: the fleet empties inside the steps

- Established by: stream reader fleet_zero
- Pointer: `mechanisms.md#admission`
- Rules out: an independent second loss

## U1: why a waited-on batch decodes slower

- Bounded by: F1, F2
- Tried: window means from the brief::`mechanisms.md#admission`
- Why undecided: the window means mix both batches
- Would need: probe
"""

def _asked(nodes, tree_dir, **over):
    kwargs = dict(
        text="why does a waited-on batch decode slower",
        motivation="U1 is the only residual left",
        observation="O1",
        observations=OBS,
        residual="U1",
        known=["F1"],
        tried=["window means::mechanisms.md#admission"],
        needs="probe",
        decides="whether a probe on decode is worth attaching",
        tree_dir=tree_dir,
        root=tree_dir,
    )
    kwargs.update(over)
    return hyp.add_question(list(nodes), **kwargs)


@pytest.fixture
def tree_dir(tmp_path: Path) -> Path:
    (tmp_path / "mechanisms.md").write_text("## admission\n")
    (tmp_path / "dossier.md").write_text(DOSSIER)
    return tmp_path


def _mech(tree_dir: Path) -> str:
    return f"{tree_dir / 'mechanisms.md'}#admission"


def _root(tree_dir: Path, nodes=(), observation="O1"):
    return _asked(
        nodes, tree_dir, text="why is the span shorter", motivation="O1 shows a gap",
        observation=observation, observations=OBS,
    )


def _hyp(nodes, tree_dir, parent="Q1", claim="c", tests=("zoom window 0, compare peak_running",)):
    """A hypothesis whose `distinguishes` is unique among its siblings and whose `consistent_with`
    covers the facts its parent question names."""
    above = hyp._find(nodes, parent)
    siblings = len(hyp._answers_to(nodes, parent))
    known = above.known if isinstance(above, hyp.Question) else ()
    return hyp.add_hypothesis(
        nodes, parent=parent, claim=claim, prediction="p", refutes_if="r",
        mechanism=_mech(tree_dir), tests=list(tests),
        consistent_with=[f"{fact}::unaffected" for fact in known],
        distinguishes=f"measurement {siblings + 1}",
    )


def _pair(tree_dir):
    """A root question Q1 with two open competing hypotheses H1 and H2."""
    return _hyp(_hyp(_root(tree_dir), tree_dir, claim="mechanism"), tree_dir, claim="deflationary")


def _write_evidence(tree_dir: Path, hid: str, tids) -> list[dict]:
    for tid in tids:
        path = tree_dir / "evidence" / hid / f"{tid}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("numbers only\n")
    return [{"pointer": f"{tree_dir / 'evidence' / hid / (tids[0] + '.md')}#all", "note": "n"}]


def _done(nodes, tree_dir, hid, status="confirmed", confidence=0.9):
    tids = [t["id"] for t in hyp._find(nodes, hid).tests]
    evidence = _write_evidence(tree_dir, hid, tids)
    return hyp.conclude(
        nodes, hid, status=status, confidence=confidence, observed="o", evidence=evidence, tree_dir=tree_dir,
    )


def test_a_root_question_must_cite_an_existing_non_figure_observation(tree_dir):
    with pytest.raises(ValueError, match="cite"):
        _asked((), tree_dir, observation=None)
    with pytest.raises(ValueError, match="No observation"):
        _root(tree_dir, observation="O9")
    with pytest.raises(ValueError, match="figure"):
        _root(tree_dir, observation="O2")


def test_ids_are_numbered_within_each_kind(tree_dir):
    nodes = _done(_pair(tree_dir), tree_dir, "H1")
    nodes = _asked(nodes, tree_dir, text="why does H1 hold", motivation="H1 confirmed", observation=None,
                   parent="H1")
    assert [n.id for n in nodes] == ["Q1", "H1", "H2", "Q2"]
    assert [t["id"] for t in hyp._find(nodes, "H1").tests] == ["T1"]


def test_root_questions_are_capped_at_max_roots(tree_dir, monkeypatch):
    monkeypatch.setattr(hyp, "MAX_ROOTS", 2)
    nodes = _root(tree_dir, _root(tree_dir))
    with pytest.raises(ValueError, match="roots"):
        _root(tree_dir, nodes)


def test_a_hypothesis_must_answer_a_question(tree_dir):
    nodes = _pair(tree_dir)
    with pytest.raises(ValueError, match="answers a question"):
        _hyp(nodes, tree_dir, parent="H1")


def test_a_child_question_goes_only_under_a_confirmed_or_inconclusive_hypothesis(tree_dir):
    nodes = _pair(tree_dir)
    with pytest.raises(ValueError, match="open"):
        _asked(nodes, tree_dir, observation=None, parent="H1")
    with pytest.raises(ValueError, match="concluded hypothesis"):
        _asked(nodes, tree_dir, observation=None, parent="Q1")
    nodes = _done(nodes, tree_dir, "H2", status="refuted")
    with pytest.raises(ValueError, match="refuted"):
        _asked(nodes, tree_dir, observation=None, parent="H2")
    nodes = _done(nodes, tree_dir, "H1")
    with pytest.raises(ValueError, match="Only a root"):
        _asked(nodes, tree_dir, parent="H1")
    nodes = _asked(nodes, tree_dir, observation=None, parent="H1")
    assert nodes[-1].parent == "H1" and nodes[-1].observation is None


def test_question_depth_is_capped(tree_dir, monkeypatch):
    monkeypatch.setattr(hyp, "MAX_DEPTH", 2)
    nodes = _done(_pair(tree_dir), tree_dir, "H1")
    nodes = _asked(nodes, tree_dir, observation=None, parent="H1")
    nodes = _hyp(_hyp(nodes, tree_dir, parent="Q2"), tree_dir, parent="Q2")
    nodes = _done(nodes, tree_dir, "H3")
    with pytest.raises(ValueError, match="depth"):
        _asked(nodes, tree_dir, observation=None, parent="H3")


def test_hypotheses_per_question_are_capped(tree_dir, monkeypatch):
    monkeypatch.setattr(hyp, "MAX_HYPOTHESES", 2)
    nodes = _pair(tree_dir)
    with pytest.raises(ValueError, match="hypotheses"):
        _hyp(nodes, tree_dir)


def test_the_mechanism_pointer_must_name_an_existing_file_and_a_row(tree_dir):
    nodes = _root(tree_dir)
    with pytest.raises(ValueError, match="does not exist"):
        hyp.add_hypothesis(nodes, parent="Q1", claim="c", prediction="p", refutes_if="r",
                           mechanism=f"{tree_dir / 'missing.md'}#row", tests=["t"])
    with pytest.raises(ValueError, match="#"):
        hyp.add_hypothesis(nodes, parent="Q1", claim="c", prediction="p", refutes_if="r",
                           mechanism=str(tree_dir / "mechanisms.md"), tests=["t"])


def test_a_hypothesis_needs_a_test(tree_dir):
    with pytest.raises(ValueError, match="test"):
        _hyp(_root(tree_dir), tree_dir, tests=())
    with pytest.raises(ValueError, match="test"):
        _hyp(_root(tree_dir), tree_dir, tests=("  ",))


def test_a_lone_hypothesis_cannot_be_concluded(tree_dir):
    nodes = _hyp(_root(tree_dir), tree_dir)
    with pytest.raises(ValueError, match="competing"):
        _done(nodes, tree_dir, "H1")
    nodes = _hyp(nodes, tree_dir)
    assert hyp._find(_done(nodes, tree_dir, "H1"), "H1").status == "confirmed"


def test_conclude_needs_evidence_or_a_reason_for_every_test(tree_dir):
    nodes = _pair(tree_dir)
    nodes = hyp.add_test(nodes, "H1", "zoom the onset at t0 2300 t1 2500")
    evidence = _write_evidence(tree_dir, "H1", ["T1"])
    with pytest.raises(ValueError, match="T2"):
        hyp.conclude(nodes, "H1", status="confirmed", confidence=0.9, observed="o",
                     evidence=evidence, tree_dir=tree_dir)
    with pytest.raises(ValueError, match="reason"):
        hyp.conclude(nodes, "H1", status="confirmed", confidence=0.9, observed="o",
                     evidence=evidence, tree_dir=tree_dir, dropped={"T2": " "})
    with pytest.raises(ValueError, match="T7"):
        hyp.conclude(nodes, "H1", status="confirmed", confidence=0.9, observed="o",
                     evidence=evidence, tree_dir=tree_dir, dropped={"T7": "no such test"})
    nodes = hyp.conclude(nodes, "H1", status="confirmed", confidence=0.9, observed="o",
                         evidence=evidence, tree_dir=tree_dir, dropped={"T2": "the window hit the cp=2 gap"})
    assert hyp._find(nodes, "H1").dropped == ({"test": "T2", "reason": "the window hit the cp=2 gap"},)


def test_add_test_appends_to_an_open_hypothesis_only(tree_dir):
    nodes = _pair(tree_dir)
    nodes = hyp.add_test(nodes, "H1", "second span")
    assert [t["id"] for t in hyp._find(nodes, "H1").tests] == ["T1", "T2"]
    assert hyp._find(nodes, "H1").prediction == "p"
    with pytest.raises(ValueError, match="test"):
        hyp.add_test(nodes, "H1", "  ")
    with pytest.raises(ValueError, match="question"):
        hyp.add_test(nodes, "Q1", "x")
    nodes = _done(nodes, tree_dir, "H1")
    with pytest.raises(ValueError, match="confirmed"):
        hyp.add_test(nodes, "H1", "too late")


def test_a_conclusion_is_never_rewritten(tree_dir):
    nodes = _done(_pair(tree_dir), tree_dir, "H1")
    with pytest.raises(ValueError, match="already"):
        _done(nodes, tree_dir, "H1")


def test_a_question_is_never_concluded_or_corrected(tree_dir):
    nodes = _pair(tree_dir)
    with pytest.raises(ValueError, match="question"):
        hyp.conclude(nodes, "Q1", status="confirmed", confidence=0.9, observed="o", tree_dir=tree_dir)
    with pytest.raises(ValueError, match="question"):
        hyp.erratum(nodes, "Q1", "x")


def test_pointers_must_exist_and_no_pointer_caps_confidence(tree_dir):
    nodes = _pair(tree_dir)
    _write_evidence(tree_dir, "H1", ["T1"])
    with pytest.raises(ValueError, match="do not exist"):
        hyp.conclude(nodes, "H1", status="confirmed", confidence=0.9, observed="o", tree_dir=tree_dir,
                     evidence=[{"pointer": f"{tree_dir / 'nope.md'}#x", "note": "n"}])
    nodes = hyp.conclude(nodes, "H1", status="confirmed", confidence=0.9, observed="o", tree_dir=tree_dir)
    assert hyp._find(nodes, "H1").confidence == hyp.UNEVIDENCED_CAP
    assert hyp._find(nodes, "H1").capped


def test_a_failed_fidelity_gate_makes_the_node_invalid_and_stops_the_tree(tree_dir):
    nodes = _pair(tree_dir)
    evidence = _write_evidence(tree_dir, "H1", ["T1"])
    nodes = hyp.conclude(nodes, "H1", status="confirmed", confidence=0.9, observed="o",
                         evidence=evidence, tree_dir=tree_dir, fidelity_ok=False)
    assert hyp._find(nodes, "H1").status == "invalid"
    assert hyp.decide(nodes).kind == "invalid"


def test_question_status_is_derived_from_its_hypotheses(tree_dir):
    nodes = _pair(tree_dir)
    assert hyp.question_status(nodes, "Q1") == "open"
    refuted = _done(_done(nodes, tree_dir, "H1", status="refuted"), tree_dir, "H2", status="refuted")
    assert hyp.question_status(refuted, "Q1") == "unanswered"
    weak = _done(_done(nodes, tree_dir, "H1", confidence=0.79), tree_dir, "H2", status="refuted")
    assert hyp.question_status(weak, "Q1") == "unanswered"
    answered = _done(_done(nodes, tree_dir, "H1"), tree_dir, "H2", status="refuted")
    assert hyp.question_status(answered, "Q1") == "answered"


def test_converged_needs_every_question_answered(tree_dir):
    nodes = _done(_done(_pair(tree_dir), tree_dir, "H1", status="refuted"), tree_dir, "H2", status="refuted")
    decision = hyp.decide(nodes)
    assert decision.kind == "continue" and decision.unanswered == ("Q1",)
    nodes = _done(_hyp(nodes, tree_dir, claim="third"), tree_dir, "H3")
    assert hyp.decide(nodes).kind == "converged"


def _unanswerable(tree_dir):
    """A root question Q1 whose only two hypotheses are both refuted firmly, which keeps them off
    `below_threshold`, yet `question_status` still reports Q1 as unanswered because neither one was
    confirmed, so Q1 can never become answered no matter what further hypothesis is added under it."""
    nodes = _pair(tree_dir)
    nodes = _done(nodes, tree_dir, "H1", status="refuted", confidence=0.9)
    nodes = _done(nodes, tree_dir, "H2", status="refuted", confidence=0.9)
    return nodes


def test_close_question_succeeds_on_a_genuinely_unanswered_question(tree_dir):
    nodes = _unanswerable(tree_dir)
    assert hyp.question_status(nodes, "Q1") == "unanswered"
    closed = hyp.close_question(nodes, "Q1", "no remaining hypothesis would clear the bar")
    assert hyp._find(closed, "Q1").closed_unanswered == "no remaining hypothesis would clear the bar"
    assert hyp.question_status(closed, "Q1") == "unanswered"


def test_close_question_rejects_an_open_question(tree_dir):
    nodes = _pair(tree_dir)
    with pytest.raises(ValueError, match="not unanswered"):
        hyp.close_question(nodes, "Q1", "reason")


def test_close_question_rejects_an_answered_question(tree_dir):
    nodes = _done(_done(_pair(tree_dir), tree_dir, "H1"), tree_dir, "H2", status="refuted")
    assert hyp.question_status(nodes, "Q1") == "answered"
    with pytest.raises(ValueError, match="not unanswered"):
        hyp.close_question(nodes, "Q1", "reason")


def test_close_question_rejects_a_hypothesis_id(tree_dir):
    nodes = _unanswerable(tree_dir)
    with pytest.raises(ValueError, match="is a hypothesis"):
        hyp.close_question(nodes, "H1", "reason")


def test_close_question_cannot_be_called_twice(tree_dir):
    nodes = _unanswerable(tree_dir)
    closed = hyp.close_question(nodes, "Q1", "first reason")
    with pytest.raises(ValueError, match="already closed"):
        hyp.close_question(closed, "Q1", "second reason")


def test_close_question_needs_a_non_empty_reason(tree_dir):
    nodes = _unanswerable(tree_dir)
    with pytest.raises(ValueError, match="reason"):
        hyp.close_question(nodes, "Q1", "")
    with pytest.raises(ValueError, match="reason"):
        hyp.close_question(nodes, "Q1", "   ")


def test_closing_an_unanswerable_question_unblocks_converged(tree_dir):
    nodes = _unanswerable(tree_dir)
    decision = hyp.decide(nodes)
    assert decision.kind == "continue"
    assert decision.unanswered == ("Q1",)
    closed = hyp.close_question(nodes, "Q1", "no remaining hypothesis would clear the bar")
    assert hyp.decide(closed).kind == "converged"


def test_render_shows_the_closed_reason_only_when_closed(tree_dir):
    nodes = _unanswerable(tree_dir)
    unclosed_line = hyp.render(nodes).splitlines()[0]
    assert "[closed:" not in unclosed_line
    closed = hyp.close_question(nodes, "Q1", "no remaining hypothesis would clear the bar")
    closed_line = hyp.render(closed).splitlines()[0]
    assert "[closed: no remaining hypothesis would clear the bar]" in closed_line


def test_decide_does_not_implicitly_close_an_unanswered_question(tree_dir):
    nodes = _unanswerable(tree_dir)
    decision = hyp.decide(nodes)
    assert decision.kind in ("continue", "cap")
    assert decision.kind != "converged"
    assert hyp._find(nodes, "Q1").closed_unanswered is None


def _weak_but_resolved(tree_dir, status="inconclusive", confidence=0.5):
    """A root question Q1 with H1 confirmed strong and H2 concluded weak, so Q1 is answered but H2
    alone keeps the tree from converging, the same structural gap close_question fixed for questions,
    now at the hypothesis level."""
    nodes = _done(_pair(tree_dir), tree_dir, "H1")
    return _done(nodes, tree_dir, "H2", status=status, confidence=confidence)


def test_accept_unresolved_succeeds_on_an_inconclusive_hypothesis(tree_dir):
    nodes = _weak_but_resolved(tree_dir, status="inconclusive", confidence=0.5)
    accepted = hyp.accept_unresolved(nodes, "H2", "no further test would move this past the bar")
    assert hyp._find(accepted, "H2").accepted_unresolved == "no further test would move this past the bar"


def test_accept_unresolved_succeeds_on_refuted_or_confirmed_below_threshold(tree_dir):
    refuted = _weak_but_resolved(tree_dir, status="refuted", confidence=0.5)
    accepted = hyp.accept_unresolved(refuted, "H2", "reason")
    assert hyp._find(accepted, "H2").accepted_unresolved == "reason"
    confirmed = _weak_but_resolved(tree_dir, status="confirmed", confidence=0.5)
    accepted = hyp.accept_unresolved(confirmed, "H2", "reason")
    assert hyp._find(accepted, "H2").accepted_unresolved == "reason"


def test_accept_unresolved_rejects_an_open_hypothesis(tree_dir):
    nodes = _pair(tree_dir)
    with pytest.raises(ValueError, match="not weak"):
        hyp.accept_unresolved(nodes, "H1", "reason")


def test_accept_unresolved_rejects_an_invalid_hypothesis(tree_dir):
    nodes = _pair(tree_dir)
    evidence = _write_evidence(tree_dir, "H1", ["T1"])
    nodes = hyp.conclude(nodes, "H1", status="confirmed", confidence=0.9, observed="o",
                         evidence=evidence, tree_dir=tree_dir, fidelity_ok=False)
    with pytest.raises(ValueError, match="not weak"):
        hyp.accept_unresolved(nodes, "H1", "reason")


def test_accept_unresolved_rejects_a_strong_hypothesis(tree_dir):
    nodes = _done(_pair(tree_dir), tree_dir, "H1")
    with pytest.raises(ValueError, match="not weak"):
        hyp.accept_unresolved(nodes, "H1", "reason")


def test_accept_unresolved_rejects_a_question_id(tree_dir):
    nodes = _weak_but_resolved(tree_dir)
    with pytest.raises(ValueError, match="is a question"):
        hyp.accept_unresolved(nodes, "Q1", "reason")


def test_accept_unresolved_cannot_be_called_twice(tree_dir):
    nodes = _weak_but_resolved(tree_dir)
    accepted = hyp.accept_unresolved(nodes, "H2", "first reason")
    with pytest.raises(ValueError, match="already accepted"):
        hyp.accept_unresolved(accepted, "H2", "second reason")


def test_accept_unresolved_needs_a_non_empty_reason(tree_dir):
    nodes = _weak_but_resolved(tree_dir)
    with pytest.raises(ValueError, match="reason"):
        hyp.accept_unresolved(nodes, "H2", "")
    with pytest.raises(ValueError, match="reason"):
        hyp.accept_unresolved(nodes, "H2", "   ")


def test_accepting_a_weak_hypothesis_unblocks_converged(tree_dir):
    nodes = _weak_but_resolved(tree_dir)
    decision = hyp.decide(nodes)
    assert decision.kind == "continue"
    accepted = hyp.accept_unresolved(nodes, "H2", "no further test would move this past the bar")
    assert hyp.decide(accepted).kind == "converged"


def test_decide_still_blocks_on_an_unaccepted_weak_hypothesis(tree_dir):
    nodes = _weak_but_resolved(tree_dir)
    decision = hyp.decide(nodes)
    assert decision.kind in ("continue", "cap")
    assert decision.kind != "converged"


def test_render_shows_the_accepted_reason_only_when_accepted(tree_dir):
    nodes = _weak_but_resolved(tree_dir)
    unaccepted_line = _node_line(hyp.render(nodes), "H2")
    assert "[accepted:" not in unaccepted_line
    accepted = hyp.accept_unresolved(nodes, "H2", "no further test would move this past the bar")
    accepted_line = _node_line(hyp.render(accepted), "H2")
    assert "[accepted: no further test would move this past the bar]" in accepted_line


def test_synthesize_still_requires_an_accepted_weak_hypothesis_in_unresolved(tree_dir):
    nodes = _weak_but_resolved(tree_dir)
    accepted = hyp.accept_unresolved(nodes, "H2", "reason")
    with pytest.raises(ValueError, match="unresolved"):
        _synth(accepted)
    conclusion = _synth(accepted, rests_on=["H1"], unresolved=["H2"])
    assert conclusion.unresolved == ("H2",)


def test_a_refuted_hypothesis_held_firmly_counts_as_understood(tree_dir):
    nodes = _done(_done(_pair(tree_dir), tree_dir, "H1"), tree_dir, "H2", status="refuted", confidence=0.9)
    assert hyp.decide(nodes).kind == "converged"


def test_a_weak_hypothesis_keeps_the_tree_going(tree_dir):
    nodes = _done(_done(_pair(tree_dir), tree_dir, "H1"), tree_dir, "H2", status="refuted", confidence=0.79)
    decision = hyp.decide(nodes)
    assert decision.kind == "continue" and decision.below_threshold == ("H2",)


def test_an_empty_tree_continues_and_a_lone_question_is_open(tree_dir):
    assert hyp.decide([]).kind == "continue"
    decision = hyp.decide(_root(tree_dir))
    assert decision.kind == "continue" and decision.open == ("Q1",)


def test_cap_when_nothing_can_grow(tree_dir, monkeypatch):
    monkeypatch.setattr(hyp, "MAX_ROOTS", 1)
    monkeypatch.setattr(hyp, "MAX_HYPOTHESES", 2)
    nodes = _done(_done(_pair(tree_dir), tree_dir, "H1", status="refuted"), tree_dir, "H2", status="refuted")
    assert hyp.decide(nodes).kind == "cap"


def _converged(tree_dir):
    return _done(_done(_pair(tree_dir), tree_dir, "H1"), tree_dir, "H2", status="refuted")


def _synth(nodes, **overrides):
    args = dict(
        summary="s", answers=[{"question": "Q1", "answer": "a"}], rests_on=["H1", "H2"], unresolved=[],
        confidence=0.9, verdicts=[{"observation": "O1", "verdict": "explained"}], observation_ids=["O1"],
    )
    args.update(overrides)
    return hyp.synthesize(nodes, **args)


def test_synthesize_answers_every_root_question_exactly_once_by_id(tree_dir):
    nodes = _converged(tree_dir)
    with pytest.raises(ValueError, match="root question"):
        _synth(nodes, answers=[{"question": "why is the span shorter", "answer": "a"}])
    with pytest.raises(ValueError, match="root question"):
        _synth(nodes, answers=[{"question": "Q1", "answer": "a"}, {"question": "Q1", "answer": "b"}])
    child = _asked(nodes, tree_dir, observation=None, parent="H1")
    child = _done(_done(_hyp(_hyp(child, tree_dir, parent="Q2"), tree_dir, parent="Q2"), tree_dir, "H3"),
                  tree_dir, "H4", status="refuted")
    with pytest.raises(ValueError, match="root question"):
        _synth(child, answers=[{"question": "Q1", "answer": "a"}, {"question": "Q2", "answer": "b"}],
               rests_on=["H1", "H2", "H3", "H4"])
    assert _synth(nodes).answers == ({"question": "Q1", "answer": "a"},)
    second = _root(tree_dir, nodes, observation="O3")
    second = _done(_done(_hyp(_hyp(second, tree_dir, parent="Q2"), tree_dir, parent="Q2"), tree_dir, "H3"),
                   tree_dir, "H4", status="refuted")
    with pytest.raises(ValueError, match="root question"):
        _synth(second, rests_on=["H1", "H2", "H3", "H4"])


def test_synthesize_names_hypotheses_only_and_rejects_weak_ones_in_rests_on(tree_dir):
    nodes = _converged(tree_dir)
    with pytest.raises(ValueError, match="Unknown"):
        _synth(nodes, rests_on=["H1", "H2", "Q1"])
    with pytest.raises(ValueError, match="exactly once"):
        _synth(nodes, rests_on=["H1"])
    weak = _done(_done(_pair(tree_dir), tree_dir, "H1"), tree_dir, "H2", status="refuted", confidence=0.6)
    with pytest.raises(ValueError, match="unresolved"):
        _synth(weak)
    conclusion = _synth(weak, rests_on=["H1"], unresolved=["H2"], confidence=0.95)
    assert conclusion.confidence == 0.9 and conclusion.capped


def test_synthesize_needs_one_verdict_per_observation(tree_dir):
    nodes = _converged(tree_dir)
    with pytest.raises(ValueError, match="observation"):
        _synth(nodes, observation_ids=["O1", "O3"])
    with pytest.raises(ValueError, match="verdict"):
        _synth(nodes, verdicts=[{"observation": "O1", "verdict": "supports"}])


def test_a_conclusion_goes_stale_when_the_tree_grows(tree_dir):
    nodes = _converged(tree_dir)
    conclusion = _synth(nodes)
    assert hyp.decide(nodes, conclusion).conclusion == "current"
    grown = _root(tree_dir, nodes, observation="O3")
    assert hyp.decide(grown, conclusion).conclusion == "stale"
    assert hyp.decide(nodes, None).conclusion == "missing"


def test_root_observation_follows_a_hypothesis_up_to_its_root_question(tree_dir):
    nodes = _asked(_converged(tree_dir), tree_dir, observation=None, parent="H1")
    nodes = _hyp(_hyp(nodes, tree_dir, parent="Q2"), tree_dir, parent="Q2")
    assert hyp.root_observation(nodes, "H4") == "O1"
    assert hyp.root_observation(nodes, "Q2") == "O1"


def test_save_and_load_round_trip(tree_dir):
    nodes = _converged(tree_dir)
    conclusion = _synth(nodes)
    path = tree_dir / "hypotheses.json"
    hyp.save(path, nodes, conclusion)
    assert hyp.load(path) == nodes
    assert hyp.load_conclusion(path) == conclusion
    kinds = [raw["kind"] for raw in json.loads(path.read_text())["nodes"]]
    assert kinds == ["question", "hypothesis", "hypothesis"]


def _node_line(rendered: str, node_id: str) -> str:
    """The first line of a node in `render`'s output, which its field lines follow."""
    return next(line for line in rendered.splitlines() if line.strip().startswith(f"{node_id} "))


def test_render_alternates_questions_and_hypotheses(tree_dir):
    nodes = _asked(_converged(tree_dir), tree_dir, text="why does it hold", observation=None, parent="H1")
    node_lines = [line for line in hyp.render(nodes).splitlines() if line.strip()[:1] in ("Q", "H")]
    assert node_lines[0].startswith("Q1 <- O1 answered")
    assert node_lines[1].startswith("  H1 confirmed 0.90")
    assert node_lines[2].startswith("    Q2 open")
    assert node_lines[3].startswith("  H2 refuted 0.90")


OLD_TREE = {
    "nodes": [
        {
            "kind": "question", "id": "Q1", "text": "why is the span shorter", "motivation": "O1 shows a gap",
            "observation": "O1", "parent": None, "closed_unanswered": None,
        },
        {
            "kind": "hypothesis", "id": "H1", "parent": "Q1", "claim": "contention", "prediction": "p",
            "refutes_if": "r", "mechanism": "mechanisms.md#admission",
            "tests": [{"id": "T1", "test": "zoom window 0"}], "status": "open", "confidence": None,
            "observed": "", "evidence": [], "tools": [], "dropped": [], "capped": False, "errata": [],
            "accepted_unresolved": None,
        },
    ],
    "conclusion": None,
}


def test_a_tree_written_before_the_new_fields_renders_exactly_as_before(tmp_path: Path) -> None:
    """Every node in an older `hypotheses.json` lacks the new keys entirely, so `load` fills them
    empty and `render` must add no line. The first line of each node is fixed too."""
    path = tmp_path / "hypotheses.json"
    path.write_text(json.dumps(OLD_TREE))
    assert hyp.render(hyp.load(path)) == (
        "Q1 <- O1 open: why is the span shorter\n"
        "  H1 open - [mechanisms.md#admission] (T1): contention"
    )


def test_render_shows_every_new_question_field_under_its_node(tree_dir: Path) -> None:
    asked = _asked(
        (), tree_dir, known=["F1", "F2"],
        tried=["window means::mechanisms.md#admission", "per-instance running::mechanisms.md#admission"],
        absent=["per-batch decode::mechanisms.md#admission"],
    )
    lines = hyp.render(asked).splitlines()
    assert lines[0].startswith("Q1 <- O1 open: why does a waited-on batch decode slower")
    assert "  - residual: U1" in lines
    assert "  - known: F1, F2" in lines
    assert "  - needs: probe" in lines
    assert "  - decides: whether a probe on decode is worth attaching" in lines
    assert "  - tried: window means::mechanisms.md#admission" in lines
    assert "  - tried: per-instance running::mechanisms.md#admission" in lines
    assert "  - absent: per-batch decode::mechanisms.md#admission" in lines


def test_render_omits_a_question_field_that_is_empty(tree_dir: Path) -> None:
    asked = _asked((), tree_dir, tried=[], absent=["per-batch decode::mechanisms.md#admission"])
    text = hyp.render(asked)
    assert "- tried:" not in text
    assert "- absent: per-batch decode::mechanisms.md#admission" in text


def test_render_shows_a_hypothesis_distinguishes_and_consistent_with(tree_dir: Path) -> None:
    asked = _asked((), tree_dir, known=["F1", "F2"])
    nodes = _proposed(asked, tree_dir, consistent_with=["F1::the gate is unchanged", "F2::idle stays inside"])
    lines = hyp.render(nodes).splitlines()
    assert lines[0].startswith("Q1 <- O1 open")
    assert lines[-3].startswith("  H1 open")
    assert lines[-2] == f"    - distinguishes: {hyp._find(nodes, 'H1').distinguishes}"
    assert lines[-1] == "    - consistent with: F1, F2"


def test_the_cli_builds_a_tree_and_decide_exits_by_kind(tree_dir, capsys):
    obs = tree_dir / "observations.json"
    obs.write_text(json.dumps({"observations": OBS}))
    file = tree_dir / "hypotheses.json"
    mech = _mech(tree_dir)
    run = hyp.main
    assert run(["add-question", "--file", str(file), "--text", "t", "--motivation", "m",
                "--observation", "O1", "--observations-file", str(obs),
                "--residual", "U1", "--known", "F1", "--tried", f"window means::{mech}",
                "--needs", "probe", "--decides", "whether to attach a probe"]) == 0
    for claim in ("a", "b"):
        assert run(["add-hypothesis", "--file", str(file), "--parent", "Q1", "--claim", claim,
                    "--prediction", "p", "--refutes-if", "r", "--mechanism", mech, "--test", "t1",
                    "--consistent-with", "F1::the gate is unchanged", "--distinguishes", f"measurement {claim}"]) == 0
    assert run(["add-test", "--file", str(file), "--id", "H1", "--test", "t2"]) == 0
    assert run(["decide", "--file", str(file)]) == 0
    _write_evidence(tree_dir, "H1", ["T1"])
    _write_evidence(tree_dir, "H2", ["T1"])
    assert run(["conclude", "--file", str(file), "--id", "H1", "--status", "confirmed", "--confidence", "0.9",
                "--observed", "o", "--evidence", f"{tree_dir / 'evidence' / 'H1' / 'T1.md'}#all::n",
                "--drop-test", "T2::span hit a known gap"]) == 0
    assert run(["conclude", "--file", str(file), "--id", "H2", "--status", "refuted", "--confidence", "0.9",
                "--observed", "o", "--evidence", f"{tree_dir / 'evidence' / 'H2' / 'T1.md'}#all::n"]) == 0
    capsys.readouterr()
    assert run(["decide", "--file", str(file)]) == 1
    assert json.loads(capsys.readouterr().out)["kind"] == "converged"


def test_the_cli_rejects_a_repeated_drop_test_id(tree_dir):
    obs = tree_dir / "observations.json"
    obs.write_text(json.dumps({"observations": OBS}))
    file = tree_dir / "hypotheses.json"
    mech = _mech(tree_dir)
    run = hyp.main
    assert run(["add-question", "--file", str(file), "--text", "t", "--motivation", "m",
                "--observation", "O1", "--observations-file", str(obs),
                "--residual", "U1", "--known", "F1", "--absent", f"per-batch decode::{mech}",
                "--needs", "probe", "--decides", "whether to attach a probe"]) == 0
    for claim in ("a", "b"):
        assert run(["add-hypothesis", "--file", str(file), "--parent", "Q1", "--claim", claim,
                    "--prediction", "p", "--refutes-if", "r", "--mechanism", mech, "--test", "t1",
                    "--consistent-with", "F1::the gate is unchanged", "--distinguishes", f"measurement {claim}"]) == 0
    assert run(["add-test", "--file", str(file), "--id", "H1", "--test", "t2"]) == 0
    _write_evidence(tree_dir, "H1", ["T1"])
    with pytest.raises(ValueError, match="T2"):
        run(["conclude", "--file", str(file), "--id", "H1", "--status", "confirmed", "--confidence", "0.9",
             "--observed", "o", "--evidence", f"{tree_dir / 'evidence' / 'H1' / 'T1.md'}#all::n",
             "--drop-test", "T2::first reason", "--drop-test", "T2::second reason"])


def test_a_question_with_every_new_field_is_accepted(tree_dir: Path) -> None:
    nodes = _asked((), tree_dir)
    question = nodes[-1]
    assert question.residual == "U1"
    assert question.known == ("F1",)
    assert question.needs == "probe"
    assert question.tried == ("window means::mechanisms.md#admission",)


def test_a_question_needs_a_residual_that_exists(tree_dir: Path) -> None:
    with pytest.raises(ValueError, match="U9"):
        _asked((), tree_dir, residual="U9")


def test_a_question_needs_a_residual_at_all(tree_dir: Path) -> None:
    with pytest.raises(ValueError, match="residual"):
        _asked((), tree_dir, residual=None)


def test_a_question_needs_known_facts_that_exist(tree_dir: Path) -> None:
    with pytest.raises(ValueError, match="F9"):
        _asked((), tree_dir, known=["F1", "F9"])


def _with_more_facts(tree_dir: Path) -> Path:
    """The dossier plus F3 to F8, so a test can name more facts than the cap allows."""
    (tree_dir / "dossier.md").write_text(
        DOSSIER
        + "".join(
            f"## F{n}: fact {n}\n\n- Established by: source read\n"
            f"- Pointer: `mechanisms.md#admission`\n- Rules out: nothing\n\n"
            for n in range(3, 9)
        )
    )
    return tree_dir


def test_a_question_may_name_at_most_five_facts(tree_dir: Path) -> None:
    _with_more_facts(tree_dir)
    with pytest.raises(ValueError, match="at most 5"):
        _asked((), tree_dir, known=["F1", "F2", "F3", "F4", "F5", "F6"])


def test_a_question_may_not_name_the_same_fact_twice(tree_dir: Path) -> None:
    with pytest.raises(ValueError, match="'F1' more than once"):
        _asked((), tree_dir, known=["F1", "F1"])
    nodes = _asked((), tree_dir, known=["F1", "F2"])
    assert nodes[-1].known == ("F1", "F2")


def test_a_question_needs_a_tried_or_an_absent(tree_dir: Path) -> None:
    with pytest.raises(ValueError, match="Absent"):
        _asked((), tree_dir, tried=[], absent=[])


def test_a_question_with_only_absent_is_accepted(tree_dir: Path) -> None:
    nodes = _asked((), tree_dir, tried=[], absent=["per-batch decode::mechanisms.md#admission"])
    assert nodes[-1].absent == ("per-batch decode::mechanisms.md#admission",)


def test_a_tried_pointer_must_resolve_to_a_file(tree_dir: Path) -> None:
    with pytest.raises(ValueError, match="gone.json"):
        _asked((), tree_dir, tried=["window means::gone.json#x"])


def test_an_absent_pointer_must_resolve_to_a_file(tree_dir: Path) -> None:
    with pytest.raises(ValueError, match="gone.json"):
        _asked((), tree_dir, tried=[], absent=["per-batch decode::gone.json#x"])


def test_a_question_needs_a_known_observation_class(tree_dir: Path) -> None:
    with pytest.raises(ValueError, match="must be one of"):
        _asked((), tree_dir, needs="thinking")


def test_a_question_needs_decides(tree_dir: Path) -> None:
    with pytest.raises(ValueError, match="decides"):
        _asked((), tree_dir, decides="   ")


def test_needs_must_equal_the_residuals_would_need(tree_dir: Path) -> None:
    """The dossier already says what class of observation U1 needs. A question that asks for a
    cheaper one has quietly changed the residual's meaning."""
    with pytest.raises(ValueError, match="U1 says Would need: probe"):
        _asked((), tree_dir, needs="full")
    with pytest.raises(ValueError, match="correct the dossier row first"):
        _asked((), tree_dir, needs="experiment")
    assert _asked((), tree_dir, needs="probe")[-1].needs == "probe"


def test_needs_must_equal_a_residual_that_says_full(tree_dir: Path) -> None:
    (tree_dir / "dossier.md").write_text(DOSSIER.replace("- Would need: probe", "- Would need: full"))
    with pytest.raises(ValueError, match="Would need: full but the question says --needs probe"):
        _asked((), tree_dir, needs="probe")
    assert _asked((), tree_dir, needs="full")[-1].needs == "full"


def test_a_child_question_carries_the_new_fields_too(tree_dir: Path) -> None:
    nodes = _done(_pair(tree_dir), tree_dir, "H1")
    child = _asked(nodes, tree_dir, observation=None, parent="H1")
    assert child[-1].parent == "H1"
    assert child[-1].residual == "U1"


def test_the_new_question_fields_survive_a_json_round_trip(tree_dir: Path) -> None:
    nodes = _asked((), tree_dir)
    path = tree_dir / "hypotheses.json"
    hyp.save(path, nodes)
    assert hyp.load(path) == nodes


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"residual": None}, "residual"),
        ({"known": []}, "at least one settled fact"),
        ({"known": ["F1", "F2", "F3", "F4", "F5", "F6"]}, "at most 5"),
        ({"tried": [], "absent": []}, "Absent"),
        ({"needs": "thinking"}, "must be one of"),
        ({"needs": "full"}, "U1 says Would need: probe"),
    ],
    ids=("residual", "no-known-facts", "too-many-facts", "no-tried-or-absent", "unknown-needs", "needs-mismatch"),
)
def test_a_child_question_obeys_the_same_gates_as_a_root(tree_dir: Path, over, match) -> None:
    """The dossier gates run before the root branch, so a child is held to every one of them."""
    nodes = _done(_pair(_with_more_facts(tree_dir)), tree_dir, "H1")
    with pytest.raises(ValueError, match=match):
        _asked(nodes, tree_dir, observation=None, parent="H1", **over)


def test_a_tried_pointer_resolves_against_root_not_tree_dir(tmp_path: Path) -> None:
    """`dossier.md` is read from `tree_dir`, while a pointer is resolved against `root`."""
    tree_dir = tmp_path / "analysis"
    tree_dir.mkdir()
    (tree_dir / "dossier.md").write_text(DOSSIER)
    root = tmp_path / "root"
    root.mkdir()
    (root / "mechanisms.md").write_text("## admission\n")

    nodes = _asked((), tree_dir, root=root)
    assert nodes[-1].tried == ("window means::mechanisms.md#admission",)

    (tree_dir / "only_here.md").write_text("x\n")
    with pytest.raises(ValueError, match="only_here.md"):
        _asked((), tree_dir, root=root, tried=["window means::only_here.md#x"])


def _proposed(nodes, tree_dir, **over):
    kwargs = dict(
        parent="Q1",
        claim="the waited-on batch shares the fleet with the next batch's body",
        prediction="its decode rate is 25 to 30 tok/s against 36 to 40 for the others",
        refutes_if="both batches decode at the same rate",
        mechanism=_mech(tree_dir),
        tests=["probe decode_rate on the span around step 3's admit"],
        consistent_with=["F1::the gate still opens two buffers; this is about what happens after"],
        distinguishes="decode tok/s of the waited-on batch, lower by about a third, inside step 3",
    )
    kwargs.update(over)
    return hyp.add_hypothesis(list(nodes), root=tree_dir, **kwargs)


def test_a_hypothesis_with_the_new_fields_is_accepted(tree_dir: Path) -> None:
    nodes = _proposed(_asked((), tree_dir), tree_dir)
    assert nodes[-1].consistent_with == (
        {"fact": "F1", "note": "the gate still opens two buffers; this is about what happens after"},
    )
    assert nodes[-1].distinguishes.startswith("decode tok/s")


def test_consistent_with_must_cover_every_fact_the_question_names(tree_dir: Path) -> None:
    asked = _asked((), tree_dir, known=["F1", "F2"])
    with pytest.raises(ValueError, match="F2"):
        _proposed(asked, tree_dir)


def test_consistent_with_may_not_name_a_fact_the_question_did_not(tree_dir: Path) -> None:
    asked = _asked((), tree_dir, known=["F1"])
    with pytest.raises(ValueError, match="F2"):
        _proposed(asked, tree_dir, consistent_with=["F1::ok", "F2::extra"])


def test_a_consistent_with_entry_needs_a_note(tree_dir: Path) -> None:
    with pytest.raises(ValueError, match="note"):
        _proposed(_asked((), tree_dir), tree_dir, consistent_with=["F1::  "])


def test_a_question_needs_at_least_one_known_fact(tree_dir: Path) -> None:
    """With no `--known` the `--consistent-with` set equality holds between two empty sets, so the
    gate would check nothing at all. The residual's `Bounded by` facts are where it starts."""
    with pytest.raises(ValueError, match="at least one settled fact"):
        _asked((), tree_dir, known=[])


def test_a_hypothesis_needs_distinguishes(tree_dir: Path) -> None:
    with pytest.raises(ValueError, match="distinguishes"):
        _proposed(_asked((), tree_dir), tree_dir, distinguishes="  ")


def test_a_sibling_may_not_repeat_a_distinguishes_verbatim(tree_dir: Path) -> None:
    first = _proposed(_asked((), tree_dir), tree_dir)
    with pytest.raises(ValueError, match="H1") as caught:
        _proposed(first, tree_dir, claim="the router sent them to a busier instance")
    assert "decode tok/s of the waited-on batch" in str(caught.value), (
        "the refusal must quote the prediction it duplicates, so a rewording is visible side by side"
    )


def test_a_sibling_with_its_own_distinguishes_is_accepted(tree_dir: Path) -> None:
    first = _proposed(_asked((), tree_dir), tree_dir)
    nodes = _proposed(
        first,
        tree_dir,
        claim="the router sent them to a busier instance",
        distinguishes="per-instance queue depth at admit, higher on the batch's own instances",
    )
    assert len(nodes) == 3


def test_a_hypothesis_under_a_hypothesis_is_refused_before_the_fact_check(tree_dir: Path) -> None:
    nodes = _proposed(_asked((), tree_dir), tree_dir)
    with pytest.raises(ValueError, match="answers a question"):
        _proposed(nodes, tree_dir, parent="H1")


def test_a_fact_named_twice_in_consistent_with_is_refused(tree_dir: Path) -> None:
    with pytest.raises(ValueError, match="F1 more than once"):
        _proposed(_asked((), tree_dir), tree_dir, consistent_with=["F1::first", "F1::second"])


def test_a_consistent_with_entry_needs_a_fact_id(tree_dir: Path) -> None:
    with pytest.raises(ValueError, match="fact id"):
        _proposed(_asked((), tree_dir), tree_dir, consistent_with=["::the note alone"])


def test_a_consistent_with_entry_without_a_separator_needs_a_note(tree_dir: Path) -> None:
    with pytest.raises(ValueError, match="note"):
        _proposed(_asked((), tree_dir), tree_dir, consistent_with=["F1"])


def test_a_sibling_may_not_repeat_a_distinguishes_after_normalising(tree_dir: Path) -> None:
    first = _proposed(_asked((), tree_dir), tree_dir)
    repeated = "  DECODE tok/s of the  waited-on batch,   lower by about a third, inside step 3 "
    with pytest.raises(ValueError, match="H1"):
        _proposed(first, tree_dir, claim="the router sent them to a busier instance", distinguishes=repeated)


def test_a_concluded_sibling_still_blocks_a_repeated_distinguishes(tree_dir: Path) -> None:
    nodes = _proposed(_asked((), tree_dir), tree_dir)
    nodes = _proposed(
        nodes,
        tree_dir,
        claim="the router sent them to a busier instance",
        distinguishes="per-instance queue depth at admit",
    )
    repeated = hyp._find(nodes, "H1").distinguishes
    nodes = _done(nodes, tree_dir, "H1", status="refuted")
    assert hyp._find(nodes, "H1").status == "refuted"
    with pytest.raises(ValueError, match="H1"):
        _proposed(nodes, tree_dir, claim="a third reading", distinguishes=repeated)


def test_the_new_hypothesis_fields_survive_a_json_round_trip(tree_dir: Path) -> None:
    nodes = _proposed(_asked((), tree_dir), tree_dir)
    path = tree_dir / "hypotheses.json"
    hyp.save(path, nodes)
    assert hyp.load(path) == nodes
