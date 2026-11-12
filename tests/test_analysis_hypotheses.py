"""The hypothesis tree: predictions are frozen, conclusions cite evidence, and the stop rules are mechanical."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "workflow" / "analysis" / "scripts" / "hypotheses.py"
    spec = importlib.util.spec_from_file_location("hypotheses", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["hypotheses"] = module
    spec.loader.exec_module(module)
    return module


hyp = _load()


@pytest.fixture
def evidence(tmp_path):
    """One real file an evidence pointer can name."""
    (tmp_path / "probe.jsonl").write_text("{}\n")
    return [{"pointer": "probe.jsonl#3", "note": "row 3"}]


def _tree(n: int = 1) -> list:
    nodes: list = []
    for i in range(n):
        nodes = hyp.add(
            nodes, claim=f"c{i}", prediction=f"p{i}", refutes_if=f"r{i}", phenomenon="idle" if i % 2 else "hang"
        )
    return nodes


def _done(nodes, node_id, tmp_path, evidence, *, status="confirmed", confidence=0.9, **kw):
    return hyp.conclude(
        nodes, node_id, status=status, confidence=confidence, observed="o", evidence=evidence, root=tmp_path, **kw
    )


# --- add ---


def test_the_eleventh_root_is_refused():
    nodes = _tree(hyp.MAX_ROOTS)
    assert len(nodes) == 10
    with pytest.raises(ValueError, match="roots"):
        hyp.add(nodes, claim="c", prediction="p", refutes_if="r", phenomenon="x")


def test_children_do_not_use_up_the_root_budget(tmp_path, evidence):
    nodes = _tree(hyp.MAX_ROOTS - 1)
    nodes = _done(nodes, "H1", tmp_path, evidence)
    nodes = hyp.add(nodes, claim="c", prediction="p", refutes_if="r", phenomenon="x", parent="H1")
    nodes = hyp.add(nodes, claim="c", prediction="p", refutes_if="r", phenomenon="x")
    assert sum(n.parent is None for n in nodes) == hyp.MAX_ROOTS


def test_a_chain_cannot_go_deeper_than_the_limit(tmp_path, evidence):
    nodes = _tree()
    for level in range(1, hyp.MAX_DEPTH):
        nodes = _done(nodes, nodes[-1].id, tmp_path, evidence)
        nodes = hyp.add(nodes, claim="c", prediction="p", refutes_if="r", phenomenon="x", parent=nodes[-1].id)
    assert hyp.depth(nodes, nodes[-1]) == hyp.MAX_DEPTH
    nodes = _done(nodes, nodes[-1].id, tmp_path, evidence)
    with pytest.raises(ValueError, match="depth"):
        hyp.add(nodes, claim="c", prediction="p", refutes_if="r", phenomenon="x", parent=nodes[-1].id)


def test_a_hypothesis_without_a_prediction_is_refused():
    with pytest.raises(ValueError, match="prediction"):
        hyp.add([], claim="c", prediction=" ", refutes_if="r", phenomenon="x")


def test_ids_are_assigned_in_order():
    assert [n.id for n in _tree(3)] == ["H1", "H2", "H3"]


def test_a_child_cannot_hang_under_an_open_node():
    nodes = _tree()
    with pytest.raises(ValueError, match="open"):
        hyp.add(nodes, claim="c", prediction="p", refutes_if="r", phenomenon="x", parent="H1")


def test_a_child_hangs_under_a_concluded_node(tmp_path, evidence):
    nodes = _done(_tree(), "H1", tmp_path, evidence, status="refuted")
    nodes = hyp.add(nodes, claim="c", prediction="p", refutes_if="r", phenomenon="x", parent="H1")
    assert nodes[-1].parent == "H1"


def test_a_child_of_a_missing_node_is_refused():
    with pytest.raises(KeyError):
        hyp.add(_tree(), claim="c", prediction="p", refutes_if="r", phenomenon="x", parent="H9")


# --- conclude ---


def test_a_concluded_node_keeps_the_prediction_it_was_added_with(tmp_path, evidence):
    before = _tree()[0]
    after = _done(_tree(), "H1", tmp_path, evidence)[0]
    assert (after.claim, after.prediction, after.refutes_if) == (before.claim, before.prediction, before.refutes_if)
    assert after.status == "confirmed"


def test_a_concluded_node_cannot_be_concluded_again(tmp_path, evidence):
    nodes = _done(_tree(), "H1", tmp_path, evidence)
    with pytest.raises(ValueError, match="already"):
        _done(nodes, "H1", tmp_path, evidence, status="refuted")


def test_confidence_without_evidence_is_capped(tmp_path):
    node = hyp.conclude(_tree(), "H1", status="confirmed", confidence=0.95, observed="o", root=tmp_path)[0]
    assert node.confidence == hyp.UNEVIDENCED_CAP and node.capped


def test_a_low_confidence_without_evidence_is_not_flagged_as_capped(tmp_path):
    node = hyp.conclude(_tree(), "H1", status="inconclusive", confidence=0.3, observed="o", root=tmp_path)[0]
    assert node.confidence == 0.3 and not node.capped


def test_evidence_must_name_a_file_that_exists(tmp_path):
    with pytest.raises(ValueError, match="do not exist"):
        hyp.conclude(
            _tree(),
            "H1",
            status="confirmed",
            confidence=0.9,
            observed="o",
            evidence=[{"pointer": "nope.jsonl#1", "note": ""}],
            root=tmp_path,
        )


def test_a_failed_fidelity_gate_makes_the_node_invalid_whatever_the_status(tmp_path, evidence):
    node = _done(_tree(), "H1", tmp_path, evidence, fidelity_ok=False)[0]
    assert node.status == "invalid"


def test_status_and_confidence_and_tool_kind_are_validated(tmp_path, evidence):
    with pytest.raises(ValueError, match="Status"):
        _done(_tree(), "H1", tmp_path, evidence, status="proven")
    with pytest.raises(ValueError, match="Confidence"):
        _done(_tree(), "H1", tmp_path, evidence, confidence=1.2)
    with pytest.raises(ValueError, match="tool kind"):
        _done(_tree(), "H1", tmp_path, evidence, tools=[{"kind": "magic", "name": "x"}])


# --- decide ---


def test_an_empty_tree_continues():
    assert hyp.decide([]).kind == "continue"


def test_an_open_node_continues_and_is_listed():
    decision = hyp.decide(_tree(2))
    assert (decision.kind, decision.proceed, decision.open) == ("continue", True, ("H1", "H2"))


def test_everything_concluded_at_the_threshold_converges(tmp_path, evidence):
    nodes = _done(_tree(2), "H1", tmp_path, evidence, confidence=hyp.THRESHOLD)
    nodes = _done(nodes, "H2", tmp_path, evidence, confidence=0.95)
    decision = hyp.decide(nodes)
    assert decision.kind == "converged" and not decision.proceed


def test_one_node_below_the_threshold_keeps_the_tree_going(tmp_path, evidence):
    nodes = _done(_tree(2), "H1", tmp_path, evidence, confidence=0.9)
    nodes = _done(nodes, "H2", tmp_path, evidence, confidence=0.79)
    decision = hyp.decide(nodes)
    assert (decision.kind, decision.below_threshold) == ("continue", ("H2",))


def test_a_refuted_hypothesis_held_firmly_counts_as_understood(tmp_path, evidence):
    nodes = _done(_tree(), "H1", tmp_path, evidence, status="refuted", confidence=0.9)
    assert hyp.decide(nodes).kind == "converged"


def test_an_inconclusive_node_never_converges_however_confident(tmp_path, evidence):
    nodes = _done(_tree(), "H1", tmp_path, evidence, status="inconclusive", confidence=0.95)
    decision = hyp.decide(nodes)
    assert (decision.kind, decision.below_threshold) == ("continue", ("H1",))


def test_the_cli_keeps_the_note_on_an_evidence_pointer(tmp_path):
    file = str(tmp_path / "h.json")
    (tmp_path / "log.jsonl").write_text("{}\n")
    hyp.main(["add", "--file", file, "--claim", "c", "--prediction", "p", "--refutes-if", "r", "--phenomenon", "x"])
    pointer = f"{tmp_path / 'log.jsonl'}#2::row two"
    args = ["conclude", "--file", file, "--id", "H1", "--status", "confirmed", "--confidence", "0.9"]
    assert hyp.main([*args, "--observed", "o", "--evidence", pointer]) == 0
    assert hyp.load(Path(file))[0].evidence[0]["note"] == "row two"


@pytest.fixture
def small(monkeypatch):
    """A tree that is full after two roots, with no room beneath them."""
    monkeypatch.setattr(hyp, "MAX_ROOTS", 2)
    monkeypatch.setattr(hyp, "MAX_DEPTH", 1)


def test_a_tree_that_cannot_grow_and_is_not_converged_is_a_cap(small, tmp_path, evidence):
    nodes = _done(_done(_tree(2), "H1", tmp_path, evidence), "H2", tmp_path, evidence, confidence=0.4)
    decision = hyp.decide(nodes)
    assert (decision.kind, decision.proceed, decision.below_threshold) == ("cap", False, ("H2",))


def test_a_full_tree_with_an_open_node_can_still_conclude_it(small):
    assert hyp.decide(_tree(2)).kind == "continue"


def test_a_concluded_node_with_room_under_it_keeps_the_tree_growing(small, monkeypatch, tmp_path, evidence):
    monkeypatch.setattr(hyp, "MAX_DEPTH", 2)
    nodes = _done(_done(_tree(2), "H1", tmp_path, evidence, confidence=0.4), "H2", tmp_path, evidence)
    assert hyp.decide(nodes).kind == "continue"


def test_a_full_tree_that_converged_is_converged_not_capped(small, tmp_path, evidence):
    nodes = _done(_done(_tree(2), "H1", tmp_path, evidence), "H2", tmp_path, evidence)
    assert hyp.decide(nodes).kind == "converged"


def test_an_invalid_node_stops_everything_even_a_full_tree(tmp_path, evidence):
    nodes = _done(_tree(hyp.MAX_ROOTS), "H1", tmp_path, evidence, fidelity_ok=False)
    assert hyp.decide(nodes).kind == "invalid"


def test_a_tree_with_no_evidence_cannot_converge(tmp_path):
    nodes = hyp.conclude(_tree(), "H1", status="confirmed", confidence=0.99, observed="o", root=tmp_path)
    assert hyp.decide(nodes).kind == "continue"


# --- files, CLI, render ---


def test_a_missing_file_is_an_empty_tree(tmp_path):
    assert hyp.load(tmp_path / "none.json") == []


def test_a_tree_survives_a_round_trip(tmp_path, evidence):
    nodes = _done(_tree(2), "H1", tmp_path, evidence, tools=[{"kind": "probe", "name": "p"}])
    hyp.save(tmp_path / "t" / "h.json", nodes)
    assert hyp.load(tmp_path / "t" / "h.json") == nodes


def test_the_cli_walks_a_tree_and_exits_nonzero_exactly_when_it_stops(tmp_path, capsys):
    file = str(tmp_path / "h.json")
    (tmp_path / "log.jsonl").write_text("{}\n")
    assert (
        hyp.main(
            ["add", "--file", file, "--claim", "c", "--prediction", "p", "--refutes-if", "r", "--phenomenon", "x"]
        )
        == 0
    )
    assert hyp.main(["decide", "--file", file]) == 0
    capsys.readouterr()
    evidence = str(tmp_path / "log.jsonl") + "#1"
    assert (
        hyp.main(
            [
                "conclude",
                "--file",
                file,
                "--id",
                "H1",
                "--status",
                "refuted",
                "--confidence",
                "0.9",
                "--observed",
                "o",
                "--evidence",
                evidence,
                "--tool",
                "probe:p",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert hyp.main(["decide", "--file", file]) == 1
    assert json.loads(capsys.readouterr().out)["kind"] == "converged"


def test_render_indents_children_under_their_parent(tmp_path, evidence):
    nodes = _done(_tree(2), "H1", tmp_path, evidence)
    nodes = hyp.add(nodes, claim="deeper", prediction="p", refutes_if="r", phenomenon="x", parent="H1")
    lines = hyp.render(nodes).splitlines()
    assert [line.startswith(" ") for line in lines] == [False, True, False]
    assert "deeper" in lines[1] and lines[2].startswith("H2")


# --- erratum ---


def test_an_erratum_is_appended_and_the_conclusion_is_untouched(tmp_path, evidence):
    nodes = _done(_tree(), "H1", tmp_path, evidence)
    nodes = hyp.erratum(hyp.erratum(nodes, "H1", "first"), "H1", "second")
    assert nodes[0].errata == ("first", "second")
    assert (nodes[0].status, nodes[0].confidence, nodes[0].observed) == ("confirmed", 0.9, "o")


def test_an_open_node_has_nothing_to_correct():
    with pytest.raises(ValueError, match="open"):
        hyp.erratum(_tree(), "H1", "text")


def test_an_erratum_survives_a_round_trip(tmp_path, evidence):
    nodes = hyp.erratum(_done(_tree(), "H1", tmp_path, evidence), "H1", "fixed")
    hyp.save(tmp_path / "h.json", nodes)
    assert hyp.load(tmp_path / "h.json")[0].errata == ("fixed",)


# --- synthesize ---

ANSWER = [{"question": "why slow", "answer": "because"}]


def _finished(tmp_path, evidence):
    nodes = _done(_tree(3), "H1", tmp_path, evidence, confidence=0.9)
    nodes = _done(nodes, "H2", tmp_path, evidence, status="refuted", confidence=0.85)
    return _done(nodes, "H3", tmp_path, evidence, status="inconclusive", confidence=0.6)


def test_a_conclusion_accounts_for_every_node_once(tmp_path, evidence):
    nodes = _finished(tmp_path, evidence)
    done = hyp.synthesize(nodes, summary="s", answers=ANSWER, rests_on=["H1", "H2"], unresolved=["H3"], confidence=0.8)
    assert (done.confidence, done.capped) == (0.8, False)
    for rests, unresolved in (
        (["H1"], ["H3"]),
        (["H1", "H2", "H3"], []),
        (["H1", "H2"], ["H3", "H3"]),
        (["H1", "H2"], ["H9"]),
    ):
        with pytest.raises(ValueError):
            hyp.synthesize(nodes, summary="s", answers=ANSWER, rests_on=rests, unresolved=unresolved, confidence=0.8)


def test_a_weak_node_cannot_be_something_the_answer_rests_on(tmp_path, evidence):
    nodes = _finished(tmp_path, evidence)
    with pytest.raises(ValueError, match="unresolved"):
        hyp.synthesize(nodes, summary="s", answers=ANSWER, rests_on=["H1", "H2", "H3"], unresolved=[], confidence=0.5)


def test_a_conclusion_is_never_more_confident_than_its_weakest_premise(tmp_path, evidence):
    nodes = _finished(tmp_path, evidence)
    done = hyp.synthesize(
        nodes, summary="s", answers=ANSWER, rests_on=["H1", "H2"], unresolved=["H3"], confidence=0.99
    )
    assert (done.confidence, done.capped) == (0.85, True)


def test_a_conclusion_waits_for_every_node_to_be_concluded(tmp_path, evidence):
    nodes = _done(_tree(2), "H1", tmp_path, evidence)
    with pytest.raises(ValueError, match="not ready"):
        hyp.synthesize(nodes, summary="s", answers=ANSWER, rests_on=["H1"], unresolved=["H2"], confidence=0.8)
    nodes = _done(_tree(2), "H1", tmp_path, evidence, fidelity_ok=False)
    with pytest.raises(ValueError, match="not ready"):
        hyp.synthesize(nodes, summary="s", answers=ANSWER, rests_on=[], unresolved=["H1", "H2"], confidence=0.8)


def test_a_conclusion_needs_an_answer_to_each_question(tmp_path, evidence):
    nodes = _finished(tmp_path, evidence)
    for answers in ([], [{"question": "q", "answer": " "}]):
        with pytest.raises(ValueError, match="answer"):
            hyp.synthesize(
                nodes, summary="s", answers=answers, rests_on=["H1", "H2"], unresolved=["H3"], confidence=0.8
            )


def test_decide_reports_whether_the_conclusion_covers_the_tree(tmp_path, evidence):
    nodes = _finished(tmp_path, evidence)
    done = hyp.synthesize(nodes, summary="s", answers=ANSWER, rests_on=["H1", "H2"], unresolved=["H3"], confidence=0.8)
    assert hyp.decide(nodes).conclusion == "missing"
    assert hyp.decide(nodes, done).conclusion == "current"
    grown = hyp.add(nodes, claim="c", prediction="p", refutes_if="r", phenomenon="x", parent="H3")
    assert hyp.decide(grown, done).conclusion == "stale"


def test_the_cli_writes_and_renders_a_conclusion_and_keeps_it_when_nodes_change(tmp_path, capsys):
    file = str(tmp_path / "h.json")
    (tmp_path / "log.jsonl").write_text("{}\n")
    hyp.main(["add", "--file", file, "--claim", "c", "--prediction", "p", "--refutes-if", "r", "--phenomenon", "x"])
    pointer = f"{tmp_path / 'log.jsonl'}#1"
    hyp.main(
        [
            "conclude",
            "--file",
            file,
            "--id",
            "H1",
            "--status",
            "confirmed",
            "--confidence",
            "0.9",
            "--observed",
            "o",
            "--evidence",
            pointer,
        ]
    )
    assert (
        hyp.main(
            [
                "synthesize",
                "--file",
                file,
                "--summary",
                "all of it",
                "--answer",
                "why::because",
                "--rests-on",
                "H1",
                "--confidence",
                "0.7",
            ]
        )
        == 0
    )
    hyp.main(["erratum", "--file", file, "--id", "H1", "--text", "typo"])
    capsys.readouterr()
    hyp.main(["render", "--file", file])
    out = capsys.readouterr().out
    assert "CONCLUSION 0.70: all of it" in out and "A: because" in out and "1 erratum" in out
