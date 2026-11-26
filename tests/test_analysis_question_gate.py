"""The question gate, replayed against the periodicity analysis that motivated it.

Q4, Q5, Q2 and Q3 of outputs/analysis/periodicity/b16_psrl_disaggregate were answerable from the
source or were judgments, and H13 was the bare negation of H12. The two questions that analysis never
asked -- why a waited-on batch decodes slower, and the instance 0/1 imbalance -- are the ones that
needed a probe. The gate must separate them.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "workflow" / "analysis" / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


hyp = _module("hypotheses_gate_test", "hypotheses.py")
dos = _module("dossier_gate_test", "dossier.py")

OBS = [{"id": "O8", "source": "brief"}, {"id": "O7", "source": "brief"}]

DISTINGUISHES = (
    "per-instance running count during the slow batch's tail, higher by the next batch's concurrency"
)

DOSSIER = """## F1: admit_quota opens 1+max_staleness buffers at once

- Established by: source read
- Pointer: `mechanisms.md#R1`
- Rules out: whether a per-step latency ratio sets the period

## F2: no warmup field reaches this policy

- Established by: source read
- Pointer: `mechanisms.md#R1`
- Rules out: whether the initial fill has its own knob

## F3: the fleet empties inside the steps, not during the waits

- Established by: stream reader fleet_zero
- Pointer: `brief.json#windows`
- Rules out: whether fleet-empty time is an independent second loss

## U1: why a waited-on batch decodes slower than one that was ready

- Bounded by: F1, F3
- Tried: per-window decode rate from the brief::`brief.json#windows`
- Why undecided: the window means mix both kinds of batch, so neither rate is attributable
- Would need: probe

## U2: why only instances 0 and 1 run past the others at the end

- Bounded by: F3
- Absent: per-instance assignment at admit::`brief.json#windows`
- Why undecided: no stream records which instance a group was assigned at admit time
- Would need: probe
"""


@pytest.fixture
def analysis_dir(tmp_path: Path) -> Path:
    (tmp_path / "mechanisms.md").write_text("## R1: PSRLPolicy admission gate\n")
    (tmp_path / "brief.json").write_text("{}\n")
    (tmp_path / "dossier.md").write_text(DOSSIER)
    return tmp_path


def _ask(analysis_dir: Path, nodes=(), **over):
    kwargs = dict(
        text="why does a waited-on batch decode slower",
        motivation="U1 is what the brief cannot attribute",
        observation="O8",
        observations=OBS,
        residual="U1",
        known=["F1", "F3"],
        tried=["per-window decode rate::brief.json#windows"],
        needs="probe",
        decides="whether the decode asymmetry deserves a mechanism",
        tree_dir=analysis_dir,
        root=analysis_dir,
    )
    kwargs.update(over)
    return hyp.add_question(list(nodes), **kwargs)


def _ask_imbalance(analysis_dir: Path, nodes=()):
    return _ask(
        analysis_dir,
        nodes,
        text="why do only instances 0 and 1 run past the others",
        motivation="U2: no stream records assignment at admit",
        observation="O7",
        residual="U2",
        known=["F3"],
        tried=[],
        absent=["per-instance assignment at admit::brief.json#windows"],
        decides="whether the imbalance is a routing effect or a tail effect",
    )


def test_the_dossier_shape_this_gate_assumes_is_valid(analysis_dir: Path) -> None:
    assert dos.check(analysis_dir / "dossier.md", root=analysis_dir) == []


def test_the_decode_asymmetry_question_is_buildable(analysis_dir: Path) -> None:
    nodes = _ask(analysis_dir)
    assert nodes[-1].needs == "probe"


def test_the_instance_imbalance_question_is_buildable(analysis_dir: Path) -> None:
    nodes = _ask_imbalance(analysis_dir)
    assert nodes[-1].absent == ("per-instance assignment at admit::brief.json#windows",)


def test_both_questions_share_one_tree_under_their_own_roots(analysis_dir: Path) -> None:
    """The real analysis asks both, so one tree must hold the O8 root and the O7 root together."""
    nodes = _ask_imbalance(analysis_dir, _ask(analysis_dir))
    roots = [node for node in nodes if isinstance(node, hyp.Question) and node.parent is None]
    assert [(node.id, node.observation, node.residual) for node in roots] == [
        ("Q1", "O8", "U1"),
        ("Q2", "O7", "U2"),
    ]


def test_a_question_with_no_declared_residual_is_unbuildable(analysis_dir: Path) -> None:
    """The old Q4 ("does any knob shorten the initial fill") and its siblings were settled by F1, F2
    or F3, so no residual covers them and a question that closes none cannot be built. Naming a
    residual the dossier does not declare is refused too, naming the unknown id."""
    with pytest.raises(ValueError, match="A question needs the dossier residual it closes"):
        _ask(analysis_dir, text="does any knob shorten the initial fill", residual=None)
    with pytest.raises(ValueError, match="U9"):
        _ask(analysis_dir, text="can oversampling shorten the wait", residual="U9")


def test_a_question_with_no_pointer_to_what_it_tried_is_unbuildable(analysis_dir: Path) -> None:
    with pytest.raises(ValueError, match="Absent"):
        _ask(analysis_dir, tried=[], absent=[])


def test_a_question_with_no_settled_fact_is_unbuildable(analysis_dir: Path) -> None:
    """The reviewer's bypass: with no `--known` the `--consistent-with` set equality holds between
    two empty sets, so the gate checked nothing at all."""
    with pytest.raises(ValueError, match="at least one settled fact"):
        _ask(analysis_dir, known=[])


def test_a_question_must_ask_for_the_class_its_residual_needs(analysis_dir: Path) -> None:
    """U1 says `Would need: probe`. A question that says `--needs full` is asking a different
    question from the one the dossier left open."""
    with pytest.raises(ValueError, match="U1 says Would need: probe but the question says --needs full"):
        _ask(analysis_dir, needs="full")
    with pytest.raises(ValueError, match="correct the dossier row first"):
        _ask(analysis_dir, needs="experiment")


def _propose(analysis_dir: Path, nodes, **over):
    kwargs = dict(
        parent="Q1",
        claim="the waited-on batch's tail shares the fleet with the next batch's body",
        prediction="its decode rate is 25 to 30 tok/s against 36 to 40",
        refutes_if="both decode at the same rate",
        mechanism=f"{analysis_dir / 'mechanisms.md'}#R1",
        tests=["probe decode_rate on the span around step 3's admit"],
        consistent_with=[
            "F1::the gate still opens two buffers; this is about what follows",
            "F3::the idle still sits inside the steps",
        ],
        distinguishes=DISTINGUISHES,
        root=analysis_dir,
    )
    kwargs.update(over)
    return hyp.add_hypothesis(list(nodes), **kwargs)


def test_a_sibling_repeating_its_rivals_distinguishes_is_unbuildable(analysis_dir: Path) -> None:
    """The old H13 said 'at least one of these is a lever after all' and predicted nothing new. The
    gate catches the part it can: a sibling whose `distinguishes` repeats H1's after normalising case
    and whitespace. A negation worded with a DIFFERENT `distinguishes` is NOT caught by the tool, and
    that stays with the prompt rules in workflow/analysis/hypothesis/AGENT.md."""
    first = _propose(analysis_dir, _ask(analysis_dir))
    with pytest.raises(ValueError, match="H1"):
        _propose(
            analysis_dir,
            first,
            claim="contention is not what does it after all",
            distinguishes=DISTINGUISHES,
        )


def test_a_hypothesis_that_ignores_a_known_fact_is_unbuildable(analysis_dir: Path) -> None:
    with pytest.raises(ValueError, match="F3"):
        _propose(
            analysis_dir,
            _ask(analysis_dir),
            consistent_with=["F1::the gate still opens two buffers"],
        )
