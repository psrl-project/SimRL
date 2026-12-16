"""Stage 3 end to end: two bundles, a diff, hand-written observations that pass the checker,
a root question citing one of them, and a conclusion that gives every observation a verdict.

This is the one test that exercises prepare.py, observations.py and hypotheses.py together,
in the order the observer subagent and the caller's own model would use them.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from diagnosis_fixtures import run_mixed

from srl.telemetry.manifest import write_manifest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, relative: str):
    path = ROOT / "workflow" / "analysis" / "scripts" / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


hyp = _load("stage3_hypotheses", "hypotheses.py")
obs_mod = _load("stage3_observations", "observations.py")
prepare_mod = _load("stage3_prepare", "prepare.py")


def test_prepare_then_observe_then_hypothesize_round_trips(tmp_path):
    a = tmp_path / "a"
    run_mixed(a)
    write_manifest(a, source="sim", level="full", config=None, n_instances=1, span_s=50.0, gated=None)
    b = tmp_path / "b"
    run_mixed(b)
    write_manifest(b, source="sim", level="full", config=None, n_instances=1, span_s=90.0, gated=None)

    out = tmp_path / "session"
    args = argparse.Namespace(
        question="why do the two bundles' spans differ",
        workspace=None, row=None, script=None, output=a, bundle_source=None, override=[],
        ref_workspace=None, ref_row=None, ref_script=None, ref_output=b, ref_bundle_source=None, ref_override=[],
        expect=None, out=out,
    )
    session = prepare_mod.prepare(args)
    assert Path(session["diff"]).is_file()

    diff = json.loads(Path(session["diff"]).read_text())
    gap = obs_mod.Observation(
        id="O1", component="run", instances=(), windows=(),
        statement="the two bundles' spans differ",
        kind="gap", numbers=("diff#/run/span_s/relative",), source="diff",
    )
    observations_path = out / "observations.json"
    obs_mod.save(observations_path, [gap])
    brief_a = json.loads((a / "brief.json").read_text())
    brief_b = json.loads((b / "brief.json").read_text())
    problems = obs_mod.check(
        obs_mod.load(observations_path), brief=brief_a, ref_brief=brief_b, diff=diff,
    )
    assert problems == []

    (out / "mechanisms.md").write_text("## step-count\n")
    (out / "dossier.md").write_text(
        "## F1: prepare wrote a diff of the two bundles' run rows\n\n"
        "- Established by: stream reader run\n"
        "- Pointer: `diff.json`\n"
        "- Rules out: a difference the diff already names\n\n"
        "## U1: which of step count and step duration accounts for the span gap\n\n"
        "- Bounded by: F1\n"
        "- Tried: each bundle's run row from the diff::`diff.json`\n"
        "- Why undecided: the diff records the totals, not the per-step rows behind them\n"
        "- Would need: probe\n"
    )
    mechanism = f"{out / 'mechanisms.md'}#step-count"
    nodes = hyp.add_question(
        [], text="why do the two bundles' spans differ", motivation="O1 shows the gap",
        observation="O1", observations=[{"id": "O1", "source": "diff"}],
        residual="U1", known=["F1"], tried=["each bundle's run row from the diff::diff.json"], needs="probe",
        decides="whether the gap is step count or per-step duration", tree_dir=out, root=out,
    )
    nodes = hyp.add_hypothesis(
        nodes, parent="Q1", claim="the reference bundle simply ran more training steps",
        prediction="its train stream has more rows than the primary's", refutes_if="the row counts are equal",
        mechanism=mechanism, tests=["count train rows in each bundle"],
        consistent_with=["F1::the diff holds totals only, so a larger step count fits it"],
        distinguishes="the reference bundle's train stream has more rows than the primary's",
    )
    nodes = hyp.add_hypothesis(
        nodes, parent="Q1", claim="each step took longer in the reference bundle",
        prediction="its mean step duration is higher", refutes_if="the mean step durations match",
        mechanism=mechanism, tests=["compare mean train step durations"],
        consistent_with=["F1::the diff holds totals only, so a longer step fits it"],
        distinguishes="the reference bundle's mean train step duration exceeds the primary's at equal row counts",
    )
    for hid in ("H1", "H2"):
        (out / "evidence" / hid).mkdir(parents=True)
        (out / "evidence" / hid / "T1.md").write_text("numbers only\n")
    nodes = hyp.conclude(
        nodes, "H1", status="confirmed", confidence=0.9, observed="row counts differ as predicted",
        evidence=[{"pointer": "brief.json#windows", "note": "a has fewer windows than b"}], root=a, tree_dir=out,
    )
    nodes = hyp.conclude(
        nodes, "H2", status="refuted", confidence=0.9, observed="the per-step durations match",
        evidence=[{"pointer": "brief.json#windows", "note": "window durations"}], root=a, tree_dir=out,
    )
    conclusion = hyp.synthesize(
        nodes, summary="the span gap is fully explained by step count, nothing left open",
        answers=[{"question": "Q1", "answer": "different training step counts"}],
        rests_on=["H1", "H2"], unresolved=[], confidence=0.9,
        verdicts=[{"observation": "O1", "verdict": "explained"}], observation_ids=["O1"],
    )
    decision = hyp.decide(nodes, conclusion)
    assert decision.kind == "converged"
    assert conclusion.verdicts == ({"observation": "O1", "verdict": "explained"},)
