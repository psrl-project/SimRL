"""The whole analysis path together, on both backends.

Native: prepare a bundle, write and check one observation, zoom into it with a probe, build a
hypothesis tree that cites the observation, conclude it from the probe's own records, synthesize
and decide, and require the tree to converge.

C++: the same zoom on a parent built with backend="cpp", covering a cold zoom, a cached zoom that
exercises a real pickled breakpoint, and the fidelity gate.

Note on the file name: an earlier, unrelated stage of this project's "run bundle and observer
design" work already owns `tests/test_analysis_stage3_integration.py` for its own prepare,
observe and hypothesize round trip. This file is named differently on purpose so as not to
collide with or repurpose that one.
"""

from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from test_analysis_prepare import _args, gated_values, prepare_mod
from test_analysis_zoom import parent_bundle, zoom_mod
from test_telemetry_logging_neutral import _sim
from workspace_fixtures import this_code

from srl.simulator.breakpoint import Pause
from srl.telemetry import JsonlStore

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent


def _load(name: str, relative: str):
    """Load a scripts/ module by path under a name distinct from any other test's copy."""
    path = ROOT / "workflow" / "analysis" / "scripts" / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


hyp = _load("zoomit_hypotheses", "hypotheses.py")
obs_mod = _load("zoomit_observations", "observations.py")


def test_the_real_path_prepare_observe_zoom_and_hypothesize_converges(tmp_path):
    parent = parent_bundle(tmp_path)

    session_path = tmp_path / "session" / "session.json"
    assert session_path.is_file(), "prepare did not write session.json."
    session = json.loads(session_path.read_text())
    assert session["bundle_zoomable"] is True, "The row bundle prepare built is not reported as zoomable."

    brief = json.loads((parent / "brief.json").read_text())
    assert len(brief["windows"]) >= 3, "Too few windows in the real fixture to pick window 1 meaningfully."
    window = brief["windows"][1]

    good = obs_mod.Observation(
        id="O1",
        component="train",
        instances=(),
        windows=(1,),
        statement="window 1's recorded version matches the brief's own window entry",
        kind="expectation_met",
        numbers=("brief#/windows/1/version",),
        source="brief",
    )
    bad = replace(good, numbers=("brief#/windows/999/version",))
    bad_problems = obs_mod.check([bad], brief=brief)
    assert bad_problems, "A pointer at a window index outside the brief should have been rejected."
    assert "O1" in bad_problems[0]

    observations_path = tmp_path / "session" / "observations.json"
    obs_mod.save(observations_path, [good])
    problems = obs_mod.check(obs_mod.load(observations_path), brief=brief)
    assert problems == [], f"The real observation should resolve cleanly against the brief: {problems}"

    out = zoom_mod.zoom(parent, tmp_path / "z", window=1, probes=["session_hung"], root=tmp_path)
    assert out["fidelity"] == "ok"
    assert out["version"] == window["version"]
    probe_path = Path(out["bundle"]) / "logs" / "probe" / "session_hung.jsonl"
    assert probe_path.is_file() and probe_path.read_text().strip(), "The probe wrote nothing inside the zoom."

    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "mechanisms.md").write_text("## breakpoint\n")
    (tree / "dossier.md").write_text(
        "## F1: the zoom re-runs window 1 from the parent's own prefix\n\n"
        "- Established by: source read\n"
        "- Pointer: `mechanisms.md#breakpoint`\n"
        "- Rules out: a cache the zoom ignores\n\n"
        "## U1: whether the zoom's train rows equal the parent's field for field\n\n"
        "- Bounded by: F1\n"
        "- Tried: the parent's train rows::`mechanisms.md#breakpoint`\n"
        "- Why undecided: the parent rows record the coarse run, not the zoomed window\n"
        "- Would need: probe\n"
    )
    mechanism = f"{tree / 'mechanisms.md'}#breakpoint"
    tried = f"the parent's train rows::{tree / 'mechanisms.md'}#breakpoint"

    with pytest.raises(ValueError, match="figure"):
        hyp.add_question(
            [], text="t", motivation="m", observation="O1", observations=[{"id": "O1", "source": "figure"}],
            residual="U1", known=["F1"], tried=[tried], needs="probe", decides="whether to zoom again",
            tree_dir=tree, root=tree,
        )

    nodes = hyp.add_question(
        [], text="does window 1 re-run deterministically off its parent's prefix", motivation="O1",
        observation="O1", observations=[{"id": "O1", "source": "brief"}],
        residual="U1", known=["F1"], tried=[tried], needs="probe",
        decides="whether the zoom can be trusted to test anything else", tree_dir=tree, root=tree,
    )
    nodes = hyp.add_hypothesis(
        nodes, parent="Q1", claim="window 1 re-runs deterministically off its parent's prefix",
        prediction="the zoom's train row for that version equals the parent's",
        refutes_if="any shared field between the two rows differs",
        mechanism=mechanism, tests=["zoom window 1 with session_hung and compare train rows"],
        consistent_with=["F1::the parent's prefix is exactly what the zoom replays"],
        distinguishes="every shared field of the zoom's train row equals the parent's, at the zoomed version",
    )
    nodes = hyp.add_hypothesis(
        nodes, parent="Q1", claim="the zoom drifts from its parent once probes attach",
        prediction="the zoom's train row differs from the parent's in some field",
        refutes_if="every shared field matches",
        mechanism=mechanism, tests=["same zoom, same comparison"],
        consistent_with=["F1::the prefix is shared, only the probes added after it could differ"],
        distinguishes="at least one shared field of the zoom's train row differs from the parent's, once probes attach",
    )
    for hid in ("H1", "H2"):
        (tree / "evidence" / hid).mkdir(parents=True)
        (tree / "evidence" / hid / "T1.md").write_text(f"probe records: {probe_path}\n")
    assert nodes[1].id == "H1" and nodes[1].status == "open"

    with pytest.raises(ValueError, match="do not exist"):
        hyp.conclude(
            nodes, "H1", status="confirmed", confidence=0.9, observed="x", tree_dir=tree,
            evidence=[{"pointer": f"{probe_path}.missing#t", "note": "bad"}],
        )

    probe_evidence = [{"pointer": f"{probe_path}#t", "note": "session_hung records from the zoom bundle"}]
    nodes = hyp.conclude(
        nodes, "H1", status="confirmed", confidence=0.9, tree_dir=tree,
        observed="the probe recorded samples inside the zoomed window as predicted",
        evidence=probe_evidence, tools=[{"kind": "probe", "name": "session_hung"}],
    )
    nodes = hyp.conclude(
        nodes, "H2", status="refuted", confidence=0.9, tree_dir=tree,
        observed="zoom fidelity was ok, so no field differs", evidence=probe_evidence,
    )
    assert nodes[1].status == "confirmed" and nodes[1].confidence == 0.9

    conclusion = hyp.synthesize(
        nodes,
        summary="the zoom reproduced the parent's window exactly, nothing left open",
        answers=[{"question": "Q1", "answer": "yes, exactly"}],
        rests_on=["H1", "H2"],
        unresolved=[],
        confidence=0.9,
        verdicts=[{"observation": "O1", "verdict": "expectation_met"}],
        observation_ids=["O1"],
    )

    missing_decision = hyp.decide(nodes, None)
    assert missing_decision.conclusion == "missing"

    decision = hyp.decide(nodes, conclusion)
    assert decision.kind == "converged"
    assert decision.conclusion == "current"


CPP_DRIVER = f"""
import sys
sys.path.insert(0, {str(TESTS)!r})
from test_telemetry_logging_neutral import _sim
from srl.telemetry import JsonlStore


def build(spec, output_dir=None):
    store = JsonlStore(output_dir, overwrite=True)
    sim = _sim(store, level="full", n_instances=1, kv_blocks=120, backend="cpp")
    return sim, 1
"""


def _cpp_row_summary(workspace: Path) -> Path:
    """A summary.json whose one row re-runs through a driver built with backend="cpp"."""
    (workspace / "driver_cpp.py").write_text(CPP_DRIVER)
    store = JsonlStore(workspace / "sweep_cpp", overwrite=True)
    sim = _sim(store, level="full", n_instances=1, kv_blocks=120, backend="cpp")
    result = sim.run()
    store.close()
    row = {
        **gated_values(sim, result, 1),
        "row_id": "r1",
        "rerun": {"script": "driver_cpp.py", "spec": {}},
        "code": this_code(),
    }
    summary_path = workspace / "summary_cpp.json"
    summary_path.write_text(json.dumps({"rows": [row]}))
    return summary_path


def cpp_parent_bundle(tmp_path: Path) -> Path:
    """A real coarse bundle, built on the C++ backend the way `prepare.py --row` builds one."""
    summary = _cpp_row_summary(tmp_path)
    session = prepare_mod.prepare(_args(row=f"{summary}#r1", out=tmp_path / "session_cpp"), root=tmp_path)
    return Path(session["bundle"])


def _cpp_pickle_unsupported_reason() -> str | None:
    """None when the C++ extension can pickle a paused instance, else the reason it cannot.

    This tries the thing itself on a real paused C++ simulator, rather than inferring support
    from a try/except around the tests below, so a failure here is never mistaken for one of
    the tests' own assertions.
    """
    sim = _sim(None, level="off", backend="cpp", n_instances=2, kv_blocks=120)
    outcome = sim.run_until(17.0)
    if not isinstance(outcome, Pause):
        return "The probe run finished before pausing, so pickling could not be tried on a paused instance."
    try:
        pickle.dumps(sim)
    except Exception as exc:  # noqa: BLE001  (any pickling failure means "unsupported here", by design)
        return f"pickle.dumps on a paused C++ instance raised {type(exc).__name__}: {exc}"
    return None


_CPP_PICKLE_REASON = _cpp_pickle_unsupported_reason()
cpp_pickle_required = pytest.mark.skipif(_CPP_PICKLE_REASON is not None, reason=_CPP_PICKLE_REASON or "")


@cpp_pickle_required
def test_cpp_cold_zoom_rebuilds_from_the_parent_and_matches_its_train_rows(tmp_path):
    parent = cpp_parent_bundle(tmp_path)
    manifest = json.loads((parent / "manifest.json").read_text())
    assert manifest["config"]["script"] == "driver_cpp.py", "The parent bundle is not backed by the cpp driver."
    brief = json.loads((parent / "brief.json").read_text())
    assert len(brief["windows"]) >= 2, "The cpp parent has too few windows to zoom into."

    out = zoom_mod.zoom(parent, tmp_path / "z1", window=1, root=tmp_path)
    assert out["fidelity"] == "ok"
    assert out["from_breakpoint"] is None, "The first zoom into this parent should have nothing cached yet."

    mine = [json.loads(line) for line in (Path(out["bundle"]) / "logs" / "train.jsonl").read_text().splitlines()]
    theirs = {r["version"]: r for r in map(json.loads, (parent / "logs" / "train.jsonl").read_text().splitlines())}
    assert mine, "The cpp zoom wrote no train rows."
    for row in mine:
        assert all(row[k] == theirs[row["version"]][k] for k in row.keys() & theirs[row["version"]].keys())

    saved = list((parent / "breakpoints").iterdir())
    assert len(saved) == 1, "The cold cpp zoom should leave exactly one breakpoint."
    meta = json.loads((saved[0] / "breakpoint.json").read_text())
    assert meta["backend"] == "cpp", "The breakpoint left behind was not actually built on the cpp backend."


@cpp_pickle_required
def test_cpp_cached_zoom_uses_a_real_pickled_breakpoint_and_agrees_with_an_uncached_zoom(tmp_path):
    parent = cpp_parent_bundle(tmp_path)
    brief = json.loads((parent / "brief.json").read_text())
    assert len(brief["windows"]) >= 3, "The cpp parent needs a third window for the cached zoom."

    cold = zoom_mod.zoom(parent, tmp_path / "z1", window=1, root=tmp_path)
    assert cold["from_breakpoint"] is None

    warm = zoom_mod.zoom(parent, tmp_path / "z2", window=2, root=tmp_path)
    assert warm["from_breakpoint"] is not None, (
        "The second cpp zoom should have started from the breakpoint the first left behind."
    )
    assert warm["fidelity"] == "ok"

    uncached = zoom_mod.zoom(parent, tmp_path / "z3", window=2, root=tmp_path, cache=False)
    assert uncached["from_breakpoint"] is None

    warm_rows = (Path(warm["bundle"]) / "logs" / "train.jsonl").read_text()
    uncached_rows = (Path(uncached["bundle"]) / "logs" / "train.jsonl").read_text()
    assert warm_rows, "Both cpp zooms wrote no train rows, so the comparison below proves nothing."
    assert warm_rows == uncached_rows, "Starting the cpp zoom from a cached breakpoint changed the window."


@cpp_pickle_required
def test_cpp_fidelity_gate_refuses_a_diverged_continuation_and_leaves_nothing_behind(tmp_path, monkeypatch):
    parent = cpp_parent_bundle(tmp_path)
    real = zoom_mod._compare_train_rows

    def _perturbed(mine, theirs):
        return real([{**mine[0], "end": mine[0]["end"] + 1.0}], theirs)

    monkeypatch.setattr(zoom_mod, "_compare_train_rows", _perturbed)
    with pytest.raises(zoom_mod.ZoomDivergence, match="diverged"):
        zoom_mod.zoom(parent, tmp_path / "z", window=1, root=tmp_path)
    assert not (tmp_path / "z" / "manifest.json").exists(), "A diverged cpp zoom was left looking valid."
    assert not (tmp_path / "z" / "brief.json").exists(), "A diverged cpp zoom was left looking valid."
