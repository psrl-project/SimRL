"""Admission history, probe coverage and arrival schedules."""


import pytest
from rollout_program_fixtures import independent_interval

from srl.cost.graph.evidence import digest, read, save
from srl.cost.rollout.program.cli import main
from srl.cost.rollout.program.coverage import (
    CalibrationQueue,
    MissingGraph,
)
from srl.cost.rollout.program.fit import assemble, extend
from srl.cost.rollout.program.layout import StepLayout, admission_prefixes
from srl.cost.rollout.program.runtime import ParameterizedRolloutProgram


def test_admissions_cover_ordered_prefixes_without_summing_alternatives(tmp_path):
    lengths = [9, 13, 7, 11]
    prefixes = admission_prefixes(lengths)
    assert len(prefixes) == 15
    assert prefixes[1, 1, 2] == [(10, 9, 1), (13, 13, 1), (0, 7, 7), (0, 11, 11)]
    assert prefixes[2, 2][0] == (9, 9, 1)
    model, panel, _ = independent_interval()
    artifact = assemble(model, [panel])
    save(tmp_path / "model.json", artifact)
    save(tmp_path / "input.json", dict(prompt_tokens=lengths))
    report = main([
        "plan", "--artifact", str(tmp_path / "model.json"), "--admissions", str(tmp_path / "input.json"),
        "--out", str(tmp_path / "out.json"),
    ])
    assert report["paths"] == 8 and report["estimated_ms"] is None
    assert report["completion"] == "Incomplete"
    stages = {tuple(r["waves"]): r for r in report["steps"]}
    assert stages[1, 3]["dispatch"] == "NONE/mixed/32/4"
    assert stages[1, 1]["dispatch"] == "NONE/mixed/14/2"
    assert stages[1, 1, 2]["dispatch"] == "NONE/mixed/20/4"
    assert stages[1, 1]["regime"] == "first_dispatch"
    assert stages[1, 1, 2]["regime"] == "first_dispatch"
    assert stages[3,]["regime"] == "startup"
    jobs = report["calibration"]["admissions"]
    assert [1, 1, 2] in jobs["waves"] and jobs["minimum_generation_steps"] == 4
    assert jobs["prompt_tokens"] == lengths
    assert set(jobs["dispatches"]) == {v["dispatch"] for v in stages.values() if "tasks" in v}
    selected = ParameterizedRolloutProgram(artifact).plan_admissions(lengths, waves=[[1, 3], [1, 1, 2]])
    assert len(selected["steps"]) == 4 and selected["paths"] == 2


def test_admissions_limit_and_isolated_projections():
    with pytest.raises(ValueError, match="prefix limit"):
        admission_prefixes([5] * 32)
    assert len(admission_prefixes([5] * 32, [[1, 3, 28]])) == 3
    for bad in ([], [[1, 1]], [[0, 3]], [[3, 0]], [[1, -1, 3]], [[True, 2]]):
        with pytest.raises(ValueError):
            admission_prefixes([3, 4, 5], bad)
    model, panel, probes = independent_interval()
    artifact = assemble(model, [panel])
    gap = ParameterizedRolloutProgram(artifact).plan_admissions([6])
    assert gap["completion"] == "Incomplete"
    assert not gap["calibration"]["admissions"]["waves"]
    assert {task["kind"] for task in gap["calibration"]["tasks"]} == {"projection"}
    done = ParameterizedRolloutProgram(extend(artifact, projections=[probes])).plan_admissions([6])
    assert done["completion"] == "Complete" and done["steps"][0]["estimated_ms"] == pytest.approx(0.022)


def test_decode_rounds_between_arrivals_preserve_history_and_probe_inputs():
    lengths = [9, 13, 7, 11]
    prefixes = admission_prefixes(lengths, max_decode_gap=1)
    assert len(prefixes) == 53
    assert prefixes[1, 0] == [(9, 9, 1)]
    assert prefixes[1, 0, 3] == [(10, 9, 1), (0, 13, 13), (0, 7, 7), (0, 11, 11)]
    assert prefixes[1, 1, 0, 2] == [(11, 9, 1), (14, 13, 1), (0, 7, 7), (0, 11, 11)]
    assert set(admission_prefixes(lengths)) < set(prefixes)
    with pytest.raises(ValueError, match="prefix limit"):
        admission_prefixes(lengths, max_decode_gap=1, max_prefixes=52)
    with pytest.raises(ValueError):
        admission_prefixes(lengths, max_decode_gap=-1)
    with pytest.raises(ValueError):
        admission_prefixes(lengths, [[1, 3]], max_decode_gap=1)
    model, panel, _ = independent_interval()
    program = ParameterizedRolloutProgram(assemble(model, [panel]))
    report = program.plan_admissions(lengths, max_decode_gap=1)
    assert report["paths"] == 27 and report["estimated_ms"] is None
    waves = [[1, 3], [1, 0, 0, 3]]
    selected = program.plan_admissions(lengths, waves=waves)
    stages = {tuple(r["waves"]): r for r in selected["steps"]}
    assert stages[1, 0]["regime"] == "first_dispatch"
    assert stages[1, 0, 0]["regime"] == "repeated"
    assert stages[1, 3]["regime"] == stages[1, 0, 0, 3]["regime"] == "first_dispatch"
    tasks = selected["calibration"]
    assert sorted(tasks["admissions"]["waves"]) == sorted(waves)
    assert tasks["admissions"]["minimum_generation_steps"] == 4
    inputs = [c["independent_inputs"] for c in tasks["contexts"] if c["dispatch"] == "NONE/mixed/32/4"]
    assert sorted(x["waves"] for x in inputs) == sorted(waves)


def test_separate_startup_probe_adds_only_missing_releases(tmp_path):
    model, panel, _ = independent_interval()
    body = panel["prices"]["body"]
    dispatch = "NONE/prefill/3/1"
    key = body["bank"]["variants"][dispatch][0][1]
    body["submission"].update(
        lifecycle="paired", prompts=["cal"], compilation=[],
        price_states={dispatch: {"repeated": "repeated"}},
        regimes_us={dispatch: {key: {"repeated": [[[0, 1]]]}}},
    )
    panel["prices"]["sha256"] = digest(body)
    initial = assemble(model, [panel])
    report = ParameterizedRolloutProgram(initial).plan_admissions([3])
    job = report["calibration"]["admissions"]
    assert not job["waves"] and job["startups"] == [dict(dispatch=dispatch, waves=[[1]])]
    for stage, delay in (("initial", 200), ("primed", 100)):
        root = tmp_path / stage
        calls = []
        for i in range(2):
            calls.append(dict(api="chat", cycle=i, folder=str(i), requests=[dict(prompt_digest="cold")]))
            save(root / str(i) / "steps-rank0.json", {"0": dict(layout=[[0, 3, 3]], dispatch=["NONE", 3])})
            save(root / str(i) / "submissions-rank0.json", {"0": [[2, 0], [2, delay]]})
            events = ["jit"] if stage == "initial" and i == 0 else []
            save(root / str(i) / "compilation-rank0.json", dict(monitored=True, events={"0": events}))
        save(root / "workload.json", dict(
            schema="workload.capture.v1", domain=body["domain"], calls=calls, sampled=False,
            submission_probe=True, submission_pass=stage,
        ))
    save(tmp_path / "original.json", initial)
    result = main([
        "extend", "--artifact", str(tmp_path / "original.json"), "--startups", str(tmp_path),
        "--out", str(tmp_path / "merged.json"),
    ])
    program = ParameterizedRolloutProgram(result)
    assert program.body["calibration_prompts"] == ["cal", "cold"]
    assert program.panels[0].body["prices"] == body["prices"]
    assert program.panels[0].body["submission"]["offsets_us"] == body["submission"]["offsets_us"]
    for state, delay in (("initial", 206), ("fresh", 106), ("warm", 13)):
        step = program.plan_admissions([3], engine_state=state)["steps"][0]
        assert step["estimated_ms"] == pytest.approx(delay / 1000)
        if state == "initial":
            assert step["submission"] == "jit_initial_startup"
    with pytest.raises(ValueError, match="already has"):
        extend(result, startups=[tmp_path])
    record = read(tmp_path / "primed/workload.json")
    save(tmp_path / "primed/workload.json", dict(record, calibration_waves=[[1]]))
    with pytest.raises(ValueError, match="paired passes"):
        extend(initial, startups=[tmp_path])
    save(tmp_path / "primed/workload.json", record)
    save(tmp_path / "primed/0/submissions-rank0.json", {"0": [[1, 0], [2, 50]]})
    with pytest.raises(ValueError, match="Launch mismatch"):
        extend(initial, startups=[tmp_path])
    assert ParameterizedRolloutProgram(initial).plan_admissions([3]) == report


def test_unresolved_first_wave_consumes_only_its_own_startup():
    model, panel, _ = independent_interval()
    panel.pop("policy")
    graph = ParameterizedRolloutProgram(assemble(model, [panel]))
    graph.dispatches["mixed", 2, 5].add(("NONE", 5))
    steps = graph.plan_admissions([6, 4])["steps"]
    assert next(r for r in steps if r["waves"] == [1, 1])["regime"] == "first_dispatch"
    assert graph.history.seen == set()


def test_missing_context_recommends_waves_without_forging_kv_or_request_ids():
    rows = [[33, 32, 1], [26, 26, 1], [0, 42, 42], [0, 16, 16]]
    step = StepLayout.from_step(dict(layout=rows, request_ids=["a", "b", "c", "d"], dispatch=["NONE", 60]), 2)
    queue = CalibrationQueue({"tp": 2})
    for _ in range(2):
        queue.add(step, MissingGraph("physical implementation"))
    info = queue.report()
    assert info["distinct"] == 1 and len(info["contexts"]) == 1
    suggestion = info["contexts"][0]["independent_inputs"]
    assert suggestion["waves"] == [1, 1, 2]
    assert suggestion["prompt_tokens"] == [32, 26, 42, 16]
    assert suggestion["minimum_generation_steps"] == 3
    partial = StepLayout.from_step(dict(layout=[[5, 12, 3]], dispatch=["NONE", 3]), 2)
    queue.add(partial, MissingGraph("chunked"))
    assert queue.report()["contexts"][-1]["independent_inputs"] is None
