"""A request that parks between agent turns is reconstructed turn by turn, and cross-checked."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from test_agentic_session_scheduler import _agentic_sim

from srl.diagnosis.bounds import solo_lifetime
from srl.diagnosis.critical_path import decompose
from srl.diagnosis.pricer import SoloPricer
from srl.diagnosis.readers import DEFAULT_READERS, run_readers
from srl.diagnosis.timeline import PHASE_KINDS, request_phases
from srl.telemetry.store import JsonlStore
from srl.workload.agentic import AgenticTrajectory, ToolTurn

ROOT = Path(__file__).resolve().parents[1]


def _load_diagnose():
    path = ROOT / "workflow" / "analysis" / "scripts" / "diagnose.py"
    spec = importlib.util.spec_from_file_location("diagnose_script_agentic", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["diagnose_script_agentic"] = module
    spec.loader.exec_module(module)
    return module


diagnose = _load_diagnose()


@pytest.fixture(autouse=True)
def _no_scratch_plugins(monkeypatch, tmp_path_factory):
    """Read no scratch plugin from the working tree: those are whatever an analysis session last left there."""
    monkeypatch.setattr(diagnose, "SCRATCH", tmp_path_factory.mktemp("no_scratch"))


def _plan(first: int, tool_latency: float, turns: int = 6) -> AgenticTrajectory:
    return AgenticTrajectory(
        first_gen_len=first,
        turns=tuple(ToolTurn(tool_tokens=24, tool_latency=tool_latency, next_gen_len=40) for _ in range(turns)),
    )


def _run(tmp_path: Path, scheduler: str):
    """Eight trajectories of six tool calls on three instances whose KV is too small to hold them all."""
    trace_dir = tmp_path / scheduler / "logs"
    store = JsonlStore(trace_dir, overwrite=True)
    args = {"check_interval_in_ms": 40.0, "buffer_per_session": 20} if scheduler == "thunder_agent" else {}
    sim = _agentic_sim(
        [_plan(30 + 11 * i, 0.3 + 0.17 * i) for i in range(8)],
        n_instances=3,
        kv_blocks=60,
        store=store,
        log_telemetry=True,
        log_instance_detail=True,
        log_agent_turns=True,
        session_scheduler=scheduler,
        session_scheduler_args=args,
    )
    result = sim.run()
    store.close()
    return sim, result, trace_dir


@pytest.fixture(scope="module")
def passthrough(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("agentic"), "passthrough")


@pytest.fixture(scope="module")
def thunder(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("agentic"), "thunder_agent")


def test_the_fixtures_really_park_and_one_of_them_really_holds(passthrough, thunder):
    for _, _, trace_dir in (passthrough, thunder):
        events = {row["event"] for row in JsonlStore(trace_dir).iter("request")}
        assert {"park", "resume"} <= events, f"Not a multi-turn run: {events!r}."
    assert thunder[1].session_continues, "ThunderAgent never held a session, so the hang path is untested."


@pytest.mark.parametrize("which", ["passthrough", "thunder"])
def test_every_cross_source_check_passes_on_a_multi_turn_run(which, passthrough, thunder):
    _, _, trace_dir = passthrough if which == "passthrough" else thunder
    timelines, checks = request_phases(JsonlStore(trace_dir))
    failed = [check for check in checks if not check.ok]
    assert failed == [] and timelines, f"Checks that failed on a multi-turn run: {failed!r}."


@pytest.mark.parametrize("which", ["passthrough", "thunder"])
def test_the_phases_tile_each_lifetime_exactly(which, passthrough, thunder):
    _, _, trace_dir = passthrough if which == "passthrough" else thunder
    timelines, _ = request_phases(JsonlStore(trace_dir))
    for line in timelines.values():
        total = sum(phase.duration for phase in line.phases)
        assert total == pytest.approx(line.complete_time - line.admit_time, abs=1e-6), (
            f"Request {line.rid}: phases cover {total!r} of a {line.complete_time - line.admit_time!r} lifetime."
        )


def test_a_request_has_one_turn_per_tool_call_plus_one(passthrough):
    _, _, trace_dir = passthrough
    timelines, _ = request_phases(JsonlStore(trace_dir))
    assert {len(line.turns) for line in timelines.values()} == {7}, "Six tool calls make seven turns."
    for line in timelines.values():
        generated_by_the_model = line.generated - 6 * 24
        assert sum(turn.decode_tokens for turn in line.turns) == generated_by_the_model, f"Request {line.rid}'s turns."


def test_tool_wait_equals_the_plans_own_latency_without_a_scheduler(passthrough):
    _, _, trace_dir = passthrough
    timelines, _ = request_phases(JsonlStore(trace_dir))
    for rid, line in timelines.items():
        latency = 0.3 + 0.17 * (rid % 8)
        assert line.seconds_in("tool_wait") == pytest.approx(6 * latency, abs=1e-6), f"Request {rid}."
        assert line.seconds_in("hang") == 0.0, f"Request {rid} hung under passthrough."


def test_a_held_session_splits_its_parked_time_into_the_tool_and_the_scheduler(thunder):
    _, _, trace_dir = thunder
    timelines, _ = request_phases(JsonlStore(trace_dir))
    hung = [line for line in timelines.values() if line.seconds_in("hang") > 0]
    assert hung, "No request shows a hang."
    for line in timelines.values():
        latency = 0.3 + 0.17 * (line.rid % 8)
        assert line.seconds_in("tool_wait") == pytest.approx(6 * latency, abs=1e-6), (
            f"Request {line.rid}: the hang was folded into the tool's own wait."
        )


@pytest.mark.parametrize("which", ["passthrough", "thunder"])
def test_the_decomposition_still_sums_to_the_lifetime(which, passthrough, thunder):
    sim, _, trace_dir = passthrough if which == "passthrough" else thunder
    timelines, _ = request_phases(JsonlStore(trace_dir))
    pricer = SoloPricer({1: sim.rollout_cost}, sim.cfg.block_size)
    tp = {inst.instance_id: inst.tp for inst in sim.instances}
    for line in timelines.values():
        parts = decompose(line, pricer, tp)
        total = sum(parts.shares().values()) * parts.observed_seconds
        assert total == pytest.approx(parts.observed_seconds, abs=1e-6), f"Request {line.rid}: {parts!r}."
        assert parts.hang_seconds == pytest.approx(line.seconds_in("hang"))
        assert parts.tool_wait_seconds == pytest.approx(line.seconds_in("tool_wait"))


def test_recompute_is_what_a_turn_computed_beyond_the_tokens_the_tool_returned(thunder):
    sim, _, trace_dir = thunder
    timelines, _ = request_phases(JsonlStore(trace_dir))
    pricer = SoloPricer({1: sim.rollout_cost}, sim.cfg.block_size)
    tp = {inst.instance_id: inst.tp for inst in sim.instances}
    total = sum(decompose(line, pricer, tp).recompute_seconds for line in timelines.values())
    assert total > 0.0, "KV this small must evict some parked contexts, and the resumed turns recompute them."
    for line in timelines.values():
        assert decompose(line, pricer, tp).recompute_seconds >= 0.0
        assert all(0.0 <= line.fresh_fraction(turn.index) <= 1.0 for turn in line.turns)


def test_a_solo_run_keeps_its_tool_waits_and_drops_the_hang_and_the_recompute(thunder):
    sim, _, trace_dir = thunder
    timelines, _ = request_phases(JsonlStore(trace_dir))
    pricer = SoloPricer({1: sim.rollout_cost}, sim.cfg.block_size)
    tp = {inst.instance_id: inst.tp for inst in sim.instances}
    for line in timelines.values():
        parts = decompose(line, pricer, tp)
        solo = solo_lifetime(line, pricer, tp, charge_reprefill=False)
        assert solo == pytest.approx(parts.solo_seconds + parts.weight_load_seconds + parts.tool_wait_seconds)
        assert solo <= line.complete_time - line.admit_time + 1e-6, (
            f"Request {line.rid} is faster observed than alone."
        )


def test_the_default_readers_and_figures_run_on_a_multi_turn_run(thunder, tmp_path):
    sim, _, trace_dir = thunder
    result = run_readers(diagnose.context(sim, trace_dir), DEFAULT_READERS)
    assert result.ran == list(DEFAULT_READERS) and result.skipped == {}, f"{result.ran!r} {result.skipped!r}"
    diagnosis = diagnose.write(sim, trace_dir, tmp_path / "out", {"row_id": "p/a"}, "test")
    breakdown = diagnosis["idle_breakdown_by_binding_phase"]
    assert {"tool_wait", "hang", "recompute"} <= set(breakdown), f"The new components are missing: {breakdown!r}."
    assert sum(breakdown.values()) == pytest.approx(1.0, abs=0.05), f"The shares do not cover the idle: {breakdown!r}."
    assert "figures_skipped" not in diagnosis and list((tmp_path / "out" / "figures").glob("*.png"))


def test_every_phase_kind_is_drawn_and_named():
    from srl.visualizer.diagnosis import _PHASE_COLORS

    missing = set(PHASE_KINDS) - set(_PHASE_COLORS)
    assert missing == set(), f"Phase kinds the figures cannot colour: {missing!r}."


def test_what_the_tool_returned_is_what_a_resumed_turn_counts_as_new(passthrough):
    _, _, trace_dir = passthrough
    timelines, _ = request_phases(JsonlStore(trace_dir))
    for line in timelines.values():
        assert [turn.new_tokens for turn in line.turns] == [32, *[24] * 6], f"Request {line.rid}: {line.turns!r}."


def test_a_token_emitted_by_the_step_that_finishes_a_prefill_is_still_counted(tmp_path):
    """The telemetry from a real 7B run has one such step in twenty thousand, which a decode-only count misses."""
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    request = {
        "rid": 7,
        "group_id": 0,
        "prompt_len": 4,
        "target_len": 3,
        "generated": 3,
        "admit_time": 0.0,
        "complete_time": 3.0,
        "num_aborts": 0,
        "num_preemptions": 0,
        "reprefill_tokens": 0,
    }
    store.write("request", t=3.0, event="consume", **request)
    for t, queue, generated, ctx, prefilled in (
        (0.0, "waiting_len", 0, 4, 0),
        (1.0, "running_len", 1, 5, 5),
        (2.0, "running_len", 2, 6, 6),
    ):
        record = {"generated": generated, "target_len": 3, "ctx": ctx, "prefilled": prefilled, "num_aborts": 0}
        queues = {"running_len": {}, "waiting_len": {}, queue: {"7": record}}
        store.write("instance_detail/0", t=t, instance_id=0, **queues)
    store.write("instance_detail/0", t=3.0, instance_id=0, running_len={}, waiting_len={})
    store.write("train", version=1, start=3.0, end=4.0, train_time=1.0, sync_time=0.0, recompute_time=0.0, dt=1.0)
    store.close()

    timelines, checks = request_phases(JsonlStore(tmp_path / "logs"))
    failed = [check for check in checks if not check.ok]
    assert failed == [], f"A step that finished a prefill and emitted a token lost it: {failed!r}."
    assert timelines[7].generated_tokens() == 3


@pytest.fixture(scope="module")
def three_steps(tmp_path_factory):
    """Twelve trajectories all admitted at t=0, trained on in three steps, so each outlives the steps before it."""
    from srl.cost.rollout import UnifiedRoofline
    from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
    from srl.policy.verl import VerlPolicy
    from srl.simulator import SimConfig, Simulator
    from srl.workload.agentic import AgenticGroup, AgenticWorkload

    groups = [
        AgenticGroup(group_id=g, prompt_len=32, trajectories=(_plan(30 + 5 * g, 0.4), _plan(60 + 5 * g, 0.9)))
        for g in range(6)
    ]
    trace_dir = tmp_path_factory.mktemp("three_steps") / "logs"
    cfg = SimConfig(
        batch_size=2,
        group_size=2,
        n_versions=3,
        staleness_horizon=2,
        agentic_workload=AgenticWorkload.from_groups(groups),
        kv_blocks=400,
        token_budget=1024,
        n_instances=2,
        log_telemetry=True,
        log_instance_detail=True,
        log_agent_turns=True,
    )
    sim = Simulator(
        rollout_cost=UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7),
        training_cost=TrainingCostModel(FixedTrainingLatency(1.0), FixedTrainingMemory(0)),
        policy=VerlPolicy(staleness_threshold=2.0),
        cfg=cfg,
        backend="native",
        store=JsonlStore(trace_dir, overwrite=True),
    )
    sim.run()
    sim.telemetry.close()
    return sim, trace_dir


def test_a_trajectory_that_outlives_a_step_is_not_charged_its_solo_lifetime_again_after_it(three_steps):
    """Starting every member at the previous step's end made this bound as long as the run, however much headroom."""
    from srl.diagnosis.bounds import span_solo_all
    from srl.diagnosis.critical_path import steps

    sim, trace_dir = three_steps
    store = JsonlStore(trace_dir)
    timelines, checks = request_phases(store)
    assert all(check.ok for check in checks), f"The fixture's reconstruction is not sound: {checks!r}."
    found = steps(store, timelines)
    assert {line.admit_time for line in timelines.values()} == {0.0}, "The fixture must admit everything at once."
    pricer = SoloPricer({1: sim.rollout_cost}, sim.cfg.block_size)
    tp = {inst.instance_id: inst.tp for inst in sim.instances}
    bound = span_solo_all(timelines, found, pricer, tp, charge_reprefill=False)
    observed = max(step.end for step in found)
    assert bound.span < observed - 1e-6, (
        f"Trajectories that run alone show no headroom: {bound!r} against {observed!r}."
    )
