"""End-to-end tests for multi-turn agentic trajectories: tool-call pauses and resumes.

Each trajectory is one `Request` object wrapped in a `Trajectory`
(`srl.component.agent`), kept in `Simulator.trajectories`. A turn ending with
more turns left pauses it (`Trajectory.begin_tool_call`) instead of
retiring it, and it resumes via the engine's unified event queue (see
`_seed_events`/`_run_engine`'s `ComponentKind.AGENT_PROXY` branch). `tests/test_kv_scenarios.py
::TestAgenticTurnBoundary` covers the KV mechanism in isolation; these tests
cover the Simulator-level wiring around it.
"""

from __future__ import annotations

import tempfile

import pytest

from srl.component.agent import PendingToolCall
from srl.cost.rollout import UnifiedRoofline
from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
from srl.policy.verl import VerlPolicy
from srl.simulator import SimConfig, Simulator
from srl.telemetry.store import JsonlStore
from srl.workload.agentic import AgenticGroup, AgenticTrajectory, AgenticWorkload, ToolTurn
from srl.workload.grouped import GroupedWorkload


def _agentic_sim(trajectories, backend="native", store=None, **cfg_kwargs):
    """One group of agentic trajectories, isolated to a single admitted group.

    `ingress_window_groups=1` keeps exactly `len(trajectories)` requests in the
    whole run, so a test can reason about KV hits without a sibling group's
    requests sharing the KV pool.
    """
    group = AgenticGroup(group_id=0, prompt_len=32, trajectories=tuple(trajectories))
    workload = AgenticWorkload.from_groups([group])
    cfg = SimConfig(
        batch_size=1,
        group_size=len(trajectories),
        n_versions=1,
        agentic_workload=workload,
        workload=GroupedWorkload.from_lengths([32], [1]),
        ingress_window_groups=1,
        kv_blocks=1000,
        token_budget=1024,
        n_instances=cfg_kwargs.pop("n_instances", 1),
        **cfg_kwargs,
    )
    return Simulator(
        rollout_cost=UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7),
        training_cost=TrainingCostModel(FixedTrainingLatency(0.1), FixedTrainingMemory(0)),
        policy=VerlPolicy(staleness_threshold=2.0),
        cfg=cfg,
        backend=backend,
        store=store,
    )


def test_a_multi_turn_trajectory_consumes_with_the_full_token_total():
    traj = AgenticTrajectory(
        first_gen_len=40,
        turns=(
            ToolTurn(tool_tokens=8, tool_latency=1.0, next_gen_len=30),
            ToolTurn(tool_tokens=5, tool_latency=0.5, next_gen_len=20),
        ),
    )
    sim = _agentic_sim([traj])
    result = sim.run()

    assert len(result.consumed) == 1
    req = result.consumed[0]
    assert req.prompt_len == 32, "prompt_len must stay frozen across turns"
    assert req.generated == 40 + 8 + 30 + 5 + 20
    final = sim.inv.trajectories[req.rid]
    assert final.pending_turns == [], "no turn plan should outlive its trajectory"
    assert final.tool_wait is None, "no pending tool-wait should outlive its trajectory"


def test_dropping_a_parked_trajectory_cleans_up_its_trajectory_entry():
    traj = AgenticTrajectory(first_gen_len=20, turns=(ToolTurn(tool_tokens=4, tool_latency=5.0, next_gen_len=10),))
    sim = _agentic_sim([traj])
    sim._stage()
    req = sim.inv.inflight[0]

    # Simulate having just parked req for a tool call, as Trajectory.begin_tool_call
    # would -- with one more turn still queued up after the one it is currently waiting on.
    parked = sim.inv.trajectories[req.rid]
    parked.pending_turns = [ToolTurn(tool_tokens=2, tool_latency=1.0, next_gen_len=5)]
    parked.tool_wait = PendingToolCall(fire_time=sim.t + 5.0, tool_tokens=4, next_gen_len=10)

    sim._discard([req])

    assert req.rid not in sim.inv.trajectories
    assert req.status.name == "DROPPED"


def test_native_and_cpp_agree_on_a_multi_turn_trajectory_with_batching():
    """Forces the batched advance_iterations path (instance stream suppressed).

    Guards the invariant this path relies on: a queue entry with a
    non-instance tie-break (training or agent) can legitimately be the "top"
    bound an instance batches against, and the 3-tuple `(t, ComponentKind, id)`
    casts correctly at the pybind boundary on both backends when that happens.
    """
    traj = AgenticTrajectory(first_gen_len=40, turns=(ToolTurn(tool_tokens=8, tool_latency=1.0, next_gen_len=30),))

    def run(backend):
        with tempfile.TemporaryDirectory() as tmp:
            store = JsonlStore(tmp, overwrite=True, exclude=("instance",))
            sim = _agentic_sim([traj], backend=backend, store=store)
            result = sim.run()
            store.close()
            return result

    native = run("native")
    cpp = run("cpp")
    assert native.consumed[0].generated == cpp.consumed[0].generated
    assert native.consumed[0].prefix_hit_tokens == cpp.consumed[0].prefix_hit_tokens
    assert native.sim_time == cpp.sim_time


def test_a_tool_return_coinciding_with_another_instances_event_is_consistent():
    """Two instances, two trajectories timed to have their tool-returns and
    natural completions land at the same simulated moment. Exercises the
    `iid < 0` branch's undo-and-align alongside an ordinary cross-instance
    event, on both backends.
    """
    traj_a = AgenticTrajectory(first_gen_len=16, turns=(ToolTurn(tool_tokens=16, tool_latency=1.0, next_gen_len=16),))
    traj_b = AgenticTrajectory(first_gen_len=16, turns=(ToolTurn(tool_tokens=16, tool_latency=1.0, next_gen_len=16),))

    def run(backend):
        sim = _agentic_sim([traj_a, traj_b], backend=backend, n_instances=2)
        return sim.run()

    native = run("native")
    cpp = run("cpp")
    assert sorted(r.generated for r in native.consumed) == sorted(r.generated for r in cpp.consumed)
    assert native.sim_time == cpp.sim_time


def test_park_and_resume_events_are_written_when_the_knob_is_on():
    traj = AgenticTrajectory(
        first_gen_len=40,
        turns=(
            ToolTurn(tool_tokens=8, tool_latency=1.0, next_gen_len=30),
            ToolTurn(tool_tokens=5, tool_latency=0.5, next_gen_len=20),
        ),
    )
    with tempfile.TemporaryDirectory() as tmp:
        store = JsonlStore(tmp, overwrite=True, exclude=("instance", "rollout_step"))
        sim = _agentic_sim([traj], store=store, telemetry_level="full")
        sim.run()
        store.close()
        rows = list(JsonlStore(tmp).iter("request"))
    events = [row["event"] for row in rows]
    assert events.count("park") == 2, "one park per tool call in the plan"
    assert events.count("resume") == 2
    parks = [row["t"] for row in rows if row["event"] == "park"]
    resumes = [row["t"] for row in rows if row["event"] == "resume"]
    assert parks == sorted(parks) and resumes == sorted(resumes)
    # The reported wait is the plan's own `tool_latency`, not the interval the
    # event loop happened to take: the park is stamped when the turn ended and
    # the resume when the tool returned. A row stamped with the loop's global
    # clock instead reported 1.77 s for a 1.0 s call on the aligned 7B trace,
    # because the fleet is aligned to whichever instance ran furthest ahead.
    assert [round(r - p, 6) for p, r in zip(parks, resumes)] == [1.0, 0.5]


def test_park_and_resume_events_are_absent_by_default():
    traj = AgenticTrajectory(
        first_gen_len=40, turns=(ToolTurn(tool_tokens=8, tool_latency=1.0, next_gen_len=30),)
    )
    with tempfile.TemporaryDirectory() as tmp:
        store = JsonlStore(tmp, overwrite=True, exclude=("instance", "rollout_step"))
        sim = _agentic_sim([traj], store=store)
        sim.run()
        store.close()
        events = [row["event"] for row in JsonlStore(tmp).iter("request")]
    assert "park" not in events and "resume" not in events


def _max_concurrent_admissions(rows):
    """Largest number of admissions outstanding at one instant.

    Completions sort before admissions at the same timestamp: a slot freed and
    reused by the same event must not look like two residents.
    """
    events = [row for row in rows if row["event"] in ("admit", "complete")]
    events.sort(key=lambda row: (row["t"], 0 if row["event"] == "complete" else 1))
    live = peak = 0
    for row in events:
        live += 1 if row["event"] == "admit" else -1
        peak = max(peak, live)
    return peak


class TestActiveTrajectoryCap:
    """The docker / agent-worker slot pool, `max_active_trajectories`."""

    def test_cap_holds_a_group_until_a_slot_frees(self):
        traj = AgenticTrajectory(
            first_gen_len=10,
            turns=(ToolTurn(tool_tokens=2, tool_latency=1.0, next_gen_len=5),),
        )
        groups = [
            AgenticGroup(group_id=i, prompt_len=32, trajectories=(traj, traj)) for i in range(2)
        ]
        workload = AgenticWorkload.from_groups(groups)
        with tempfile.TemporaryDirectory() as tmp:
            store = JsonlStore(tmp, overwrite=True, exclude=("instance", "rollout_step"))
            cfg = SimConfig(
                batch_size=2,
                group_size=2,
                n_versions=1,
                agentic_workload=workload,
                workload=GroupedWorkload.from_lengths([32], [1]),
                ingress_window_groups=2,
                kv_blocks=1000,
                token_budget=1024,
                n_instances=1,
                max_active_trajectories=2,
            )
            sim = Simulator(
                rollout_cost=UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7),
                training_cost=TrainingCostModel(
                    FixedTrainingLatency(0.1), FixedTrainingMemory(0)
                ),
                policy=VerlPolicy(staleness_threshold=2.0),
                cfg=cfg,
                backend="native",
                store=store,
            )
            result = sim.run()
            store.close()
            rows = list(JsonlStore(tmp).iter("request"))

        assert len(result.consumed) == 4, "the held group must still be trained, only later"
        assert _max_concurrent_admissions(rows) == 2

    def test_cap_below_one_group_is_refused(self):
        traj = AgenticTrajectory(first_gen_len=10, turns=())
        with pytest.raises(ValueError, match="admits no complete group"):
            _agentic_sim([traj, traj], max_active_trajectories=1)
