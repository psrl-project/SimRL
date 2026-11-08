"""End-to-end tests for the session scheduler wired into `AgentProxy`.

`tests/test_session_schedulers.py` and `tests/test_session_router.py` cover
the decision rule and the proxy's own mechanics in isolation. These exercise
the full `Simulator` wiring: `_session_tick`, the `AGENT_PROXY` branch's
`SESSION_TICK` case, and `_generate_status_session_infos`.
"""

from __future__ import annotations

from srl.cost.rollout import UnifiedRoofline
from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
from srl.policy.verl import VerlPolicy
from srl.simulator import SimConfig, Simulator
from srl.workload.agentic import AgenticGroup, AgenticTrajectory, AgenticWorkload, ToolTurn
from srl.workload.grouped import GroupedWorkload


def _agentic_sim(trajectories, backend="native", **cfg_kwargs):
    group = AgenticGroup(group_id=0, prompt_len=32, trajectories=tuple(trajectories))
    workload = AgenticWorkload.from_groups([group])
    cfg = SimConfig(
        batch_size=1,
        group_size=len(trajectories),
        n_versions=1,
        agentic_workload=workload,
        workload=GroupedWorkload.from_lengths([32], [1]),
        ingress_window_groups=1,
        kv_blocks=cfg_kwargs.pop("kv_blocks", 1000),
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
    )


def _two_turn_trajectory() -> AgenticTrajectory:
    return AgenticTrajectory(
        first_gen_len=40,
        turns=(
            ToolTurn(tool_tokens=8, tool_latency=1.0, next_gen_len=30),
            ToolTurn(tool_tokens=5, tool_latency=0.5, next_gen_len=20),
        ),
    )


def test_unset_session_scheduler_is_passthrough():
    assert SimConfig(
        workload=GroupedWorkload.from_lengths([32], [1]),
        group_size=1,
    ).session_scheduler == "passthrough"


def test_a_tick_that_never_fires_matches_passthrough_exactly():
    """A tick outside the run's horizon never invalidates and realigns the
    fleet, so the result must be bit-identical to never having ticked at all."""
    baseline = _agentic_sim([_two_turn_trajectory()], session_scheduler="passthrough").run()
    thunder = _agentic_sim(
        [_two_turn_trajectory()],
        session_scheduler="thunder_agent",
        session_scheduler_args={"check_interval_in_ms": 1e8, "buffer_per_session": 0},
    ).run()
    assert baseline.consumed[0].generated == thunder.consumed[0].generated
    assert baseline.sim_time == thunder.sim_time


def test_thunder_agent_with_ample_capacity_never_hangs_anything():
    """Frequent no-op ticks (ample capacity, nothing ever hung) realign the
    fleet repeatedly, which can legitimately shift intermediate step timing,
    but must not change what gets generated or consumed."""
    baseline = _agentic_sim([_two_turn_trajectory()], session_scheduler="passthrough").run()
    thunder = _agentic_sim(
        [_two_turn_trajectory()],
        session_scheduler="thunder_agent",
        session_scheduler_args={"check_interval_in_ms": 10.0, "buffer_per_session": 0},
    ).run()
    assert baseline.consumed[0].generated == thunder.consumed[0].generated
    assert len(baseline.consumed) == len(thunder.consumed)


def test_thunder_agent_native_and_cpp_agree():
    def run(backend):
        return _agentic_sim(
            [_two_turn_trajectory()],
            backend=backend,
            session_scheduler="thunder_agent",
            session_scheduler_args={"check_interval_in_ms": 30.0, "buffer_per_session": 0},
        ).run()

    native = run("native")
    cpp = run("cpp")
    assert native.consumed[0].generated == cpp.consumed[0].generated
    assert native.sim_time == cpp.sim_time


def test_a_starved_thunder_agent_still_completes_the_run():
    """`env_token_weight` large enough that every parked trajectory is hung at
    the first tick. The run must still finish: a tick's own `continue` phase
    is what lets a hung trajectory back in once its sibling frees capacity,
    so this is also a livelock guard on the hang/continue cycle itself."""
    traj_a = AgenticTrajectory(first_gen_len=16, turns=(ToolTurn(tool_tokens=16, tool_latency=1.0, next_gen_len=16),))
    traj_b = AgenticTrajectory(first_gen_len=16, turns=(ToolTurn(tool_tokens=16, tool_latency=1.0, next_gen_len=16),))
    result = _agentic_sim(
        [traj_a, traj_b],
        session_scheduler="thunder_agent",
        session_scheduler_args={
            "check_interval_in_ms": 50.0,
            "env_token_weight": 1000.0,
            "buffer_per_session": 0,
        },
    ).run()
    assert len(result.consumed) == 2
