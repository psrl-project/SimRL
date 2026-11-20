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
from srl.telemetry.store import JsonlStore
from srl.workload.agentic import AgenticGroup, AgenticTrajectory, AgenticWorkload, ToolTurn
from srl.workload.grouped import GroupedWorkload


def _agentic_sim(trajectories, backend="native", store=None, **cfg_kwargs):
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
        store=store,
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
    assert (
        SimConfig(
            workload=GroupedWorkload.from_lengths([32], [1]),
            group_size=1,
        ).session_scheduler
        == "passthrough"
    )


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


def test_a_tick_stamps_its_resume_rows_at_its_own_due_time_not_the_aligned_clock(monkeypatch, tmp_path):
    """The global clock can sit past a tick, because an instance may have committed a step beyond it.

    `_align_rollout_instances` widens `self.t` to that instance, and says so. The scheduler decided at the
    tick's own due time, so a row stamped with the widened clock reports a continue that happened later than it
    did, and lands after the instance's own record of the same turn.
    """
    delay = 0.37
    real_align = Simulator._align_rollout_instances

    def align_then_widen(self, t):
        real_align(self, t)
        self.t += delay

    ticks: list[tuple[float, list[float]]] = []
    real_tick = Simulator._session_tick

    def spy(self, t_event):
        written: list[float] = []
        real_write = self.telemetry.write_request

        def record(event, t, req):
            if event == "resume":
                written.append(t)
            return real_write(event, t, req)

        self.telemetry.write_request = record
        try:
            real_tick(self, t_event)
        finally:
            del self.telemetry.write_request
        ticks.append((t_event, written))

    monkeypatch.setattr(Simulator, "_align_rollout_instances", align_then_widen)
    monkeypatch.setattr(Simulator, "_session_tick", spy)

    def plan(first, tool_latency):
        return AgenticTrajectory(
            first_gen_len=first,
            turns=tuple(ToolTurn(tool_tokens=24, tool_latency=tool_latency, next_gen_len=40) for _ in range(6)),
        )

    sim = _agentic_sim(
        [plan(30 + 11 * i, 0.3 + 0.17 * i) for i in range(8)],
        n_instances=3,
        kv_blocks=60,
        store=JsonlStore(tmp_path / "logs", overwrite=True),
        telemetry_level="full",
        session_scheduler="thunder_agent",
        session_scheduler_args={"check_interval_in_ms": 40.0, "buffer_per_session": 20},
    )
    result = sim.run()
    assert result.session_continues, "The run never continued a session, so it tests nothing."
    stamped = [(t_event, w) for t_event, w in ticks if w]
    assert stamped, "No tick wrote a resume row."
    wrong = [(t_event, w) for t_event, w in stamped if any(t != t_event for t in w)]
    assert wrong == [], f"Resume rows not stamped at the tick's due time: {wrong[:3]!r}."


def _starved_run(tmp_path, scheduler: str):
    def plan(first, tool_latency):
        return AgenticTrajectory(
            first_gen_len=first,
            turns=tuple(ToolTurn(tool_tokens=24, tool_latency=tool_latency, next_gen_len=40) for _ in range(6)),
        )

    store = JsonlStore(tmp_path / "logs", overwrite=True)
    args = {"check_interval_in_ms": 40.0, "buffer_per_session": 20} if scheduler == "thunder_agent" else {}
    sim = _agentic_sim(
        [plan(30 + 11 * i, 0.3 + 0.17 * i) for i in range(8)],
        n_instances=3,
        kv_blocks=60,
        store=store,
        telemetry_level="full",
        session_scheduler=scheduler,
        session_scheduler_args=args,
    )
    result = sim.run()
    store.close()
    return result, list(JsonlStore(tmp_path / "logs").iter("request"))


def test_a_withheld_session_writes_a_hold_row_between_its_park_and_its_resume(tmp_path):
    """The tool wait ends at `hold` and the scheduler's wait runs from `hold` to `resume`."""
    result, rows = _starved_run(tmp_path, "thunder_agent")
    assert result.session_continues, "The run never continued a session, so it tests nothing."
    holds = [r for r in rows if r["event"] == "hold"]
    assert holds, "A scheduler that withheld sessions wrote no hold row."
    by_rid: dict[int, list[dict]] = {}
    for row in rows:
        by_rid.setdefault(row["rid"], []).append(row)
    for hold in holds:
        events = by_rid[hold["rid"]]
        i = events.index(hold)
        assert events[i - 1]["event"] == "park" and events[i - 1]["t"] <= hold["t"], (
            f"A hold without its park: {hold!r}."
        )
        later = [r for r in events[i + 1 :] if r["event"] == "resume"]
        assert later and later[0]["t"] >= hold["t"], f"A hold that never resumed or resumed earlier: {hold!r}."


def test_no_hold_row_is_written_when_no_session_is_withheld(tmp_path):
    _, rows = _starved_run(tmp_path, "passthrough")
    events = {r["event"] for r in rows}
    assert "park" in events and "hold" not in events, f"Unexpected events: {events!r}."


def _original_arm(trajectories, **kwargs):
    return _agentic_sim(
        trajectories,
        session_scheduler="thunder_agent_original",
        routing_strategy="session_pinned",
        session_scheduler_args={"check_interval_in_ms": 20.0, "buffer_per_session": 0},
        **kwargs,
    )


def test_the_original_arm_completes_a_two_turn_run():
    """The paired strategy places nothing the scheduler did not pin, so this is
    a livelock guard on the pin path as much as an equality check: a workload
    that never gets placed would return with nothing consumed."""
    baseline = _agentic_sim([_two_turn_trajectory()]).run()
    arm = _original_arm([_two_turn_trajectory()]).run()
    assert len(arm.consumed) == len(baseline.consumed) == 1
    assert arm.consumed[0].generated == baseline.consumed[0].generated


def test_the_original_arm_places_new_work_with_no_hung_session():
    """Two fresh trajectories, ample capacity, nothing hung and no instance
    over its reservation: the inherited tick filter says no, so only the
    unplaced-session condition can trigger the tick that places them."""
    traj = _two_turn_trajectory()
    result = _original_arm([traj, traj]).run()
    assert len(result.consumed) == 2
    assert all(req.generated > 0 for req in result.consumed)


def test_the_original_arm_refuses_an_admission_cap_at_construction():
    """The original has no router-level admission cap; running behind one would
    silently measure a different algorithm."""
    try:
        _original_arm([_two_turn_trajectory()], max_concurrent_seqs_per_instance=4)
    except ValueError as exc:
        assert "requires every AdmissionGate cap disabled" in str(exc)
    else:  # pragma: no cover - the assertion is the point
        raise AssertionError("construction should have been refused")


def test_the_original_arm_refuses_a_workload_without_tool_turns():
    """A request that is not a session is invisible to the scheduler and would
    never be pinned, so the run must refuse rather than stall."""
    sim = _original_arm([AgenticTrajectory(first_gen_len=8, turns=())])
    try:
        sim.run()
    except ValueError as exc:
        assert "at least one tool turn" in str(exc)
    else:  # pragma: no cover - the assertion is the point
        raise AssertionError("staging should have been refused")


def test_a_starved_original_arm_hangs_continues_and_still_completes():
    """`env_token_weight` large enough to hang every parked trajectory at the
    first tick. The run must finish, which is a livelock guard on the
    hang/continue cycle through the new pin path."""
    traj = _two_turn_trajectory()
    sim = _agentic_sim(
        [traj, traj],
        session_scheduler="thunder_agent_original",
        routing_strategy="session_pinned",
        session_scheduler_args={
            "check_interval_in_ms": 50.0,
            "env_token_weight": 1000.0,
            "buffer_per_session": 0,
        },
    )
    result = sim.run()
    assert sim._session_hangs > 0
    assert len(result.consumed) == 2
    assert all(req.generated > 0 for req in result.consumed)


def test_the_original_arm_resumes_an_unhung_session_without_a_tick():
    """In the original, a program that was never paused goes straight back to
    its own backend when its tool returns -- no tick, no re-placement. A tick
    that never fires must therefore not stop a two-turn run from finishing.
    Without the resume-time pin the second turn would wait for a tick forever."""
    result = _agentic_sim(
        [_two_turn_trajectory()],
        session_scheduler="thunder_agent_original",
        routing_strategy="session_pinned",
        session_scheduler_args={"check_interval_in_ms": 1e8, "buffer_per_session": 0},
    ).run()
    assert len(result.consumed) == 1
    assert result.consumed[0].generated == 103


def _shadow_arm(trajectories, **kwargs):
    args = {"check_interval_in_ms": 20.0, "buffer_per_session": 0}
    args.update(kwargs.pop("session_scheduler_args", {}))
    return _agentic_sim(
        trajectories,
        session_scheduler="shadow_length_agent",
        routing_strategy="session_pinned",
        session_scheduler_args=args,
        **kwargs,
    )


def test_the_shadow_arm_completes_a_two_turn_run():
    """A livelock guard on the pin path and the return gate together: a run that
    never places anything returns with nothing consumed."""
    baseline = _agentic_sim([_two_turn_trajectory()]).run()
    arm = _shadow_arm([_two_turn_trajectory()]).run()
    assert len(arm.consumed) == len(baseline.consumed) == 1
    assert arm.consumed[0].generated == baseline.consumed[0].generated


def test_the_shadow_arm_is_the_original_run_at_watermark_one_without_the_shadow():
    """The control arm of the comparison, end to end.

    With the shadow switched off, the watermark open, the packing order back on
    current size and the return gate closed, the two runs must agree on every
    number the comparison reads. If this ever fails, a later result attributed
    to the shadow is measuring the refactor instead.
    """
    baseline = _original_arm([_two_turn_trajectory(), _two_turn_trajectory()]).run()
    arm = _shadow_arm(
        [_two_turn_trajectory(), _two_turn_trajectory()],
        session_scheduler_args={
            "buffer_per_session": 0,
            "watermark": 1.0,
            "shadow_weight": 0.0,
            "order_by": "tokens",
            "return_gate": False,
        },
    ).run()
    assert arm.sim_time == baseline.sim_time
    assert [r.generated for r in arm.consumed] == [r.generated for r in baseline.consumed]


def test_a_tight_watermark_holds_at_a_tool_return_and_a_tick_releases_it(tmp_path):
    """The gate is the only difference between these two runs, so the holds it
    adds are the ones the engine never makes on its own."""

    def plan(first, tool_latency):
        return AgenticTrajectory(
            first_gen_len=first,
            turns=tuple(
                ToolTurn(tool_tokens=24, tool_latency=tool_latency, next_gen_len=40)
                for _ in range(6)
            ),
        )

    def run(return_gate):
        root = tmp_path / ("gate" if return_gate else "open")
        store = JsonlStore(root, overwrite=True)
        sim = _shadow_arm(
            [plan(30 + 11 * i, 0.3 + 0.17 * i) for i in range(8)],
            n_instances=3,
            kv_blocks=60,
            store=store,
            telemetry_level="full",
            session_scheduler_args={
                "check_interval_in_ms": 40.0,
                "buffer_per_session": 20,
                "watermark": 0.9,
                "return_gate": return_gate,
            },
        )
        result = sim.run()
        store.close()
        rows = list(JsonlStore(root).iter("request"))
        return result, [r for r in rows if r["event"] == "hold"], rows

    result, holds, rows = run(return_gate=True)
    _, holds_open, _ = run(return_gate=False)
    assert len(result.consumed) == 8, "The gated run dropped work rather than delaying it."
    assert len(holds) > len(holds_open), (
        f"The gate added no hold at a tool return: {len(holds)} against {len(holds_open)}."
    )
    by_rid: dict[int, list[dict]] = {}
    for row in rows:
        by_rid.setdefault(row["rid"], []).append(row)
    for hold in holds:
        events = by_rid[hold["rid"]]
        i = events.index(hold)
        assert events[i - 1]["event"] == "park" and events[i - 1]["t"] <= hold["t"]
        later = [r for r in events[i + 1 :] if r["event"] == "resume"]
        assert later and later[0]["t"] >= hold["t"], f"A hold that never resumed: {hold!r}."
