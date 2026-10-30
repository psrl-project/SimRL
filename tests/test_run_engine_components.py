"""End-to-end tests for the unified component queue in `Simulator._run_engine`:
RolloutInstance, TrainingSystem, and AgentProxy sharing one priority queue.

These exercise exactly the three properties the plan's undo-scope table
depends on, each a real regression risk this refactor introduced:

1. A park is a *targeted* refresh (only `agent_proxy`), never a broadcast --
   `TestParkDoesNotBroadcast`.
2. The targeted refresh actually fixes the staleness class of bug it was
   built for: a later-parking, sooner-firing tool call must not be delayed
   behind an earlier-parking, later-firing one's now-stale queue entry --
   `TestTargetedRefreshFixesStaleness`.
3. `TrainingSystem` firing broadcasts to `agent_proxy` too (not just every
   `RolloutInstance`), and a still-pending tool call survives that broadcast
   into the next `_run_engine` call rather than being lost -- `TestTrainingBroadcastsToAgentProxy`.
"""

from __future__ import annotations

from srl.cost.rollout import UnifiedRoofline
from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
from srl.policy.verl import VerlPolicy
from srl.simulator import SimConfig, Simulator
from srl.workload.agentic import AgenticGroup, AgenticTrajectory, AgenticWorkload, ToolTurn


def _sim(groups, **cfg_kwargs) -> Simulator:
    workload = AgenticWorkload.from_groups(groups)
    cfg = SimConfig(
        n_versions=1,
        agentic_workload=workload,
        kv_blocks=1000,
        token_budget=1024,
        **cfg_kwargs,
    )
    return Simulator(
        rollout_cost=UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7),
        training_cost=TrainingCostModel(FixedTrainingLatency(0.1), FixedTrainingMemory(0)),
        policy=VerlPolicy(staleness_threshold=2.0),
        cfg=cfg,
        backend="native",
    )


class TestParkDoesNotBroadcast:
    def test_a_park_with_nothing_dispatchable_triggers_zero_broadcast_undos(self):
        """Instance 0 parks (no other router work pending, cheap path).
        Instance 1 runs an unrelated plain completion concurrently.
        `_undo_and_align` is always called with `t == self.t` at the moment of
        whatever triggered it, so no call sharing the park's exact simulated
        time means the park provably did not cause one.
        """
        traj_parks = AgenticTrajectory(
            first_gen_len=8,
            turns=(ToolTurn(tool_tokens=4, tool_latency=50.0, next_gen_len=4),),
        )
        traj_plain = AgenticTrajectory(first_gen_len=200, turns=())
        sim = _sim(
            [
                AgenticGroup(group_id=0, prompt_len=16, trajectories=(traj_parks,)),
                AgenticGroup(group_id=1, prompt_len=16, trajectories=(traj_plain,)),
            ],
            batch_size=2,
            group_size=1,
            ingress_window_groups=2,
            n_instances=2,
        )

        broadcast_calls = []
        orig_undo_and_align = sim._undo_and_align

        def traced_undo_and_align(events, queue, t, force_align_t_local=False):
            broadcast_calls.append(sim.t)
            return orig_undo_and_align(events, queue, t, force_align_t_local=force_align_t_local)

        sim._undo_and_align = traced_undo_and_align

        park_events = []
        orig_park = sim._park_for_tool_call

        def traced_park(req):
            parked = orig_park(req)
            if parked:
                park_events.append(sim.t)
            return parked

        sim._park_for_tool_call = traced_park

        sim.run()

        assert len(park_events) == 1
        park_t = park_events[0]
        assert park_t not in broadcast_calls, (
            f"park at t={park_t} must not trigger a broadcast undo; "
            f"broadcast_calls={broadcast_calls}"
        )


class TestTargetedRefreshFixesStaleness:
    def test_a_later_parking_sooner_firing_call_is_not_delayed_behind_an_earlier_one(self):
        """A parks first with a long tool_latency (fires late). B parks
        second -- after A's queue entry already exists -- with a short
        tool_latency (fires soon). B must resume before A despite parking
        second: this is the exact staleness class of bug the targeted
        refresh (`_refresh_agent_proxy_event`) exists to fix.
        """
        traj_a = AgenticTrajectory(
            first_gen_len=10,
            turns=(ToolTurn(tool_tokens=4, tool_latency=5.0, next_gen_len=4),),
        )
        traj_b = AgenticTrajectory(
            first_gen_len=20,
            turns=(ToolTurn(tool_tokens=4, tool_latency=0.2, next_gen_len=4),),
        )
        sim = _sim(
            [AgenticGroup(group_id=0, prompt_len=32, trajectories=(traj_a, traj_b))],
            batch_size=1,
            group_size=2,
            ingress_window_groups=1,
            n_instances=2,
        )

        resume_log = []
        orig_commit = sim.agent_proxy.commit_last_event

        def traced_commit():
            req = orig_commit()
            resume_log.append((sim.t, req.rid))
            return req

        sim.agent_proxy.commit_last_event = traced_commit

        sim.run()

        assert len(resume_log) == 2
        a_resume = next(t for t, rid in resume_log if rid == 0)
        b_resume = next(t for t, rid in resume_log if rid == 1)
        assert b_resume < a_resume, (
            f"B parks later but fires sooner than A -- B must resume first: {resume_log}"
        )


class TestTrainingBroadcastsToAgentProxy:
    def test_training_undoes_agent_proxy_and_the_pending_call_survives(self):
        """Group 0 parks with a tool_latency long enough to still be pending
        when groups 1 and 2 alone satisfy the training batch. Training's
        broadcast must call `agent_proxy.undo_last_event` too (not just every
        instance's), and the still-pending call must survive into the next
        `_run_engine` call rather than being lost or incorrectly resolved.
        """
        traj_parks = AgenticTrajectory(
            first_gen_len=8,
            turns=(ToolTurn(tool_tokens=4, tool_latency=1000.0, next_gen_len=4),),
        )
        traj_plain_1 = AgenticTrajectory(first_gen_len=10, turns=())
        traj_plain_2 = AgenticTrajectory(first_gen_len=10, turns=())
        sim = _sim(
            [
                AgenticGroup(group_id=0, prompt_len=16, trajectories=(traj_parks,)),
                AgenticGroup(group_id=1, prompt_len=16, trajectories=(traj_plain_1,)),
                AgenticGroup(group_id=2, prompt_len=16, trajectories=(traj_plain_2,)),
            ],
            batch_size=2,  # satisfied by the two plain groups alone
            group_size=1,
            ingress_window_groups=3,
            n_instances=3,
        )

        undo_calls = []
        orig_undo = sim.agent_proxy.undo_last_event

        def traced_undo():
            undo_calls.append(sim.t)
            return orig_undo()

        sim.agent_proxy.undo_last_event = traced_undo

        result = sim.run()

        assert undo_calls, "training must call agent_proxy.undo_last_event at least once"
        assert 0 in sim.agent_proxy.pending, (
            "the still-parked trajectory must survive training's broadcast undo"
        )
        assert len(result.consumed) == 2


class TestBatchedPathBoundsAgainstAgentProxy:
    def test_batched_decode_stops_exactly_at_the_agent_fire_time(self):
        """Without a telemetry store, every instance takes the batched
        advance_iterations path (_batches_iterations is True whenever
        self.store is None). Before this fix, that path had no bound
        against AgentProxy's pending time at all -- only against other
        instances and training's separate deadline argument -- so a tool
        call could resolve later than its real fire_time. This is the
        documented gap in SimRL-demo/agentic-simulation-walkthrough.md's
        5.5 section. Uses the exact scenario and cost model from that
        doc's worked example, not the shared `_sim()` helper's cost model
        -- that one does not have enough batching headroom to exhibit the
        gap (verified: a simpler scenario under `_sim()`'s cost model
        resolves exactly even today).
        """
        cost = UnifiedRoofline(F=0.01, W=0.002, G=0.0005, A_p=0, A_d=0.0005)
        training_cost = TrainingCostModel(FixedTrainingLatency(0.05), FixedTrainingMemory(0))
        group = AgenticGroup(
            group_id=0,
            prompt_len=4,
            trajectories=(
                AgenticTrajectory(first_gen_len=8),
                AgenticTrajectory(
                    first_gen_len=4,
                    turns=(ToolTurn(tool_tokens=2, tool_latency=0.04, next_gen_len=6),),
                ),
                AgenticTrajectory(first_gen_len=8),
                AgenticTrajectory(first_gen_len=2),
            ),
        )
        workload = AgenticWorkload.from_groups([group])
        cfg = SimConfig(
            batch_size=1,
            group_size=4,
            n_versions=1,
            agentic_workload=workload,
            ingress_window_groups=1,
            n_instances=2,
            kv_blocks=4,
            block_size=4,
            token_budget=64,
        )
        sim = Simulator(
            rollout_cost=cost,
            training_cost=training_cost,
            policy=VerlPolicy(staleness_threshold=2.0),
            cfg=cfg,
            backend="native",
        )  # No store passed: every instance takes the batched path.
        assert sim._batches_iterations(0)
        assert sim._batches_iterations(1)

        park_log = []
        orig_park = sim._park_for_tool_call

        def traced_park(req):
            parked = orig_park(req)
            if parked:
                park_log.append(sim.t)
            return parked

        sim._park_for_tool_call = traced_park

        resume_log = []
        orig_commit = sim.agent_proxy.commit_last_event

        def traced_commit():
            req = orig_commit()
            resume_log.append(sim.t)
            return req

        sim.agent_proxy.commit_last_event = traced_commit

        sim.run()

        assert len(park_log) == 1
        assert len(resume_log) == 1
        park_t = park_log[0]
        resume_t = resume_log[0]
        expected = park_t + 0.04
        assert resume_t == expected, (
            f"batched decode must stop exactly at the agent's fire time: "
            f"parked at {park_t}, tool_latency=0.04, expected resume={expected}, "
            f"got {resume_t}"
        )
