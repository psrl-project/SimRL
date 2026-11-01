"""The shared queue holds at most one entry per participant.

This is what lets `_run_engine` treat a popped entry as live and go straight to
committing it. Until `_invalidate_agent_proxy` started removing the entry it
supersedes, it was not true: the agent proxy could have a stale duplicate in the
queue, and the loop carried a pop-time check that re-asked the component and
skipped a mismatch. Deleting that check is only safe while this holds, and
nothing else would notice if it stopped: a stale entry would be committed as a
live event, quietly.

So this file watches every pop of a real run, rather than asserting on a
constructed queue. The scenarios are the ones that push outside the
seed-from-empty cycle, since those are the only ways a duplicate can arise.
"""

from __future__ import annotations

import heapq
from collections import Counter

import pytest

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
        **{"kv_blocks": 1000, "token_budget": 1024, **cfg_kwargs},
    )
    return Simulator(
        rollout_cost=UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7),
        training_cost=TrainingCostModel(FixedTrainingLatency(0.1), FixedTrainingMemory(0)),
        policy=VerlPolicy(staleness_threshold=2.0),
        cfg=cfg,
        backend="native",
    )


def _run_watching_every_pop(sim: Simulator) -> int:
    """Run `sim`, checking the one-entry-per-participant invariant before every
    pop. Returns how many pops were seen, so a test cannot pass by never
    reaching the loop."""
    violations: list[list] = []
    n_pops = 0
    real_heappop = heapq.heappop
    module = type(sim).__module__
    target = __import__(module, fromlist=["heapq"])

    def watched_heappop(queue):
        nonlocal n_pops
        n_pops += 1
        counts = Counter((kind, cid) for _, kind, cid in queue)
        duplicated = {key: count for key, count in counts.items() if count > 1}
        if duplicated:
            violations.append([sim.t, duplicated, list(queue)])
        return real_heappop(queue)

    target.heapq.heappop = watched_heappop
    try:
        sim.run()
    finally:
        target.heapq.heappop = real_heappop

    assert not violations, (
        f"the queue held more than one entry for the same participant: {violations[:3]}"
    )
    return n_pops


class TestAtMostOneEntryPerParticipant:
    def test_a_park_that_supersedes_an_existing_entry(self):
        """The scenario that made duplicates possible: A parks first and fires
        late, B parks second and fires sooner, so B's push supersedes A's entry
        rather than following it. Before the entry was removed, both sat in the
        queue at once."""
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
        assert _run_watching_every_pop(sim) > 0, "the loop never ran"

    def test_many_parks_across_a_fleet_with_training(self):
        """Every pushing path at once: repeated parks, several instances
        producing iterations, and a training deadline in the queue."""
        groups = [
            AgenticGroup(
                group_id=g,
                prompt_len=16,
                trajectories=tuple(
                    AgenticTrajectory(
                        first_gen_len=8 + 2 * i,
                        turns=(
                            ToolTurn(tool_tokens=4, tool_latency=0.5 + 0.3 * i, next_gen_len=6),
                            ToolTurn(tool_tokens=2, tool_latency=0.1 * (i + 1), next_gen_len=4),
                        ),
                    )
                    for i in range(2)
                ),
            )
            for g in range(4)
        ]
        sim = _sim(
            groups,
            batch_size=2,
            group_size=2,
            ingress_window_groups=4,
            n_instances=3,
        )
        assert _run_watching_every_pop(sim) > 0, "the loop never ran"

    def test_a_single_turn_workload_with_preemption_loopback(self):
        """No parks at all, so the agent proxy never pushes. Included because
        the invariant must hold for the paths that remain, and this one
        exercises the cross-instance reclaim."""
        groups = [
            AgenticGroup(
                group_id=g,
                prompt_len=64,
                trajectories=(AgenticTrajectory(first_gen_len=120, turns=()),),
            )
            for g in range(6)
        ]
        sim = _sim(
            groups,
            batch_size=2,
            group_size=1,
            ingress_window_groups=6,
            n_instances=2,
            kv_blocks=40,
            block_size=16,
            max_waiting_after_preempt=1,
        )
        assert _run_watching_every_pop(sim) > 0, "the loop never ran"


class TestTheDeletedCheckWouldHaveCaughtThis:
    def test_a_superseded_entry_is_removed_rather_than_left_behind(self):
        """Directly: two parks whose order reverses, and the queue must hold one
        agent entry, not two. Asserted on the queue itself because the behavior
        it protects (the loop trusting a popped entry) has no other symptom
        until something commits a stale event."""
        from srl.component.rollout.engine import ComponentKind

        traj_a = AgenticTrajectory(
            first_gen_len=10,
            turns=(ToolTurn(tool_tokens=4, tool_latency=9.0, next_gen_len=4),),
        )
        traj_b = AgenticTrajectory(
            first_gen_len=12,
            turns=(ToolTurn(tool_tokens=4, tool_latency=0.1, next_gen_len=4),),
        )
        sim = _sim(
            [AgenticGroup(group_id=0, prompt_len=32, trajectories=(traj_a, traj_b))],
            batch_size=1,
            group_size=2,
            ingress_window_groups=1,
            n_instances=2,
        )

        agent_entry_counts: list[int] = []
        real_invalidate = sim._invalidate_agent_proxy

        def traced(queue):
            real_invalidate(queue)
            agent_entry_counts.append(
                sum(1 for _, kind, _ in queue if kind is ComponentKind.AGENT_PROXY)
            )

        sim._invalidate_agent_proxy = traced
        sim.run()

        assert agent_entry_counts, "no completion ever invalidated the proxy"
        assert max(agent_entry_counts) <= 1, (
            f"a superseded agent entry was left in the queue: {agent_entry_counts}"
        )
        assert any(count == 1 for count in agent_entry_counts), (
            "a park must leave exactly one entry, or this test proves nothing"
        )


def _parked_and_stopped() -> Simulator:
    """A simulator holding one trajectory parked for a tool call.

    `_stage` then `_run_engine` rather than `run()`: `run()` would carry on past
    the park until the tool call fires, leaving nothing in `pending` to drop,
    and `_run_engine` on its own stages nothing at all. The second group is what
    lets `stop_on_batch` be satisfiable without the parked trajectory.
    """
    parks = AgenticTrajectory(
        first_gen_len=8,
        turns=(ToolTurn(tool_tokens=4, tool_latency=1000.0, next_gen_len=4),),
    )
    plain = AgenticTrajectory(first_gen_len=10, turns=())
    sim = _sim(
        [
            AgenticGroup(group_id=0, prompt_len=16, trajectories=(parks,)),
            AgenticGroup(group_id=1, prompt_len=16, trajectories=(plain,)),
        ],
        batch_size=1,
        group_size=1,
        ingress_window_groups=2,
        n_instances=2,
    )
    sim._stage()
    sim._run_engine(stop_on_batch=True)
    assert sim.agent_proxy.pending, "nothing parked, so there is nothing to drop"
    return sim


class TestDiscardReachesTheAgentProxy:
    """`_discard` pops `agent_proxy.pending`, and that pop was reached zero times
    by the whole test suite, both aligned runs and both `diff_backends` modes.
    It is the one way a committed training step can change the proxy's answer,
    which is exactly the question of whether training invalidates the agent. So
    it gets a direct test rather than being left to a sweep that cannot see it.
    """

    def test_dropping_a_parked_trajectory_deregisters_it(self):
        sim = _parked_and_stopped()

        parked = list(sim.agent_proxy.pending.values())
        assert len(parked) == 1, "the trajectory must be parked for this to test anything"
        req = parked[0].request
        assert sim.agent_proxy.speculate(sim.rollout_version) is not None

        sim._discard([req])

        assert sim.agent_proxy.pending == {}, (
            "a dropped trajectory must leave `pending`, or `_resume_from_tool_call` "
            "would later re-enqueue a request the simulator has written off"
        )
        assert sim.trajectories.get(req.rid) is None
        assert sim.agent_proxy.speculate(sim.rollout_version) is None, (
            "with nothing parked the proxy must report no pending call"
        )

    def test_a_proxy_whose_speculation_was_dropped_does_not_commit_it(self):
        """The failure the pop guards against: `commit` would `del
        pending[tid]` for a trajectory `_discard` already removed."""
        sim = _parked_and_stopped()
        req = next(iter(sim.agent_proxy.pending.values())).request

        sim.agent_proxy.speculate(sim.rollout_version)  # the proxy now points at it
        assert sim.agent_proxy.has_speculation
        sim._discard([req])

        with pytest.raises(KeyError):
            sim.agent_proxy.commit()
