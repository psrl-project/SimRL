"""The shared queue holds at most one entry per participant.

This is what lets `_run_engine` treat a popped entry as live and go straight to
committing it. Until `_refresh_agent_proxy_entry` started removing the entry it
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

pytestmark = pytest.mark.core


def _sim(groups, **cfg_kwargs) -> Simulator:
    workload = AgenticWorkload.from_groups(groups)
    cfg = SimConfig(
        agentic_workload=workload,
        **{"n_versions": 1, "kv_blocks": 1000, "token_budget": 1024, **cfg_kwargs},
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
        real_refresh = sim._refresh_agent_proxy_entry

        def traced(queue):
            real_refresh(queue)
            agent_entry_counts.append(
                sum(1 for _, kind, _ in queue if kind is ComponentKind.AGENT_PROXY)
            )

        sim._refresh_agent_proxy_entry = traced
        sim.run()

        assert agent_entry_counts, "no completion ever refreshed the proxy"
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
    sim._run_engine()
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
        assert sim.inv.trajectories.get(req.rid) is None
        assert sim.agent_proxy.speculate(sim.rollout_version) is None, (
            "with nothing parked the proxy must report no pending call"
        )

    def test_discarding_the_speculated_trajectory_clears_the_speculation(self):
        """Dropping the trajectory the proxy currently points at must take the
        pointer with it, not leave a reference to an object the proxy no longer
        owns.

        Nothing would commit that dangling pointer today -- the next reseed
        re-derives it -- so this is defence, and it is cheap: without it
        `commit` reaches `del pending[tid]` for a trajectory that is already
        gone and fails with a bare `KeyError` instead of saying what happened.
        """
        sim = _parked_and_stopped()
        req = next(iter(sim.agent_proxy.pending.values())).request

        sim.agent_proxy.speculate(sim.rollout_version)  # the proxy now points at it
        assert sim.agent_proxy.has_speculation
        sim._discard([req])

        assert not sim.agent_proxy.has_speculation
        with pytest.raises(AssertionError, match="nothing speculated"):
            sim.agent_proxy.commit()

    def test_discarding_an_unrelated_trajectory_leaves_the_speculation_alone(self):
        """Only the dropped one. A proxy waiting on A must keep waiting when B
        is written off."""
        sim = _parked_and_stopped()
        parked_rid = next(iter(sim.agent_proxy.pending))
        event = sim.agent_proxy.speculate(sim.rollout_version)
        assert event is not None

        sim.agent_proxy.discard(parked_rid + 10_000)  # never parked

        assert sim.agent_proxy.has_speculation
        assert sim.agent_proxy.speculate(sim.rollout_version) == event


class TestPublishDoesNotReachAParkedTrajectory:
    """A weight update interrupts what is resident on an instance. A trajectory
    parked for a tool call is not: it left its instance when its turn ended
    (`_retire`), so it lives on the agent proxy, its call keeps running across
    the update, and `_resume_from_tool_call` puts its request back on the router
    afterwards.

    That is the whole model, and it needs no mechanism -- `abort_all` is
    per-instance, so it cannot reach a parked request. These tests pin it,
    because "nothing happens" is the kind of property that quietly stops being
    true.

    Not to be confused with a *drop*: `policy.on_publish` cancelling a group
    does reach the proxy, and must (see `TestDiscardReachesTheAgentProxy`).
    Abort and drop are different things.
    """

    def _sim_with_a_park_and_two_plain_groups(self, n_versions: int = 2) -> Simulator:
        """Group 0 parks early and stays parked across a publish. Groups 1 and 2
        are plain, so the first two versions do not need the parked one.

        `n_versions=3` makes the run *require* it: the third batch can only come
        from group 0, so the run cannot finish unless the call fires after the
        update and its request comes back through the router.
        """
        parks = AgenticTrajectory(
            first_gen_len=8,
            turns=(ToolTurn(tool_tokens=4, tool_latency=500.0, next_gen_len=6),),
        )
        return _sim(
            [
                AgenticGroup(group_id=0, prompt_len=16, trajectories=(parks,)),
                AgenticGroup(
                    group_id=1, prompt_len=16,
                    trajectories=(AgenticTrajectory(first_gen_len=10, turns=()),),
                ),
                AgenticGroup(
                    group_id=2, prompt_len=16,
                    trajectories=(AgenticTrajectory(first_gen_len=10, turns=()),),
                ),
            ],
            n_versions=n_versions,
            batch_size=1,
            group_size=1,
            ingress_window_groups=3,
            n_instances=2,
        )

    def test_the_abort_does_not_touch_it_and_it_survives_the_publish(self):
        sim = self._sim_with_a_park_and_two_plain_groups()
        assert sim.policy.pause_mode(sim._state()) == "abort", "this test needs the abort path"

        parked_across_publish: list[tuple[list[int], list[int]]] = []
        real_publish = sim._publish_weights

        def traced_publish():
            before = sorted(sim.agent_proxy.pending)
            real_publish()
            parked_across_publish.append((before, sorted(sim.agent_proxy.pending)))

        sim._publish_weights = traced_publish
        sim.run()

        assert parked_across_publish, "no publish happened, so this test proves nothing"
        assert any(before for before, _ in parked_across_publish), (
            "nothing was ever parked across a publish, so this test proves nothing"
        )
        for before, after in parked_across_publish:
            assert before == after, (
                f"a weight update changed what was parked: {before} -> {after}"
            )

    def test_the_policy_is_told_what_was_aborted_not_what_was_in_flight(self):
        """`inflight` includes requests waiting in the router and trajectories
        parked on the agent proxy. Neither was interrupted."""
        sim = self._sim_with_a_park_and_two_plain_groups()

        calls: list[tuple[list[int], list[int]]] = []
        real_on_interrupt = sim.policy.on_interrupt

        def traced(reqs, st):
            calls.append((sorted(r.rid for r in reqs), sorted(sim.agent_proxy.pending)))
            return real_on_interrupt(reqs, st)

        sim.policy.on_interrupt = traced
        sim.run()

        assert calls, "the abort path never ran, so this test proves nothing"
        assert any(parked for _, parked in calls), (
            "no call happened while something was parked, so this test proves nothing"
        )
        for interrupted, parked in calls:
            overlap = set(interrupted) & set(parked)
            assert not overlap, (
                f"a parked trajectory was reported as interrupted: {sorted(overlap)}"
            )

    def test_the_call_spans_the_update_and_its_request_returns_via_the_router(self):
        """The whole claim, asserted directly rather than through run dynamics:
        the parked request is on neither an instance nor the router while it
        waits, a publish does not move it, and when the call fires it reappears
        in the router queue.

        Direct because the workload cycles -- a run that merely *could* need the
        parked trajectory gets a freshly staged group instead, so waiting for
        `run()` to resume it proves nothing.
        """
        sim = _parked_and_stopped()
        traj = next(iter(sim.agent_proxy.pending.values()))
        req = traj.request

        def residency() -> tuple[bool, bool]:
            """Whether the request is on an instance, and whether it is queued."""
            return (
                any(req in (*inst.waiting, *inst.running) for inst in sim.instances),
                any(req is queued for queued in _queued(sim)),
            )

        assert residency() == (False, False), (
            "while parked, the request is on neither an instance nor the router"
        )

        sim._publish_weights()

        assert req.rid in sim.agent_proxy.pending, "the publish must not deregister it"
        assert residency() == (False, False), "the publish must not place it anywhere"
        fires = sim.agent_proxy.speculate(sim.rollout_version)
        assert fires is not None

        # The call fires on its own schedule and hands the request back.
        sim._resume_from_tool_call(fires.t)

        on_instance, in_router = residency()
        assert in_router and not on_instance, (
            "a returning tool call puts its request back in the router queue, "
            "to be placed like any other queued work"
        )


def _queued(sim: Simulator):
    """Every request currently sitting in the router queue, across version layers."""
    return [
        req
        for version in sim.router.queue.versions()
        for req in sim.router.queue.candidates_version(version, 1 << 30)
    ]
