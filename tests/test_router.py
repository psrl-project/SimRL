"""The router's queue, dispatch, group pinning, and preemption loopback."""

from __future__ import annotations

import pytest

from srl.component.rollout.engine import PythonRolloutInstance, Request
from srl.component.rollout.router import (
    AdmissionGate,
    Router,
    RouterQueue,
    SortKey,
    build_strategy,
)
from srl.cost.rollout import LinearLPS

pytestmark = pytest.mark.core


def _req(rid: int, prompt_len: int = 100, group_id: int = 0, v_traj: int = 0) -> Request:
    return Request(
        rid=rid,
        prompt_len=prompt_len,
        target_len=50,
        v_traj=v_traj,
        group_id=group_id,
        group_index=rid,
    )


def _instances(n: int, kv_blocks: int = 1000, **kwargs) -> list[PythonRolloutInstance]:
    return [
        PythonRolloutInstance(
            LinearLPS(),
            token_budget=8192,
            kv_blocks=kv_blocks,
            instance_id=i,
            **kwargs,
        )
        for i in range(n)
    ]


def _all_routable(_instance_id: int) -> bool:
    """Stand-in for the coordinator: every instance may serve."""
    return True


try:
    from srl._engine_cpp import CppRolloutInstance  # noqa: F401

    BACKENDS_BUILT = ["native", "cpp"]
except ImportError:
    BACKENDS_BUILT = ["native"]


def _backend_instance(backend: str):
    """One instance of either engine, built the way the simulator builds a fleet."""
    from srl.component.rollout.backend import build_rollout_fleet
    from srl.cost.rollout import UnifiedRoofline
    from srl.simulator import SimConfig

    cfg = SimConfig(n_instances=1, token_budget=8192, kv_blocks=1000, block_size=16)
    fleet, request_class, _ = build_rollout_fleet(cfg, UnifiedRoofline(F=1e-4, b=16), backend)
    return fleet[0], request_class


def _router(instances, strategy: str = "request_num_balance", **kwargs) -> Router:
    return Router(build_strategy(strategy), instances, routable=_all_routable, **kwargs)


class TestQueueOrdering:
    def test_shortest_prompt_first(self):
        queue = RouterQueue(SortKey.SHORT_LENGTH)
        for rid, length in enumerate([300, 100, 200]):
            queue.push(_req(rid, prompt_len=length), t=0.0)
        assert [r.prompt_len for r in queue.drain()] == [100, 200, 300]

    def test_longest_prompt_first(self):
        queue = RouterQueue(SortKey.LONG_LENGTH)
        for rid, length in enumerate([300, 100, 200]):
            queue.push(_req(rid, prompt_len=length), t=0.0)
        assert [r.prompt_len for r in queue.drain()] == [300, 200, 100]

    def test_small_id_first(self):
        queue = RouterQueue(SortKey.SMALL_ID)
        for rid in (5, 1, 3):
            queue.push(_req(rid), t=0.0)
        assert [r.rid for r in queue.drain()] == [1, 3, 5]

    def test_lower_version_outranks_a_shorter_prompt(self):
        """An older trajectory is closer to expiring, so version dominates."""
        queue = RouterQueue(SortKey.SHORT_LENGTH)
        queue.push(_req(0, prompt_len=10, v_traj=5), t=0.0)
        queue.push(_req(1, prompt_len=999, v_traj=1), t=0.0)
        assert [r.rid for r in queue.drain()] == [1, 0]

    def test_version_layers_report_every_version_depth(self):
        queue = RouterQueue()
        for rid, version in enumerate((0, 0, 2, 3)):
            queue.push(_req(rid, v_traj=version), t=0.0)
        assert queue.versions() == (0, 2, 3)
        assert queue.depths() == {0: 2, 2: 1, 3: 1}

    def test_pop_version_does_not_disturb_other_layers(self):
        queue = RouterQueue()
        queue.push(_req(0, prompt_len=200, v_traj=0), t=0.0)
        queue.push(_req(1, prompt_len=100, v_traj=1), t=0.0)
        assert queue.pop_version(1).rid == 1
        assert queue.peek().rid == 0

    def test_equal_keys_keep_arrival_order(self):
        queue = RouterQueue(SortKey.SHORT_LENGTH)
        for rid in range(5):
            queue.push(_req(rid, prompt_len=100), t=0.0)
        assert [r.rid for r in queue.drain()] == [0, 1, 2, 3, 4]

    def test_a_looped_back_request_keeps_its_original_priority(self):
        """Keying on `ctx` would push a resumed request further back each time
        it returns, starving exactly the requests that have already paid most."""
        queue = RouterQueue(SortKey.SHORT_LENGTH)
        resumed = _req(0, prompt_len=100)
        resumed.add_tokens(0, 5000)  # a long partial rollout
        queue.push(resumed, t=0.0)
        queue.push(_req(1, prompt_len=200), t=0.0)
        assert [r.rid for r in queue.drain()] == [0, 1]

    def test_remove_reports_only_what_it_held(self):
        queue = RouterQueue()
        held, absent = _req(0), _req(1)
        queue.push(held, t=0.0)
        assert queue.remove([held, absent]) == [held]
        assert len(queue) == 0

    def test_remove_preserves_order_of_the_rest(self):
        queue = RouterQueue(SortKey.SHORT_LENGTH)
        reqs = [_req(i, prompt_len=100 * (i + 1)) for i in range(4)]
        for req in reqs:
            queue.push(req, t=0.0)
        queue.remove([reqs[1]])
        assert [r.rid for r in queue.drain()] == [0, 2, 3]

    def test_enqueue_records_the_wait_start(self):
        queue = RouterQueue()
        req = _req(0)
        queue.push(req, t=12.5)
        assert req.router_enqueue_time == 12.5


class TestDispatch:
    def test_it_places_what_it_can(self):
        instances = _instances(2)
        router = _router(instances)
        router.enqueue([_req(i) for i in range(4)], t=0.0)
        placed = router.dispatch(t=0.0)
        assert len(placed) == 4
        assert len(router) == 0
        assert sum(inst.n_active for inst in instances) == 4

    def test_balance_spreads_across_instances(self):
        instances = _instances(2)
        router = _router(instances)
        router.enqueue([_req(i) for i in range(4)], t=0.0)
        router.dispatch(t=0.0)
        assert [inst.n_active for inst in instances] == [2, 2]

    def test_a_refused_request_dwells_instead_of_being_lost(self):
        """The whole point of the queue: no rollback, no drop."""
        instances = _instances(1)
        router = _router(instances, gate=AdmissionGate(max_concurrent_seqs_per_instance=2))
        router.enqueue([_req(i) for i in range(5)], t=0.0)
        placed = router.dispatch(t=0.0)
        assert len(placed) == 2
        assert len(router) == 3

    def test_capacity_released_later_drains_the_queue(self):
        instances = _instances(1)
        router = _router(instances, gate=AdmissionGate(max_concurrent_seqs_per_instance=2))
        router.enqueue([_req(i) for i in range(4)], t=0.0)
        router.dispatch(t=0.0)
        instances[0].cancel(list(instances[0].waiting)[:1], keep_tokens=False)
        assert len(router.dispatch(t=1.0)) == 1

    def test_dispatch_stops_at_the_first_request_nothing_can_take(self):
        """Head-of-line, as SMG's peek-then-pop is. Skipping the head to place
        a later request would starve whatever needs the most room."""
        # `reject_if_kv_full` is off by default, so it is named here to give the
        # head of the queue something that refuses it.
        instances = _instances(1, kv_blocks=64, block_size=16, reject_if_kv_full=True)
        # `long_length` puts the big request at the head, so it is genuinely the
        # blocker rather than being sorted out of the way.
        router = _router(instances, sort_key=SortKey.LONG_LENGTH)
        # Fill most of the pool: admitting the big request would reserve
        # ceil((800 + 400) / 16) = 75 blocks against the 64 available, so it is
        # refused, while the small one would need only 51 and still fits. The
        # small one must not be allowed to jump the queue.
        instances[0].add_request(_req(9, prompt_len=800), 0.0)
        router.enqueue([_req(0, prompt_len=400), _req(1, prompt_len=16)], t=0.0)
        placed = router.dispatch(t=0.0)
        assert placed == []
        assert len(router) == 2

    def test_default_strategy_does_not_bypass_a_blocked_version(self):
        instances = _instances(1, kv_blocks=64, block_size=16, reject_if_kv_full=True)
        router = _router(instances)
        instances[0].add_request(_req(99, prompt_len=800), 0.0)
        router.enqueue(
            [
                _req(0, prompt_len=400, v_traj=0),
                _req(1, prompt_len=16, v_traj=1),
            ],
            t=0.0,
        )

        assert router.dispatch(t=0.0) == []
        assert router.queue_depths == {0: 1, 1: 1}

    def test_has_dispatchable_tracks_the_queue(self):
        router = _router(_instances(1))
        assert not router.has_dispatchable()
        router.enqueue([_req(0)], t=0.0)
        assert router.has_dispatchable()

    def test_dispatch_inside_a_speculative_event_is_refused(self):
        """The invariant the no-undo design rests on, asserted rather than assumed."""
        instances = _instances(1)
        router = _router(instances)
        router.enqueue([_req(0)], t=0.0)
        instances[0].add_request(_req(99), 0.0)
        instances[0].advance_one_event(version=0)  # leaves a snapshot open
        with pytest.raises(AssertionError, match="speculative"):
            router.dispatch(t=0.0)

    def test_committing_an_event_releases_the_guard(self):
        instances = _instances(1)
        router = _router(instances)
        instances[0].add_request(_req(99), 0.0)
        instances[0].advance_one_event(version=0)
        instances[0].commit_last_event()
        router.enqueue([_req(0)], t=0.0)
        assert len(router.dispatch(t=0.0)) == 1

    def test_nothing_is_placed_while_no_instance_is_awake(self):
        """A colocated fleet hands its GPUs to training by making every instance unroutable."""
        instances = _instances(2)
        awake: set[int] = set()
        router = Router(
            build_strategy("request_num_balance"),
            instances,
            routable=lambda instance_id: instance_id in awake,
        )
        router.enqueue([_req(i) for i in range(3)], t=0.0)
        assert router.dispatch(t=0.0) == []
        assert len(router) == 3
        awake.update({0, 1})
        assert len(router.dispatch(t=0.0)) == 3

    def test_only_the_routable_subset_receives_work(self):
        """A hybrid fleet keeps serving on the instances training does not share."""
        instances = _instances(2)
        router = Router(
            build_strategy("request_num_balance"),
            instances,
            routable=lambda instance_id: instance_id == 1,
        )
        router.enqueue([_req(i) for i in range(3)], t=0.0)
        placed = router.dispatch(t=0.0)
        assert {instance_id for _, instance_id in placed} == {1}
        assert instances[0].n_active == 0
        assert len(router) == 0


class TestStrategyHooks:
    def test_enqueue_shows_a_strategy_the_whole_group_once(self):
        """Admission is per group and placement per request, so a strategy keyed on the
        group needs this moment, the only one at which every member is known to be queued."""
        seen = []

        class Watcher:
            name = "watcher"

            def observe_enqueue(self, reqs):
                seen.append([r.rid for r in reqs])

            def select(self, req, candidates):
                return 0

        router = Router(Watcher(), _instances(1), routable=_all_routable)
        router.enqueue([_req(0), _req(1), _req(2)], t=0.0)
        assert seen == [[0, 1, 2]]

    def test_ranking_picks_within_the_configured_window(self):
        """`queue_window` bounds how many queued requests a ranking strategy may choose among."""
        offered = []

        class Picker:
            name = "picker"

            def rank_queued(self, window, now):
                offered.append(len(window))
                return window[-1]

            def select(self, req, candidates):
                return 0

        router = Router(Picker(), _instances(1), routable=_all_routable, queue_window=3)
        router.enqueue([_req(i) for i in range(10)], t=0.0)
        router.dispatch(t=0.0)
        assert max(offered) == 3


class _TierStub:
    """Stale versions enter only the highest TP tier, and a blocked version never stops a newer one."""

    name = "tier_stub"

    def __init__(self, reference_version: int) -> None:
        self.reference_version = reference_version

    def narrow_candidates(self, req, candidates, context):
        if req.v_traj < self.reference_version:
            return [i for i, view in enumerate(candidates) if view.tp == context.fleet_max_tp]
        if context.blocked_versions and context.fleet_min_tp < context.fleet_max_tp:
            return [i for i, view in enumerate(candidates) if view.tp == context.fleet_min_tp]
        return list(range(len(candidates)))

    def allow_version_bypass(self, req, context):
        return True

    def select(self, req, candidates):
        return min(range(len(candidates)), key=lambda i: candidates[i].n_active)


class TestNarrowedDispatch:
    @staticmethod
    def _heterogeneous_router(reference_version: int, cap: int) -> tuple[Router, list[PythonRolloutInstance]]:
        instances = [
            PythonRolloutInstance(LinearLPS(), token_budget=8192, kv_blocks=1000, instance_id=i, tp=tp)
            for i, tp in enumerate((1, 2))
        ]
        router = Router(
            _TierStub(reference_version),
            instances,
            routable=_all_routable,
            gate=AdmissionGate(max_concurrent_seqs_per_instance=cap),
        )
        return router, instances

    def test_blocked_version_layers_are_bypassed_one_by_one(self):
        router, instances = self._heterogeneous_router(reference_version=3, cap=2)
        oldest = [_req(rid, v_traj=0) for rid in range(3)]
        newer_stale = [_req(10 + rid, v_traj=1) for rid in range(2)]
        current = [_req(20 + rid, v_traj=3) for rid in range(3)]
        router.enqueue(oldest + newer_stale + current, t=0.0)

        placed = router.dispatch(t=0.0)

        assert len(placed) == 4
        assert all(req.v_traj == 0 for req in instances[1].waiting)
        assert all(req.v_traj == 3 for req in instances[0].waiting)
        assert router.queue_depths == {0: 1, 1: 2, 3: 1}
        assert all(inst.n_active <= 2 for inst in instances)

    def test_current_work_uses_high_tp_after_stale_queue_drains(self):
        router, instances = self._heterogeneous_router(reference_version=1, cap=3)
        stale = _req(0, v_traj=0)
        current = [_req(10 + rid, v_traj=1) for rid in range(4)]
        router.enqueue([stale, *current], t=0.0)

        router.dispatch(t=0.0)

        assert 0 not in router.queue_depths
        assert any(req.v_traj == 1 for req in instances[1].waiting)
        assert all(inst.n_active <= 3 for inst in instances)


class TestRerouteAccounting:
    def test_a_first_placement_is_not_a_reroute(self):
        router = _router(_instances(2))
        router.enqueue([_req(0)], t=0.0)
        router.dispatch(t=0.0)
        assert router.n_routed == 1
        assert router.n_reroutes == 0

    def test_a_second_placement_counts_as_a_reroute(self):
        instances = _instances(2)
        router = _router(instances)
        req = _req(0)
        router.enqueue([req], t=0.0)
        router.dispatch(t=0.0)
        first = req.instance_id
        instances[first].cancel([req], keep_tokens=True, requeue=False)
        router.enqueue([req], t=1.0)
        router.dispatch(t=1.0)
        assert router.n_reroutes == 1
        assert req.num_reroutes == 1

    def test_a_cross_instance_reroute_is_counted_separately(self):
        """The quantity the real run puts at 58.5%, so it must be measurable.

        Trajectory-sticky is on by default (see TestTrajectorySticky), which
        would pin this reroute right back to `origin` regardless of load, so
        this test -- specifically about the free-reroute balance path -- opts
        out of it.
        """
        instances = _instances(2)
        router = _router(instances, enable_trajectory_sticky=False)
        req = _req(0)
        router.enqueue([req], t=0.0)
        router.dispatch(t=0.0)
        origin = req.instance_id
        instances[origin].cancel([req], keep_tokens=True, requeue=False)
        # Load the origin so balance sends the request to the other instance.
        for filler in range(5):
            instances[origin].add_request(_req(100 + filler), 0.0)
        router.enqueue([req], t=1.0)
        router.dispatch(t=1.0)
        assert req.instance_id != origin
        assert router.n_cross_instance_reroutes == 1


class TestGroupSticky:
    def test_siblings_follow_the_first_placement(self):
        instances = _instances(2)
        router = _router(instances, enable_group_sticky=True)
        router.enqueue([_req(i, group_id=7) for i in range(4)], t=0.0)
        router.dispatch(t=0.0)
        assert len({inst.n_active for inst in instances}) == 2  # all on one
        assert max(inst.n_active for inst in instances) == 4

    def test_disabled_by_default_so_groups_scatter(self):
        """The matched run sets enable_group_sticky=False and scatters all 160
        groups 4/4, so scattering is the faithful default."""
        instances = _instances(2)
        router = _router(instances)
        router.enqueue([_req(i, group_id=7) for i in range(4)], t=0.0)
        router.dispatch(t=0.0)
        assert [inst.n_active for inst in instances] == [2, 2]

    def test_the_pin_is_soft_when_its_instance_cannot_help(self):
        """A hard pin would dwell a request behind one busy instance while
        others idle. SMG falls through instead."""
        instances = _instances(2)
        router = _router(
            instances,
            gate=AdmissionGate(max_concurrent_seqs_per_instance=2),
            enable_group_sticky=True,
        )
        router.enqueue([_req(i, group_id=7) for i in range(4)], t=0.0)
        router.dispatch(t=0.0)
        assert [inst.n_active for inst in instances] == [2, 2]

    def test_releasing_a_pin_frees_the_group(self):
        """A held pin would let a repeating workload be routed by a group that
        no longer exists."""
        instances = _instances(2)
        router = _router(instances, enable_group_sticky=True)
        router.enqueue([_req(0, group_id=7)], t=0.0)
        router.dispatch(t=0.0)
        assert 7 in router._group_pin
        router.release_group_pins({7})
        assert 7 not in router._group_pin

    def test_a_held_pin_keeps_sending_siblings_to_one_instance(self):
        """The contrast case: without the release the group stays welded on."""
        instances = _instances(2)
        router = _router(instances, enable_group_sticky=True)
        for rid in range(3):
            router.enqueue([_req(rid, group_id=7)], t=float(rid))
            router.dispatch(t=float(rid))
        assert sorted(inst.n_active for inst in instances) == [0, 3]


class TestTrajectorySticky:
    """An optional pin: a resumed request returns to the instance it was on.

    Off by default. Placement is the strategy's decision, and a blanket pin
    overrides what a cache-aware strategy would choose, so leaving it on makes
    every arm measure the same behaviour. The flag exists for deployments that
    genuinely refuse to migrate a resumed trajectory. `req.instance_id` already
    survives an abort (`instance.py::_release` never touches it), so the prior
    instance is available without new state whenever the pin is enabled.
    """

    def test_default_is_disabled(self):
        router = _router(_instances(2))
        assert router.enable_trajectory_sticky is False

    def test_resumed_request_returns_to_its_prior_instance(self):
        instances = _instances(2)
        router = _router(instances, enable_trajectory_sticky=True)
        req = _req(0)
        router.enqueue([req], t=0.0)
        router.dispatch(t=0.0)
        origin = req.instance_id
        instances[origin].cancel([req], keep_tokens=True, requeue=False)
        # Load the origin so a load-balancing strategy, left unchecked, would
        # send this request to the other instance instead.
        for filler in range(5):
            instances[origin].add_request(_req(100 + filler), 0.0)
        router.enqueue([req], t=1.0)
        router.dispatch(t=1.0)
        assert req.instance_id == origin

    def test_disabled_falls_back_to_free_reroute(self):
        instances = _instances(2)
        router = _router(instances, enable_trajectory_sticky=False)
        req = _req(0)
        router.enqueue([req], t=0.0)
        router.dispatch(t=0.0)
        origin = req.instance_id
        instances[origin].cancel([req], keep_tokens=True, requeue=False)
        for filler in range(5):
            instances[origin].add_request(_req(100 + filler), 0.0)
        router.enqueue([req], t=1.0)
        router.dispatch(t=1.0)
        assert req.instance_id != origin

    def test_the_pin_is_soft_when_the_prior_instance_cannot_help(self):
        """A hard pin would strand a resumed request forever once its prior
        instance fills up. SMG's own group pin falls through the same way."""
        instances = _instances(2)
        router = _router(
            instances,
            gate=AdmissionGate(max_concurrent_seqs_per_instance=1),
            enable_trajectory_sticky=True,
        )
        req = _req(0)
        router.enqueue([req], t=0.0)
        router.dispatch(t=0.0)
        origin = req.instance_id
        instances[origin].cancel([req], keep_tokens=True, requeue=False)
        # Fill the origin to its cap so it can no longer take the resume.
        instances[origin].add_request(_req(100), 0.0)
        router.enqueue([req], t=1.0)
        router.dispatch(t=1.0)
        assert req.instance_id != origin

    def test_first_placement_is_unaffected(self):
        """A request with no prior instance has nothing to stick to, so the
        very first placement is ordinary balance routing either way."""
        instances = _instances(2)
        router = _router(instances)
        router.enqueue([_req(i) for i in range(4)], t=0.0)
        router.dispatch(t=0.0)
        assert [inst.n_active for inst in instances] == [2, 2]

    def test_an_explicit_scheduler_pin_outranks_sticky(self):
        """A pin the scheduler wrote is a decision that already priced the
        move, so sticky must not send the request back to where it last ran.
        The strategy still consumes the pin on the attempt that follows."""
        instances = _instances(2)
        router = _router(instances, strategy="session_pinned", enable_trajectory_sticky=True)
        req = _req(0)
        router.strategy.set_pin(req.rid, 0)
        router.enqueue([req], t=0.0)
        router.dispatch(t=0.0)
        assert req.instance_id == 0
        instances[0].cancel([req], keep_tokens=True, requeue=False)
        router.strategy.set_pin(req.rid, 1)
        router.enqueue([req], t=1.0)
        router.dispatch(t=1.0)
        assert req.instance_id == 1


class TestPreemptLoopback:
    def test_it_is_off_by_default(self):
        """Without a threshold every preemption stays local, as vLLM's does."""
        instances = _instances(1)
        router = _router(instances)
        for i in range(10):
            instances[0].add_request(_req(i), 0.0)
        assert router.reclaim_preempted(t=0.0) == []

    def test_below_the_threshold_nothing_is_reclaimed(self):
        instances = _instances(1)
        router = _router(instances, max_waiting_after_preempt=100)
        for i in range(10):
            instances[0].add_request(_req(i), 0.0)
        assert router.reclaim_preempted(t=0.0) == []

    def test_overflow_returns_to_the_router(self):
        instances = _instances(1)
        router = _router(instances, max_waiting_after_preempt=2)
        for i in range(5):
            req = _req(i)
            instances[0].add_request(req, 0.0)
            req.num_preemptions = 1  # these were preempted, not fresh
        reclaimed = router.reclaim_preempted(t=0.0)
        assert len(reclaimed) == 3
        assert len(instances[0].waiting) == 2
        assert len(router) == 3

    @pytest.mark.parametrize("backend", BACKENDS_BUILT)
    def test_overflow_is_reclaimed_from_either_backend(self, backend):
        """The overflow read goes through the backend protocol, which declares
        `waiting` a sequence. Reaching for the Python engine's queue methods
        instead raises `AttributeError` on a C++ fleet, and nothing but an
        overflow reaches that read."""
        inst, request_class = _backend_instance(backend)
        for rid in range(5):
            req = request_class(rid=rid, prompt_len=100, target_len=50, v_traj=0)
            assert inst.add_request(req, 0.0)
            req.num_preemptions = 1  # these were preempted, not fresh
        router = Router(
            build_strategy("request_num_balance"),
            [inst],
            routable=_all_routable,
            max_waiting_after_preempt=2,
        )

        reclaimed = router.reclaim_preempted(t=1.0)

        assert [r.rid for r in reclaimed] == [4, 3, 2], "the newest waiters go back"
        assert [r.rid for r in inst.waiting] == [0, 1]
        assert len(router) == 3

    def test_waiting_at_the_threshold_loops_back_the_new_victim(self):
        instances = _instances(1)
        router = _router(instances, max_waiting_after_preempt=1)
        local = _req(0)
        assert instances[0].add_request(local, 0.0)
        victim = _req(1)
        assert instances[0].add_request(victim, 0.0)
        victim.num_preemptions = 1

        reclaimed = router.reclaim_preempted(t=1.0)

        assert reclaimed == [victim]
        assert list(instances[0].waiting) == [local]
        assert router.queue_len == 1

    def test_preempt_waiting_gate_does_not_block_fresh_admission(self):
        instances = _instances(1)
        router = _router(
            instances,
            gate=AdmissionGate(reject_preempted_on_waiting=True),
        )
        assert instances[0].add_request(_req(0), 0.0)
        fresh = _req(1)
        router.enqueue([fresh], t=1.0)

        assert router.dispatch(t=1.0) == [(fresh, 0)]

    def test_preempt_waiting_gate_keeps_the_victim_in_the_router(self):
        instances = _instances(1)
        router = _router(
            instances,
            gate=AdmissionGate(reject_preempted_on_waiting=True),
            max_waiting_after_preempt=1,
        )
        assert instances[0].add_request(_req(0), 0.0)
        victim = _req(1)
        assert instances[0].add_request(victim, 0.0)
        victim.num_preemptions = 1
        assert router.reclaim_preempted(t=1.0) == [victim]

        assert router.dispatch(t=1.0) == []
        assert router.queue.peek() is victim

    def test_the_loopback_is_recorded_by_rid_not_by_object_identity(self):
        """`_preempt_loopbacks` must hold `req.rid`, a plain pickled int, not `id(req)`, a
        process-local memory address with no defined relationship across a pickle round
        trip. This stands in for that round trip: a new `Request` object carrying the
        victim's `rid` is what unpickling into a fresh process would hand back, a
        different Python object with the same logical identity. The router must still
        recognise it as the loopback it is, by `rid`, not lose that status because its
        `id()` changed."""
        instances = _instances(1)
        router = _router(
            instances,
            gate=AdmissionGate(reject_preempted_on_waiting=True),
            max_waiting_after_preempt=1,
        )
        assert instances[0].add_request(_req(0), 0.0)
        victim = _req(1)
        assert instances[0].add_request(victim, 0.0)
        victim.num_preemptions = 1
        assert router.reclaim_preempted(t=1.0) == [victim]

        assert victim.rid in router._preempt_loopbacks, "The loopback was not recorded by rid."
        assert id(victim) not in router._preempt_loopbacks, (
            "The set holds an object id, which a pickle round trip cannot preserve."
        )

        reborn = _req(victim.rid)
        assert reborn is not victim and reborn.rid == victim.rid, (
            "The stand-in must be a distinct object carrying the victim's rid, as unpickling would produce."
        )
        assert id(reborn) != id(victim), "The stand-in coincidentally shares the victim's id, so this proves nothing."

        # Swap the queued object for the stand-in without touching `_preempt_loopbacks`,
        # which is what a fresh process's unpickle does: the rid survives, the object does not.
        assert router.queue.remove([victim]) == [victim]
        router.enqueue([reborn], t=1.0)

        assert router.dispatch(t=1.0) == [], (
            "The stand-in was placed despite carrying a reclaimed rid, so the loopback status was lost."
        )
        assert router.queue.peek() is reborn

    def test_only_preempted_requests_are_taken(self):
        """A fresh admission has not been preempted, so it is not overflow."""
        instances = _instances(1)
        router = _router(instances, max_waiting_after_preempt=1)
        for i in range(4):
            instances[0].add_request(_req(i), 0.0)
        assert router.reclaim_preempted(t=0.0) == []

    def test_a_mid_prefill_request_is_never_taken(self):
        """It holds blocks without decoding, so moving it throws away prefill
        the instance has already paid for."""
        instances = _instances(1)
        router = _router(instances, max_waiting_after_preempt=1)
        for i in range(4):
            req = _req(i)
            instances[0].add_request(req, 0.0)
            req.num_preemptions = 1
            req.prefilled = 50  # mid-prefill
        assert router.reclaim_preempted(t=0.0) == []

    def test_a_reclaimed_request_keeps_its_generated_tokens(self):
        instances = _instances(1)
        router = _router(instances, max_waiting_after_preempt=0)
        req = _req(0)
        instances[0].add_request(req, 0.0)
        req.num_preemptions = 1
        req.add_tokens(0, 300)
        router.reclaim_preempted(t=0.0)
        assert req.generated == 300
        assert req.instance_id == 0  # the hint survives, for reroute accounting


class TestDecisionTraceForwarding:
    def test_on_placed_receives_none_for_a_strategy_without_the_hook(self):
        router = _router(_instances(1))
        req = _req(1)
        router.enqueue([req], t=0.0)
        received = []
        router.dispatch(t=0.0, on_placed=lambda r, i, trace: received.append(trace))
        assert received == [None]

    def test_on_placed_receives_the_strategy_s_trace(self):
        class _TracingStrategy:
            name = "tracing"

            def select(self, req, candidates):
                self.last_decision = {"branch": "scored", "chosen_instance_id": 0}
                return 0

        router = Router(_TracingStrategy(), _instances(1), routable=_all_routable)
        req = _req(1)
        router.enqueue([req], t=0.0)
        received = []
        router.dispatch(t=0.0, on_placed=lambda r, i, trace: received.append(trace))
        assert received == [{"branch": "scored", "chosen_instance_id": 0}]

    def test_the_trace_is_not_reported_when_the_instance_rejects_the_placement(self):
        class _TracingStrategy:
            name = "tracing"

            def select(self, req, candidates):
                self.last_decision = {"branch": "scored", "chosen_instance_id": 0}
                return 0

        # A real instance, with `add_request` monkeypatched to refuse: there is
        # no `kv_blocks` value that makes a real instance return False rather
        # than raise (0 blocks raises "can never be admitted"; a few blocks
        # still admit a 100-token request), so this is the direct way to
        # exercise the rejection branch.
        full_instance = _instances(1)[0]
        full_instance.add_request = lambda req, t: False
        router = Router(_TracingStrategy(), [full_instance], routable=_all_routable)
        req = _req(1)
        router.enqueue([req], t=0.0)
        received = []
        refused = []
        placed = router.dispatch(
            t=0.0,
            on_placed=lambda r, i, trace: received.append(trace),
            on_decision_refused=lambda r, trace: refused.append(trace),
        )
        assert placed == []
        assert received == []
        assert refused == []
        assert router._last_decision_trace is None

    def test_on_decision_refused_fires_when_the_strategy_refuses_every_candidate(self):
        class _AlwaysRefusingStrategy:
            name = "refusing"

            def select(self, req, candidates):
                self.last_decision = {"branch": "no_score_fallback", "chosen_instance_id": None}
                return None

        router = Router(_AlwaysRefusingStrategy(), _instances(1), routable=_all_routable)
        req = _req(1)
        router.enqueue([req], t=0.0)
        refused = []
        placed = router.dispatch(
            t=0.0,
            on_placed=lambda r, i, trace: (_ for _ in ()).throw(AssertionError("on_placed must not fire")),
            on_decision_refused=lambda r, trace: refused.append(trace),
        )
        assert placed == []
        assert refused == [{"branch": "no_score_fallback", "chosen_instance_id": None}]

    def test_on_decision_refused_does_not_fire_when_no_trace_was_built(self):
        # A gate-driven zero-candidate case: `_candidates` comes back empty,
        # so `select` never runs and no trace is ever built to report.
        router = _router(_instances(1), gate=AdmissionGate(max_concurrent_seqs_per_instance=1))
        req1, req2 = _req(1), _req(2)
        router.enqueue([req1, req2], t=0.0)
        router.dispatch(t=0.0)  # places req1, fills the one slot
        refused = []
        router.dispatch(t=0.0, on_decision_refused=lambda r, trace: refused.append(trace))
        assert refused == []
