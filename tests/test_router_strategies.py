"""Routing strategies and the admission gate, tested on synthetic views.

A strategy is pure selection over `InstanceView`, so none of this needs an
engine. That is the point of the split: a selection rule is checkable without
building a simulation around it.
"""

from __future__ import annotations

import pytest

from srl.component.rollout.engine import InstanceView, Request
from srl.component.rollout.router import (
    STRATEGY_REGISTRY,
    AdmissionGate,
    build_strategy,
    register_strategy,
)
from srl.component.rollout.router.strategy import pop_decision_trace
from srl.component.rollout.router.strategies.cache_aware_v1 import CacheAwareV1

pytestmark = pytest.mark.core


def _view(
    instance_id: int,
    n_running: int = 0,
    n_waiting: int = 0,
    free_blocks: int = 0,
    committed_blocks: int = 0,
    hit: int = 0,
    delta: float = 0.0,
) -> InstanceView:
    return InstanceView(
        instance_id=instance_id,
        n_waiting=n_waiting,
        n_running=n_running,
        kv_utilization=0.0,
        total_ctx=0,
        free_blocks=free_blocks,
        committed_blocks=committed_blocks,
        prefix_hit_tokens=lambda req, v=hit: v,
        step_time_delta=lambda req, v=delta: v,
    )


def _req(rid: int = 0, prompt_len: int = 100, group_id: int = 0) -> Request:
    return Request(rid=rid, prompt_len=prompt_len, target_len=50, v_traj=0, group_id=group_id)


class TestPopDecisionTrace:
    def test_a_strategy_with_no_hook_returns_none(self):
        strategy = build_strategy("request_num_balance")
        assert pop_decision_trace(strategy) is None

    def test_it_pops_the_trace_so_a_second_call_returns_none(self):
        class _Fixture:
            name = "fixture"

            def __init__(self):
                self.last_decision = {"branch": "scored"}

            def select(self, req, candidates):
                return 0

        strategy = _Fixture()
        assert pop_decision_trace(strategy) == {"branch": "scored"}
        assert pop_decision_trace(strategy) is None


class TestRegistry:
    def test_every_built_in_strategy_is_registered(self):
        assert set(STRATEGY_REGISTRY) == {
            "placement_probe",
            "request_num_balance",
            "round_robin",
            "random",
            "kv_cache_aware",
            "prefix_aware",
            "cache_aware_v1",
            "throughput_balance",
            "length_aware",
            "inventory_deadline",
            "tier_threshold",
            "slack_lane",
            "length_lane",
            "session_pinned",
        }

    def test_an_unknown_name_lists_the_known_ones(self):
        with pytest.raises(KeyError, match="request_num_balance"):
            build_strategy("nonexistent")

    def test_a_duplicate_name_is_refused(self):
        """Two strategies sharing a name would silently shadow each other."""
        with pytest.raises(ValueError, match="already registered"):

            @register_strategy("request_num_balance")
            class _Clash:
                pass


class TestRequestNumBalance:
    def test_fewest_active_wins(self):
        strategy = build_strategy("request_num_balance")
        views = [_view(0, n_running=5), _view(1, n_running=2), _view(2, n_running=9)]
        assert strategy.select(_req(), views) == 1

    def test_waiting_counts_towards_active(self):
        strategy = build_strategy("request_num_balance")
        views = [_view(0, n_running=2, n_waiting=8), _view(1, n_running=4, n_waiting=0)]
        assert strategy.select(_req(), views) == 1

    def test_a_tie_takes_the_lowest_index(self):
        """Determinism: a run must not depend on dict or set ordering."""
        strategy = build_strategy("request_num_balance")
        views = [_view(0, n_running=3), _view(1, n_running=3), _view(2, n_running=3)]
        assert strategy.select(_req(), views) == 0

    def test_a_single_candidate_is_chosen(self):
        strategy = build_strategy("request_num_balance")
        assert strategy.select(_req(), [_view(0, n_running=99)]) == 0


class TestRoundRobin:
    def test_it_cycles(self):
        strategy = build_strategy("round_robin")
        views = [_view(0), _view(1), _view(2)]
        assert [strategy.select(_req(), views) for _ in range(7)] == [0, 1, 2, 0, 1, 2, 0]

    def test_the_counter_survives_a_changing_candidate_set(self):
        """The cycle shifts rather than restarting, as SMG's does."""
        strategy = build_strategy("round_robin")
        three = [_view(0), _view(1), _view(2)]
        assert strategy.select(_req(), three) == 0
        assert strategy.select(_req(), [_view(0), _view(1)]) == 1
        assert strategy.select(_req(), three) == 2


class TestRandom:
    def test_it_is_reproducible_from_its_seed(self):
        picks = [
            [build_strategy("random", seed=7).select(_req(), [_view(i) for i in range(4)])]
            for _ in range(3)
        ]
        assert picks[0] == picks[1] == picks[2]

    def test_it_stays_in_range(self):
        strategy = build_strategy("random", seed=1)
        views = [_view(i) for i in range(3)]
        assert all(0 <= strategy.select(_req(), views) < 3 for _ in range(50))


class TestKvCacheAware:
    def test_most_free_blocks_wins(self):
        strategy = build_strategy("kv_cache_aware")
        views = [_view(0, free_blocks=100), _view(1, free_blocks=900), _view(2, free_blocks=50)]
        assert strategy.select(_req(), views) == 1

    def test_it_ignores_request_count(self):
        """The resource that binds is blocks, not request count."""
        strategy = build_strategy("kv_cache_aware")
        views = [_view(0, n_running=1, free_blocks=10), _view(1, n_running=50, free_blocks=800)]
        assert strategy.select(_req(), views) == 1

    def test_committed_but_unallocated_context_still_counts(self):
        """Regression: queued requests hold no blocks yet, so two instances
        with very different commitments report identical `free_blocks`. Reading
        that alone made `max` always return index 0 and piled a whole batch
        onto one instance while the other sat empty."""
        strategy = build_strategy("kv_cache_aware")
        views = [
            _view(0, n_waiting=100, free_blocks=100_000, committed_blocks=9_000),
            _view(1, free_blocks=100_000, committed_blocks=0),
        ]
        assert strategy.select(_req(), views) == 1


class TestPrefixAware:
    def test_the_best_hit_wins_when_balanced(self):
        strategy = build_strategy("prefix_aware", cache_threshold=0.3)
        req = _req(prompt_len=100)
        views = [_view(0, hit=0), _view(1, hit=80)]
        assert strategy.select(req, views) == 1

    def test_a_hit_below_the_threshold_falls_back_to_balance(self):
        strategy = build_strategy("prefix_aware", cache_threshold=0.5)
        req = _req(prompt_len=100)
        # 20% hit on a loaded instance is not worth the imbalance.
        views = [_view(0, n_running=1, hit=0), _view(1, n_running=9, hit=20)]
        assert strategy.select(req, views) == 0

    def test_imbalance_overrides_affinity(self):
        """Both limbs must trip: a big absolute gap AND a big ratio."""
        strategy = build_strategy(
            "prefix_aware",
            cache_threshold=0.1,
            balance_abs_threshold=64,
            balance_rel_threshold=1.5,
        )
        req = _req(prompt_len=100)
        views = [_view(0, n_running=10, hit=0), _view(1, n_running=500, hit=100)]
        assert strategy.select(req, views) == 0

    def test_a_large_ratio_with_a_small_gap_is_not_imbalance(self):
        """2 vs 4 requests is a 2x ratio and means nothing."""
        strategy = build_strategy(
            "prefix_aware",
            cache_threshold=0.1,
            balance_abs_threshold=64,
            balance_rel_threshold=1.5,
        )
        req = _req(prompt_len=100)
        views = [_view(0, n_running=2, hit=0), _view(1, n_running=4, hit=100)]
        assert strategy.select(req, views) == 1


def _v1_view(
    instance_id: int,
    n_running: int = 0,
    n_waiting: int = 0,
    kv_utilization: float = 0.0,
    committed_blocks: int = 0,
    kv_blocks: int = 1000,
    block_size: int = 16,
    hit: int = 0,
) -> InstanceView:
    return InstanceView(
        instance_id=instance_id,
        n_waiting=n_waiting,
        n_running=n_running,
        kv_utilization=kv_utilization,
        total_ctx=0,
        free_blocks=kv_blocks - committed_blocks,
        committed_blocks=committed_blocks,
        prefix_hit_tokens=lambda req, v=hit: v,
        step_time_delta=lambda req: 0.0,
        kv_blocks=kv_blocks,
        block_size=block_size,
    )


class TestCacheAwareV1:
    def test_balanced_picks_the_candidate_with_more_matched_blocks(self):
        strategy = CacheAwareV1()
        req = _req(prompt_len=100)
        views = [_v1_view(0, hit=0), _v1_view(1, hit=32)]
        assert strategy.select(req, views) == 1

    def test_a_request_count_imbalance_overrides_matching(self):
        strategy = CacheAwareV1(balance_abs_threshold=16, balance_rel_threshold=1.5)
        req = _req(prompt_len=100)
        views = [_v1_view(0, n_running=0, hit=0), _v1_view(1, n_running=20, hit=1600)]
        assert strategy.select(req, views) == 0

    def test_a_kv_usage_spread_overrides_matching(self):
        strategy = CacheAwareV1(balance_token_usage_threshold=0.75)
        req = _req(prompt_len=100)
        views = [
            _v1_view(0, kv_utilization=0.1, hit=0),
            _v1_view(1, kv_utilization=0.9, hit=1600),
        ]
        assert strategy.select(req, views) == 0

    def test_no_candidate_matches_anything_falls_back_to_least_loaded(self):
        strategy = CacheAwareV1()
        req = _req(prompt_len=100)
        views = [_v1_view(0, n_running=2, hit=0), _v1_view(1, n_running=5, hit=0)]
        assert strategy.select(req, views) == 0

    def test_a_queued_candidate_is_skipped_for_the_next_best_match(self):
        strategy = CacheAwareV1()
        req = _req(prompt_len=100)
        views = [_v1_view(0, n_waiting=1, hit=32), _v1_view(1, n_waiting=0, hit=16)]
        assert strategy.select(req, views) == 1

    def test_a_candidate_that_would_overflow_its_kv_capacity_is_skipped(self):
        strategy = CacheAwareV1(kv_capacity_threshold=1.0)
        req = _req(prompt_len=1000)
        views = [
            # 10 matched blocks (160 tokens) still leaves 840 tokens to
            # prefill, which overflows this candidate's 800-token capacity.
            _v1_view(0, kv_blocks=50, block_size=16, hit=160),
            _v1_view(1, kv_blocks=1000, block_size=16, hit=0),
        ]
        assert strategy.select(req, views) == 1

    def test_no_trace_by_default(self):
        """The compute this plan adds is paid only by a run that asks for it."""
        strategy = CacheAwareV1()
        req = _req(prompt_len=100)
        strategy.select(req, [_v1_view(0, hit=0), _v1_view(1, hit=32)])
        assert strategy.last_decision is None

    def test_imbalanced_branch_is_traced_even_though_it_never_scored(self):
        strategy = CacheAwareV1(
            balance_abs_threshold=16, balance_rel_threshold=1.5, record_decision_trace=True
        )
        req = _req(prompt_len=100)
        req.instance_id = 1
        views = [_v1_view(0, n_running=0, hit=0), _v1_view(1, n_running=20, hit=1600)]
        assert strategy.select(req, views) == 0
        trace = strategy.last_decision
        assert trace["branch"] == "imbalanced"
        assert trace["is_imbalanced"] is True
        assert trace["imbalance_reason"] == "load_spread"
        assert trace["chosen_instance_id"] == 0
        assert trace["previous_instance_id"] == 1
        # The branch never looked at matched tokens, but the trace still
        # reports instance 1 (1600 tokens) as the best-hit candidate: that
        # is the whole point of this diagnostic.
        assert trace["best_hit_instance_id"] == 1
        assert trace["best_hit_tokens"] == 1600
        assert trace["chosen_matched_tokens"] == 0
        assert {c["instance_id"] for c in trace["candidates"]} == {0, 1}

    def test_scored_branch_is_traced(self):
        strategy = CacheAwareV1(record_decision_trace=True)
        req = _req(prompt_len=100)
        views = [_v1_view(0, hit=0), _v1_view(1, hit=32)]
        assert strategy.select(req, views) == 1
        trace = strategy.last_decision
        assert trace["branch"] == "scored"
        assert trace["is_imbalanced"] is False
        assert trace["imbalance_reason"] is None
        assert trace["chosen_instance_id"] == 1
        assert trace["best_hit_instance_id"] == 1
        assert trace["best_hit_tokens"] == 32
        assert trace["chosen_matched_tokens"] == 32

    def test_gated_fallback_branch_is_traced(self):
        strategy = CacheAwareV1(kv_capacity_threshold=1.0, record_decision_trace=True)
        req = _req(prompt_len=1000)
        views = [
            _v1_view(0, kv_blocks=50, block_size=16, hit=160),
            _v1_view(1, kv_blocks=1000, block_size=16, hit=0),
        ]
        assert strategy.select(req, views) == 1
        trace = strategy.last_decision
        assert trace["branch"] == "scored_gated_fallback"
        assert trace["chosen_instance_id"] == 1
        assert trace["best_hit_instance_id"] == 0
        assert trace["best_hit_tokens"] == 160
        assert trace["chosen_matched_tokens"] == 0

    def test_no_score_fallback_branch_is_traced(self):
        strategy = CacheAwareV1(record_decision_trace=True)
        req = _req(prompt_len=100)
        views = [_v1_view(0, n_running=2, hit=0), _v1_view(1, n_running=5, hit=0)]
        assert strategy.select(req, views) == 0
        trace = strategy.last_decision
        assert trace["branch"] == "no_score_fallback"
        assert trace["chosen_instance_id"] == 0
        assert trace["best_hit_tokens"] == 0


class TestThroughputBalance:
    def test_the_cheapest_marginal_step_wins(self):
        strategy = build_strategy("throughput_balance")
        views = [_view(0, delta=0.05), _view(1, delta=0.01), _view(2, delta=0.30)]
        assert strategy.select(_req(), views) == 1


class TestAdmissionGate:
    def test_it_admits_by_default(self):
        assert AdmissionGate().reject_reason(_view(0, n_running=10_000)) is None

    def test_the_count_cap_rejects_a_full_instance(self):
        gate = AdmissionGate(max_concurrent_seqs_per_instance=4)
        assert gate.reject_reason(_view(0, n_running=4)) == "count_cap"
        assert gate.reject_reason(_view(0, n_running=3)) is None

    def test_a_zero_cap_disables_the_limb(self):
        gate = AdmissionGate(max_concurrent_seqs_per_instance=0)
        assert gate.reject_reason(_view(0, n_running=10_000)) is None

    def test_reject_on_waiting_is_opt_in(self):
        busy = _view(0, n_waiting=1)
        assert AdmissionGate().reject_reason(busy) is None
        assert AdmissionGate(reject_on_waiting=True).reject_reason(busy) == "waiting_queue"

    def test_preempt_waiting_gate_does_not_reject_fresh_work(self):
        busy = _view(0, n_waiting=1)
        gate = AdmissionGate(reject_preempted_on_waiting=True)

        assert gate.reject_reason(busy) is None
        assert (
            gate.reject_reason(busy, is_preempt_loopback=True)
            == "waiting_queue"
        )


class TestSessionPinnedStrategy:
    """The strategy never chooses: it only honours pins the session scheduler
    wrote, and leaves everything else queued."""

    def test_the_runs_first_placement_needs_no_pin(self):
        """A run starts with an empty fleet and nothing for the scheduler to
        honour, so the first request is admitted directly, as in the original."""
        strategy = build_strategy("session_pinned")
        assert strategy.pick_queued([_req(rid=1)], [_view(0)]) is not None
        assert strategy.narrow_candidates(_req(rid=1), [_view(0), _view(1)], None) == [0, 1]

    def test_an_unpinned_request_is_left_queued_after_the_first_placement(self):
        strategy = build_strategy("session_pinned")
        strategy.select(_req(rid=9), [_view(0)])
        assert strategy.narrow_candidates(_req(rid=1), [_view(0), _view(1)], None) == []

    def test_a_pinned_request_is_confined_to_its_target(self):
        strategy = build_strategy("session_pinned")
        strategy.set_pin(1, 1)
        assert strategy.narrow_candidates(_req(rid=1), [_view(0), _view(1)], None) == [1]

    def test_the_pin_lasts_exactly_one_attempt(self):
        strategy = build_strategy("session_pinned")
        strategy.select(_req(rid=9), [_view(0)])
        strategy.set_pin(1, 1)
        assert strategy.narrow_candidates(_req(rid=1), [_view(1)], None) == [0]
        assert strategy.narrow_candidates(_req(rid=1), [_view(1)], None) == []

    def test_a_pin_whose_target_is_gone_is_dropped(self):
        """A slot can stop being a candidate (dynamic parallel) or a placement
        can fail. Either way the pin must not survive to a later attempt."""
        strategy = build_strategy("session_pinned")
        strategy.select(_req(rid=9), [_view(0)])
        strategy.set_pin(1, 7)
        assert strategy.narrow_candidates(_req(rid=1), [_view(0)], None) == []
        assert strategy.narrow_candidates(_req(rid=1), [_view(7)], None) == []

    def test_select_takes_the_only_candidate(self):
        strategy = build_strategy("session_pinned")
        assert strategy.select(_req(rid=1), [_view(1)]) == 0
        assert strategy.select(_req(rid=1), []) is None

    def test_pick_queued_skips_an_unpinned_head(self):
        """Dispatch only inspects the heap head of a version layer. Without
        this hook an unpinned head would block every pinned request behind it
        for the rest of the run."""
        strategy = build_strategy("session_pinned")
        strategy.select(_req(rid=9), [_view(0)])
        head, pinned = _req(rid=1), _req(rid=2)
        strategy.set_pin(2, 1)
        assert strategy.pick_queued([head, pinned], [_view(0), _view(1)]) is pinned

    def test_pick_queued_returns_none_when_no_pin_is_live(self):
        strategy = build_strategy("session_pinned")
        strategy.select(_req(rid=9), [_view(0)])
        strategy.set_pin(1, 9)
        assert strategy.pick_queued([_req(rid=1)], [_view(0)]) is None

    def test_validate_gate_rejects_every_cap(self):
        strategy = build_strategy("session_pinned")
        strategy.validate_gate(AdmissionGate())
        for gate in (
            AdmissionGate(max_concurrent_seqs_per_instance=4),
            AdmissionGate(reject_on_waiting=True),
            AdmissionGate(reject_preempted_on_waiting=True),
        ):
            with pytest.raises(ValueError, match="requires every AdmissionGate cap disabled"):
                strategy.validate_gate(gate)

    def test_a_blocked_version_does_not_stop_the_pass(self):
        """Versions are bookkeeping, not priority: a head that cannot be placed
        must not hold back a pinned request in another layer."""
        strategy = build_strategy("session_pinned")
        assert strategy.allow_version_bypass(None, None) is True
        assert strategy.allow_version_bypass(_req(rid=1), None) is True


class TestPlacementProbe:
    def test_it_picks_what_request_num_balance_picks(self):
        probe = build_strategy("placement_probe")
        views = [_view(0, n_running=5), _view(1, n_running=2), _view(2, n_running=9)]
        assert probe.select(_req(), views) == build_strategy("request_num_balance").select(_req(), views)

    def test_it_counts_placements_and_candidate_sets(self):
        probe = build_strategy("placement_probe")
        probe.select(_req(), [_view(0), _view(1)])
        probe.select(_req(), [_view(0)])
        stats = probe.stats()
        assert stats["placements"] == 2
        assert stats["multi_candidate"] == 1
        assert stats["candidate_histogram"] == {2: 1, 1: 1}

    def test_a_publish_resets_the_cycle_counter(self):
        probe = build_strategy("placement_probe")
        probe.select(_req(), [_view(0)])
        probe.select(_req(), [_view(0)])
        probe.observe_train_cycle(1, 10.0)
        probe.select(_req(), [_view(0)])
        stats = probe.stats()
        assert stats["publishes"] == 1
        # The key is the 1-based index of the placement within its cycle, so the two
        # placements before the publish are the 1st and 2nd, and the one after it is a 1st again.
        assert stats["placements_since_publish_histogram"] == {1: 2, 2: 1}
        assert stats["max_placements_in_one_cycle"] == 2

    def test_it_records_what_the_candidates_would_hit(self):
        probe = build_strategy("placement_probe")
        probe.select(_req(), [_view(0, hit=0), _view(1, hit=64)])
        probe.select(_req(), [_view(0, hit=0)])
        hits = probe.hit_stats()
        assert hits["placements"] == 2
        assert hits["placements_with_zero_best_hit"] == 1
        assert hits["best_hit_tokens_total"] == 64

    def test_its_trace_is_foldable(self):
        """`_fold_route_decision` raises on an unknown branch, so the probe's trace must name one."""
        probe = build_strategy("placement_probe")
        probe.select(_req(), [_view(0), _view(1)])
        trace = pop_decision_trace(probe)
        assert trace["branch"] == "no_score_fallback"
        assert trace["best_hit_tokens"] == 0
        assert trace["chosen_matched_tokens"] == 0
