"""`RouteDecisionStats`: a routing strategy's opt-in per-decision trace,
folded into a run-level tally and reported on `SimResult`.

Mirrors `tests/test_sim_telemetry.py`'s `_sim` helper shape, but with two
instances: `cache_aware_v1` only has a real placement choice to trace when
there is more than one candidate.
"""

from __future__ import annotations

from srl.cost.rollout import UnifiedRoofline
from srl.policy.verl import VerlPolicy
from srl.simulator import SimConfig, Simulator
from srl.telemetry.store import JsonlStore
from srl.workload.grouped import GroupedWorkload
from srl.workload.trace import RequestGroup


def _workload(n_groups: int = 6, group_size: int = 2) -> GroupedWorkload:
    return GroupedWorkload.from_groups(
        [
            RequestGroup(group_id=gid, prompt_len=150, output_lens=tuple([64] * group_size))
            for gid in range(n_groups)
        ]
    )


def _sim(store=None, **cfg_kwargs) -> Simulator:
    cfg = SimConfig(
        batch_size=2,
        group_size=2,
        staleness_horizon=1,
        n_versions=3,
        n_instances=2,
        workload=_workload(),
        **cfg_kwargs,
    )
    return Simulator(
        rollout_cost=UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7),
        policy=VerlPolicy(staleness_threshold=2.0),
        cfg=cfg,
        store=store,
    )


class TestPresentWhenTheStrategyTraces:
    def test_tallies_add_up_to_the_total(self):
        result = _sim(
            routing_strategy="cache_aware_v1",
            routing_strategy_args={
                "enable_kv_admission_control": False,
                "reject_on_waiting": False,
                "record_decision_trace": True,
            },
        ).run()
        rd = result.route_decisions
        assert rd is not None
        assert rd.decisions > 0
        assert (
            rd.imbalanced + rd.scored + rd.scored_gated_fallback + rd.no_score_fallback
            == rd.decisions
        )

    def test_the_stream_is_off_unless_also_asked_for(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        _sim(
            store=store,
            routing_strategy="cache_aware_v1",
            routing_strategy_args={
                "enable_kv_admission_control": False,
                "reject_on_waiting": False,
                "record_decision_trace": True,
            },
        ).run()
        assert list(store.iter("route_decision")) == []

    def test_the_stream_is_written_when_both_flags_are_on(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        result = _sim(
            store=store,
            log_route_decisions=True,
            routing_strategy="cache_aware_v1",
            routing_strategy_args={
                "enable_kv_admission_control": False,
                "reject_on_waiting": False,
                "record_decision_trace": True,
            },
        ).run()
        rows = list(store.iter("route_decision"))
        assert len(rows) == result.route_decisions.decisions
        assert {"branch", "chosen_instance_id", "best_hit_tokens"} <= set(rows[0])

    def test_a_refused_decision_is_tallied_too(self):
        # An essentially-zero KV-capacity threshold forces every candidate to
        # fail the admission check, so every decision this strategy ever
        # traces is a total refusal; this only needs to confirm refusals are
        # now counted at all, not a specific count.
        result = _sim(
            routing_strategy="cache_aware_v1",
            routing_strategy_args={
                "enable_kv_admission_control": True,
                "kv_capacity_threshold": 1e-9,
                "reject_on_waiting": False,
                "record_decision_trace": True,
            },
        ).run()
        rd = result.route_decisions
        assert rd is not None
        assert rd.refused > 0
        # This scenario never places anything, so a regression that folds a
        # refusal back into the placement counters (reverting the fix this
        # test exists to lock) would show up here as decisions == refused
        # instead of decisions == 0.
        assert rd.decisions == 0
        assert rd.imbalanced == 0
        assert rd.scored == 0
        assert rd.scored_gated_fallback == 0
        assert rd.no_score_fallback == 0
        assert rd.imbalanced_tokens_lost == 0.0
        assert rd.scored_gated_fallback_tokens_lost == 0.0

    def test_a_refused_decision_s_row_is_in_the_stream_too(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        result = _sim(
            store=store,
            log_route_decisions=True,
            routing_strategy="cache_aware_v1",
            routing_strategy_args={
                "enable_kv_admission_control": True,
                "kv_capacity_threshold": 1e-9,
                "reject_on_waiting": False,
                "record_decision_trace": True,
            },
        ).run()
        rows = list(store.iter("route_decision"))
        refused_rows = [r for r in rows if r["chosen_instance_id"] is None]
        assert result.route_decisions.refused > 0
        assert len(refused_rows) == result.route_decisions.refused
        # Every row in this scenario is a refusal, so the placed-row count
        # must be exactly `decisions` (0 here) -- this is what would catch a
        # regression that logs a refusal row as if it were a placement.
        assert len(rows) - len(refused_rows) == result.route_decisions.decisions


class TestAbsentByDefault:
    def test_default_strategy_produces_no_route_decisions(self):
        result = _sim().run()
        assert result.route_decisions is None

    def test_cache_aware_v1_without_the_trace_flag_still_reports_nothing(self, tmp_path):
        store = JsonlStore(tmp_path / "logs")
        result = _sim(
            store=store,
            routing_strategy="cache_aware_v1",
            routing_strategy_args={
                "enable_kv_admission_control": False,
                "reject_on_waiting": False,
            },
        ).run()
        assert result.route_decisions is None
        assert list(store.iter("route_decision")) == []
