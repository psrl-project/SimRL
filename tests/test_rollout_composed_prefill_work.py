"""Prefill attention pricing: the `mean_extent` and `chunk_work` reductions.

The queries are recorded rather than priced against the real kernel tables, so these
run without a checkpoint and pin the reduction itself, not the interpolation.
"""

from __future__ import annotations

import math
import random

import pytest

from srl.cost.rollout.base import RolloutWorkload
from srl.cost.rollout.composed import ComposedRollout


class _Ops:
    """Only the surface `ComposedRollout` reads for a dense, attention-only model."""

    tensor_parallel = 1
    attention_layers = 1
    gdn_layers = 0
    num_experts = 0

    def attention_query(self, phase, *, batch_size, seq_len=1, step=0, backend=None):
        return (phase, batch_size, seq_len, step)

    def gemm_queries(self, tokens, requests, *, backend=None):
        return ()

    def comm_queries(self, tokens, *, backend=None):
        return ()

    def moe_queries(self, tokens):
        return ()


class _Database:
    """Record every attention query and price it as a cheap closed form."""

    def __init__(self) -> None:
        self.queries: list[tuple] = []

    def query_attention(self, query):
        self.queries.append(query)
        phase, batch, seq_len, step = query
        if phase == "context":
            return 1e-6 + 1e-9 * batch * seq_len * seq_len
        return 1e-9 * batch * max(step, 1)


def _model(mode: str) -> tuple[ComposedRollout, _Database]:
    database = _Database()
    model = ComposedRollout(database, _Ops(), tensor_parallel=1, prefill_attention=mode)
    return model, database


def _workload(spans, *, with_moments: bool = True) -> RolloutWorkload:
    """Build a prefill-only step from `(prefix, chunk)` pairs."""
    extents = [prefix + chunk for prefix, chunk in spans]
    work = sum(chunk * (prefix + chunk / 2) for prefix, chunk in spans)
    return RolloutWorkload.from_step(
        float(sum(extents)),
        float(sum(extent * extent for extent in extents)),
        0.0,
        len(spans),
        float(sum(extents)),
        work if with_moments else 0.0,
        len(spans) if with_moments else 0,
    )


def test_equal_lengths_without_prefix_query_exactly_like_mean_extent():
    spans = [(0, 2048)] * 4
    fold, fold_db = _model("mean_extent")
    work, work_db = _model("chunk_work")
    workload = _workload(spans)
    assert work.predict(workload) == fold.predict(workload)
    assert work_db.queries == fold_db.queries == [("context", 4, 2048, 0)]


def test_a_single_request_without_prefix_queries_exactly_like_fold():
    spans = [(0, 2000)]
    fold, _ = _model("mean_extent")
    work, work_db = _model("chunk_work")
    workload = _workload(spans)
    assert work.predict(workload) == fold.predict(workload)
    assert work_db.queries == [("context", 1, 2000, 0)]


def test_a_longer_prefix_costs_less_relative_to_mean_extent():
    ratios = []
    for prefix in (0, 512, 2048, 8192, 14336):
        workload = _workload([(prefix, 512)])
        fold, _ = _model("mean_extent")
        work, _ = _model("chunk_work")
        ratios.append(work.predict(workload) / fold.predict(workload))
    assert ratios[0] == 1.0
    assert ratios == sorted(ratios, reverse=True)
    assert ratios[-1] < 0.35


def test_mixed_lengths_use_the_work_preserving_length():
    spans = [(0, 1000), (0, 7000)]
    work, work_db = _model("chunk_work")
    work.predict(_workload(spans))
    work_total = 1000 * 500 + 7000 * 3500
    expected = max(int(round(math.sqrt(2.0 * work_total / 2))), 1)
    assert work_db.queries == [("context", 2, expected, 0)]


def test_mixed_lengths_price_above_mean_extent():
    """Attention work is convex, so one mean-length request understates the batch."""
    workload = _workload([(0, 1000), (0, 7000)])
    fold, _ = _model("mean_extent")
    work, _ = _model("chunk_work")
    assert work.predict(workload) > fold.predict(workload)


def test_missing_moments_fall_back_to_the_no_prefix_reduction():
    spans = [(0, 1000), (0, 7000)]
    workload = _workload(spans, with_moments=False)
    work, work_db = _model("chunk_work")
    work.predict(workload)
    # Without per-request data the extents are read as chunks, and the request
    # count comes from the moments exactly as mean_extent derives it.
    extent_sum = float(sum(prefix + chunk for prefix, chunk in spans))
    count = max(int(round(extent_sum**2 / workload.sum_l2)), 1)
    expected = max(
        int(round(math.sqrt(2.0 * (workload.sum_l2 / 2.0) / count))), 1
    )
    assert work_db.queries == [("context", count, expected, 0)]


def test_mean_extent_ignores_the_work_moments():
    spans = [(1536, 512), (0, 4096)]
    fold, fold_db = _model("mean_extent")
    with_moments = fold.predict(_workload(spans))
    without_moments = fold.predict(_workload(spans, with_moments=False))
    assert with_moments == without_moments
    # Both workloads reduce to the same attention key, so the term memo answers the
    # second without a table lookup.
    assert len(fold_db.queries) == 1


@pytest.mark.parametrize("mode", ["mean_extent", "chunk_work"])
def test_memoised_prediction_equals_the_uncached_one(mode):
    model, _ = _model(mode)
    workload = _workload([(1536, 512), (0, 4096), (9000, 512)])
    model._clear_term_memo()
    assert model.predict(workload) == model._predict_uncached(workload)


def test_cpp_term_spec_publishes_the_mode():
    fold, _ = _model("mean_extent")
    work, _ = _model("chunk_work")
    assert fold.cpp_term_spec() == {"attention_layers": 1, "prefill_attention": "mean_extent"}
    assert work.cpp_term_spec() == {"attention_layers": 1, "prefill_attention": "chunk_work"}


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="Unknown prefill_attention"):
        ComposedRollout(_Database(), _Ops(), tensor_parallel=1, prefill_attention="profiled")


def test_mean_extent_keeps_the_historical_derivation():
    """The mean-extent branch must stay the two-moment reduction it has always been."""
    rng = random.Random(0)
    fold, _ = _model("mean_extent")
    for _ in range(500):
        prefill_ctx = rng.choice([0.0, float(rng.randint(1, 20000))])
        n_tokens = float(rng.randint(1, 50000))
        sum_l2 = float(rng.randint(1, 10**9))
        workload = RolloutWorkload.from_step(
            n_tokens, sum_l2, 0.0, rng.randint(1, 200), prefill_ctx
        )
        extent_sum = prefill_ctx or n_tokens
        expected = (
            max(int(sum_l2 // extent_sum), 1),
            max(int(round(extent_sum**2 / sum_l2)), 1),
        )
        assert fold._context_extent(workload) == expected


def test_work_matches_fold_for_equal_extents_without_prefix():
    fold, _ = _model("mean_extent")
    work, _ = _model("chunk_work")
    for requests in (1, 2, 3, 8, 64):
        for length in (1, 127, 512, 2048, 8192, 16384):
            workload = _workload([(0, length)] * requests)
            assert work._context_extent(workload) == fold._context_extent(workload), (
                requests,
                length,
            )
