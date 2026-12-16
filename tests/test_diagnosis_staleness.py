"""The staleness reduction must account for every generated token exactly once.

The length-bias reduction must report each trajectory's target length, split by
the same fate that the token accounting uses.
"""

from __future__ import annotations

import math

import pytest

from srl.diagnosis.staleness import (
    StalenessBreakdown,
    check_same_consumption,
    consumed_by_step,
    length_bias,
    staleness_breakdown,
)
from srl.telemetry.store import JsonlStore

# Three consumed trajectories at two staleness levels, two discards with distinct
# reasons. Span is the largest `t`, which the last discard carries.
ROWS = [
    dict(event="consume", t=10.0, staleness_true=0, generated=100, reprefill_tokens=10),
    dict(event="consume", t=20.0, staleness_true=0, generated=200, reprefill_tokens=20),
    dict(event="consume", t=30.0, staleness_true=2, generated=300, reprefill_tokens=30),
    dict(event="drop", t=40.0, drop_reason="l3_stale", generated=50),
    dict(event="drop", t=50.0, drop_reason="l2_cancel", generated=25),
]


def _store(tmp_path, rows, name="logs"):
    """Write `rows` to a fresh `request` stream and hand back a reader."""
    root = tmp_path / name
    store = JsonlStore(root, overwrite=True)
    for row in rows:
        store.write("request", **row)
    store.close()
    return JsonlStore(root)


def test_consumed_tokens_bucket_by_true_staleness(tmp_path):
    bd = staleness_breakdown(_store(tmp_path, ROWS))
    assert bd.consumed_tokens == {0: 300, 2: 300}, f"Got {bd.consumed_tokens!r}."
    assert bd.n_consumed == 3, f"Got {bd.n_consumed!r}."
    assert bd.max_staleness == 2, f"Got {bd.max_staleness!r}."


def test_wasted_tokens_bucket_by_drop_reason(tmp_path):
    bd = staleness_breakdown(_store(tmp_path, ROWS))
    assert bd.wasted_tokens == {"l2_cancel": 25, "l3_stale": 50}, f"Got {bd.wasted_tokens!r}."
    assert bd.total_wasted_tokens == 75, f"Got {bd.total_wasted_tokens!r}."


def test_span_is_the_largest_timestamp(tmp_path):
    bd = staleness_breakdown(_store(tmp_path, ROWS))
    assert bd.span == 50.0, f"Got {bd.span!r}."


def test_throughput_counts_consumed_and_wasted(tmp_path):
    bd = staleness_breakdown(_store(tmp_path, ROWS))
    assert bd.total_consumed_tokens == 600, f"Got {bd.total_consumed_tokens!r}."
    assert bd.throughput == pytest.approx(675.0 / 50.0), f"Got {bd.throughput!r}."


def test_scg_is_cumulative_and_saturates(tmp_path):
    bd = staleness_breakdown(_store(tmp_path, ROWS))
    assert bd.scg(0) == pytest.approx(300.0 / 50.0), f"Got {bd.scg(0)!r}."
    assert bd.scg(1) == pytest.approx(300.0 / 50.0), f"Got {bd.scg(1)!r}."
    assert bd.scg(2) == pytest.approx(600.0 / 50.0), f"Got {bd.scg(2)!r}."
    assert bd.scg(9) == pytest.approx(bd.scg(2)), "SCG must not grow past the highest staleness."


def test_reprefill_tokens_are_reported_separately(tmp_path):
    bd = staleness_breakdown(_store(tmp_path, ROWS))
    assert bd.reprefill_tokens == 60, f"Got {bd.reprefill_tokens!r}."
    assert bd.total_consumed_tokens == 600, "Re-prefill must not be folded into consumed tokens."


def test_a_drop_without_a_reason_is_named_rather_than_dropped(tmp_path):
    rows = [ROWS[0], dict(event="drop", t=9.0, generated=7)]
    bd = staleness_breakdown(_store(tmp_path, rows))
    assert bd.wasted_tokens == {"unknown": 7}, f"Got {bd.wasted_tokens!r}."


def test_a_run_with_no_consumed_trajectories_is_refused(tmp_path):
    rows = [dict(event="drop", t=5.0, drop_reason="l3_stale", generated=10)]
    with pytest.raises(ValueError, match="no consumed trajectories"):
        staleness_breakdown(_store(tmp_path, rows))


def test_a_non_positive_span_is_refused(tmp_path):
    rows = [dict(event="consume", t=0.0, staleness_true=0, generated=100)]
    with pytest.raises(ValueError, match="non-positive span"):
        staleness_breakdown(_store(tmp_path, rows))


def test_a_training_tail_past_the_last_request_row_extends_the_span(tmp_path):
    """The clock can force-align to a training deadline with no request row at that instant."""
    root = tmp_path / "tail_logs"
    store = JsonlStore(root, overwrite=True)
    store.write("request", event="consume", t=10.0, staleness_true=0, generated=100)
    store.write("train", t=10.0, start=5.0, end=50.0)
    store.close()
    bd = staleness_breakdown(JsonlStore(root))
    assert bd.span == 50.0, f"Got {bd.span!r}."


def _bd(n_consumed, n_versions=10):
    return StalenessBreakdown(
        span=10.0,
        n_consumed=n_consumed,
        consumed_tokens={0: 10},
        wasted_tokens={},
        reprefill_tokens=0,
        n_versions=n_versions,
    )


def test_the_gate_accepts_an_equal_consumption_set():
    check_same_consumption([("a", _bd(64)), ("b", _bd(64))])


def test_the_gate_refuses_an_unequal_consumption_set():
    with pytest.raises(ValueError, match="consumed different trajectory counts"):
        check_same_consumption([("a", _bd(64)), ("b", _bd(32))])


def test_the_gate_refuses_points_that_all_finished_zero_versions():
    with pytest.raises(ValueError, match="'a' finished no training version"):
        check_same_consumption([("a", _bd(64, n_versions=0)), ("b", _bd(64, n_versions=0))])


# Two training steps. Step 0 consumed two trajectories at staleness 0; step 1
# consumed one at 0 and two at 2. A drop row must not reach the composition.
STEP_ROWS = [
    dict(event="consume", t=10.0, consume_version=0, staleness_true=0, generated=100),
    dict(event="consume", t=11.0, consume_version=0, staleness_true=0, generated=100),
    dict(event="consume", t=20.0, consume_version=1, staleness_true=0, generated=100),
    dict(event="consume", t=21.0, consume_version=1, staleness_true=2, generated=100),
    dict(event="consume", t=22.0, consume_version=1, staleness_true=2, generated=100),
    dict(event="drop", t=23.0, consume_version=1, drop_reason="l3_stale", generated=50),
]


def test_consumed_by_step_counts_trajectories_per_version_and_level(tmp_path):
    per_step = consumed_by_step(_store(tmp_path, STEP_ROWS))
    assert per_step == {0: {0: 2}, 1: {0: 1, 2: 2}}, f"Got {per_step!r}."


# Staleness 3 appears nowhere among the consume rows, so it can only reach the
# composition through the drop row.
DISCARD_ROWS = [
    dict(event="consume", t=10.0, consume_version=0, staleness_true=0, generated=100),
    dict(event="consume", t=11.0, consume_version=0, staleness_true=1, generated=100),
    dict(
        event="drop",
        t=12.0,
        consume_version=0,
        staleness_true=3,
        drop_reason="l3_stale",
        generated=50,
    ),
]


def test_consumed_by_step_excludes_discards(tmp_path):
    """A discard is excluded by its event type, whatever other fields it carries.

    The fixture's drop row is deliberately synthetic: it carries both a
    `consume_version` and a `staleness_true`, which the current writer does not
    emit on a discard. The event guard exists so this reducer does not depend on
    that remaining true; with both fields present it is the only thing that can
    exclude the row.
    """
    per_step = consumed_by_step(_store(tmp_path, DISCARD_ROWS))
    total = sum(sum(c.values()) for c in per_step.values())
    levels = {level for c in per_step.values() for level in c}
    assert total == 2, f"Got {total!r}: a dropped trajectory never entered a training batch."
    assert 3 not in levels, f"Got {levels!r}: the discard's staleness leaked into the composition."


def test_consumed_by_step_skips_a_consume_row_with_no_staleness(tmp_path):
    rows = [*STEP_ROWS, dict(event="consume", t=30.0, consume_version=2, generated=100)]
    per_step = consumed_by_step(_store(tmp_path, rows))
    assert 2 not in per_step, f"Got {per_step!r}."


def test_consumed_by_step_on_a_run_with_no_consume_rows_is_empty(tmp_path):
    rows = [dict(event="drop", t=5.0, drop_reason="l3_stale", generated=10)]
    assert consumed_by_step(_store(tmp_path, rows)) == {}, "An empty run has no composition."


def test_n_versions_counts_distinct_training_versions(tmp_path):
    root = tmp_path / "versions_logs"
    store = JsonlStore(root, overwrite=True)
    store.write("request", event="consume", t=10.0, staleness_true=0, generated=100)
    store.write("train", t=10.0, start=0.0, end=10.0, version=0)
    store.write("train", t=20.0, start=10.0, end=20.0, version=1)
    store.close()
    bd = staleness_breakdown(JsonlStore(root))
    assert bd.n_versions == 2, f"Got {bd.n_versions!r}."


def test_n_versions_counts_a_repeated_version_once(tmp_path):
    """The field counts training steps completed, so a repeated row must not inflate it."""
    root = tmp_path / "repeated_versions_logs"
    store = JsonlStore(root, overwrite=True)
    store.write("request", event="consume", t=10.0, staleness_true=0, generated=100)
    store.write("train", t=10.0, start=0.0, end=10.0, version=0)
    store.write("train", t=20.0, start=10.0, end=20.0, version=1)
    store.write("train", t=21.0, start=10.0, end=21.0, version=1)
    store.close()
    bd = staleness_breakdown(JsonlStore(root))
    assert bd.n_versions == 2, f"Got {bd.n_versions!r}."


def test_n_versions_is_zero_when_no_training_step_finished(tmp_path):
    bd = staleness_breakdown(_store(tmp_path, ROWS))
    assert bd.n_versions == 0, f"Got {bd.n_versions!r}."


def test_the_gate_refuses_a_point_that_finished_fewer_versions():
    """A livelocked point ends early, so its rate is computed over a shorter span."""
    full = StalenessBreakdown(
        span=10.0, n_consumed=64, consumed_tokens={0: 10},
        wasted_tokens={}, reprefill_tokens=0, n_versions=10,
    )
    short = StalenessBreakdown(
        span=2.0, n_consumed=64, consumed_tokens={0: 10},
        wasted_tokens={}, reprefill_tokens=0, n_versions=2,
    )
    with pytest.raises(ValueError, match="finished different training version counts"):
        check_same_consumption([("full", full), ("short", short)])


def _consumed(length):
    return dict(event="consume", t=1.0, staleness_true=0, generated=length, target_len=length)


def _dropped(length, generated=None):
    return dict(
        event="drop",
        t=1.0,
        drop_reason="l3_stale",
        generated=length if generated is None else generated,
        target_len=length,
    )


def test_length_bias_reports_target_length_not_generated_length(tmp_path):
    """A cancelled trajectory generated only a prefix, so its generated length understates it."""
    rows = [_consumed(500), _dropped(9000, generated=120)]
    bias = length_bias(_store(tmp_path, rows))
    assert bias.dropped_target_len == (9000,), f"Got {bias.dropped_target_len!r}."
    assert bias.consumed_target_len == (500,), f"Got {bias.consumed_target_len!r}."
    assert bias.mean_dropped == 9000.0, f"Got {bias.mean_dropped!r}."


def test_length_bias_splits_by_the_fate_staleness_breakdown_uses(tmp_path):
    """Lifecycle rows are not outcomes, and a consume row with no staleness has no fate."""
    rows = [
        dict(event="enqueue", t=0.0, generated=0, target_len=7777),
        dict(event="complete", t=0.5, generated=300, target_len=300),
        _consumed(300),
        dict(event="consume", t=2.0, generated=400, target_len=400),
        _dropped(800),
    ]
    store = _store(tmp_path, rows)
    bias = length_bias(store)
    assert bias.consumed_target_len == (300,), f"Got {bias.consumed_target_len!r}."
    assert bias.dropped_target_len == (800,), f"Got {bias.dropped_target_len!r}."
    assert bias.n_consumed == staleness_breakdown(store).n_consumed, "The two reducers disagree on what was consumed."


def _biased_rows():
    """100 trajectories. Every one of the 10 longest is dropped, 10 of the 90 shorter ones are too."""
    return [
        *(_consumed(100) for _ in range(80)),
        *(_dropped(100) for _ in range(10)),
        *(_dropped(1000) for _ in range(10)),
    ]


def test_length_bias_summaries_on_a_deliberately_biased_run(tmp_path):
    bias = length_bias(_store(tmp_path, _biased_rows()))
    assert bias.mean_consumed == 100.0, f"Got {bias.mean_consumed!r}."
    assert bias.mean_dropped == 550.0, f"Got {bias.mean_dropped!r}."
    assert bias.ratio == pytest.approx(5.5), f"Got {bias.ratio!r}."
    assert bias.top_decile_cut == 1000, f"Got {bias.top_decile_cut!r}."
    assert bias.top_decile_dropped_pct == pytest.approx(100.0), f"Got {bias.top_decile_dropped_pct!r}."
    assert bias.overall_dropped_pct == pytest.approx(20.0), f"Got {bias.overall_dropped_pct!r}."
    assert bias.enrichment == pytest.approx(5.0), f"Got {bias.enrichment!r}."


def test_length_bias_enrichment_is_one_when_length_plays_no_part(tmp_path):
    rows = [*(_consumed(100) for _ in range(9)), _dropped(100)]
    bias = length_bias(_store(tmp_path, rows))
    assert bias.enrichment == pytest.approx(1.0), f"Got {bias.enrichment!r}."


def test_length_bias_top_decile_is_the_longest_tenth_of_all_trajectories(tmp_path):
    """With 20 distinct lengths the decile is exactly the two longest, and the cut is one of them."""
    rows = [_consumed(length) if length % 2 else _dropped(length) for length in range(1, 21)]
    bias = length_bias(_store(tmp_path, rows))
    assert bias.top_decile_cut == 19, f"Got {bias.top_decile_cut!r}."
    assert bias.top_decile_dropped_pct == pytest.approx(50.0), f"Got {bias.top_decile_dropped_pct!r}."


def test_length_bias_of_a_run_that_dropped_nothing_has_no_enrichment(tmp_path):
    bias = length_bias(_store(tmp_path, [_consumed(100), _consumed(200)]))
    assert bias.overall_dropped_pct == 0.0, f"Got {bias.overall_dropped_pct!r}."
    assert bias.top_decile_dropped_pct == 0.0, f"Got {bias.top_decile_dropped_pct!r}."
    assert math.isnan(bias.enrichment), f"Got {bias.enrichment!r}."
    assert math.isnan(bias.ratio), f"Got {bias.ratio!r}."


def test_length_bias_of_a_run_with_no_consumed_trajectories_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no consumed trajectories"):
        length_bias(_store(tmp_path, [_dropped(100)]))
