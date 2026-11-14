"""The generic engine every brief section's bands and numbers go through."""

import pytest

from srl.telemetry.brief.segments import cut_segments, delta, fixed_bins, integrate, peak


def _events(*pairs):
    """`pairs` is a sequence of `(t, value)` tuples, each wrapped into `{"t": t, "v": value}`."""
    return [{"t": t, "v": v} for t, v in pairs]


class TestIntegrate:
    def test_a_constant_value_integrates_to_itself(self):
        events = _events((0.0, 5.0))
        assert integrate(events, 0.0, 10.0, lambda e: e["v"]) == 5.0

    def test_two_equal_halves_average_to_the_midpoint(self):
        events = _events((0.0, 0.0), (5.0, 10.0))
        assert integrate(events, 0.0, 10.0, lambda e: e["v"]) == pytest.approx(5.0)

    def test_a_window_entirely_before_any_event_is_zero(self):
        events = _events((5.0, 9.0))
        assert integrate(events, 0.0, 5.0, lambda e: e["v"]) == 0.0

    def test_an_event_exactly_at_t1_does_not_count(self):
        events = _events((0.0, 1.0), (10.0, 99.0))
        assert integrate(events, 0.0, 10.0, lambda e: e["v"]) == 1.0


class TestPeak:
    def test_the_max_value_inside_the_window_wins(self):
        events = _events((0.0, 1.0), (5.0, 9.0), (8.0, 2.0))
        assert peak(events, 0.0, 10.0, lambda e: e["v"]) == 9.0

    def test_an_event_at_or_after_t1_is_excluded(self):
        events = _events((0.0, 1.0), (10.0, 99.0))
        assert peak(events, 0.0, 10.0, lambda e: e["v"]) == 1.0

    def test_no_events_in_the_window_is_zero(self):
        assert peak(_events((20.0, 5.0)), 0.0, 10.0, lambda e: e["v"]) == 0.0


class TestDelta:
    def test_the_cumulative_change_strictly_inside_the_window(self):
        events = _events((0.0, 0), (3.0, 2), (7.0, 5), (12.0, 9))
        assert delta(events, 2.0, 10.0, lambda e: e["v"]) == 5

    def test_nothing_at_or_before_t0_is_a_zero_baseline(self):
        events = _events((5.0, 3))
        assert delta(events, 0.0, 10.0, lambda e: e["v"]) == 3

    def test_no_change_in_the_window_is_zero(self):
        events = _events((0.0, 7))
        assert delta(events, 2.0, 5.0, lambda e: e["v"]) == 0

    def test_a_change_exactly_at_t0_is_already_the_baseline_not_inside_the_window(self):
        events = _events((0.0, 0), (5.0, 3))
        assert delta(events, 5.0, 10.0, lambda e: e["v"]) == 0


class TestCutSegments:
    def test_a_segment_starts_wherever_the_band_changes(self):
        events = _events((0.0, "a"), (4.0, "a"), (4.0 + 1e-9, "b"), (9.0, "b"))
        segs = cut_segments(
            events, 0.0, 10.0,
            band_fn=lambda e: (e["v"],),
            numbers_fn=lambda evs, t0, t1: {"width": t1 - t0},
            min_segment_s=0.5,
        )
        assert [(s.t0, s.t1, s.label) for s in segs] == [
            (0.0, pytest.approx(4.0 + 1e-9), "a"),
            (pytest.approx(4.0 + 1e-9), 10.0, "b"),
        ]
        assert segs[0].numbers["width"] == pytest.approx(4.0 + 1e-9)

    def test_a_short_segment_in_the_middle_merges_into_its_predecessor(self):
        events = _events((0.0, "a"), (4.0, "b"), (4.2, "a"))
        segs = cut_segments(
            events, 0.0, 10.0,
            band_fn=lambda e: (e["v"],),
            numbers_fn=lambda evs, t0, t1: {},
            min_segment_s=1.0,
        )
        assert [(round(s.t0, 2), round(s.t1, 2), s.label) for s in segs] == [(0.0, 10.0, "a")]

    def test_a_short_first_segment_merges_forward(self):
        events = _events((0.0, "a"), (0.3, "b"))
        segs = cut_segments(
            events, 0.0, 10.0,
            band_fn=lambda e: (e["v"],),
            numbers_fn=lambda evs, t0, t1: {},
            min_segment_s=1.0,
        )
        assert [(s.t0, s.t1, s.label) for s in segs] == [(0.0, 10.0, "b")]

    def test_no_events_is_no_segments(self):
        assert cut_segments(
            [], 0.0, 10.0, band_fn=lambda e: (), numbers_fn=lambda evs, t0, t1: {}, min_segment_s=1.0
        ) == []

    def test_the_carried_in_value_covers_the_window_when_nothing_changes_inside_it(self):
        events = _events((0.0, "a"), (5.0, "a"), (20.0, "b"))
        segs = cut_segments(
            events, 10.0, 15.0,
            band_fn=lambda e: (e["v"],),
            numbers_fn=lambda evs, t0, t1: {},
            min_segment_s=0.5,
        )
        assert [(s.t0, s.t1, s.label) for s in segs] == [(10.0, 15.0, "a")]


class TestFixedBins:
    def test_n_bins_equal_width_slices_tile_the_window(self):
        events = _events((0.0, 3.0))
        bins = fixed_bins(
            events, 0.0, 10.0, n_bins=5,
            numbers_fn=lambda evs, t0, t1: {"mean": integrate(evs, t0, t1, lambda e: e["v"])},
        )
        assert [(b["t0"], b["t1"]) for b in bins] == [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0), (8.0, 10.0)]
        assert all(b["mean"] == 3.0 for b in bins)

    def test_zero_bins_is_an_empty_list(self):
        assert fixed_bins([], 0.0, 10.0, n_bins=0, numbers_fn=lambda evs, t0, t1: {}) == []

    def test_the_last_bins_t1_is_bit_exact_with_the_window_even_when_the_width_does_not_divide_evenly(self):
        t0, t1 = 502.2385584334831, 993.2768951261127
        bins = fixed_bins([], t0, t1, n_bins=10, numbers_fn=lambda evs, t0, t1: {})
        assert bins[-1]["t1"] == t1
        assert bins[0]["t0"] == t0
