"""The generic engine behind every brief section: cut a time-ordered event list into band-change
segments or fixed bins, with three small primitives (`integrate`, `peak`, `delta`) every section's
`numbers_fn` composes from. Nothing here knows what a stream, a KV fraction or a training phase is.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    """One band-constant stretch of one component, within one training-step window."""

    t0: float
    t1: float
    bands: tuple[str, ...]
    label: str
    numbers: dict[str, float]


def _ordered(events: Sequence[dict]) -> list[dict]:
    return sorted(events, key=lambda e: e["t"])


class EventList(list):
    """A list of events that remembers its own time-sorted copy, so it dies with the list."""

    _sorted: tuple[list[dict], list[float]] | None = None


def _sorted_with_times(events: Sequence[dict]) -> tuple[list[dict], list[float]]:
    """`events` sorted by `t`, and that sort's `t` values on their own.

    An `EventList` keeps the pair on itself after the first call, so the many `integrate`, `peak`
    and `delta` calls a section makes per segment and per bin sort once. Any other sequence is
    sorted afresh on every call.
    """
    if isinstance(events, EventList) and events._sorted is not None:
        return events._sorted
    ordered = sorted(events, key=lambda e: e["t"])
    pair = (ordered, [e["t"] for e in ordered])
    if isinstance(events, EventList):
        events._sorted = pair
    return pair


def subtract_spans(t0: float, t1: float, spans: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """
    Return the pieces of `[t0, t1)` outside every `(start, end)` in `spans`.

    Args:
        t0 (float): The interval start.
        t1 (float): The interval end.
        spans (Sequence[tuple[float, float]]): Intervals to remove, possibly overlapping.

    Returns:
        list[tuple[float, float]]: Remaining pieces in time order. `[(t0, t1)]` when no span falls inside.
    """
    if t1 <= t0:
        return []
    clipped = sorted((max(start, t0), min(end, t1)) for start, end in spans if end > t0 and start < t1)
    pieces: list[tuple[float, float]] = []
    cursor = t0
    for start, end in clipped:
        if start > cursor:
            pieces.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < t1:
        pieces.append((cursor, t1))
    return pieces


def integrate_spans(
    events: Sequence[dict],
    spans: Sequence[tuple[float, float]],
    value_fn: Callable[[dict], float],
) -> tuple[float, float]:
    """
    Time-weighted sum of `value_fn` over `spans`, and the width it was summed over.

    Args:
        events: An event list, each event holding its value until the next one.
        spans (Sequence[tuple[float, float]]): Intervals to sum over, in any order.
        value_fn: The value of one event.

    Returns:
        tuple[float, float]: The weighted sum and the covered width. `(0.0, 0.0)` if no event covers a span.
    """
    ordered, times = _sorted_with_times(events)
    n = len(ordered)
    total = width = 0.0
    for t0, t1 in spans:
        if t1 <= t0:
            continue
        i = max(bisect.bisect_right(times, t0) - 1, 0)
        while i < n and times[i] < t1:
            event = ordered[i]
            seg0 = max(event["t"], t0)
            seg1 = min(times[i + 1], t1) if i + 1 < n else t1
            if seg1 > seg0:
                total += value_fn(event) * (seg1 - seg0)
                width += seg1 - seg0
            i += 1
    return total, width


def integrate(events: Sequence[dict], t0: float, t1: float, value_fn: Callable[[dict], float]) -> float:
    """Time-weighted mean of `value_fn` over `[t0, t1)`. An event holds its value until the next one."""
    total, width = integrate_spans(events, ((t0, t1),), value_fn)
    return total / width if width else 0.0


def peak(events: Sequence[dict], t0: float, t1: float, value_fn: Callable[[dict], float]) -> float:
    """Max of `value_fn` over events with `t0 <= t < t1`, or 0.0 if none fall inside."""
    ordered, times = _sorted_with_times(events)
    lo = bisect.bisect_left(times, t0)
    hi = bisect.bisect_left(times, t1)
    return max((value_fn(ordered[i]) for i in range(lo, hi)), default=0.0)


def delta(events: Sequence[dict], t0: float, t1: float, value_fn: Callable[[dict], float]) -> float:
    """Change of a monotone cumulative field strictly inside `[t0, t1)`, against its value at `t0`."""
    ordered, times = _sorted_with_times(events)

    def last_value(limit: float, inclusive: bool) -> float:
        idx = bisect.bisect_right(times, limit) if inclusive else bisect.bisect_left(times, limit)
        return value_fn(ordered[idx - 1]) if idx > 0 else 0.0

    return last_value(t1, inclusive=False) - last_value(t0, inclusive=True)


def _band_bounds(
    events: Sequence[dict], t0: float, t1: float, band_fn: Callable[[dict], tuple[str, ...]]
) -> list[tuple[float, float, tuple[str, ...]]]:
    ordered = _ordered(events)
    carry_in = [e for e in ordered if e["t"] <= t0][-1:]
    inside = [e for e in ordered if t0 < e["t"] < t1]
    active = carry_in + inside
    if not active:
        return []
    bounds = [t0] + [e["t"] for e in active[1:]] + [t1]
    bands = [band_fn(e) for e in active]
    out_bounds, out_bands = [bounds[0]], [bands[0]]
    for start, band in zip(bounds[1:-1], bands[1:]):
        if band == out_bands[-1]:
            continue
        out_bounds.append(start)
        out_bands.append(band)
    out_bounds.append(bounds[-1])
    return list(zip(out_bounds, out_bounds[1:], out_bands))


def _merge_short(
    raw: list[tuple[float, float, tuple[str, ...]]], min_segment_s: float
) -> list[tuple[float, float, tuple[str, ...]]]:
    out = list(raw)
    i = 1
    while i < len(out):
        seg_t0, seg_t1, _ = out[i]
        if seg_t1 - seg_t0 < min_segment_s:
            prev_t0, _, prev_band = out[i - 1]
            out[i - 1] = (prev_t0, seg_t1, prev_band)
            del out[i]
            continue
        i += 1
    if len(out) > 1 and out[0][1] - out[0][0] < min_segment_s:
        first_t0, _, _ = out[0]
        _, next_t1, next_band = out[1]
        out[1] = (first_t0, next_t1, next_band)
        del out[0]
    return out


def _collapse_adjacent(
    raw: list[tuple[float, float, tuple[str, ...]]]
) -> list[tuple[float, float, tuple[str, ...]]]:
    """Merging a short segment away can leave two neighbours with the same band, so join them too."""
    if not raw:
        return raw
    out = [raw[0]]
    for seg_t0, seg_t1, band in raw[1:]:
        prev_t0, prev_t1, prev_band = out[-1]
        if band == prev_band:
            out[-1] = (prev_t0, seg_t1, prev_band)
        else:
            out.append((seg_t0, seg_t1, band))
    return out


def cut_segments(
    events: Sequence[dict],
    t0: float,
    t1: float,
    *,
    band_fn: Callable[[dict], tuple[str, ...]],
    numbers_fn: Callable[[Sequence[dict], float, float], dict[str, float]],
    min_segment_s: float,
) -> list[Segment]:
    """
    Cut `[t0, t1)` into band-constant segments, merging anything shorter than `min_segment_s`.

    Args:
        events: The component's full, whole-run event list, unsliced.
        t0 (float): The window start.
        t1 (float): The window end.
        band_fn: The band combination active at one event.
        numbers_fn: Computes a segment's numbers from the full `events` list and its own `[t0, t1)`.
        min_segment_s (float): A segment under this width is absorbed into a neighbour, never dropped.

    Returns:
        list[Segment]: In time order. Empty if no event is active anywhere in `[t0, t1)`.
    """
    raw = _collapse_adjacent(_merge_short(_band_bounds(events, t0, t1, band_fn), min_segment_s))
    return [
        Segment(t0=s0, t1=s1, bands=band, label="x".join(band), numbers=numbers_fn(events, s0, s1))
        for s0, s1, band in raw
    ]


def fixed_bins(
    events: Sequence[dict],
    t0: float,
    t1: float,
    *,
    n_bins: int,
    numbers_fn: Callable[[Sequence[dict], float, float], dict[str, float]],
) -> list[dict]:
    """`n_bins` equal-width slices of `[t0, t1)`, each `{"t0", "t1", **numbers_fn(...)}`.

    The last bin's own `t1` is the window's `t1` itself, not a recomputed `t0 + n_bins * width`:
    that sum can drift from `t1` by a few ULPs, and a caller comparing the last bin's `t1` against
    the window's own `t1` must see them bit-exact, not merely close.
    """
    if n_bins <= 0:
        return []
    width = (t1 - t0) / n_bins
    bounds = [t0 + i * width for i in range(n_bins)] + [t1]
    return [
        {"t0": bounds[i], "t1": bounds[i + 1], **numbers_fn(events, bounds[i], bounds[i + 1])}
        for i in range(n_bins)
    ]
