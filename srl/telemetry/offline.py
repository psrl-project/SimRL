"""Colocated training windows: when the rollout instances hold no GPU because training has them.

Only a colocated simulation writes the `offline` stream, one row per training step. A run without
it, disaggregated or converted from a real system, never had its instances offline, so every
reader gets an empty list and its numbers are unchanged.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from .store import JsonlStore


@dataclass(frozen=True)
class OfflineWindow:
    """One colocated training step, from the interrupt that took the GPUs to the publish that returned them."""

    version: int
    start: float
    end: float
    rollout_to_train_s: float
    train_to_rollout_s: float
    n_interrupted: int
    reprefill_tokens: int


def offline_windows(store: JsonlStore) -> list[OfflineWindow]:
    """Every offline window in `store`, in time order. Empty for a run that wrote no `offline` stream."""
    rows = sorted(store.iter("offline"), key=lambda r: r["start"])
    return [
        OfflineWindow(
            version=r["version"],
            start=r["start"],
            end=r["end"],
            rollout_to_train_s=r["rollout_to_train_time"],
            train_to_rollout_s=r["train_to_rollout_time"],
            n_interrupted=r["n_interrupted"],
            reprefill_tokens=r["reprefill_tokens"],
        )
        for r in rows
    ]


@dataclass(frozen=True)
class OfflineTimeline:
    """Total offline seconds as a piecewise-linear function of time.

    `bounds` holds the sorted breakpoints, `prefix` the offline seconds at each
    breakpoint, and `slopes` how many windows are active just after it. Each
    window contributes its own intersection, so overlapping windows stay additive
    and match `overlap_s` rather than collapsing into a merged union.
    """

    bounds: tuple[float, ...]
    prefix: tuple[float, ...]
    slopes: tuple[int, ...]

    def before(self, t: float) -> float:
        """
        Total offline seconds before `t` across the windows.

        Args:
            t (float): The time to accumulate up to.

        Returns:
            float: Offline seconds in `(-inf, t)`.
        """
        i = bisect_right(self.bounds, t) - 1
        if i < 0:
            return 0.0
        return self.prefix[i] + self.slopes[i] * (t - self.bounds[i])


def offline_timeline(windows: list[OfflineWindow]) -> OfflineTimeline:
    """
    Build the offline measure over `windows`.

    Args:
        windows (list[OfflineWindow]): Training windows, in any order.

    Returns:
        OfflineTimeline: A timeline whose `before` method costs one bisect per query.
    """
    events: list[tuple[float, int]] = []
    for window in windows:
        if window.end <= window.start:
            continue
        events.append((window.start, 1))
        events.append((window.end, -1))
    events.sort()

    bounds: list[float] = []
    prefix: list[float] = []
    slopes: list[int] = []
    value = 0.0
    slope = 0
    previous = 0.0
    i = 0
    while i < len(events):
        time = events[i][0]
        value += slope * (time - previous)
        delta = 0
        while i < len(events) and events[i][0] == time:
            delta += events[i][1]
            i += 1
        slope += delta
        bounds.append(time)
        prefix.append(value)
        slopes.append(slope)
        previous = time
    return OfflineTimeline(tuple(bounds), tuple(prefix), tuple(slopes))


def overlap_s(t0: float, t1: float, windows: list[OfflineWindow]) -> float:
    """Seconds of `[t0, t1)` inside any of `windows`, summed per window."""
    if t1 <= t0:
        return 0.0
    timeline = offline_timeline(windows)
    return timeline.before(t1) - timeline.before(t0)
