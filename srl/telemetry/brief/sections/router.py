"""The router brief section: queue depth and dispatch activity, from the gateway stream alone."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...store import JsonlStore
from ..base import BriefSection, cached_events, register_brief_section, segment_to_dict
from ..segments import cut_segments, delta, fixed_bins, integrate, peak

if TYPE_CHECKING:
    from ..windows import TrainWindow


def _events(store: JsonlStore) -> list[dict]:
    return cached_events(store, ("router",), lambda: sorted(store.iter("gateway"), key=lambda r: r["t"]))


def _band(event: dict) -> tuple[str, ...]:
    return ("queue>0" if event["queue_len"] > 0 else "queue=0",)


def _numbers(events, t0, t1) -> dict:
    width = t1 - t0
    return {
        "mean_queue": integrate(events, t0, t1, lambda e: e["queue_len"]),
        "peak_queue": peak(events, t0, t1, lambda e: e["queue_len"]),
        "dispatch_rate": delta(events, t0, t1, lambda e: e["n_routed"]) / width if width else 0.0,
        "reroutes": delta(events, t0, t1, lambda e: e["n_reroutes"]),
    }


@register_brief_section("router")
class Router(BriefSection):
    requires = ("gateway",)

    def read(self, store: JsonlStore, window: TrainWindow, thresholds: dict) -> dict:
        events = _events(store)
        min_segment_s = thresholds.get("min_segment_s", 1.0)
        n_bins = thresholds.get("n_bins", 10)
        segs = cut_segments(
            events, window.t0, window.t1, band_fn=_band, numbers_fn=_numbers, min_segment_s=min_segment_s,
        )
        return {
            "segments": [segment_to_dict(s) for s in segs],
            "bins": fixed_bins(events, window.t0, window.t1, n_bins=n_bins, numbers_fn=_numbers),
        }
