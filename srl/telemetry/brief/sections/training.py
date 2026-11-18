"""The training brief section: one window's single train row, expressed as four fixed sub-phases
cut by the same generic engine every other section uses, not a special case.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...store import JsonlStore
from ..base import BriefSection, register_brief_section, segment_to_dict
from ..segments import EventList, cut_segments, fixed_bins

if TYPE_CHECKING:
    from ..windows import TrainWindow


def _row_ending(store: JsonlStore, window: TrainWindow) -> dict | None:
    rows = [r for r in store.iter("train") if r["end"] == window.t1]
    return rows[-1] if rows else None


def _events(row: dict, window: TrainWindow) -> list[dict]:
    recompute = row.get("recompute_time", 0.0)
    train = row.get("train_time", 0.0)
    return [
        {"t": window.t0, "phase": "wait", "tokens": 0, "n_reqs": 0},
        {"t": window.t0 + window.wait_s, "phase": "recompute", "tokens": 0, "n_reqs": 0},
        {"t": window.t0 + window.wait_s + recompute, "phase": "train", "tokens": row.get("total_tokens", 0),
         "n_reqs": row.get("n_reqs", 0)},
        {"t": window.t0 + window.wait_s + recompute + train, "phase": "sync", "tokens": 0, "n_reqs": 0},
    ]


def _band(event: dict) -> tuple[str, ...]:
    return (f"phase={event['phase']}",)


def _numbers_fn(row: dict):
    def numbers(events, t0, t1) -> dict:
        active = [e for e in events if t0 <= e["t"] < t1]
        return {
            "duration_s": t1 - t0,
            "tokens": sum(e["tokens"] for e in active),
            "n_reqs": sum(e["n_reqs"] for e in active),
        }

    return numbers


@register_brief_section("training")
class Training(BriefSection):
    requires = ("train",)

    def read(self, store: JsonlStore, window: TrainWindow, thresholds: dict) -> dict:
        row = _row_ending(store, window)
        if row is None:
            return {"segments": [], "bins": []}
        events = EventList(_events(row, window))
        # Every sub-phase boundary is kept, however short: unlike every other section, training's
        # four fixed phases must never merge into each other just because `sync` (often a few
        # milliseconds) is shorter than the usual `min_segment_s`.
        n_bins = thresholds.get("n_bins", 10)
        numbers_fn = _numbers_fn(row)
        segs = cut_segments(events, window.t0, window.t1, band_fn=_band, numbers_fn=numbers_fn, min_segment_s=0.0)
        return {
            "segments": [segment_to_dict(s) for s in segs],
            "bins": fixed_bins(events, window.t0, window.t1, n_bins=n_bins, numbers_fn=numbers_fn),
        }
