"""The training brief section: one window's single train row, expressed as fixed sub-phases
cut by the same generic engine every other section uses, not a special case.

A colocated step hands the GPUs over on both ends, and its `transition` rows record how long
each handover took. The train row does not carry them, so they get a phase of their own rather
than being left inside `sync`, which `cut_segments` would otherwise stretch to the window end.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...offline import TrainingWindow
from ...store import JsonlStore
from ..base import BriefSection, cached_training_windows, register_brief_section, segment_to_dict
from ..segments import EventList, cut_segments, fixed_bins

if TYPE_CHECKING:
    from ..windows import TrainWindow


def _row_ending(store: JsonlStore, window: TrainWindow) -> dict | None:
    """The train row this window reports, keyed by version rather than by its end instant.

    A window with a handover-out ends after the row, so `end == window.t1` no longer holds.
    """
    rows = [r for r in store.iter("train") if r.get("version") == window.version]
    return rows[-1] if rows else None


def _handover(store: JsonlStore, version: int) -> TrainingWindow | None:
    return next((window for window in cached_training_windows(store) if window.version == version), None)


def _events(row: dict, window: TrainWindow, handover: TrainingWindow | None) -> list[dict]:
    recompute = row.get("recompute_time", 0.0)
    train = row.get("train_time", 0.0)
    sync = row.get("sync_time", 0.0)
    switch_in = handover.rollout_to_train_s if handover is not None else 0.0
    switch_out = handover.train_to_rollout_s if handover is not None else 0.0
    events = [{"t": window.t0, "phase": "wait", "tokens": 0, "n_reqs": 0}]
    if switch_in > 0:
        # The wait ends where the handover into training begins, which is the take.
        events.append(
            {
                "t": max(window.t0, row["start"] - switch_in),
                "phase": "rollout_to_train",
                "tokens": 0,
                "n_reqs": 0,
            }
        )
    cursor = row["start"]
    events.append({"t": cursor, "phase": "recompute", "tokens": 0, "n_reqs": 0})
    cursor += recompute
    events.append(
        {"t": cursor, "phase": "train", "tokens": row.get("total_tokens", 0), "n_reqs": row.get("n_reqs", 0)}
    )
    cursor += train
    events.append({"t": cursor, "phase": "sync", "tokens": 0, "n_reqs": 0})
    cursor += sync
    if switch_out > 0:
        events.append({"t": row["end"], "phase": "train_to_rollout", "tokens": 0, "n_reqs": 0})
    return events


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
        events = EventList(_events(row, window, _handover(store, window.version)))
        # Every sub-phase boundary is kept, however short: unlike every other section, training's
        # fixed phases must never merge into each other just because `sync` (often a few
        # milliseconds) is shorter than the usual `min_segment_s`.
        n_bins = thresholds.get("n_bins", 10)
        numbers_fn = _numbers_fn(row)
        segs = cut_segments(events, window.t0, window.t1, band_fn=_band, numbers_fn=numbers_fn, min_segment_s=0.0)
        return {
            "segments": [segment_to_dict(s) for s in segs],
            "bins": fixed_bins(events, window.t0, window.t1, n_bins=n_bins, numbers_fn=numbers_fn),
        }
