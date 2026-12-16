"""The buffer brief section: whether the live buffer has ready work, and how stale its reservations
are. Staleness reuses the `buffer_id - v_traj(group)` technique `srl.diagnosis.fleet` already has for
the reconstruction-based reading, duplicated here, a few lines, rather than imported, since
`srl.telemetry.brief` must not depend on `srl.diagnosis`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...store import JsonlStore
from ..base import BriefSection, cached_events, register_brief_section, segment_to_dict
from ..segments import cut_segments, fixed_bins, integrate

if TYPE_CHECKING:
    from ..windows import TrainWindow


def _v_traj_of_group(store: JsonlStore) -> dict[int, int]:
    out: dict[int, int] = {}
    for rec in store.iter("request"):
        if rec["event"] == "admit":
            out[rec["group_id"]] = rec["v_traj"]
    return out


def _events(store: JsonlStore) -> list[dict]:
    return cached_events(store, ("buffer",), lambda: _build_events(store))


def _build_events(store: JsonlStore) -> list[dict]:
    v_traj = _v_traj_of_group(store)
    events = []
    for rec in sorted(store.iter("buffer"), key=lambda r: r["t"]):
        buffers = rec["buffers"]
        staleness = [
            buf["buffer_id"] - v_traj[gid]
            for buf in buffers
            for gid in buf["reserved_group_ids"]
            if gid in v_traj
        ]
        events.append(
            {
                "t": rec["t"],
                "ready": sum(b["ready_num_entries"] for b in buffers),
                "occupied": sum(b["n_occupied"] for b in buffers),
                "reserved": sum(b["n_reserved"] for b in buffers),
                "staleness_values": staleness,
            }
        )
    return events


def _band(event: dict) -> tuple[str, ...]:
    return ("ready" if event["ready"] > 0 else "empty",)


def _numbers(events, t0, t1) -> dict:
    active = [e for e in events if t0 <= e["t"] < t1]
    all_staleness = [v for e in active for v in e["staleness_values"]]
    return {
        "mean_ready": integrate(events, t0, t1, lambda e: e["ready"]),
        "mean_occupied": integrate(events, t0, t1, lambda e: e["occupied"]),
        "mean_reserved": integrate(events, t0, t1, lambda e: e["reserved"]),
        "mean_staleness": (sum(all_staleness) / len(all_staleness)) if all_staleness else 0.0,
        "max_staleness": max(all_staleness, default=0),
    }


@register_brief_section("buffer")
class Buffer(BriefSection):
    requires = ("buffer", "request")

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
