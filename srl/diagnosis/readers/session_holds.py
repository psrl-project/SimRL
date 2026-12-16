"""Scheduler holds and per-instance occupancy, read straight from the streams.

`session_holds` rebuilds every withhold from the request stream: a `hold` row marks the session
(its `instance_id` is where it last ran), and the next `resume` of the same rid is the tick that
released it, with `instance_id` already rewritten to the continue target. That pair is the only
place a cross-instance continue is visible -- the gateway's reroute counters read
`req.instance_id` after `apply_continue` has overwritten it, so they report zero moves however
many there were.

`instance_series` is the per-instance occupancy a plot draws, sampled at a fixed cadence, so a
reader can tell a pool held full by live requests from one held full by a parked cache. It
cannot distinguish cache blocks itself: `kv_cache_usage` counts allocated blocks, and a block
released with its hash kept returns to the free list, so a warm cache reads as free, not used.
"""

from __future__ import annotations

import collections
from typing import Any

from .base import Reader, ReaderContext, register_reader


def _percentile(values: list[float], fraction: float) -> float:
    """Return the nearest-rank percentile of a non-empty list."""
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


@register_reader("session_holds")
class SessionHolds(Reader):
    """Every scheduler withhold, how long it lasted, and where the release landed."""

    keys = ("session_holds",)
    requires = ("request",)

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        holds: dict[int, tuple[float, int | None]] = {}
        episodes: list[dict[str, Any]] = []
        held_events: list[tuple[float, int]] = []
        sessions: set[int] = set()
        for row in ctx.store.iter("request"):
            event = row.get("event")
            rid = int(row["rid"])
            sessions.add(rid)
            if event == "hold":
                holds[rid] = (float(row["t"]), row.get("instance_id"))
                held_events.append((float(row["t"]), 1))
            elif event == "resume" and rid in holds:
                start, origin = holds.pop(rid)
                end = float(row["t"])
                target = row.get("instance_id")
                episodes.append(
                    {
                        "rid": rid,
                        "start": start,
                        "seconds": end - start,
                        "from_instance": origin,
                        "to_instance": target,
                        "moved": origin is not None and target is not None and origin != target,
                    }
                )
                held_events.append((end, -1))

        if not episodes:
            return {"session_holds": {"episodes": 0}}

        durations = [episode["seconds"] for episode in episodes]
        held_events.sort()
        concurrent = 0
        peak = 0
        integral = 0.0
        last_t = held_events[0][0]
        for t, delta in held_events:
            integral += concurrent * (t - last_t)
            last_t = t
            concurrent += delta
            peak = max(peak, concurrent)
        span = held_events[-1][0] - held_events[0][0]

        moved = [episode for episode in episodes if episode["moved"]]
        by_from: dict[int, float] = collections.defaultdict(float)
        for episode in episodes:
            if episode["from_instance"] is not None:
                by_from[int(episode["from_instance"])] += episode["seconds"]

        hold_sessions = {episode["rid"] for episode in episodes}
        return {
            "session_holds": {
                "episodes": len(episodes),
                "sessions_held": len(hold_sessions),
                "sessions_total": len(sessions),
                "peak_concurrent_held": peak,
                "time_weighted_mean_held": integral / span if span > 0 else 0.0,
                "held_session_seconds": sum(durations),
                "seconds": {
                    "p10": _percentile(durations, 0.10),
                    "p50": _percentile(durations, 0.50),
                    "p90": _percentile(durations, 0.90),
                    "max": max(durations),
                    "mean": sum(durations) / len(durations),
                },
                "released_on_another_instance": {
                    "episodes": len(moved),
                    "share": len(moved) / len(episodes),
                },
                "held_seconds_by_origin_instance": {
                    iid: round(seconds, 3) for iid, seconds in sorted(by_from.items())
                },
                "unreleased_at_end": len(holds),
            }
        }


@register_reader("instance_series")
class InstanceSeries(Reader):
    """Per-instance running, waiting and KV occupancy, sampled evenly across the run."""

    keys = ("instance_series",)
    requires = ("instance",)

    samples = 21
    """Sampled points per instance, first sample at its first row and last at its last."""

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        series: dict[str, Any] = {}
        for name in sorted(ctx.store.list_streams()):
            if not name.startswith("instance/"):
                continue
            suffix = name[len("instance/") :]
            if not suffix.isdigit():
                continue
            rows = list(ctx.store.iter(name))
            if not rows:
                continue
            first, last = rows[0]["t"], rows[-1]["t"]
            span = last - first
            points = []
            cursor = 0
            for k in range(self.samples):
                target = first + span * k / (self.samples - 1) if span > 0 else first
                while cursor + 1 < len(rows) and rows[cursor + 1]["t"] <= target:
                    cursor += 1
                row = rows[cursor]
                points.append(
                    {
                        "t": row["t"],
                        "running": row["num_running_reqs"],
                        "waiting": row["num_waiting_reqs"],
                        "kv": row.get("kv_cache_usage", 0.0),
                        "preemptions": row.get("num_preemptions", 0),
                    }
                )
            kv = [row.get("kv_cache_usage", 0.0) for row in rows]
            running = [row["num_running_reqs"] for row in rows]
            series[suffix] = {
                "span": [first, last],
                "kv_mean": sum(kv) / len(kv),
                "kv_p95": _percentile(kv, 0.95),
                "share_of_time_kv_at_least_0_9": sum(1 for v in kv if v >= 0.9) / len(kv),
                "running_mean": sum(running) / len(running),
                "running_max": max(running),
                "waiting_max": max(row["num_waiting_reqs"] for row in rows),
                "points": points,
            }
        return {"instance_series": series}
