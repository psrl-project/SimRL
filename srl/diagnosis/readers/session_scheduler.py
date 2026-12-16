"""Readers of what a session scheduler's tick did, from the `session_hung` and `session_capacity` probe streams.

`session_tick` counts the ticks that acted and splits each hang into the part spent with room on the instance and the
part spent without it. `session_release` is how many sessions each release let go at once, per instance.
"""

from __future__ import annotations

import bisect
import collections
import statistics
from typing import Any

from .agentic_trace import read_trajectories
from .base import Reader, ReaderContext, register_reader


@register_reader("session_tick")
class SessionTick(Reader):
    """How often the scheduler's tick acted, and how much of each hang waited for the tick rather than for room."""

    keys = ("session_tick",)
    requires = ("probe/session_capacity", "request", "rollout_step")

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        store = ctx.store
        records = sorted(store.iter("probe/session_capacity"), key=lambda r: r["t"])
        ticks = [r for r in records if r["ticked"]]
        acted = 0
        previous = (0, 0)
        for r in ticks:
            now = (r["hangs_total"], r["continues_total"])
            if now != previous:
                acted += 1
            previous = now
        tick_times = [r["t"] for r in ticks]
        ends = []
        n_seg = 0
        n_steps = 0
        for rec in store.iter("rollout_step"):
            n_seg += 1
            n_steps += rec["steps"]
            ends.append(rec["t"])
        ends.sort()
        at_tick = 0
        for t in tick_times:
            k = bisect.bisect_left(ends, t - 0.01)
            while k < len(ends) and ends[k] <= t + 0.01:
                at_tick += 1
                k += 1
        # Episodes: a session is hung from the record where it enters `hung_rids` to the one where it leaves.
        open_since: dict[int, float] = {}
        fit_since: dict[int, float | None] = {}
        episodes: list[dict[str, Any]] = []
        for rec in records:
            now = set(rec["hung_rids"])
            fit = set(rec["fit_rids"])
            for rid in list(open_since):
                if rid not in now:
                    episodes.append(
                        {"rid": rid, "t_in": open_since.pop(rid), "t_out": rec["t"], "t_fit": fit_since.pop(rid)}
                    )
            for rid in now:
                if rid not in open_since:
                    open_since[rid] = rec["t"]
                    fit_since[rid] = None
                if rid in fit:
                    if fit_since[rid] is None:
                        fit_since[rid] = rec["t"]
                else:
                    fit_since[rid] = None
        end = records[-1]["t"] if records else 0.0
        for rid, t_in in open_since.items():
            episodes.append({"rid": rid, "t_in": t_in, "t_out": end, "t_fit": fit_since[rid], "open_at_end": True})
        total = sum(e["t_out"] - e["t_in"] for e in episodes)
        waiting_for_tick = sum((e["t_out"] - e["t_fit"]) for e in episodes if e["t_fit"] is not None)
        waiting_for_room = total - waiting_for_tick
        # The binding trajectory of each step is the consumed member with the latest completion.
        rids = read_trajectories(store)
        binding: dict[int, int] = {}
        for rid, r in rids.items():
            if r.consumed and r.complete_t is not None:
                v = r.version
                if v not in binding or r.complete_t > rids[binding[v]].complete_t:
                    binding[v] = rid
        per_binding = {}
        for v, rid in sorted(binding.items()):
            mine = [e for e in episodes if e["rid"] == rid]
            per_binding[str(v)] = {
                "rid": rid,
                "hang_s": sum(e["t_out"] - e["t_in"] for e in mine),
                "hang_with_room_s": sum(e["t_out"] - e["t_fit"] for e in mine if e["t_fit"] is not None),
                "episodes": len(mine),
                "complete_t": rids[rid].complete_t,
            }
        consumed_ids = {rid for rid, r in rids.items() if r.consumed}
        mine = [e for e in episodes if e["rid"] in consumed_ids]
        gaps = sorted(e["t_out"] - e["t_fit"] for e in episodes if e["t_fit"] is not None)
        return {
            "session_tick": {
                "tick_records": len(ticks),
                "acted_ticks": acted,
                "hangs_total": records[-1]["hangs_total"] if records else 0,
                "continues_total": records[-1]["continues_total"] if records else 0,
                "rollout_step_segments": n_seg,
                "rollout_step_engine_steps": n_steps,
                "segments_ending_within_10ms_of_a_tick": at_tick,
                "episodes": len(episodes),
                "total_hang_s": total,
                "hang_with_room_s": waiting_for_tick,
                "hang_with_room_share": waiting_for_tick / total if total else None,
                "hang_without_room_s": waiting_for_room,
                "consumed_hang_s": sum(e["t_out"] - e["t_in"] for e in mine),
                "consumed_hang_with_room_s": sum(e["t_out"] - e["t_fit"] for e in mine if e["t_fit"] is not None),
                "with_room_gap_quantiles_s": {
                    q: gaps[min(len(gaps) - 1, int(q * (len(gaps) - 1) + 0.5))] for q in (0.5, 0.9, 0.99)
                }
                if gaps
                else None,
                "binding": per_binding,
            }
        }


@register_reader("session_release")
class SessionRelease(Reader):
    """Sessions leaving the held set at one record, grouped by the instance they were held on.

    A record of `probe/session_hung` whose held set lost members is one release. Its members are grouped by the
    instance they were held on, so the cohort size per instance is exact and does not mix in tool returns that
    happen to share a timestamp.
    """

    keys = ("session_release",)
    requires = ("probe/session_hung",)

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        records = sorted(ctx.store.iter("probe/session_hung"), key=lambda r: r["t"])
        previous: dict[int, int] = {}
        sizes = collections.Counter()
        per_release_total = []
        for rec in records:
            now = dict(zip(rec["hung_rids"], rec["hung_instance"]))
            left = [rid for rid in previous if rid not in now]
            if left:
                by_inst = collections.Counter(previous[rid] for rid in left)
                for n in by_inst.values():
                    sizes[n] += 1
                per_release_total.append(len(left))
            previous = now
        per_instance_cohorts = [n for n, c in sizes.items() for _ in range(c)]
        total = sum(n * c for n, c in sizes.items())
        return {
            "session_release": {
                "release_records": len(per_release_total),
                "sessions_released": total,
                "mean_sessions_per_release_record": statistics.fmean(per_release_total) if per_release_total else None,
                "per_instance_cohort_histogram": {str(k): v for k, v in sorted(sizes.items())},
                "mean_per_instance_cohort": statistics.fmean(per_instance_cohorts) if per_instance_cohorts else None,
                "share_in_cohorts_of_3_plus": sum(n * c for n, c in sizes.items() if n >= 3) / total
                if total
                else None,
            }
        }
