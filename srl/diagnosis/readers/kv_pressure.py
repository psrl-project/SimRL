"""Readers of how close to full an agentic run kept its instances' KV pools, and what the session scheduler did there.

`kv_pool` asks whether running contexts alone fill the pool or cached ones do. `kv_edge` is the time each instance
spent near full and what came just before it got there. `kv_near_full` splits that time by whether the scheduler held a
session on the instance.
"""

from __future__ import annotations

import bisect
import collections
import statistics
from typing import Any

from .agentic_trace import FleetTrace, bin_of
from .base import Reader, ReaderContext, register_reader


@register_reader("kv_edge")
class KvEdge(Reader):
    """How long each instance sat near full KV, and what happened just before it got there.

    An excursion is a maximal stretch with `kv_cache_usage >= 0.9` on one instance. Its onset is classed by the
    session-scheduler action that preceded it on that instance, from `probe/session_hung` (a session leaving the
    hung set is a continue, one entering it a hang): a continue within `LOOKBACK_S` before the onset, a hang, or
    neither, which means the usage grew by itself. Reaction lag is the time from usage first reaching 0.97 inside an
    excursion to the next session entering the hung set on that instance.
    """

    keys = ("kv_edge",)
    requires = ("instance", "probe/session_hung")
    LOOKBACK_S = 3.0

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        store = ctx.store
        fleet = FleetTrace(store)
        records = sorted(store.iter("probe/session_hung"), key=lambda r: r["t"])
        enters: dict[int, list[float]] = collections.defaultdict(list)
        leaves: dict[int, list[float]] = collections.defaultdict(list)
        inst_of: dict[int, int] = {}
        previous: set[int] = set()
        for rec in records:
            now = set(rec["hung_rids"])
            for rid, inst in zip(rec["hung_rids"], rec["hung_instance"]):
                inst_of[rid] = inst
            for rid in now - previous:
                enters[inst_of[rid]].append(rec["t"])
            for rid in previous - now:
                leaves[inst_of[rid]].append(rec["t"])
            previous = now
        bins = [0.9, 0.97, 0.995]
        out: dict[str, Any] = {}
        total_bins = [0.0] * 4
        onset_classes = collections.Counter()
        lag_all: list[float] = []
        per_instance = []
        for iid in sorted(fleet.kv):
            ts, vals = fleet.kv[iid]
            seconds = [0.0] * 4
            excursions = []
            current = None
            for k, t in enumerate(ts):
                nxt = ts[k + 1] if k + 1 < len(ts) else t
                seconds[bin_of(vals[k], bins)] += nxt - t
                if vals[k] >= 0.9:
                    if current is None:
                        current = {"t0": t, "peak": vals[k], "t97": t if vals[k] >= 0.97 else None}
                    current["peak"] = max(current["peak"], vals[k])
                    if current["t97"] is None and vals[k] >= 0.97:
                        current["t97"] = t
                    current["t1"] = nxt
                elif current is not None:
                    excursions.append(current)
                    current = None
            if current is not None:
                excursions.append(current)
            for ex in excursions:
                if ex["t1"] - ex["t0"] < 1.0:
                    continue
                cont = any(ex["t0"] - self.LOOKBACK_S <= x <= ex["t0"] for x in leaves[iid])
                hang = any(ex["t0"] - self.LOOKBACK_S <= x <= ex["t0"] for x in enters[iid])
                klass = "continue" if cont else ("hang_only" if hang else "grew")
                ex["onset"] = klass
                onset_classes[klass] += 1
                if ex["t97"] is not None:
                    later = [x for x in enters[iid] if x >= ex["t97"]]
                    ex["lag_to_next_hang_s"] = (later[0] - ex["t97"]) if later else None
                    if later and later[0] <= ex["t1"]:
                        lag_all.append(later[0] - ex["t97"])
            long_ex = [e for e in excursions if e["t1"] - e["t0"] >= 1.0]
            per_instance.append(
                {
                    "instance": iid,
                    "seconds_by_usage_bin": dict(zip(["<0.9", "0.9-0.97", "0.97-0.995", ">=0.995"], seconds)),
                    "excursions_ge_1s": len(long_ex),
                    "excursion_seconds": sum(e["t1"] - e["t0"] for e in long_ex),
                    "longest_excursion_s": max((e["t1"] - e["t0"] for e in long_ex), default=0.0),
                }
            )
            total_bins = [a + b for a, b in zip(total_bins, seconds)]
        out["fleet_seconds_by_usage_bin"] = dict(zip(["<0.9", "0.9-0.97", "0.97-0.995", ">=0.995"], total_bins))
        out["onset_class_counts"] = dict(onset_classes)
        out["lookback_s"] = self.LOOKBACK_S
        out["reaction_lag_s"] = {
            "n": len(lag_all),
            "median": statistics.median(lag_all) if lag_all else None,
            "mean": statistics.fmean(lag_all) if lag_all else None,
        }
        out["per_instance"] = per_instance
        return {"kv_edge": out}


@register_reader("kv_pool")
class KvPool(Reader):
    """Whether the live (running) contexts alone fill the KV pool, or parked caches do.

    Per instance, time weighted over `instance_detail` intervals: the tokens of running residents that hold blocks
    (`prefilled` of each, capped at `ctx`) over the pool size, against the instance's `kv_cache_usage`. What is
    left of the usage after the running residents is cached context that nobody is running (parked sessions and
    finished prefixes), the part an eviction takes first. Reported fleet-wide for the stretches with usage at
    least 0.9, and for all time.
    """

    keys = ("kv_pool",)
    requires = ("instance_detail", "instance")

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        store = ctx.store
        pool = ctx.cfg.kv_blocks * ctx.cfg.block_size
        fleet = FleetTrace(store)
        hi = collections.Counter()
        allt = collections.Counter()
        per_instance = {}
        for stream in sorted(s for s in store.list_streams() if s.startswith("instance_detail/")):
            iid = int(stream.split("/")[1])
            before = None
            mine = collections.Counter()
            for rec in store.iter(stream):
                t = rec["t"]
                if before is not None and t > before[0]:
                    dt = t - before[0]
                    usage = fleet.kv_at(iid, before[0])
                    running = before[1]
                    keys = ("hi" if usage >= 0.9 else "lo",)
                    for key in (*keys, "all"):
                        bucket = hi if key == "hi" else allt if key == "all" else None
                        if bucket is None:
                            continue
                        bucket["seconds"] += dt
                        bucket["running_tokens_s"] += running * dt
                        bucket["usage_tokens_s"] += usage * pool * dt
                    mine["seconds"] += dt
                    mine["running_tokens_s"] += running * dt
                    mine["usage_tokens_s"] += usage * pool * dt
                    if usage >= 0.9:
                        mine["hi_seconds"] += dt
                        mine["hi_running_tokens_s"] += running * dt
                        mine["hi_usage_tokens_s"] += usage * pool * dt
                running = sum(min(v["prefilled"], v["ctx"]) for v in rec["running_len"].values())
                before = (t, running)
            per_instance[str(iid)] = {
                "mean_running_share_of_pool": mine["running_tokens_s"] / (pool * mine["seconds"])
                if mine["seconds"]
                else None,
                "mean_usage": mine["usage_tokens_s"] / (pool * mine["seconds"]) if mine["seconds"] else None,
                "hi_seconds": mine["hi_seconds"],
                "hi_running_share_of_pool": mine["hi_running_tokens_s"] / (pool * mine["hi_seconds"])
                if mine["hi_seconds"]
                else None,
                "hi_usage": mine["hi_usage_tokens_s"] / (pool * mine["hi_seconds"]) if mine["hi_seconds"] else None,
            }

        def share(c):
            return {
                "seconds": c["seconds"],
                "running_share_of_pool": c["running_tokens_s"] / (pool * c["seconds"]) if c["seconds"] else None,
                "usage": c["usage_tokens_s"] / (pool * c["seconds"]) if c["seconds"] else None,
            }

        return {
            "kv_pool": {
                "pool_tokens": pool,
                "all_time": share(allt),
                "usage_at_least_0.9": share(hi),
                "per_instance": per_instance,
            }
        }


@register_reader("kv_near_full")
class KvNearFull(Reader):
    """Near-full KV time, split by whether the session scheduler holds a session on that instance.

    Joins `instance` (`kv_cache_usage`) with `probe/session_hung` (`hung_by_instance`, a step function that holds from
    one record to the next), per instance, and reports fleet seconds at usage >= 0.9 with and without a held session,
    plus the dwell-weighted median usage over instance-time that has at least one held session.
    """

    keys = ("kv_near_full",)
    requires = ("instance", "probe/session_hung")

    def read(self, ctx: ReaderContext) -> dict[str, Any]:
        store = ctx.store
        held_rec = sorted(store.iter("probe/session_hung"), key=lambda r: r["t"])
        times = [r["t"] for r in held_rec]
        counts = [r["hung_by_instance"] for r in held_rec]
        fleet = FleetTrace(store)
        out = collections.Counter()
        weighted: list[tuple[float, float]] = []
        by_inst = {}
        for iid in sorted(fleet.kv):
            ts, vals = fleet.kv[iid]
            mine = collections.Counter()
            for k, t in enumerate(ts):
                nxt = ts[k + 1] if k + 1 < len(ts) else t
                if nxt <= t:
                    continue
                # Split [t, nxt] at the probe's records so the held count is exact inside each piece.
                cuts = [t] + [x for x in times[bisect.bisect_right(times, t) : bisect.bisect_left(times, nxt)]] + [nxt]
                for a, b in zip(cuts, cuts[1:]):
                    if b <= a:
                        continue
                    j = bisect.bisect_right(times, a) - 1
                    held = counts[j].get(str(iid), 0) if j >= 0 else 0
                    near = vals[k] >= 0.9
                    mine[
                        "near_held" if near and held else "near_free" if near else "far_held" if held else "far_free"
                    ] += b - a
                    if held:
                        weighted.append((vals[k], b - a))
            for key, v in mine.items():
                out[key] += v
            by_inst[str(iid)] = dict(mine)
        weighted.sort()
        total = sum(w for _, w in weighted)
        acc = 0.0
        median = None
        for v, w in weighted:
            acc += w
            if acc >= total / 2:
                median = v
                break
        near = out["near_held"] + out["near_free"]
        return {
            "kv_near_full": {
                "seconds": {k: out[k] for k in ("near_held", "near_free", "far_held", "far_free")},
                "near_full_share_with_held": out["near_held"] / near if near else None,
                "held_instance_seconds": total,
                "median_usage_over_held_instance_time": median,
                "per_instance": by_inst,
            }
        }
