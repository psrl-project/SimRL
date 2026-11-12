"""Per trajectory turns and per instance step functions, read from the streams of an agentic run.

`request` rows cut a trajectory into turns at its `park` and `resume` rows. A turn that ends at a `park` or
`complete` row ran on that row's `instance_id`. The turn after a tool call has

    ctx_start  = the `resume` row's `ctx`
    fresh      = tokens the tool returned, the `resume` row's `generated` minus the previous `park` row's
    hit        = growth of the cumulative `prefix_hit_tokens` over the turn
    cached     = min(1, hit / ctx_start)
    recompute  = max(0, ctx_start - fresh - hit), context the engine had computed before and computed again
    reprefill  = growth of `reprefill_tokens` over the turn, the re-prefill after an in-turn preemption

This module is a helper for the readers beside it and registers nothing.
"""

from __future__ import annotations

import bisect
import collections
import statistics
from typing import Any


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


class TraceTurn:
    __slots__ = (
        "kind",
        "end_t",
        "instance",
        "prev_instance",
        "ctx_start",
        "fresh",
        "hit",
        "reprefill",
        "away0",
        "away1",
        "decode",
        "prompt",
        "gen0",
    )

    def __init__(self) -> None:
        self.kind = "admit"
        self.prev_instance = None
        self.ctx_start = 0
        self.fresh = 0
        self.hit = 0
        self.reprefill = 0
        self.away0 = 0.0
        self.away1 = 0.0
        self.decode = 0
        self.prompt = 0
        self.gen0 = 0


class TraceRid:
    __slots__ = (
        "rid",
        "group",
        "admit_instance",
        "admit_t",
        "turns",
        "consumed",
        "version",
        "complete_t",
        "final_ctx",
    )

    def __init__(self, rid: int) -> None:
        self.rid = rid
        self.group = -1
        self.admit_instance = None
        self.admit_t = 0.0
        self.turns: list[TraceTurn] = []
        self.consumed = False
        self.version = None
        self.complete_t = None
        self.final_ctx = 0


def read_trajectories(store) -> dict[int, TraceRid]:
    """Every admitted rid with its turns, from the request stream. A turn still running when the run ends is absent."""
    out: dict[int, TraceRid] = {}
    state: dict[int, dict[str, Any]] = {}
    for rec in store.iter("request"):
        ev = rec["event"]
        rid = rec["rid"]
        if ev == "admit":
            r = out.setdefault(rid, TraceRid(rid))
            r.group = rec["group_id"]
            r.admit_instance = rec["instance_id"]
            r.admit_t = rec["t"]
            state[rid] = {
                "hit": 0,
                "reprefill": 0,
                "gen": 0,
                "park_t": None,
                "park_instance": None,
                "pending": admit_turn(rec),
            }
        elif ev in ("park", "complete"):
            s = state[rid]
            turn = s["pending"]
            turn.kind = "admit" if not out[rid].turns else "resume"
            turn.instance = rec["instance_id"]
            turn.end_t = rec["t"] if ev == "park" else rec["complete_time"]
            turn.hit = rec["prefix_hit_tokens"] - s["hit"]
            turn.reprefill = rec["reprefill_tokens"] - s["reprefill"]
            turn.decode = rec["generated"] - turn.gen0
            s["hit"] = rec["prefix_hit_tokens"]
            s["reprefill"] = rec["reprefill_tokens"]
            s["gen"] = rec["generated"]
            s["park_t"] = rec["t"]
            s["park_instance"] = rec["instance_id"]
            out[rid].turns.append(turn)
            s["pending"] = None
            if ev == "complete":
                out[rid].complete_t = rec["complete_time"]
                out[rid].final_ctx = rec["ctx"]
        elif ev == "resume":
            s = state[rid]
            turn = TraceTurn()
            turn.kind = "resume"
            turn.ctx_start = rec["ctx"]
            turn.fresh = rec["generated"] - s["gen"]
            turn.prev_instance = s["park_instance"]
            turn.away0 = s["park_t"]
            turn.away1 = rec["t"]
            turn.gen0 = rec["generated"]
            s["pending"] = turn
        elif ev == "consume":
            out[rid].consumed = True
            out[rid].version = rec["consume_version"]
    return out


def admit_turn(rec) -> TraceTurn:
    turn = TraceTurn()
    turn.ctx_start = rec["ctx"]
    turn.prompt = rec["prompt_len"]
    turn.fresh = rec["prompt_len"]
    turn.gen0 = rec["generated"]
    return turn


class FleetTrace:
    """Per instance step functions and cumulative token volumes, for window queries."""

    def __init__(self, store) -> None:
        self.kv: dict[int, tuple[list[float], list[float]]] = {}
        self.has_work: dict[int, list[tuple[float, float]]] = collections.defaultdict(list)
        samples: dict[int, list[tuple[float, float, float]]] = collections.defaultdict(list)
        for stream in sorted(s for s in store.list_streams() if s.startswith("instance/")):
            for rec in store.iter(stream):
                samples[rec["instance_id"]].append(
                    (rec["t"], rec["kv_cache_usage"], rec["num_running_reqs"] + rec["num_waiting_reqs"])
                )
        self.end = 0.0
        for iid, rows in samples.items():
            rows.sort()
            self.kv[iid] = ([r[0] for r in rows], [r[1] for r in rows])
            for i, (t, _, work) in enumerate(rows):
                nxt = rows[i + 1][0] if i + 1 < len(rows) else t
                if work > 0 and nxt > t:
                    self.has_work[iid].append((t, nxt))
            self.end = max(self.end, rows[-1][0])
        self.seg_t0: dict[int, list[float]] = collections.defaultdict(list)
        self.seg: dict[int, list[tuple[float, float, float]]] = collections.defaultdict(list)
        self.cum: dict[int, list[float]] = {}
        rows_by: dict[int, list[tuple[float, float, float]]] = collections.defaultdict(list)
        self.n_segments = collections.Counter()
        self.n_steps = collections.Counter()
        self.computed = collections.Counter()
        self.decode = collections.Counter()
        self.busy = collections.Counter()
        self.segment_ends: dict[int, list[float]] = collections.defaultdict(list)
        for rec in store.iter("rollout_step"):
            iid = rec["instance_id"]
            a = rec["t"] - rec["dt"]
            rows_by[iid].append((a, rec["t"], rec["n_prefill_computed"] + rec["n_decode"]))
            self.n_segments[iid] += 1
            self.n_steps[iid] += rec["steps"]
            self.computed[iid] += rec["n_prefill_computed"]
            self.decode[iid] += rec["n_decode"]
            self.busy[iid] += rec["dt"]
            self.segment_ends[iid].append(rec["t"])
        for iid, rows in rows_by.items():
            rows.sort()
            self.seg[iid] = rows
            self.seg_t0[iid] = [r[0] for r in rows]

    def kv_window(self, iid: int, t0: float, t1: float) -> tuple[float, float]:
        """Time-weighted mean and the max of the instance's `kv_cache_usage` over `[t0, t1]`."""
        ts, vals = self.kv.get(iid, ([], []))
        if not ts or t1 <= t0:
            return 0.0, 0.0
        i = max(0, bisect.bisect_right(ts, t0) - 1)
        total = peak = 0.0
        while i < len(ts) and ts[i] < t1:
            end = ts[i + 1] if i + 1 < len(ts) else t1
            ov = overlap(ts[i], end, t0, t1)
            if ov > 0:
                total += ov * vals[i]
                peak = max(peak, vals[i])
            i += 1
        return total / (t1 - t0), peak

    def kv_at(self, iid: int, t: float) -> float:
        """The instance's `kv_cache_usage` as of time `t`."""
        ts, vals = self.kv.get(iid, ([], []))
        if not ts:
            return 0.0
        return vals[max(0, bisect.bisect_right(ts, t) - 1)]

    def churn(self, iid: int, t0: float, t1: float) -> float:
        """Tokens the engine computed and decoded on the instance during `[t0, t1]`, prorated by overlap."""
        rows = self.seg.get(iid, [])
        starts = self.seg_t0.get(iid, [])
        i = max(0, bisect.bisect_right(starts, t0) - 1)
        total = 0.0
        while i < len(rows) and rows[i][0] < t1:
            a, b, tokens = rows[i]
            if b > a:
                total += tokens * overlap(a, b, t0, t1) / (b - a)
            i += 1
        return total


def bin_of(value: float, edges: list[float]) -> int:
    return bisect.bisect_right(edges, value)


def bin_labels(edges: list[float], unit: str = "") -> list[str]:
    names = [f"<{edges[0]}{unit}"]
    names += [f"{lo}-{hi}{unit}" for lo, hi in zip(edges, edges[1:])]
    names.append(f">={edges[-1]}{unit}")
    return names


def summarise(rows: list[tuple[float, float, int, int]]) -> dict[str, Any]:
    """`rows` is `(cached_fraction, recompute, ctx_start, fresh)`."""
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        "mean_cached": statistics.fmean(r[0] for r in rows),
        "share_under_5pct_cached": sum(1 for r in rows if r[0] < 0.05) / len(rows),
        "recompute_tokens": sum(r[1] for r in rows),
        "recompute_per_turn": sum(r[1] for r in rows) / len(rows),
    }
