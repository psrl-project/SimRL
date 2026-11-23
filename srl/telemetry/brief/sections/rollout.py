"""The rollout-instance brief section.

`instance/*` is a step function (running/waiting/KV, held until the next sample). `rollout_step`
is a sequence of discrete, non-overlapping intervals (one per committed engine step, each with a
phase). Neither alone has the full picture: KV comes only from `instance/*`, and "what kind of
work" comes only from `rollout_step`. `_events` merges them into one event list carrying both,
with a `phase` of None wherever no `rollout_step` interval is active, which is this section's
definition of idle. Inside a colocated training window (`offline` stream) the instance holds no
GPU, and that time is `offline` instead.
"""

from __future__ import annotations

import bisect
from typing import TYPE_CHECKING

from ...store import JsonlStore
from ..base import (
    BriefSection,
    cached_events,
    cached_offline_windows,
    cached_per_store,
    register_brief_section,
    segment_to_dict,
)
from ..segments import cut_segments, delta, fixed_bins, integrate_spans, peak, subtract_spans

if TYPE_CHECKING:
    from ..windows import TrainWindow

_PHASE_BAND = {"prefill": "prefill-heavy", "decode": "decode-heavy", "mixed": "mixed"}


def _instance_ids(store: JsonlStore) -> list[int]:
    return sorted(
        int(name.split("/", 1)[1])
        for name in store.list_streams()
        if name.startswith("instance/") and name.split("/", 1)[1].isdigit()
    )


def _phase_intervals(store: JsonlStore, instance_id: int) -> list[tuple[float, float, str]]:
    rows = [r for r in store.iter("rollout_step") if r["instance_id"] == instance_id and r["dt"] > 0]
    return sorted((r["t"] - r["dt"], r["t"], r["phase"]) for r in rows)


def _phase_at(starts: list[float], intervals: list[tuple[float, float, str]], t: float) -> str | None:
    """The phase of the interval containing `t`, found by bisecting `starts`.

    `starts` is `[start for start, _, _ in intervals]`, kept sorted by the caller. The docstring
    above calls `rollout_step` intervals non-overlapping, but real logs do not always honor that
    by more than a few microseconds: one committed step's `dt` and the next one's start do not
    always land on the exact same float, so a handful of consecutive intervals per instance can
    overlap by a sliver. The original scanned `intervals` from the front for every `t` and
    returned the FIRST (earliest-starting) one containing it, which this must still return when
    an overlap puts `t` inside more than one. A plain bisect alone would return the LATEST-
    starting one instead, disagreeing with the original on exactly those slivers. So after
    bisecting to the latest start at or before `t`, this walks backward only as long as the
    interval just before still ends after `t`, i.e. only as long as an overlap is actually
    possible, which is a handful of steps even on a run where this is common, not the whole list.
    """
    idx = bisect.bisect_right(starts, t) - 1
    if idx < 0:
        return None
    best = idx if intervals[idx][0] <= t < intervals[idx][1] else None
    j = idx - 1
    while j >= 0 and intervals[j][1] > t:
        if intervals[j][0] <= t:
            best = j
        j -= 1
    return intervals[best][2] if best is not None else None


def _events(store: JsonlStore, instance_id: int) -> list[dict]:
    return cached_events(store, ("rollout", instance_id), lambda: _build_events(store, instance_id))


def _build_events(store: JsonlStore, instance_id: int) -> list[dict]:
    occ = sorted(store.iter(f"instance/{instance_id}"), key=lambda r: r["t"])
    intervals = _phase_intervals(store, instance_id)
    starts = [start for start, _, _ in intervals]
    windows = cached_offline_windows(store)
    boundary_ts = sorted(
        {start for start, _, _ in intervals}
        | {end for _, end, _ in intervals}
        | {bound for w in windows for bound in (w.start, w.end)}
    )
    events: list[dict] = []
    for row in occ:
        events.append(
            {
                "t": row["t"],
                "running": row["num_running_reqs"],
                "waiting": row["num_waiting_reqs"],
                "kv": row.get("kv_cache_usage", 0.0),
                "preemptions": row.get("num_preemptions", 0),
            }
        )
    occupied_ts = {e["t"] for e in events}
    # `occ` and `boundary_ts` are each already sorted by t, so the most recent occupancy sample
    # at or before any boundary can be found by walking `occ` once with a single forward pointer,
    # instead of re-scanning the whole `events` list built so far for every boundary (quadratic
    # in the event count, which is what made this loop the other half of the same cost blowup
    # `_phase_at` had). A synthesized boundary event only ever copies an occupancy sample's
    # fields forward, so it never carries information `occ` alone does not already have, which is
    # what lets this pointer ignore previously synthesized boundary events and still agree with
    # the original "scan everything so far" definition exactly. One more thing the original's
    # `max(prior, key=lambda e: e["t"])` did, easy to miss: several `instance/*` samples can share
    # the exact same `t` (several things committed in one simulated instant), and `max` resolves a
    # tie to the FIRST one it meets, i.e. the oldest of that instant, not the newest. `state` is
    # therefore only overwritten on the first row of a run of equal `t`, matching that tie-break
    # instead of the newest-wins choice a naive forward walk would otherwise make.
    occ_idx = 0
    state = {"running": 0, "waiting": 0, "kv": 0.0, "preemptions": 0}
    state_t: float | None = None
    for t in boundary_ts:
        while occ_idx < len(occ) and occ[occ_idx]["t"] <= t:
            row = occ[occ_idx]
            if row["t"] != state_t:
                state = {
                    "running": row["num_running_reqs"],
                    "waiting": row["num_waiting_reqs"],
                    "kv": row.get("kv_cache_usage", 0.0),
                    "preemptions": row.get("num_preemptions", 0),
                }
                state_t = row["t"]
            occ_idx += 1
        if t in occupied_ts:
            continue
        events.append({"t": t, **state})
    events.sort(key=lambda e: e["t"])
    offline_starts = [w.start for w in windows]
    for event in events:
        event["phase"] = _phase_at(starts, intervals, event["t"])
        i = bisect.bisect_right(offline_starts, event["t"]) - 1
        event["offline"] = i >= 0 and event["t"] < windows[i].end
    return events


def _kv_band(kv: float, kv_low: float, kv_high: float) -> str:
    if kv < kv_low:
        return "<0.5"
    return "0.5-0.9" if kv < kv_high else ">=0.9"


def _band_fn(kv_low: float, kv_high: float):
    def band(event: dict) -> tuple[str, ...]:
        waiting_band = "waiting>0" if event["waiting"] > 0 else "waiting=0"
        phase = event["phase"]
        if event["offline"]:
            step_band = "offline"
        else:
            step_band = "idle" if phase is None else _PHASE_BAND[phase]
        return (_kv_band(event["kv"], kv_low, kv_high), waiting_band, step_band)

    return band


def _rollout_rows(store: JsonlStore, instance_id: int) -> tuple[list[dict], list[int], list[float]]:
    return cached_per_store(store, ("rollout_rows", instance_id), lambda: _build_rollout_rows(store, instance_id))


def _build_rollout_rows(store: JsonlStore, instance_id: int) -> tuple[list[dict], list[int], list[float]]:
    """Every `rollout_step` row for `instance_id`, in the file's own order, plus an index into it
    sorted by `t` for `_attributed_steps` to bisect without rebuilding or reordering anything.

    One instance's own rows are not always already in strict `t` order within the shared
    `rollout_step` stream: a later-committed row's own `t` can be very slightly earlier than one
    committed just before it (confirmed on a real run, about 15 milliseconds apart). Returning
    the rows in `t` order instead of file order would be an observable change for any caller
    this function's original full rescan never had, even though the only current caller only
    sums over the result, so `order` is kept separate and the match is re-sorted back to the
    original row order before it is returned.
    """
    rows = [r for r in store.iter("rollout_step") if r["instance_id"] == instance_id]
    order = sorted(range(len(rows)), key=lambda i: rows[i]["t"])
    return rows, order, [rows[i]["t"] for i in order]


def _attributed_steps(store: JsonlStore, instance_id: int, t0: float, t1: float) -> list[dict]:
    """`rollout_step` rows whose own end time falls in `[t0, t1)`, in file order: a step is never
    split.

    `cut_segments` and `fixed_bins` each call this once per segment or bin, many times per
    window. Rescanning the whole stream for every call, as this used to, is what made a brief
    with hundreds of thousands of rows per instance cost that scan's full length again for each
    of those many calls. Bisecting the one cached index from `_rollout_rows` instead costs only
    the slice each call actually needs, plus sorting that slice's row numbers back into file
    order, which costs less than the original scan unless a call's own window covers nearly the
    whole run.
    """
    rows, order, ts = _rollout_rows(store, instance_id)
    lo = bisect.bisect_left(ts, t0)
    hi = bisect.bisect_left(ts, t1)
    return [rows[i] for i in sorted(order[lo:hi])]


def _numbers_fn(store: JsonlStore, instance_id: int, holes: tuple[tuple[float, float], ...] = ()):
    """Per-segment numbers. `prefix_hit_rate` is hits over hits plus computed prefill tokens,
    since `n_prefill` counts computed tokens only.

    `holes` are the colocated training windows. They are removed from every mean and from the
    throughput denominators, so a segment straddling a step reports the rate over the time the
    GPUs belonged to rollout rather than deflating it with time they did not. `duration_s` still
    reports the segment's full width.
    """
    def numbers(events, t0, t1) -> dict:
        width = t1 - t0
        online = subtract_spans(t0, t1, holes)
        online_width = sum(end - start for start, end in online)
        steps = _attributed_steps(store, instance_id, t0, t1)
        n_prefill = sum(r["n_prefill"] for r in steps)
        n_prefill_hit = sum(r["n_prefill_hit"] for r in steps)
        n_prefill_computed = sum(r["n_prefill_computed"] for r in steps)
        n_prompt = n_prefill_hit + n_prefill_computed
        n_decode = sum(r["n_decode"] for r in steps)
        running_total, running_cover = integrate_spans(events, online, lambda e: e["running"])
        waiting_total, waiting_cover = integrate_spans(events, online, lambda e: e["waiting"])
        kv_total, kv_cover = integrate_spans(events, online, lambda e: e["kv"])
        return {
            "duration_s": width,
            "mean_running": running_total / running_cover if running_cover else 0.0,
            "peak_running": peak(events, t0, t1, lambda e: e["running"]),
            "mean_waiting": waiting_total / waiting_cover if waiting_cover else 0.0,
            "peak_waiting": peak(events, t0, t1, lambda e: e["waiting"]),
            "mean_kv": kv_total / kv_cover if kv_cover else 0.0,
            "peak_kv": peak(events, t0, t1, lambda e: e["kv"]),
            "prefill_tok_s": n_prefill / online_width if online_width else 0.0,
            "decode_tok_s": n_decode / online_width if online_width else 0.0,
            "prefix_hit_rate": n_prefill_hit / n_prompt if n_prompt else 0.0,
            "saturated_share": (sum(1 for r in steps if r["saturated"]) / len(steps)) if steps else 0.0,
            "preemptions": delta(events, t0, t1, lambda e: e["preemptions"]),
        }

    return numbers


@register_brief_section("rollout")
class Rollout(BriefSection):
    requires = ("instance",)

    def read(self, store: JsonlStore, window: TrainWindow, thresholds: dict) -> dict:
        kv_low = thresholds.get("kv_low", 0.5)
        kv_high = thresholds.get("kv_high", 0.9)
        min_segment_s = thresholds.get("min_segment_s", 1.0)
        n_bins = thresholds.get("n_bins", 10)
        segments: dict[str, list[dict]] = {}
        bins: dict[str, list[dict]] = {}
        holes = tuple((window.start, window.end) for window in cached_offline_windows(store))
        for instance_id in _instance_ids(store):
            events = _events(store, instance_id)
            numbers_fn = _numbers_fn(store, instance_id, holes)
            segs = cut_segments(
                events, window.t0, window.t1,
                band_fn=_band_fn(kv_low, kv_high), numbers_fn=numbers_fn, min_segment_s=min_segment_s,
            )
            segments[str(instance_id)] = [segment_to_dict(s) for s in segs]
            bins[str(instance_id)] = fixed_bins(events, window.t0, window.t1, n_bins=n_bins, numbers_fn=numbers_fn)
        return {"segments": segments, "bins": bins}
