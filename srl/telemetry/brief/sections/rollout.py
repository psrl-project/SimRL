"""The rollout-instance brief section.

`instance/*` is a step function (running/waiting/KV, held until the next sample). `rollout_step`
is a sequence of discrete, non-overlapping intervals (one per committed engine step, each with a
phase). Neither alone has the full picture: KV comes only from `instance/*`, and "what kind of
work" comes only from `rollout_step`. `_events` merges them into one event list carrying both,
with a `phase` of None wherever no `rollout_step` interval is active, which is this section's
definition of idle.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...store import JsonlStore
from ..base import BriefSection, register_brief_section, segment_to_dict
from ..segments import cut_segments, delta, fixed_bins, integrate, peak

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


def _phase_at(intervals: list[tuple[float, float, str]], t: float) -> str | None:
    for start, end, phase in intervals:
        if start <= t < end:
            return phase
    return None


def _events(store: JsonlStore, instance_id: int) -> list[dict]:
    occ = sorted(store.iter(f"instance/{instance_id}"), key=lambda r: r["t"])
    intervals = _phase_intervals(store, instance_id)
    boundary_ts = sorted({start for start, _, _ in intervals} | {end for _, end, _ in intervals})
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
    for t in boundary_ts:
        if t in occupied_ts:
            continue
        prior = [e for e in events if e["t"] <= t]
        # The most recent prior event by its own time, not the last one appended: a boundary
        # event synthesized for an earlier t sits later in this list than a genuinely more recent
        # `instance/*` sample, since the two are appended in separate passes.
        base = max(prior, key=lambda e: e["t"]) if prior else {"running": 0, "waiting": 0, "kv": 0.0, "preemptions": 0}
        events.append({"t": t, "running": base["running"], "waiting": base["waiting"], "kv": base["kv"],
                        "preemptions": base["preemptions"]})
    events.sort(key=lambda e: e["t"])
    for event in events:
        event["phase"] = _phase_at(intervals, event["t"])
    return events


def _kv_band(kv: float, kv_low: float, kv_high: float) -> str:
    if kv < kv_low:
        return "<0.5"
    return "0.5-0.9" if kv < kv_high else ">=0.9"


def _band_fn(kv_low: float, kv_high: float):
    def band(event: dict) -> tuple[str, ...]:
        waiting_band = "waiting>0" if event["waiting"] > 0 else "waiting=0"
        phase = event["phase"]
        step_band = "idle" if phase is None else _PHASE_BAND[phase]
        return (_kv_band(event["kv"], kv_low, kv_high), waiting_band, step_band)

    return band


def _attributed_steps(store: JsonlStore, instance_id: int, t0: float, t1: float) -> list[dict]:
    """`rollout_step` rows whose own end time falls in `[t0, t1)`: a step is never split."""
    return [r for r in store.iter("rollout_step") if r["instance_id"] == instance_id and t0 <= r["t"] < t1]


def _numbers_fn(store: JsonlStore, instance_id: int):
    def numbers(events, t0, t1) -> dict:
        width = t1 - t0
        steps = _attributed_steps(store, instance_id, t0, t1)
        n_prefill = sum(r["n_prefill"] for r in steps)
        n_prefill_hit = sum(r["n_prefill_hit"] for r in steps)
        n_decode = sum(r["n_decode"] for r in steps)
        return {
            "duration_s": width,
            "mean_running": integrate(events, t0, t1, lambda e: e["running"]),
            "peak_running": peak(events, t0, t1, lambda e: e["running"]),
            "mean_waiting": integrate(events, t0, t1, lambda e: e["waiting"]),
            "peak_waiting": peak(events, t0, t1, lambda e: e["waiting"]),
            "mean_kv": integrate(events, t0, t1, lambda e: e["kv"]),
            "peak_kv": peak(events, t0, t1, lambda e: e["kv"]),
            "prefill_tok_s": n_prefill / width if width else 0.0,
            "decode_tok_s": n_decode / width if width else 0.0,
            "prefix_hit_rate": n_prefill_hit / n_prefill if n_prefill else 0.0,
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
        for instance_id in _instance_ids(store):
            events = _events(store, instance_id)
            numbers_fn = _numbers_fn(store, instance_id)
            segs = cut_segments(
                events, window.t0, window.t1,
                band_fn=_band_fn(kv_low, kv_high), numbers_fn=numbers_fn, min_segment_s=min_segment_s,
            )
            segments[str(instance_id)] = [segment_to_dict(s) for s in segs]
            bins[str(instance_id)] = fixed_bins(events, window.t0, window.t1, n_bins=n_bins, numbers_fn=numbers_fn)
        return {"segments": segments, "bins": bins}
