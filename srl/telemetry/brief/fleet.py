"""Stragglers, the tail and per-instance imbalance, from instance/rollout_step streams alone."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from ..store import JsonlStore


@dataclass(frozen=True)
class Straggler:
    instance_id: int
    last_active: float
    excess_s: float


def _rollout_segments(store: JsonlStore) -> dict[int, list[tuple[float, float, int]]]:
    out: dict[int, list[tuple[float, float, int]]] = {}
    for rec in store.iter("rollout_step"):
        end = rec["t"]
        out.setdefault(rec["instance_id"], []).append((end - rec["dt"], end, rec["n_tokens"]))
    for segments in out.values():
        segments.sort()
    return out


def fleet_summary(store: JsonlStore, straggler_s: float) -> dict:
    """
    Describe how evenly the fleet carried the run.

    Args:
        store (JsonlStore): A finished run's log store.
        straggler_s (float): An instance whose last activity is this much later than the median is a straggler.

    Returns:
        dict: `stragglers`, `tail_s` (first-to-last "went idle for good"), `imbalance` per instance.
    """
    segments = _rollout_segments(store)
    last_active = {iid: max(t1 for _, t1, _ in runs) for iid, runs in segments.items() if runs}
    imbalance = {
        str(iid): {
            "busy_s": sum(t1 - t0 for t0, t1, _ in runs),
            "tokens": sum(tok for _, _, tok in runs),
            "last_active": last_active[iid],
        }
        for iid, runs in segments.items()
        if runs
    }
    if not last_active:
        return {"stragglers": [], "tail_s": 0.0, "imbalance": {}}
    median = statistics.median(last_active.values())
    stragglers = [
        {"instance_id": iid, "last_active": t, "excess_s": t - median}
        for iid, t in sorted(last_active.items())
        if t - median > straggler_s
    ]
    tail_s = max(last_active.values()) - min(last_active.values())
    return {"stragglers": stragglers, "tail_s": tail_s, "imbalance": imbalance}
