"""Colocated training windows: when the rollout instances hold no GPU because training has them.

Only a colocated simulation writes the `offline` stream, one row per training step. A run without
it, disaggregated or converted from a real system, never had its instances offline, so every
reader gets an empty list and its numbers are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

from .store import JsonlStore


@dataclass(frozen=True)
class OfflineWindow:
    """One colocated training step, from the interrupt that took the GPUs to the publish that returned them."""

    version: int
    start: float
    end: float
    rollout_to_train_s: float
    train_to_rollout_s: float
    n_interrupted: int
    reprefill_tokens: int


def offline_windows(store: JsonlStore) -> list[OfflineWindow]:
    """Every offline window in `store`, in time order. Empty for a run that wrote no `offline` stream."""
    rows = sorted(store.iter("offline"), key=lambda r: r["start"])
    return [
        OfflineWindow(
            version=r["version"],
            start=r["start"],
            end=r["end"],
            rollout_to_train_s=r["rollout_to_train_time"],
            train_to_rollout_s=r["train_to_rollout_time"],
            n_interrupted=r["n_interrupted"],
            reprefill_tokens=r["reprefill_tokens"],
        )
        for r in rows
    ]


def overlap_s(t0: float, t1: float, windows: list[OfflineWindow]) -> float:
    """Seconds of `[t0, t1)` inside any of `windows`. Training steps never overlap, so neither do these."""
    return sum(max(0.0, min(t1, w.end) - max(t0, w.start)) for w in windows)
