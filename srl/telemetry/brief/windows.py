"""Training-step windows: the interval between one weight publish and the next.

Publish, not train start, is the boundary: under async RL rollout and training overlap, publish
is the instant rollout sees the new version. The simulator's own `write_train` always has
`t == end == self.t`, and the psrl and verl converters write no `t` at all, only `start`/`end`,
so windows are cut from `end` alone.

When the `transition` stream says how long the publish took to hand the GPUs back, the window
ends there instead: rollout can serve again at that instant, and the next window's wait starts
from it. A store without transitions keeps the plain publish boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..offline import training_windows as handover_windows
from ..store import JsonlStore


@dataclass(frozen=True)
class TrainWindow:
    """One training-step window: from the previous publish to this one."""

    version: int
    t0: float
    t1: float
    duration_s: float
    wait_s: float
    """Time training sat idle before this step started, within this window."""
    active_s: float
    """Time this step actually spent computing, within this window."""


def training_windows(store: JsonlStore, t_start: float = 0.0) -> list[TrainWindow]:
    """
    Cut the run into one window per `train` row, in publish order.

    Args:
        store (JsonlStore): A finished run's log store.
        t_start (float): The instant the first window starts at. Zero for a full run. A zoom
            bundle's logs begin partway through its parent, so its first window starts there.

    Returns:
        list[TrainWindow]: Empty if the run wrote no `train` stream.
    """
    rows = sorted(store.iter("train"), key=lambda r: r["end"])
    rollout_ready = {window.version: window.rollout_ready for window in handover_windows(store)}
    out = []
    t0 = t_start
    for row in rows:
        t1 = max(row["end"], rollout_ready.get(row["version"], row["end"]))
        wait_s = max(0.0, row["start"] - t0)
        active_s = max(0.0, t1 - row["start"])
        out.append(
            TrainWindow(
                version=row["version"],
                t0=t0,
                t1=t1,
                duration_s=t1 - t0,
                wait_s=wait_s,
                active_s=active_s,
            )
        )
        t0 = t1
    return out
