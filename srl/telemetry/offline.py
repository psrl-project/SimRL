"""When a rollout instance held no GPU, and how one training step's handovers were spent.

Offline time is per instance, not per fleet: under a partial overlap only the instances on
the shared GPUs stop serving, so a fleet-wide window would charge training's occupancy to
instances that never noticed it. The `lifecycle` stream is the source, because it records the
moment routing closed on an instance and the moment it could serve again.

A step's handover durations come from the `transition` stream instead, since they span both
sides of the boundary and no single instance's lifecycle row carries them.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from .store import JsonlStore


@dataclass(frozen=True)
class OfflineWindow:
    """One stretch one rollout instance could not serve, from routing closing to its wake completing."""

    instance_id: int
    start: float
    end: float


@dataclass(frozen=True)
class TrainingWindow:
    """One training step as the GPUs saw it, from taking them to everyone being able to serve again."""

    version: int
    take: float
    train_start: float
    publish: float
    rollout_ready: float

    @property
    def rollout_to_train_s(self) -> float:
        """Seconds from closing routing to training's first usable instant."""
        return self.train_start - self.take

    @property
    def train_to_rollout_s(self) -> float:
        """Seconds from the publish to the last woken instance being able to serve."""
        return max(0.0, self.rollout_ready - self.publish)


def offline_windows(store: JsonlStore) -> list[OfflineWindow]:
    """Every instance's offline stretches, in time order. Empty when nothing ever slept."""
    windows: list[OfflineWindow] = []
    open_at: dict[int, float] = {}
    last_t = 0.0
    for row in store.iter("lifecycle"):
        last_t = max(last_t, row["t"])
        if row.get("role") != "rollout":
            continue
        instance_id = row["instance_id"]
        state = row["state"]
        if state == "sleeping":
            open_at.setdefault(instance_id, row["t"])
        elif state == "awake" and instance_id in open_at:
            start = open_at.pop(instance_id)
            if row["t"] > start:
                windows.append(OfflineWindow(instance_id=instance_id, start=start, end=row["t"]))
    # An instance still asleep when the run ends was offline until the end.
    for instance_id, start in open_at.items():
        if last_t > start:
            windows.append(OfflineWindow(instance_id=instance_id, start=start, end=last_t))
    windows.sort(key=lambda w: (w.start, w.instance_id))
    return windows


def instance_offline_spans(store: JsonlStore, instance_id: int) -> tuple[tuple[float, float], ...]:
    """`(start, end)` pairs for one instance, ready for a bisect over `start`."""
    return tuple(
        (window.start, window.end)
        for window in offline_windows(store)
        if window.instance_id == instance_id
    )


def training_windows(store: JsonlStore) -> list[TrainingWindow]:
    """Every training step, paired with the transition that took the GPUs and the one that returned them.

    A training transition carries the version of the step it begins. The publish that follows
    it has already advanced the counter, so it belongs to the previous version.
    """
    windows: list[TrainingWindow] = []
    pending: dict | None = None
    for row in sorted(store.iter("transition"), key=lambda r: r["t"]):
        reason = row.get("reason")
        if reason == "training":
            pending = row
            continue
        if reason != "publish" or pending is None:
            continue
        if row["version"] != pending["version"] + 1:
            continue
        ready = row.get("ready") or {}
        rollout_ready = [
            when
            for resource, when in ready.items()
            if resource.startswith("rollout:")
        ]
        train_ready = pending.get("ready", {}).get("training:0", pending["t"])
        windows.append(
            TrainingWindow(
                version=row["version"],
                take=pending["t"],
                train_start=train_ready,
                publish=row["t"],
                rollout_ready=max(rollout_ready) if rollout_ready else row["t"],
            )
        )
        pending = None
    return windows


@dataclass(frozen=True)
class OfflineTimeline:
    """Total offline seconds as a piecewise-linear function of time.

    `bounds` holds the sorted breakpoints, `prefix` the offline seconds at each
    breakpoint, and `slopes` how many windows are active just after it. Each
    window contributes its own intersection, so overlapping windows stay additive
    and match `overlap_s` rather than collapsing into a merged union.
    """

    bounds: tuple[float, ...]
    prefix: tuple[float, ...]
    slopes: tuple[int, ...]

    def before(self, t: float) -> float:
        """
        Total offline seconds before `t` across the windows.

        Args:
            t (float): The time to accumulate up to.

        Returns:
            float: Offline seconds in `(-inf, t)`.
        """
        i = bisect_right(self.bounds, t) - 1
        if i < 0:
            return 0.0
        return self.prefix[i] + self.slopes[i] * (t - self.bounds[i])


def offline_timeline(windows: list[OfflineWindow]) -> OfflineTimeline:
    """
    Build the offline measure over `windows`.

    Args:
        windows (list[OfflineWindow]): Instance windows, in any order.

    Returns:
        OfflineTimeline: A timeline whose `before` method costs one bisect per query.
    """
    events: list[tuple[float, int]] = []
    for window in windows:
        if window.end <= window.start:
            continue
        events.append((window.start, 1))
        events.append((window.end, -1))
    events.sort()

    bounds: list[float] = []
    prefix: list[float] = []
    slopes: list[int] = []
    value = 0.0
    slope = 0
    previous = 0.0
    i = 0
    while i < len(events):
        time = events[i][0]
        value += slope * (time - previous)
        delta = 0
        while i < len(events) and events[i][0] == time:
            delta += events[i][1]
            i += 1
        slope += delta
        bounds.append(time)
        prefix.append(value)
        slopes.append(slope)
        previous = time
    return OfflineTimeline(tuple(bounds), tuple(prefix), tuple(slopes))


def overlap_s(t0: float, t1: float, windows: list[OfflineWindow]) -> float:
    """Seconds of `[t0, t1)` inside any of `windows`, summed per window."""
    if t1 <= t0:
        return 0.0
    timeline = offline_timeline(windows)
    return timeline.before(t1) - timeline.before(t0)
