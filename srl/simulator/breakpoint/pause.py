"""What a paused run reports back about where it stopped."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pause:
    """A run stopped because it reached a requested time rather than finishing.

    Attributes:
        t: The time the run actually stopped at, which is at or after the
            requested target. The engine stops only where it was already going
            to be in a committed, aligned state, so an exact stop at the target
            is not offered.
        train_version: The training version in force at that moment.
    """

    t: float
    train_version: int
