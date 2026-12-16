"""What a paused run reports back about where it stopped."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pause:
    """A run stopped because it reached a requested time rather than finishing.

    Attributes:
        t: The time the run stopped at. A pause is at any time, once every
            event at or before the target is committed, so this is the target
            itself unless the committed clock had already moved past it. It is
            never earlier than the committed clock.
        train_version: The training version in force at that moment.
    """

    t: float
    train_version: int
