"""The four states a resource can be in, and the diff that moves between awake sets.

A resource is awake, asleep, or partway through one of the two. The two
intermediate states are not decoration: a GPU is free for its next tenant only
once the departing tenant has released it, so a wake that targets a GPU someone
else is still sleeping on has to wait. Keeping the transition in the state is
what lets that ordering be arithmetic instead of a call order someone has to
maintain.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .table import ResourceId


class Lifecycle(str, Enum):
    """Where a resource is in its awake/asleep cycle."""

    AWAKE = "awake"
    ASLEEP = "asleep"
    WAKING = "waking"
    SLEEPING = "sleeping"

    @property
    def transitioning(self) -> bool:
        """Whether the resource is on its way to the other state."""
        return self is Lifecycle.WAKING or self is Lifecycle.SLEEPING

    @property
    def target(self) -> Lifecycle:
        """The state this one is heading for. Only meaningful while transitioning."""
        if self is Lifecycle.WAKING:
            return Lifecycle.AWAKE
        if self is Lifecycle.SLEEPING:
            return Lifecycle.ASLEEP
        return self


@dataclass(frozen=True)
class Transition:
    """What a change of the awake set would do, computed before anything mutates.

    `unchanged` is what makes a partial change cost the diff rather than the whole
    pool: a resource in it keeps its clocks, its KV and its readiness untouched.
    """

    to_sleep: frozenset[ResourceId] = frozenset()
    to_wake: frozenset[ResourceId] = frozenset()
    unchanged: frozenset[ResourceId] = frozenset()

    def __post_init__(self) -> None:
        overlap = self.to_sleep & self.to_wake
        if overlap:
            names = sorted(str(resource) for resource in overlap)
            raise ValueError(f"A transition cannot both sleep and wake {names!r}.")
        for name, group in (("to_sleep", self.to_sleep), ("to_wake", self.to_wake)):
            shared = group & self.unchanged
            if shared:
                names = sorted(str(resource) for resource in shared)
                raise ValueError(f"{name} overlaps unchanged on {names!r}.")

    @property
    def is_empty(self) -> bool:
        return not self.to_sleep and not self.to_wake

    @property
    def touched(self) -> frozenset[ResourceId]:
        """Every resource this transition changes."""
        return self.to_sleep | self.to_wake
