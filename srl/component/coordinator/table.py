"""Tenant identity, and the hardware budget a run's tenants share.

A `Resource` is one GPU, the smallest unit a lease can move between tenants. A
`ResourceTable` does not enumerate claims: it states the budget and the shapes that
are legal on it, so an `Assignment` can be checked rather than pre-baked. Who
holds which pods, and whether two tenants collide, is `Assignment`'s business.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RoleKind(str, Enum):
    """Which side of the training loop a resource belongs to."""

    ROLLOUT = "rollout"
    TRAINING = "training"


@dataclass(frozen=True, order=True)
class Role:
    """One tenant: a rollout instance or the trainer. `index` is its instance id."""

    kind: RoleKind
    index: int

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError(f"Role index must be non-negative, got {self.index!r}.")

    def __str__(self) -> str:
        return f"{self.kind.value}:{self.index}"


@dataclass(frozen=True, order=True)
class Resource:
    """One GPU, the smallest unit an assignment can move between tenants."""

    index: int

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError(f"Resource index must be non-negative, got {self.index!r}.")

    def __str__(self) -> str:
        return f"resource:{self.index}"


@dataclass(frozen=True)
class ResourceTable:
    """The hardware budget and the shapes a tenant may take on it.

    A rollout tenant's pod set is a legal slot window for its TP degree, and training may
    claim any pods. Legality is checked when an `Assignment` is validated, not here.
    """

    n_resources: int
    """Total resources, including whatever training owns outright."""

    rollout_resources: int
    """Leading resources the rollout slots tile. Training's outright block starts after them."""

    tp_degrees: tuple[int, ...] = (1,)

    def __post_init__(self) -> None:
        if self.n_resources <= 0:
            raise ValueError(f"n_resources must be positive, got {self.n_resources!r}.")
        if not 0 < self.rollout_resources <= self.n_resources:
            raise ValueError(
                f"rollout_resources={self.rollout_resources} must be in (0, n_resources={self.n_resources}]."
            )
        if not self.tp_degrees:
            raise ValueError("Need at least one TP degree.")
        degrees = tuple(sorted(set(self.tp_degrees)))
        for degree in degrees:
            if degree <= 0 or self.rollout_resources % degree != 0:
                raise ValueError(f"TP={degree} does not divide rollout_gpus={self.rollout_resources}.")
        # Normalised, because `slot_degrees_assignment` numbers slots degree by degree.
        object.__setattr__(self, "tp_degrees", degrees)

    def slot(self, tp: int, start: int) -> frozenset[Resource]:
        """The pods of the TP=`tp` slot beginning at `start`. Must be aligned and in budget."""
        if tp not in self.tp_degrees:
            raise ValueError(f"TP={tp} is not a configured degree {self.tp_degrees}.")
        if start < 0 or start % tp != 0 or start + tp > self.rollout_resources:
            raise ValueError(f"TP={tp} slot at {start} is not an aligned window of the rollout budget.")
        return frozenset(Resource(index) for index in range(start, start + tp))

    def is_slot(self, pods: frozenset[Resource], tp: int) -> bool:
        """Whether `pods` is exactly one aligned window of degree `tp`."""
        if tp not in self.tp_degrees or len(pods) != tp:
            return False
        start = min(pod.index for pod in pods)
        if start % tp != 0 or start + tp > self.rollout_resources:
            return False
        return self.slot(tp, start) == pods

    def slots_of_degree(self, tp: int) -> tuple[frozenset[Resource], ...]:
        return tuple(self.slot(tp, start) for start in range(0, self.rollout_resources, tp))
