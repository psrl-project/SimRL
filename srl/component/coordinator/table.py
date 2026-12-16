"""Every tenant's GPU claim, and the queries that decide whether two tenants collide.

A claim is the set of GPUs a resource occupies while it is awake. Claims may
overlap: that overlap is exactly what makes a run colocated, so the table does
not forbid it. What must never overlap is the set of resources awake at one
instant, which is why `is_disjoint` checks a caller's target rather than the
table itself.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import cached_property


class Role(str, Enum):
    """Which side of the training loop a resource belongs to."""

    ROLLOUT = "rollout"
    TRAINING = "training"


@dataclass(frozen=True, order=True)
class ResourceId:
    """One addressable resource. `index` is a rollout instance id, or 0 for training."""

    role: Role
    index: int

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError(f"Resource index must be non-negative, got {self.index!r}.")

    def __str__(self) -> str:
        return f"{self.role.value}:{self.index}"


@dataclass(frozen=True)
class Claim:
    """The GPUs one resource occupies while it is awake."""

    resource: ResourceId
    gpus: frozenset[int]

    def __post_init__(self) -> None:
        if not self.gpus:
            raise ValueError(f"Resource {self.resource} claims no GPUs.")
        if min(self.gpus) < 0:
            raise ValueError(f"Resource {self.resource} claims a negative GPU id: {sorted(self.gpus)!r}.")


@dataclass(frozen=True)
class ResourceTable:
    """Every resource a run may use, and the GPU budget their claims draw from."""

    claims: tuple[Claim, ...]
    n_gpus: int

    def __post_init__(self) -> None:
        if not self.claims:
            raise ValueError("A resource table needs at least one claim.")
        if self.n_gpus <= 0:
            raise ValueError(f"n_gpus must be positive, got {self.n_gpus!r}.")
        ids = [claim.resource for claim in self.claims]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate resources in the table: {ids!r}.")
        for claim in self.claims:
            outside = sorted(gpu for gpu in claim.gpus if gpu >= self.n_gpus)
            if outside:
                raise ValueError(
                    f"Resource {claim.resource} claims GPUs {outside!r} outside the "
                    f"n_gpus={self.n_gpus} budget."
                )

    @cached_property
    def by_id(self) -> dict[ResourceId, Claim]:
        return {claim.resource: claim for claim in self.claims}

    @cached_property
    def gpu_owners(self) -> dict[int, frozenset[ResourceId]]:
        """Reverse index: each GPU to every resource that claims it, awake or not."""
        owners: dict[int, set[ResourceId]] = {}
        for claim in self.claims:
            for gpu in claim.gpus:
                owners.setdefault(gpu, set()).add(claim.resource)
        return {gpu: frozenset(ids) for gpu, ids in owners.items()}

    @property
    def rollout(self) -> tuple[ResourceId, ...]:
        return tuple(claim.resource for claim in self.claims if claim.resource.role is Role.ROLLOUT)

    @property
    def training(self) -> ResourceId:
        """The training singleton's id. Training is one resource by construction."""
        found = [claim.resource for claim in self.claims if claim.resource.role is Role.TRAINING]
        if len(found) != 1:
            raise ValueError(f"A resource table needs exactly one training resource, got {found!r}.")
        return found[0]

    def is_disjoint(self, resources: Iterable[ResourceId]) -> bool:
        """Whether no two of `resources` share a GPU, and each of them is in the table.

        This is the one invariant a planner cannot be trusted to respect: two awake
        resources on one GPU would simulate more hardware than the operator configured.
        """
        used: set[int] = set()
        for resource in resources:
            claim = self.by_id.get(resource)
            if claim is None:
                return False
            if used & claim.gpus:
                return False
            used |= claim.gpus
        return True

    def conflicts_of(self, resource: ResourceId) -> frozenset[ResourceId]:
        """Every other resource whose claim intersects `resource`'s claim."""
        claim = self.by_id[resource]
        conflicting: set[ResourceId] = set()
        for gpu in claim.gpus:
            conflicting |= self.gpu_owners[gpu]
        conflicting.discard(resource)
        return frozenset(conflicting)

    def describe(self, resources: Iterable[ResourceId]) -> str:
        """A compact shape such as ``2xTP2 + training:1xTP8`` for `resources`."""
        by_id = self.by_id
        hist = Counter((by_id[rid].resource.role, len(by_id[rid].gpus)) for rid in resources)
        roles = {role for role, _ in hist}
        parts = []
        for (role, width), count in sorted(hist.items(), key=lambda item: (item[0][0].value, -item[0][1])):
            label = f"{count}xTP{width}"
            if len(roles) > 1:
                label = f"{role.value}:{label}"
            parts.append(label)
        return " + ".join(parts) if parts else "(nothing awake)"

    @classmethod
    def from_slot_degrees(
        cls,
        tp_degrees: Sequence[int],
        n_gpus: int,
        training_width: int,
        shared_gpus: int = 0,
    ) -> ResourceTable:
        """Build every aligned GPU window for each rollout TP degree, plus training.

        ``{1, 2}`` on 8 GPUs gives 8 TP1 slots (one per GPU) plus 4 TP2 slots (the
        windows ``[0,1], [2,3], [4,5], [6,7]``), numbered degree by degree. Slots of
        different degrees overlap on purpose, which is what lets a run switch shapes
        without renumbering an instance.

        Args:
            tp_degrees (Sequence[int]): Every TP degree the run may use. Each must divide
                `n_gpus`.
            n_gpus (int): The rollout GPU budget every awake subset must tile.
            training_width (int): GPUs training occupies, which is its `world_size`.
            shared_gpus (int): Leading rollout GPUs training also claims.

        Raises:
            ValueError: If a degree is not positive or does not divide `n_gpus`, or if
                `shared_gpus` is out of range or not a whole number of leading slots.
        """
        degrees = sorted(set(tp_degrees))
        if not degrees:
            raise ValueError("Need at least one TP degree.")
        if n_gpus <= 0:
            raise ValueError(f"n_gpus must be positive, got {n_gpus!r}.")
        if training_width <= 0:
            raise ValueError(f"Training width must be positive, got {training_width!r}.")
        if shared_gpus < 0:
            raise ValueError(f"shared_gpus must be non-negative, got {shared_gpus!r}.")
        if shared_gpus > min(n_gpus, training_width):
            raise ValueError(
                f"shared_gpus={shared_gpus} exceeds what either side has: "
                f"rollout={n_gpus}, training={training_width}."
            )
        claims: list[Claim] = []
        index = 0
        for degree in degrees:
            if degree <= 0:
                raise ValueError(f"TP degree must be positive, got {degree!r}.")
            if n_gpus % degree != 0:
                raise ValueError(f"TP={degree} does not divide n_gpus={n_gpus}.")
            for start in range(0, n_gpus, degree):
                claims.append(
                    Claim(
                        resource=ResourceId(Role.ROLLOUT, index),
                        gpus=frozenset(range(start, start + degree)),
                    )
                )
                index += 1
        table = cls(claims=tuple(claims), n_gpus=n_gpus + training_width - shared_gpus)
        shared = frozenset(range(0, shared_gpus))
        if not table.is_disjoint(
            {
                claim.resource
                for claim in claims
                if claim.gpus <= shared
            }
        ):
            raise ValueError(f"shared_gpus={shared_gpus} does not end on a slot boundary.")
        owned = training_width - shared_gpus
        training = Claim(
            resource=ResourceId(Role.TRAINING, 0),
            gpus=shared | frozenset(range(n_gpus, n_gpus + owned)),
        )
        return cls(claims=(*claims, training), n_gpus=n_gpus + owned)

    def uniform_awake(self, tp: int) -> frozenset[ResourceId]:
        """Every rollout slot of one TP degree, the homogeneous baseline for a dynamic run."""
        matching = frozenset(
            resource
            for resource in self.rollout
            if len(self.by_id[resource].gpus) == tp
        )
        if not matching:
            raise ValueError(f"No TP={tp} slots in this table.")
        if not self.is_disjoint(matching):
            raise ValueError(f"TP={tp} slots do not tile the GPU budget disjointly.")
        return matching

    @classmethod
    def from_rollout_widths(
        cls,
        rollout_widths: Sequence[int],
        training_width: int,
        shared_gpus: int = 0,
    ) -> ResourceTable:
        """Build the static-fleet table from each instance's GPU width.

        GPUs are laid out rollout first, then whatever training owns outright. Training
        claims the first `shared_gpus` rollout GPUs plus its own block, so a rollout
        instance either shares every GPU with training or none of them.

        Args:
            rollout_widths (Sequence[int]): One GPU count per rollout instance, in id order.
            training_width (int): GPUs training occupies, which is its `world_size`.
            shared_gpus (int): Leading rollout GPUs training also claims.

        Raises:
            ValueError: If a width is not positive, or `shared_gpus` is negative,
                larger than either side, or does not end on an instance boundary.
        """
        widths = list(rollout_widths)
        if not widths:
            raise ValueError("A table needs at least one rollout instance.")
        if any(width <= 0 for width in widths):
            raise ValueError(f"Rollout widths must be positive, got {widths!r}.")
        if training_width <= 0:
            raise ValueError(f"Training width must be positive, got {training_width!r}.")
        rollout_gpus = sum(widths)
        if shared_gpus < 0:
            raise ValueError(f"shared_gpus must be non-negative, got {shared_gpus!r}.")
        if shared_gpus > min(rollout_gpus, training_width):
            raise ValueError(
                f"shared_gpus={shared_gpus} exceeds what either side has: "
                f"rollout={rollout_gpus}, training={training_width}."
            )
        boundaries = {0}
        offset = 0
        for width in widths:
            offset += width
            boundaries.add(offset)
        if shared_gpus not in boundaries:
            raise ValueError(
                f"shared_gpus={shared_gpus} does not end on an instance boundary of {widths!r}. "
                "A rollout instance either sleeps with training or does not."
            )

        claims: list[Claim] = []
        offset = 0
        for index, width in enumerate(widths):
            claims.append(
                Claim(
                    resource=ResourceId(Role.ROLLOUT, index),
                    gpus=frozenset(range(offset, offset + width)),
                )
            )
            offset += width
        owned = training_width - shared_gpus
        training_gpus = frozenset(range(0, shared_gpus)) | frozenset(range(rollout_gpus, rollout_gpus + owned))
        claims.append(Claim(resource=ResourceId(Role.TRAINING, 0), gpus=training_gpus))
        return cls(claims=tuple(claims), n_gpus=rollout_gpus + owned)
