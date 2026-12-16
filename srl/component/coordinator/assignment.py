"""The frozen catalogue: which resources each role may claim, and nothing that changes.

A `ResourceTable` describes the hardware budget and the legal slot shapes. An `Assignment`
is the catalogue itself — every role that could ever be awake, with the resources it may
hold. It is fixed for the whole run: there is no install, no version, nothing to go stale.
What changes is `Placement` (which declared roles are awake now), in `placement.py`.

Claims may overlap. That overlap is what makes a run colocated, and it is how one block of
resources can be offered to both a rollout slot and a training role. What may never overlap
is the set of roles awake at one instant, which `Placement.from_roles` enforces.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property

from srl.cost.training.base import TrainingParallelism

from .table import Resource, ResourceTable, Role, RoleKind


@dataclass(frozen=True)
class Assignment:
    """Each role's claim, plus the parallelism of every training role.

    `parallelism_of` carries an entry only for training roles: a rollout role's width is
    already its resource count.
    """

    claims: tuple[tuple[Role, frozenset[Resource]], ...]
    parallelism_of: Mapping[Role, TrainingParallelism]

    def __post_init__(self) -> None:
        by_role = dict(self.claims)
        if len(by_role) != len(self.claims):
            raise ValueError("An assignment names a role twice.")
        for role, resources in self.claims:
            if not resources:
                raise ValueError(f"Role {role} claims no resources.")
            if min(resource.index for resource in resources) < 0:
                raise ValueError(f"Role {role} claims a negative resource.")
        training = [role for role in by_role if role.kind is RoleKind.TRAINING]
        if not training:
            raise ValueError("An assignment needs at least one training role.")
        missing = sorted(str(role) for role in training if role not in self.parallelism_of)
        if missing:
            raise ValueError(f"Training roles {missing!r} have no parallelism entry.")
        extra = sorted(str(role) for role in self.parallelism_of if role.kind is not RoleKind.TRAINING)
        if extra:
            raise ValueError(f"Non-training roles {extra!r} carry a parallelism entry.")
        for role in training:
            world = self.parallelism_of[role].world_size
            if len(by_role[role]) != world:
                raise ValueError(
                    f"Training role {role} claims {len(by_role[role])} resources but its "
                    f"parallelism needs {world}."
                )

    @cached_property
    def by_role(self) -> dict[Role, frozenset[Resource]]:
        return dict(self.claims)

    @property
    def rollout(self) -> tuple[Role, ...]:
        return tuple(role for role, _ in self.claims if role.kind is RoleKind.ROLLOUT)

    @property
    def training_roles(self) -> tuple[Role, ...]:
        return tuple(role for role, _ in self.claims if role.kind is RoleKind.TRAINING)

    def claims_of(self, role: Role) -> frozenset[Resource]:
        return self.by_role[role]

    def conflicts_of(self, role: Role) -> frozenset[Role]:
        """Every other role whose claim intersects this one's."""
        resources = self.claims_of(role)
        return frozenset(
            other for other, other_resources in self.claims if other != role and other_resources & resources
        )

    def is_placement_valid(self, roles: Iterable[Role]) -> bool:
        """Whether these roles can all be awake at once: known, and pairwise resource-disjoint."""
        used: set[Resource] = set()
        for role in roles:
            resources = self.by_role.get(role)
            if resources is None or used & resources:
                return False
            used |= resources
        return True

    def describe(self, roles: Iterable[Role]) -> str:
        """A compact shape such as ``2xTP2 + training:1xTP4`` for `roles`.

        The `transition` stream embeds these strings, so they are fixed. One role's width is
        its resource count, which is its TP degree.
        """
        hist = Counter((role.kind, len(self.claims_of(role))) for role in roles)
        kinds = {kind for kind, _ in hist}
        parts = []
        for (kind, width), count in sorted(hist.items(), key=lambda item: (item[0][0].value, -item[0][1])):
            label = f"{count}xTP{width}"
            if len(kinds) > 1:
                label = f"{kind.value}:{label}"
            parts.append(label)
        return " + ".join(parts) if parts else "(nothing awake)"

    def uniform_awake(self, tp: int) -> frozenset[Role]:
        """Every rollout role of one TP degree, the homogeneous baseline for a dynamic run."""
        matching = frozenset(role for role in self.rollout if len(self.claims_of(role)) == tp)
        if not matching:
            raise ValueError(f"No TP={tp} slots in this assignment.")
        if not self.is_placement_valid(matching):
            raise ValueError(f"TP={tp} slots do not tile the resource budget disjointly.")
        return matching


def _training_resources(rollout_resources: int, world: int, shared_gpus: int) -> frozenset[Resource]:
    """Training's resources: the first `shared_gpus` rollout ones, plus its own block after them."""
    if not 0 <= shared_gpus <= min(rollout_resources, world):
        raise ValueError(
            f"shared_gpus={shared_gpus} exceeds rollout={rollout_resources} or training={world}."
        )
    owned = world - shared_gpus
    shared = frozenset(Resource(index) for index in range(shared_gpus))
    outright = frozenset(
        Resource(index) for index in range(rollout_resources, rollout_resources + owned)
    )
    return shared | outright


def static_assignment(
    table: ResourceTable,
    rollout_widths: Sequence[int],
    training: TrainingParallelism,
    shared_gpus: int = 0,
) -> Assignment:
    """The catalogue a static fleet runs on: one claim per instance width, plus training."""
    widths = list(rollout_widths)
    if not widths or any(width <= 0 for width in widths):
        raise ValueError(f"Rollout widths must be positive, got {widths!r}.")
    if sum(widths) != table.rollout_resources:
        raise ValueError(
            f"Widths {widths} do not tile rollout_resources={table.rollout_resources}."
        )
    claims: list[tuple[Role, frozenset[Resource]]] = []
    offset = 0
    for index, width in enumerate(widths):
        if width not in table.tp_degrees:
            raise ValueError(f"Instance {index} has TP={width}, which the table does not allow.")
        claims.append((Role(RoleKind.ROLLOUT, index), table.slot(width, offset)))
        offset += width
    training_role = Role(RoleKind.TRAINING, 0)
    claims.append(
        (training_role, _training_resources(table.rollout_resources, training.world_size, shared_gpus))
    )
    return Assignment(tuple(claims), {training_role: training})


def slot_degrees_assignment(
    table: ResourceTable,
    training: TrainingParallelism,
    shared_gpus: int = 0,
) -> Assignment:
    """Every slot of every configured degree, plus training. Only a subset is ever awake."""
    claims: list[tuple[Role, frozenset[Resource]]] = []
    for degree in table.tp_degrees:
        for start in range(0, table.rollout_resources, degree):
            # Instance ids run degree by degree, as they always have: TP1 slots first.
            index = (
                sum(table.rollout_resources // d for d in table.tp_degrees if d < degree)
                + start // degree
            )
            claims.append((Role(RoleKind.ROLLOUT, index), table.slot(degree, start)))
    training_role = Role(RoleKind.TRAINING, 0)
    claims.append(
        (training_role, _training_resources(table.rollout_resources, training.world_size, shared_gpus))
    )
    return Assignment(tuple(claims), {training_role: training})


def validate_assignment(table: ResourceTable, assignment: Assignment) -> None:
    """Refuse a catalogue the table does not allow."""
    for role, resources in assignment.claims:
        if role.kind is RoleKind.TRAINING:
            continue
        if not table.is_slot(resources, len(resources)):
            raise ValueError(f"Rollout role {role} does not claim a legal slot window.")
    for resource in (resource for _, resources in assignment.claims for resource in resources):
        if resource.index >= table.n_resources:
            raise ValueError(f"Role claims {resource} outside n_resources={table.n_resources}.")
