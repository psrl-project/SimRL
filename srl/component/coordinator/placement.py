"""Which role holds each resource right now, as a value that cannot double-book one.

An `Assignment` is the frozen catalogue: every role that could ever be awake, with the
resources it may hold, overlaps allowed. A `Placement` is one cut of that catalogue — the
roles awake at a single instant — and because it maps each `Resource` to at most one `Role`,
resource-disjointness is a property of the data structure rather than a check a caller has to
remember. What changes at a switch is the `Placement`, and nothing else.

`Placement.diff` is what the executor acts on: it names every resource that changed hands,
so the cost of a switch is read off one comparison and never from re-resolving claims.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property

from .assignment import Assignment
from .table import Resource, Role, RoleKind


@dataclass(frozen=True)
class PlacementDiff:
    """What changed between two placements, per resource and per role."""

    moved: Mapping[Resource, tuple[Role | None, Role | None]]
    """Resource -> (who held it before, who holds it now). A side is None when idle."""

    releasing: frozenset[Role]
    """Roles that lost at least one resource. They must sleep before the new holders wake."""

    acquiring: frozenset[Role]
    """Roles that gained at least one resource. They wake once the releasing side is down."""

    @property
    def is_empty(self) -> bool:
        return not self.moved


@dataclass(frozen=True)
class Placement:
    """The roles awake right now, keyed by the resource each one holds.

    A resource absent from `by_resource` is idle. Each resource maps to exactly one role, so
    two roles can never be awake on the same resource — the invariant a switch has to respect
    is this type's shape, not a validation step.
    """

    by_resource: Mapping[Resource, Role]

    def __post_init__(self) -> None:
        # Copied so a caller's later mutation cannot reach through the placement, and set on
        # the instance so `from_roles` can hand a plain dict in. `frozen=True` still stops the
        # field from being rebound.
        object.__setattr__(self, "by_resource", dict(self.by_resource))

    @classmethod
    def empty(cls) -> "Placement":
        return cls({})

    @classmethod
    def from_roles(cls, assignment: Assignment, roles: Iterable[Role]) -> "Placement":
        """The placement where exactly `roles` are awake, each holding the resources it claims.

        Args:
            assignment: The catalogue the roles belong to. A role's resources are read from it.
            roles: The roles to make awake. They must all be in the catalogue and pairwise
                resource-disjoint, and at most one may be a training role.

        Raises:
            ValueError: If a role is unknown, two share a resource, or two training roles are
                awake at once.
        """
        by_resource: dict[Resource, Role] = {}
        training: list[Role] = []
        for role in roles:
            resources = assignment.by_role.get(role)
            if resources is None:
                raise ValueError(f"Role {role} is not in the assignment.")
            for resource in resources:
                holder = by_resource.get(resource)
                if holder is not None and holder != role:
                    raise ValueError(
                        f"Roles {holder} and {role} both hold {resource}; a placement is resource-disjoint."
                    )
                by_resource[resource] = role
            if role.kind is RoleKind.TRAINING:
                training.append(role)
        if len(training) > 1:
            raise ValueError(f"At most one training role may be awake, got {sorted(map(str, training))!r}.")
        return cls(by_resource)

    @cached_property
    def roles(self) -> frozenset[Role]:
        """The roles awake, in no particular order."""
        return frozenset(self.by_resource.values())

    def rollout_roles(self) -> frozenset[Role]:
        """The rollout half of `roles`, the set a within-pool planner reasons about."""
        return frozenset(role for role in self.roles if role.kind is RoleKind.ROLLOUT)

    def resources_of(self, role: Role) -> frozenset[Resource]:
        """Every resource `role` currently holds. Empty when it is asleep."""
        return frozenset(resource for resource, holder in self.by_resource.items() if holder == role)

    def is_consistent(self, assignment: Assignment) -> bool:
        """Whether every awake role holds exactly the resources the catalogue gives it.

        A `Placement` can be hand-built, and one whose resource set disagrees with the
        catalogue would let a switch sleep only part of a role. The executor checks this once
        on a plan it receives.
        """
        for role in self.roles:
            resources = assignment.by_role.get(role)
            if resources is None or resources != self.resources_of(role):
                return False
        return True

    def diff(self, other: "Placement") -> PlacementDiff:
        """What changed from this placement to `other`."""
        moved: dict[Resource, tuple[Role | None, Role | None]] = {}
        releasing: set[Role] = set()
        acquiring: set[Role] = set()
        for resource in self.by_resource.keys() | other.by_resource.keys():
            before = self.by_resource.get(resource)
            after = other.by_resource.get(resource)
            if before == after:
                continue
            moved[resource] = (before, after)
            if before is not None:
                releasing.add(before)
            if after is not None:
                acquiring.add(after)
        return PlacementDiff(
            moved=MappingProxyType(moved),
            releasing=frozenset(releasing),
            acquiring=frozenset(acquiring),
        )
