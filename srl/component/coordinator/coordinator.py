"""The one component that owns every awake-set change, and the time each takes.

Nothing else decides whether a rollout instance serves. The router asks this component, the
training boundary asks it for a transition, and its own queue entry is what turns a sleep or
wake into a fact at a known instant. That is the whole difference from a placement flag: a
flag says what is true now, while a transition says what will be true and when.

The state is a `Placement`: one role per resource, resource-disjoint by construction. The
catalogue an assignment describes never changes, so there is no install and no version —
only which declared roles are awake.

Lifecycle state lives on resources, keyed by the role that occupies them. Two roles share a
resource whenever a run is colocated, and a switch has the sleeper and the waker in flight on
it at once, so a resource records one state per role rather than one state overall. A role's
resources always move together, which keeps its own state a single value.

Like `TrainingSystem`, this component never revises a scheduled transition, so
`has_speculation` is permanently false. `apply` must run at a committed point with the engine
queue dead or about to be rebuilt, because it moves the very times the queue entries were
pushed for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ..base import Component, QueueEntry
from ..rollout.engine import ComponentKind, Request
from .assignment import Assignment
from .cost import LifecycleCost
from .lifecycle import Lifecycle, Transition
from .placement import Placement
from .table import Resource, ResourceTable, Role, RoleKind


@dataclass(frozen=True)
class CoordinatorEvent:
    """The soonest role finishing a sleep or wake."""

    t: float
    role: Role


@dataclass
class _RoleState:
    """One role's lifecycle on one resource."""

    lifecycle: Lifecycle
    ready_at: float = 0.0


class Coordinator(Component):
    """Owns every resource's lifecycle and times the roles' transitions between states."""

    kind: ClassVar[ComponentKind] = ComponentKind.COORDINATOR

    def __init__(
        self,
        table: ResourceTable,
        assignment: Assignment,
        cost: LifecycleCost,
        awake: frozenset[Role],
    ) -> None:
        """
        Args:
            table (ResourceTable): The hardware budget every resource's lifecycle is kept for.
            assignment (Assignment): The frozen catalogue of roles and their claims.
            cost (LifecycleCost): Seconds charged to each sleep and wake.
            awake (frozenset[Role]): Roles serving at `t=0`. They must be resource-disjoint,
                which is why a colocated run starts with training asleep.

        Raises:
            ValueError: If `awake` names a role the assignment does not hold, or two roles
                that share a resource.
        """
        self.cid = 0
        self.table = table
        self.cost = cost
        self._assignment = assignment
        self._placement = Placement.from_roles(assignment, awake)
        self._by_resource: dict[Resource, dict[Role, _RoleState]] = {
            resource: {
                role: _RoleState(Lifecycle.AWAKE if role in self._placement.roles else Lifecycle.ASLEEP)
                for role in assignment.by_role
                if resource in assignment.claims_of(role)
            }
            for resource in (Resource(index) for index in range(table.n_resources))
        }
        self._last_ready_at: float | None = None
        self.last_ready: frozenset[Role] = frozenset()
        """Roles this component last made fully awake or fully asleep."""
        self.last_awake: frozenset[Role] = frozenset()
        """Those of them that finished waking. Kept apart from the sleepers because a caller
        reacting to a wake must not react to a sleep at the same instant."""

    # --- queries ---------------------------------------------------------

    @property
    def assignment(self) -> Assignment:
        """The frozen catalogue. Fixing the fleet at construction means this never changes."""
        return self._assignment

    @property
    def placement(self) -> Placement:
        """The roles the last applied transition asked to serve, even while it is in flight."""
        return self._placement

    def lifecycle_of(self, role: Role) -> Lifecycle:
        """The role's current state, read off its own occupancy of its resources."""
        return self._role_state(role)[0]

    def ready_at(self, role: Role) -> float:
        """When the role's in-flight transition completes. Meaningful only while transitioning."""
        return self._role_state(role)[1]

    def is_awake(self, role: Role) -> bool:
        """Whether the role is fully awake and may serve. A role outside the catalogue cannot."""
        return role in self._assignment.by_role and self.lifecycle_of(role) is Lifecycle.AWAKE

    def is_routable(self, instance_id: int) -> bool:
        """Whether a rollout instance may receive a request."""
        return self.is_awake(Role(RoleKind.ROLLOUT, instance_id))

    def snapshot(self) -> dict[str, tuple[str, float]]:
        """Every role's lifecycle and readiness, as plain values for a digest."""
        snapshot: dict[str, tuple[str, float]] = {}
        for role in sorted(self._assignment.by_role):
            lifecycle, ready_at = self._role_state(role)
            snapshot[str(role)] = (lifecycle.value, ready_at)
        return snapshot

    def _role_state(self, role: Role) -> tuple[Lifecycle, float]:
        """The role's lifecycle and readiness, from the state of every resource it claims.

        Terminal states report zero readiness. While a transition is in flight its closing
        state is reported at the latest resource, so a caller sees the role, not its resources.
        """
        states = [self._by_resource[resource][role] for resource in self._assignment.claims_of(role)]
        lifecycles = {state.lifecycle for state in states}
        if lifecycles == {Lifecycle.AWAKE}:
            return Lifecycle.AWAKE, 0.0
        if lifecycles == {Lifecycle.ASLEEP}:
            return Lifecycle.ASLEEP, 0.0
        closing = Lifecycle.WAKING if Lifecycle.WAKING in lifecycles else Lifecycle.SLEEPING
        return closing, max(state.ready_at for state in states)

    def _free_at(self, resource: Resource, t: float) -> float:
        """The earliest instant `resource` can be occupied again: `t`, or its last tenant leaves.

        Every role in flight on the resource counts, not only this transition's sleepers, so a
        wake cannot overtake a sleep an earlier transition started.
        """
        free = t
        for state in self._by_resource[resource].values():
            if state.lifecycle.transitioning:
                free = max(free, state.ready_at)
        return free

    # --- planning --------------------------------------------------------

    def plan(self, target: frozenset[Role]) -> Transition:
        """Diff the placement against `target` without changing anything.

        Args:
            target (frozenset[Role]): The roles the caller wants awake after this transition.
                They must be resource-disjoint, since sleepers release their resources before
                wakers take them.

        Raises:
            ValueError: If `target` names an unknown role or is not resource-disjoint.
        """
        target = frozenset(target)
        unknown = sorted(str(role) for role in target - set(self._assignment.by_role))
        if unknown:
            raise ValueError(f"Target awake set names roles outside the assignment: {unknown!r}.")
        if not self._assignment.is_placement_valid(target):
            raise ValueError(
                f"Target awake set {sorted(str(r) for r in target)!r} is not resource-disjoint."
            )
        current = self._placement.roles
        return Transition(
            to_sleep=current - target,
            to_wake=target - current,
            unchanged=current & target,
        )

    def plan_serving(self, required: frozenset[Role]) -> Transition:
        """The transition that makes `required` servable, sleeping whatever conflicts with it.

        Everything already awake stays awake unless a required role's claim collides with it,
        so a partial change costs only the roles that actually have to move.
        """
        required = frozenset(required)
        keep = set(self._placement.roles) | set(required)
        for role in required:
            keep -= self._assignment.conflicts_of(role)
        keep |= required
        return self.plan(frozenset(keep))

    def apply(
        self,
        transition: Transition,
        t: float,
        rollout_weight_load_s: float = 0.0,
    ) -> dict[Role, float]:
        """Commit `transition` at `t`, scheduling each completion from the resources' own clocks.

        A waker starts only once every role in flight on its resources is done, which is what
        makes sleep strictly precede wake without any caller ordering them.

        Args:
            transition (Transition): A transition from `plan` against the current placement.
            t (float): When the transition is requested.
            rollout_weight_load_s (float): Extra seconds a rollout wake needs to load the
                published weights before it can serve.

        Returns:
            dict[Role, float]: When each touched role reaches its target state.

        Raises:
            ValueError: If `transition` no longer matches the current placement.
        """
        current = self._placement.roles
        if transition.to_sleep - current:
            stale = sorted(str(role) for role in transition.to_sleep - current)
            raise ValueError(f"Transition sleeps roles that are not awake: {stale!r}.")
        if transition.to_wake & current:
            stale = sorted(str(role) for role in transition.to_wake & current)
            raise ValueError(f"Transition wakes roles that are already awake: {stale!r}.")
        if rollout_weight_load_s < 0:
            raise ValueError(f"rollout_weight_load_s must be non-negative, got {rollout_weight_load_s!r}.")

        ready: dict[Role, float] = {}
        for role in transition.to_sleep:
            for resource in self._assignment.claims_of(role):
                state = self._by_resource[resource][role]
                start = max(t, state.ready_at) if state.lifecycle.transitioning else t
                state.lifecycle = Lifecycle.SLEEPING
                state.ready_at = start + self.cost.sleep_s(role.kind)
                ready[role] = max(ready.get(role, 0.0), state.ready_at)
        for role in transition.to_wake:
            extra = rollout_weight_load_s if role.kind is RoleKind.ROLLOUT else 0.0
            for resource in self._assignment.claims_of(role):
                state = self._by_resource[resource][role]
                start = self._free_at(resource, t)
                state.lifecycle = Lifecycle.WAKING
                state.ready_at = start + self.cost.wake_s(role.kind) + extra
                ready[role] = max(ready.get(role, 0.0), state.ready_at)
        self._placement = Placement.from_roles(
            self._assignment, (current - transition.to_sleep) | transition.to_wake
        )
        return ready

    # --- Component -------------------------------------------------------

    @property
    def has_speculation(self) -> bool:
        """Always False. A scheduled completion is a fact, not a guess nothing can revise."""
        return False

    def speculate(
        self,
        version: int,
        bound: QueueEntry | None = None,
    ) -> CoordinatorEvent | None:
        """The soonest in-flight transition completion, or None when nothing is moving."""
        pending: list[tuple[float, str, int, Role]] = []
        for role in self._assignment.by_role:
            lifecycle, ready_at = self._role_state(role)
            if lifecycle.transitioning:
                pending.append((ready_at, role.kind.value, role.index, role))
        if not pending:
            self._last_ready_at = None
            return None
        ready_at, _, _, role = min(pending)
        self._last_ready_at = ready_at
        return CoordinatorEvent(t=ready_at, role=role)

    def commit(self) -> Request | None:
        """Every transition due at the speculated instant reaches its target state."""
        t = self._last_ready_at
        assert t is not None, "commit() called with nothing speculated."
        done: list[Role] = []
        for role in self._assignment.by_role:
            lifecycle, ready_at = self._role_state(role)
            if lifecycle.transitioning and ready_at <= t:
                done.append(role)
        for role in done:
            target = self.lifecycle_of(role).target
            for resource in self._assignment.claims_of(role):
                self._by_resource[resource][role].lifecycle = target
        self._last_ready_at = None
        self.last_ready = frozenset(done)
        self.last_awake = frozenset(
            role for role in done if self.lifecycle_of(role) is Lifecycle.AWAKE
        )
        return None

    def rollback(self) -> None:
        raise AssertionError("Coordinator's speculation is never invalidated by anything else")
