"""The one component that owns every awake-set change, and the time each takes.

Nothing else decides whether a rollout instance serves. The router asks this
component, the training boundary asks it for a transition, and its own queue
entry is what turns a sleep or wake into a fact at a known instant. That is the
whole difference from a placement flag: a flag says what is true now, while a
transition says what will be true and when, which is what a GPU handover
actually is.

Like `TrainingSystem`, this component never revises a scheduled transition, so
`has_speculation` is permanently false. `apply` must run at a committed point
with the engine queue dead or about to be rebuilt, because it moves the very
times the queue entries were pushed for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ..base import Component, QueueEntry
from ..rollout.engine import ComponentKind, Request
from .cost import LifecycleCost
from .lifecycle import Lifecycle, Transition
from .table import ResourceId, ResourceTable, Role


@dataclass(frozen=True)
class CoordinatorEvent:
    """The soonest resource finishing a sleep or wake."""

    t: float
    resource: ResourceId


@dataclass
class _ResourceState:
    lifecycle: Lifecycle
    ready_at: float = 0.0


class Coordinator(Component):
    """Owns every resource's lifecycle and times the transitions between states."""

    kind: ClassVar[ComponentKind] = ComponentKind.COORDINATOR

    def __init__(
        self,
        table: ResourceTable,
        cost: LifecycleCost,
        awake: frozenset[ResourceId],
    ) -> None:
        """
        Args:
            table (ResourceTable): Every resource and the GPUs it claims.
            cost (LifecycleCost): Seconds charged to each sleep and wake.
            awake (frozenset[ResourceId]): Resources serving at `t=0`. They must be
                GPU-disjoint, which is why a colocated run starts with training asleep.
        """
        unknown = sorted(str(resource) for resource in awake - set(table.by_id))
        if unknown:
            raise ValueError(f"Initial awake set names resources outside the table: {unknown!r}.")
        if not table.is_disjoint(awake):
            raise ValueError(f"Initial awake set {sorted(str(r) for r in awake)!r} is not GPU-disjoint.")
        self.cid = 0
        self.table = table
        self.cost = cost
        self._states: dict[ResourceId, _ResourceState] = {
            resource: _ResourceState(Lifecycle.AWAKE if resource in awake else Lifecycle.ASLEEP)
            for resource in table.by_id
        }
        self._desired: frozenset[ResourceId] = frozenset(awake)
        self._last_ready_at: float | None = None
        self.last_ready: frozenset[ResourceId] = frozenset()
        """Resources this component last made fully awake or fully asleep."""
        self.last_awake: frozenset[ResourceId] = frozenset()
        """Those of them that finished waking. Kept apart from the sleepers because a caller
        reacting to a wake must not react to a sleep at the same instant."""

    # --- queries ---------------------------------------------------------

    @property
    def desired(self) -> frozenset[ResourceId]:
        """The awake set the last applied transition asked for, even while it is in flight."""
        return self._desired

    @property
    def awake(self) -> frozenset[ResourceId]:
        """Resources fully awake right now. A resource mid-wake is not routable yet."""
        return frozenset(
            resource for resource, state in self._states.items() if state.lifecycle is Lifecycle.AWAKE
        )

    def lifecycle_of(self, resource: ResourceId) -> Lifecycle:
        """The resource's current state."""
        return self._states[resource].lifecycle

    def ready_at(self, resource: ResourceId) -> float:
        """When the resource's in-flight transition completes. Meaningful only while transitioning."""
        return self._states[resource].ready_at

    def is_awake(self, resource: ResourceId) -> bool:
        """Whether the resource is fully awake and may serve."""
        return self._states[resource].lifecycle is Lifecycle.AWAKE

    def is_routable(self, instance_id: int) -> bool:
        """Whether a rollout instance may receive a request."""
        return self.is_awake(ResourceId(Role.ROLLOUT, instance_id))

    def awake_rollout(self) -> tuple[int, ...]:
        """Instance ids a placement may consider, in id order."""
        return tuple(
            resource.index
            for resource in sorted(self.awake)
            if resource.role is Role.ROLLOUT
        )

    def snapshot(self) -> dict[str, tuple[str, float]]:
        """Every resource's lifecycle and readiness, as plain values for a digest."""
        return {
            str(resource): (state.lifecycle.value, state.ready_at)
            for resource, state in sorted(self._states.items())
        }

    # --- planning --------------------------------------------------------

    def plan(self, target: frozenset[ResourceId]) -> Transition:
        """Diff the desired awake set against `target` without changing anything.

        Args:
            target (frozenset[ResourceId]): The awake set the caller wants after the
                transition. It must be GPU-disjoint, since sleepers release their GPUs
                before wakers take them.

        Raises:
            ValueError: If `target` names an unknown resource or is not GPU-disjoint.
        """
        target = frozenset(target)
        unknown = sorted(str(resource) for resource in target - set(self.table.by_id))
        if unknown:
            raise ValueError(f"Target awake set names resources outside the table: {unknown!r}.")
        if not self.table.is_disjoint(target):
            raise ValueError(f"Target awake set {sorted(str(r) for r in target)!r} is not GPU-disjoint.")
        return Transition(
            to_sleep=self._desired - target,
            to_wake=target - self._desired,
            unchanged=self._desired & target,
        )

    def plan_serving(self, required: frozenset[ResourceId]) -> Transition:
        """The transition that makes `required` servable, sleeping whatever conflicts with it.

        Everything already desired stays desired unless a required resource's claim
        collides with it, so a partial change costs only the resources that actually
        have to move.
        """
        required = frozenset(required)
        keep = set(self._desired) | set(required)
        for resource in required:
            keep -= self.table.conflicts_of(resource)
        keep |= required
        return self.plan(frozenset(keep))

    def apply(
        self,
        transition: Transition,
        t: float,
        rollout_weight_load_s: float = 0.0,
    ) -> dict[ResourceId, float]:
        """Commit `transition` at `t`, scheduling each completion from the sleepers' clocks.

        A waker starts only once every conflicting sleeper has released its GPUs, which
        is what makes sleep strictly precede wake without any caller ordering them.

        Args:
            transition (Transition): A transition from `plan` against the current desire.
            t (float): When the transition is requested.
            rollout_weight_load_s (float): Extra seconds a rollout wake needs to load
                the published weights before it can serve.

        Returns:
            dict[ResourceId, float]: When each touched resource reaches its target state.

        Raises:
            ValueError: If `transition` no longer matches the desired awake set.
        """
        if transition.to_sleep - self._desired:
            stale = sorted(str(resource) for resource in transition.to_sleep - self._desired)
            raise ValueError(f"Transition sleeps resources that are not desired: {stale!r}.")
        if transition.to_wake & self._desired:
            stale = sorted(str(resource) for resource in transition.to_wake & self._desired)
            raise ValueError(f"Transition wakes resources that are already desired: {stale!r}.")
        if rollout_weight_load_s < 0:
            raise ValueError(f"rollout_weight_load_s must be non-negative, got {rollout_weight_load_s!r}.")

        ready: dict[ResourceId, float] = {}
        for resource in transition.to_sleep:
            state = self._states[resource]
            start = max(t, state.ready_at) if state.lifecycle.transitioning else t
            state.lifecycle = Lifecycle.SLEEPING
            state.ready_at = start + self.cost.sleep_s(resource.role)
            ready[resource] = state.ready_at
        for resource in transition.to_wake:
            state = self._states[resource]
            start = max(t, state.ready_at) if state.lifecycle.transitioning else t
            for conflict in self.table.conflicts_of(resource) & transition.to_sleep:
                start = max(start, self._states[conflict].ready_at)
            extra = rollout_weight_load_s if resource.role is Role.ROLLOUT else 0.0
            state.lifecycle = Lifecycle.WAKING
            state.ready_at = start + self.cost.wake_s(resource.role) + extra
            ready[resource] = state.ready_at
        self._desired = (self._desired - transition.to_sleep) | transition.to_wake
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
        pending = [
            (state.ready_at, resource.role.value, resource.index, resource)
            for resource, state in self._states.items()
            if state.lifecycle.transitioning
        ]
        if not pending:
            self._last_ready_at = None
            return None
        ready_at, _, _, resource = min(pending)
        self._last_ready_at = ready_at
        return CoordinatorEvent(t=ready_at, resource=resource)

    def commit(self) -> Request | None:
        """Every transition due at the speculated instant reaches its target state."""
        t = self._last_ready_at
        assert t is not None, "commit() called with nothing speculated."
        done = frozenset(
            resource
            for resource, state in self._states.items()
            if state.lifecycle.transitioning and state.ready_at <= t
        )
        for resource in done:
            state = self._states[resource]
            state.lifecycle = state.lifecycle.target
        self._last_ready_at = None
        self.last_ready = done
        self.last_awake = frozenset(
            resource for resource in done if self._states[resource].lifecycle is Lifecycle.AWAKE
        )
        return None

    def rollback(self) -> None:
        raise AssertionError("Coordinator's speculation is never invalidated by anything else")
