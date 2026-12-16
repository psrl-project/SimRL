"""Unit tests for the coordinator: claims from an assignment, and transitions in isolation.

The central properties: a target awake set is validated before anything mutates,
a waker starts only after every conflicting pod is released, a partial transition
leaves the rest untouched, a tenant is routable only once all of its pods are
fully awake, and a new assignment is installed only once the pods it hands over
are asleep.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from srl.component.base import Component
from srl.component.coordinator import (
    Assignment,
    Coordinator,
    Lifecycle,
    LifecycleCost,
    ResourceTable,
    Role,
    RoleKind,
    Transition,
    static_assignment,
)
from srl.component.rollout.engine import ComponentKind
from srl.cost.training.base import TrainingParallelism

pytestmark = pytest.mark.core

R = RoleKind.ROLLOUT
T = RoleKind.TRAINING
TRAINING = Role(T, 0)


def rid(index: int) -> Role:
    return Role(R, index)


def _static(widths: Sequence[int], world: int, shared_gpus: int = 0) -> tuple[ResourceTable, Assignment]:
    """The pod table and version-0 assignment a static fleet of these widths starts on."""
    rollout_gpus = sum(widths)
    table = ResourceTable(
        n_resources=rollout_gpus + world - shared_gpus,
        rollout_resources=rollout_gpus,
        tp_degrees=tuple(sorted(set(widths))),
    )
    return table, static_assignment(table, widths, TrainingParallelism(dp=world), shared_gpus)


def _coordinator(
    widths: Sequence[int],
    world: int,
    awake: frozenset[Role],
    shared_gpus: int = 0,
    cost: LifecycleCost | None = None,
) -> Coordinator:
    table, assignment = _static(widths, world, shared_gpus)
    return Coordinator(table, assignment, cost or LifecycleCost(), awake)


def _settle(coordinator: Coordinator) -> None:
    """Complete every scheduled transition, the way the engine loop drains its queue."""
    while coordinator.speculate(0) is not None:
        coordinator.commit()


# --- Transition and cost ---


class TestTransitionAndCost:
    def test_transition_cannot_sleep_and_wake_one_resource(self):
        with pytest.raises(ValueError, match="both sleep and wake"):
            Transition(to_sleep=frozenset({rid(0)}), to_wake=frozenset({rid(0)}))

    def test_transition_cannot_touch_an_unchanged_resource(self):
        with pytest.raises(ValueError, match="overlaps unchanged"):
            Transition(to_sleep=frozenset({rid(0)}), unchanged=frozenset({rid(0)}))

    def test_empty_transition(self):
        assert Transition().is_empty
        assert not Transition(to_wake=frozenset({rid(0)})).is_empty

    def test_cost_refuses_negative_or_infinite(self):
        with pytest.raises(ValueError, match="rollout_sleep_s"):
            LifecycleCost(rollout_sleep_s=-1.0)
        with pytest.raises(ValueError, match="training_wake_s"):
            LifecycleCost(training_wake_s=float("inf"))

    def test_cost_reads_the_role(self):
        cost = LifecycleCost(
            rollout_sleep_s=1.0,
            rollout_wake_s=2.0,
            training_sleep_s=3.0,
            training_wake_s=4.0,
        )
        assert (cost.sleep_s(R), cost.wake_s(R)) == (1.0, 2.0)
        assert (cost.sleep_s(T), cost.wake_s(T)) == (3.0, 4.0)


# --- Coordinator ---


class TestCoordinatorIdentity:
    def test_identifies_itself_for_a_queue_entry(self):
        coordinator = _coordinator([1], 1, frozenset({rid(0), TRAINING}))
        assert isinstance(coordinator, Component)
        assert coordinator.kind is ComponentKind.COORDINATOR
        assert coordinator.cid == 0

    def test_initial_awake_set_must_be_pod_disjoint(self):
        table, assignment = _static([1], 1, shared_gpus=1)
        with pytest.raises(ValueError, match="resource-disjoint"):
            Coordinator(table, assignment, LifecycleCost(), frozenset({rid(0), TRAINING}))

    def test_initial_awake_set_must_name_tenants_in_the_assignment(self):
        table, assignment = _static([1], 1)
        with pytest.raises(ValueError, match="is not in the assignment"):
            Coordinator(table, assignment, LifecycleCost(), frozenset({rid(9)}))

    def test_the_assignment_it_was_given_is_readable(self):
        table, assignment = _static([2, 2], 4)
        coordinator = Coordinator(table, assignment, LifecycleCost(), frozenset({rid(0)}))
        assert coordinator.table is table
        assert coordinator.assignment is assignment
        

class TestTenantView:
    def test_a_tenant_is_awake_only_when_all_its_pods_are(self):
        table = ResourceTable(n_resources=4, rollout_resources=2, tp_degrees=(2,))
        assignment = static_assignment(table, [2], TrainingParallelism(tp=2, dp=1))
        rollout = Role(RoleKind.ROLLOUT, 0)
        coordinator = Coordinator(table, assignment, LifecycleCost(), frozenset({rollout}))
        assert coordinator.lifecycle_of(rollout) is Lifecycle.AWAKE
        assert coordinator.lifecycle_of(Role(RoleKind.TRAINING, 0)) is Lifecycle.ASLEEP

    def test_a_co_owners_awake_pod_does_not_make_a_tenant_awake(self):
        """A colocated tenant claims every awake pod and still asleep: the pod is awake for
        the tenant that holds it, so only a tenant's own occupancy decides its state."""
        table, assignment = _static([2], 2, shared_gpus=2)
        coordinator = Coordinator(table, assignment, LifecycleCost(), frozenset({rid(0)}))
        assert coordinator.lifecycle_of(rid(0)) is Lifecycle.AWAKE
        assert coordinator.lifecycle_of(TRAINING) is Lifecycle.ASLEEP
        assert coordinator.placement.roles == frozenset({rid(0)})
        assert coordinator.snapshot()[str(TRAINING)] == (Lifecycle.ASLEEP.value, 0.0)

    def test_a_handover_keeps_both_tenants_states_on_the_same_pods(self):
        """The sleeper and the waker occupy one pod at once, so the pod records both."""
        cost = LifecycleCost(rollout_sleep_s=3.0, training_wake_s=2.0)
        coordinator = _coordinator([1], 1, frozenset({rid(0)}), shared_gpus=1, cost=cost)
        coordinator.apply(coordinator.plan_serving(frozenset({TRAINING})), t=10.0)
        assert coordinator.lifecycle_of(rid(0)) is Lifecycle.SLEEPING
        assert coordinator.ready_at(rid(0)) == pytest.approx(13.0)
        assert coordinator.lifecycle_of(TRAINING) is Lifecycle.WAKING
        assert coordinator.ready_at(TRAINING) == pytest.approx(15.0)

    def test_snapshot_is_tenant_keyed(self):
        coordinator = _coordinator([1, 1], 2, frozenset({rid(0), rid(1)}))
        assert coordinator.snapshot() == {
            "rollout:0": (Lifecycle.AWAKE.value, 0.0),
            "rollout:1": (Lifecycle.AWAKE.value, 0.0),
            "training:0": (Lifecycle.ASLEEP.value, 0.0),
        }


class TestPlanning:
    def _colocated(self) -> Coordinator:
        return _coordinator([1, 1], 2, frozenset({rid(0), rid(1)}), shared_gpus=2)

    def test_planning_reads_claims_from_the_assignment(self):
        table = ResourceTable(n_resources=4, rollout_resources=2, tp_degrees=(2,))
        assignment = static_assignment(table, [2], TrainingParallelism(tp=2, dp=1), shared_gpus=2)
        rollout = Role(RoleKind.ROLLOUT, 0)
        training = Role(RoleKind.TRAINING, 0)
        coordinator = Coordinator(table, assignment, LifecycleCost(), frozenset({rollout}))
        transition = coordinator.plan_serving(frozenset({training}))
        assert transition.to_sleep == frozenset({rollout})
        assert transition.to_wake == frozenset({training})

    def test_plan_serving_sleeps_only_the_conflicting_instances(self):
        coordinator = _coordinator([1, 1, 1, 1], 2, frozenset({rid(0), rid(1), rid(2), rid(3)}), shared_gpus=2)
        transition = coordinator.plan_serving(frozenset({TRAINING}))
        assert transition.to_sleep == frozenset({rid(0), rid(1)})
        assert transition.to_wake == frozenset({TRAINING})
        assert transition.unchanged == frozenset({rid(2), rid(3)})

    def test_plan_does_not_mutate(self):
        coordinator = self._colocated()
        coordinator.plan_serving(frozenset({TRAINING}))
        assert coordinator.placement.roles == frozenset({rid(0), rid(1)})
        assert coordinator.is_awake(rid(0))

    def test_invalid_target_is_rejected_before_any_mutation(self):
        coordinator = self._colocated()
        with pytest.raises(ValueError, match="resource-disjoint"):
            coordinator.plan(frozenset({rid(0), TRAINING}))
        assert coordinator.placement.roles == frozenset({rid(0), rid(1)})
        assert coordinator.lifecycle_of(rid(0)) is Lifecycle.AWAKE

    def test_unknown_target_resource_is_rejected(self):
        coordinator = self._colocated()
        with pytest.raises(ValueError, match="outside the assignment"):
            coordinator.plan(frozenset({rid(7)}))

    def test_a_stale_plan_is_refused_at_apply(self):
        coordinator = self._colocated()
        stale = coordinator.plan_serving(frozenset({TRAINING}))
        coordinator.apply(coordinator.plan_serving(frozenset({TRAINING})), t=0.0)
        with pytest.raises(ValueError, match="not awake"):
            coordinator.apply(stale, t=0.0)


class TestApplyOrdering:
    def _hybrid(self, cost: LifecycleCost) -> Coordinator:
        return _coordinator([1, 1, 1, 1], 2, frozenset({rid(0), rid(1), rid(2), rid(3)}), shared_gpus=2, cost=cost)

    def test_training_wakes_only_after_the_sleepers_release_their_gpus(self):
        coordinator = self._hybrid(LifecycleCost(rollout_sleep_s=3.0, training_wake_s=2.0))
        transition = coordinator.plan_serving(frozenset({TRAINING}))
        ready = coordinator.apply(transition, t=10.0)
        assert ready[rid(0)] == pytest.approx(13.0)
        assert ready[rid(1)] == pytest.approx(13.0)
        assert ready[TRAINING] == pytest.approx(15.0)

    def test_a_wake_waiting_on_no_one_starts_immediately(self):
        coordinator = _coordinator([1, 1, 1, 1], 2, frozenset(), shared_gpus=2, cost=LifecycleCost(rollout_wake_s=5.0))
        ready = coordinator.apply(coordinator.plan(frozenset({rid(2)})), t=20.0)
        assert ready[rid(2)] == pytest.approx(25.0)

    def test_a_non_conflicting_sleeper_does_not_block_a_wake(self):
        coordinator = _coordinator(
            [1, 1, 1, 1],
            2,
            frozenset({rid(0), rid(1)}),
            shared_gpus=2,
            cost=LifecycleCost(rollout_sleep_s=30.0, rollout_wake_s=5.0),
        )
        coordinator.apply(coordinator.plan_serving(frozenset({TRAINING})), t=0.0)
        ready = coordinator.apply(coordinator.plan(frozenset({rid(2)})), t=1.0)
        assert ready[rid(2)] == pytest.approx(6.0)

    def test_unchanged_resources_keep_their_state_and_readiness(self):
        coordinator = self._hybrid(LifecycleCost(rollout_sleep_s=3.0, training_wake_s=2.0))
        before = {
            resource: (coordinator.lifecycle_of(resource), coordinator.ready_at(resource))
            for resource in (rid(2), rid(3))
        }
        coordinator.apply(coordinator.plan_serving(frozenset({TRAINING})), t=10.0)
        after = {
            resource: (coordinator.lifecycle_of(resource), coordinator.ready_at(resource))
            for resource in (rid(2), rid(3))
        }
        assert after == before
        assert coordinator.is_awake(rid(2))

    def test_sleeping_a_waking_resource_waits_for_the_wake_to_finish(self):
        coordinator = self._hybrid(LifecycleCost(rollout_wake_s=4.0, rollout_sleep_s=3.0))
        coordinator.apply(coordinator.plan_serving(frozenset({TRAINING})), t=0.0)
        _settle(coordinator)
        coordinator.apply(coordinator.plan(frozenset({TRAINING})), t=5.0)
        _settle(coordinator)
        coordinator.apply(
            coordinator.plan(frozenset({rid(0), rid(1), rid(2), rid(3)})),
            t=10.0,
        )
        ready = coordinator.apply(coordinator.plan(frozenset({rid(0), rid(1), rid(2)})), t=11.0)
        assert ready[rid(3)] == pytest.approx(17.0)

    def test_a_wake_waits_for_a_sleeper_from_an_earlier_transition(self):
        """A handover's wake reads the pod, not the waker's own record, so a sleep another
        transition started still gates it."""
        cost = LifecycleCost(rollout_sleep_s=10.0, training_wake_s=1.0)
        coordinator = _coordinator([2], 2, frozenset({rid(0)}), shared_gpus=2, cost=cost)
        coordinator.apply(coordinator.plan(frozenset()), t=0.0)
        ready = coordinator.apply(coordinator.plan(frozenset({TRAINING})), t=0.0)
        assert ready[TRAINING] == pytest.approx(11.0)

    def test_weight_load_is_charged_to_rollout_wakes_only(self):
        coordinator = self._hybrid(LifecycleCost(rollout_wake_s=5.0, training_wake_s=4.0))
        coordinator.apply(coordinator.plan_serving(frozenset({TRAINING})), t=0.0)
        _settle(coordinator)
        ready = coordinator.apply(
            coordinator.plan(frozenset({rid(0), rid(1), rid(2), rid(3)})),
            t=20.0,
            rollout_weight_load_s=7.0,
        )
        assert ready[rid(0)] == pytest.approx(32.0)
        assert ready[TRAINING] == pytest.approx(20.0)


class TestCompletion:
    def _colocated(self, cost: LifecycleCost) -> Coordinator:
        return _coordinator([1, 1], 2, frozenset({rid(0), rid(1)}), shared_gpus=2, cost=cost)

    def test_a_waking_resource_is_not_routable(self):
        coordinator = self._colocated(LifecycleCost(rollout_sleep_s=1.0, training_wake_s=1.0))
        coordinator.apply(coordinator.plan_serving(frozenset({TRAINING})), t=0.0)
        assert coordinator.placement.rollout_roles() == frozenset()
        assert not coordinator.is_routable(0)

    def test_desired_changes_at_apply_while_the_realized_state_lags(self):
        coordinator = self._colocated(LifecycleCost(rollout_sleep_s=1.0, training_wake_s=1.0))
        coordinator.apply(coordinator.plan_serving(frozenset({TRAINING})), t=0.0)
        assert coordinator.placement.roles == frozenset({TRAINING})
        assert coordinator.lifecycle_of(rid(0)) is Lifecycle.SLEEPING
        assert not coordinator.is_routable(0)

    def test_commit_flips_one_simultaneous_instant(self):
        coordinator = self._colocated(LifecycleCost(rollout_sleep_s=1.0, training_wake_s=2.0))
        coordinator.apply(coordinator.plan_serving(frozenset({TRAINING})), t=0.0)
        event = coordinator.speculate(0)
        assert event is not None and event.t == pytest.approx(1.0)
        coordinator.commit()
        assert coordinator.last_ready == frozenset({rid(0), rid(1)})
        assert coordinator.lifecycle_of(rid(0)) is Lifecycle.ASLEEP
        assert coordinator.lifecycle_of(TRAINING) is Lifecycle.WAKING
        event = coordinator.speculate(0)
        assert event is not None and event.role == TRAINING
        assert event.t == pytest.approx(3.0)
        coordinator.commit()
        assert coordinator.is_awake(TRAINING)

    def test_a_completion_touches_only_the_tenant_that_finished(self):
        coordinator = self._colocated(LifecycleCost(rollout_sleep_s=1.0, training_wake_s=2.0))
        coordinator.apply(coordinator.plan_serving(frozenset({TRAINING})), t=0.0)
        coordinator.speculate(0)
        coordinator.commit()
        assert coordinator.last_awake == frozenset()

    def test_speculate_is_none_when_nothing_moves(self):
        coordinator = self._colocated(LifecycleCost())
        assert coordinator.speculate(0) is None

    def test_has_speculation_is_always_false(self):
        coordinator = self._colocated(LifecycleCost(rollout_sleep_s=1.0))
        coordinator.apply(coordinator.plan_serving(frozenset({TRAINING})), t=0.0)
        assert coordinator.has_speculation is False

    def test_rollback_asserts(self):
        coordinator = self._colocated(LifecycleCost())
        with pytest.raises(AssertionError, match="never invalidated"):
            coordinator.rollback()
