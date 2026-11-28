"""Unit tests for the coordinator: the resource table, and transitions in isolation.

The central properties: a target awake set is validated before anything mutates,
a waker starts only after every conflicting sleeper has released its GPUs, a
partial transition leaves the rest untouched, and a resource is routable only
once it is fully awake.
"""

from __future__ import annotations

import pytest

from srl.component.base import Component
from srl.component.coordinator import (
    Claim,
    Coordinator,
    Lifecycle,
    LifecycleCost,
    ResourceId,
    ResourceTable,
    Role,
    Transition,
)
from srl.component.rollout.engine import ComponentKind

pytestmark = pytest.mark.core

R = Role.ROLLOUT
T = Role.TRAINING
TRAINING = ResourceId(T, 0)


def rid(index: int) -> ResourceId:
    return ResourceId(R, index)


def _settle(coordinator: Coordinator) -> None:
    """Complete every scheduled transition, the way the engine loop drains its queue."""
    while coordinator.speculate(0) is not None:
        coordinator.commit()


# --- ResourceTable ---


class TestResourceTable:
    def test_disaggregated_claims_do_not_touch(self):
        table = ResourceTable.from_rollout_widths([2, 2], training_width=4)
        assert table.by_id[rid(0)].gpus == frozenset({0, 1})
        assert table.by_id[rid(1)].gpus == frozenset({2, 3})
        assert table.by_id[TRAINING].gpus == frozenset({4, 5, 6, 7})
        assert table.n_gpus == 8
        assert table.conflicts_of(TRAINING) == frozenset()

    def test_full_overlap_is_one_gpu_pool(self):
        table = ResourceTable.from_rollout_widths([2, 2], training_width=4, shared_gpus=4)
        assert table.by_id[TRAINING].gpus == frozenset({0, 1, 2, 3})
        assert table.n_gpus == 4
        assert table.conflicts_of(TRAINING) == frozenset({rid(0), rid(1)})

    def test_partial_overlap_conflicts_with_a_prefix_only(self):
        table = ResourceTable.from_rollout_widths([1] * 6, training_width=4, shared_gpus=2)
        assert table.conflicts_of(TRAINING) == frozenset({rid(0), rid(1)})
        assert table.by_id[TRAINING].gpus == frozenset({0, 1, 6, 7})
        assert table.n_gpus == 8

    def test_shared_gpus_must_end_on_an_instance_boundary(self):
        with pytest.raises(ValueError, match="instance boundary"):
            ResourceTable.from_rollout_widths([2, 2], training_width=4, shared_gpus=1)

    def test_shared_gpus_cannot_exceed_either_side(self):
        with pytest.raises(ValueError, match="exceeds"):
            ResourceTable.from_rollout_widths([2, 2], training_width=4, shared_gpus=8)

    def test_rejects_a_claim_outside_the_budget(self):
        with pytest.raises(ValueError, match="outside"):
            ResourceTable(claims=(Claim(resource=rid(0), gpus=frozenset({0, 2})),), n_gpus=2)

    def test_rejects_duplicate_resources(self):
        claim = Claim(resource=rid(0), gpus=frozenset({0}))
        with pytest.raises(ValueError, match="Duplicate"):
            ResourceTable(claims=(claim, claim), n_gpus=1)

    def test_is_disjoint_names_the_missing_resource(self):
        table = ResourceTable.from_rollout_widths([2, 2], training_width=4, shared_gpus=4)
        assert table.is_disjoint({rid(0), rid(1)})
        assert not table.is_disjoint({rid(0), TRAINING})
        assert not table.is_disjoint({rid(5)})

    def test_describe_separates_roles(self):
        table = ResourceTable.from_rollout_widths([2, 2], training_width=4)
        assert table.describe({rid(0), rid(1)}) == "2xTP2"
        assert table.describe({rid(0), rid(1), TRAINING}) == "rollout:2xTP2 + training:1xTP4"
        assert table.describe(set()) == "(nothing awake)"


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
        table = ResourceTable.from_rollout_widths([1], training_width=1)
        coordinator = Coordinator(table, LifecycleCost(), frozenset({rid(0), TRAINING}))
        assert isinstance(coordinator, Component)
        assert coordinator.kind is ComponentKind.COORDINATOR
        assert coordinator.cid == 0

    def test_initial_awake_set_must_be_disjoint(self):
        table = ResourceTable.from_rollout_widths([1], training_width=1, shared_gpus=1)
        with pytest.raises(ValueError, match="not GPU-disjoint"):
            Coordinator(table, LifecycleCost(), frozenset({rid(0), TRAINING}))

    def test_initial_awake_set_must_name_resources_in_the_table(self):
        table = ResourceTable.from_rollout_widths([1], training_width=1)
        with pytest.raises(ValueError, match="outside the table"):
            Coordinator(table, LifecycleCost(), frozenset({rid(9)}))


class TestPlanning:
    def _colocated(self) -> Coordinator:
        table = ResourceTable.from_rollout_widths([1, 1], training_width=2, shared_gpus=2)
        return Coordinator(table, LifecycleCost(), frozenset({rid(0), rid(1)}))

    def test_plan_serving_sleeps_only_the_conflicting_instances(self):
        table = ResourceTable.from_rollout_widths([1, 1, 1, 1], training_width=2, shared_gpus=2)
        coordinator = Coordinator(
            table, LifecycleCost(), frozenset({rid(0), rid(1), rid(2), rid(3)})
        )
        transition = coordinator.plan_serving(frozenset({TRAINING}))
        assert transition.to_sleep == frozenset({rid(0), rid(1)})
        assert transition.to_wake == frozenset({TRAINING})
        assert transition.unchanged == frozenset({rid(2), rid(3)})

    def test_plan_does_not_mutate(self):
        coordinator = self._colocated()
        coordinator.plan_serving(frozenset({TRAINING}))
        assert coordinator.desired == frozenset({rid(0), rid(1)})
        assert coordinator.is_awake(rid(0))

    def test_invalid_target_is_rejected_before_any_mutation(self):
        coordinator = self._colocated()
        with pytest.raises(ValueError, match="not GPU-disjoint"):
            coordinator.plan(frozenset({rid(0), TRAINING}))
        assert coordinator.desired == frozenset({rid(0), rid(1)})
        assert coordinator.lifecycle_of(rid(0)) is Lifecycle.AWAKE

    def test_unknown_target_resource_is_rejected(self):
        coordinator = self._colocated()
        with pytest.raises(ValueError, match="outside the table"):
            coordinator.plan(frozenset({rid(7)}))

    def test_a_stale_plan_is_refused_at_apply(self):
        coordinator = self._colocated()
        stale = coordinator.plan_serving(frozenset({TRAINING}))
        coordinator.apply(coordinator.plan_serving(frozenset({TRAINING})), t=0.0)
        with pytest.raises(ValueError, match="not desired"):
            coordinator.apply(stale, t=0.0)


class TestApplyOrdering:
    def _hybrid(self, cost: LifecycleCost) -> Coordinator:
        table = ResourceTable.from_rollout_widths([1, 1, 1, 1], training_width=2, shared_gpus=2)
        return Coordinator(table, cost, frozenset({rid(0), rid(1), rid(2), rid(3)}))

    def test_training_wakes_only_after_the_sleepers_release_their_gpus(self):
        coordinator = self._hybrid(LifecycleCost(rollout_sleep_s=3.0, training_wake_s=2.0))
        transition = coordinator.plan_serving(frozenset({TRAINING}))
        ready = coordinator.apply(transition, t=10.0)
        assert ready[rid(0)] == pytest.approx(13.0)
        assert ready[rid(1)] == pytest.approx(13.0)
        assert ready[TRAINING] == pytest.approx(15.0)

    def test_a_wake_waiting_on_no_one_starts_immediately(self):
        table = ResourceTable.from_rollout_widths([1, 1, 1, 1], training_width=2, shared_gpus=2)
        coordinator = Coordinator(table, LifecycleCost(rollout_wake_s=5.0), frozenset())
        ready = coordinator.apply(coordinator.plan(frozenset({rid(2)})), t=20.0)
        assert ready[rid(2)] == pytest.approx(25.0)

    def test_a_non_conflicting_sleeper_does_not_block_a_wake(self):
        table = ResourceTable.from_rollout_widths([1, 1, 1, 1], training_width=2, shared_gpus=2)
        coordinator = Coordinator(
            table,
            LifecycleCost(rollout_sleep_s=30.0, rollout_wake_s=5.0),
            frozenset({rid(0), rid(1)}),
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
        table = ResourceTable.from_rollout_widths([1, 1], training_width=2, shared_gpus=2)
        return Coordinator(table, cost, frozenset({rid(0), rid(1)}))

    def test_a_waking_resource_is_not_routable(self):
        coordinator = self._colocated(LifecycleCost(rollout_sleep_s=1.0, training_wake_s=1.0))
        coordinator.apply(coordinator.plan_serving(frozenset({TRAINING})), t=0.0)
        assert coordinator.awake_rollout() == ()
        assert not coordinator.is_routable(0)

    def test_desired_changes_at_apply_while_the_realized_state_lags(self):
        coordinator = self._colocated(LifecycleCost(rollout_sleep_s=1.0, training_wake_s=1.0))
        coordinator.apply(coordinator.plan_serving(frozenset({TRAINING})), t=0.0)
        assert coordinator.desired == frozenset({TRAINING})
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
        assert event is not None and event.resource == TRAINING
        assert event.t == pytest.approx(3.0)
        coordinator.commit()
        assert coordinator.is_awake(TRAINING)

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
