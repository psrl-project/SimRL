"""Unit tests for pods, pod tables, and versioned assignments.

The central properties: a slot is an aligned window of its degree, an assignment
is well formed before it is ever checked against a table, and the two builders
number rollout instances the way the slot catalogue always has.
"""

from __future__ import annotations

import pytest

from srl.component.coordinator import Resource, ResourceTable
from srl.component.coordinator.assignment import (
    Assignment,
    slot_degrees_assignment,
    static_assignment,
    validate_assignment,
)
from srl.component.coordinator.table import Role, RoleKind
from srl.cost.training.base import TrainingParallelism

pytestmark = pytest.mark.core

R = RoleKind.ROLLOUT
T = RoleKind.TRAINING
TRAINING = Role(T, 0)


def _parallelism(tp=1, pp=1, dp=1, cp=1):
    return TrainingParallelism(tp=tp, pp=pp, dp=dp, cp=cp)


def rid(index: int) -> Role:
    return Role(R, index)


def _static(widths, world, shared_gpus=0) -> tuple[ResourceTable, Assignment]:
    """The table and assignment a static fleet of these widths starts on."""
    rollout_gpus = sum(widths)
    table = ResourceTable(
        n_resources=rollout_gpus + world - shared_gpus,
        rollout_resources=rollout_gpus,
        tp_degrees=tuple(sorted(set(widths))),
    )
    return table, static_assignment(table, widths, _parallelism(dp=world), shared_gpus)


def _slots(tp_degrees=(1, 2), n_gpus=4, world=1, shared_gpus=0) -> tuple[ResourceTable, Assignment]:
    """The table and assignment a dynamic run of these degrees starts on."""
    table = ResourceTable(
        n_resources=n_gpus + world - shared_gpus,
        rollout_resources=n_gpus,
        tp_degrees=tp_degrees,
    )
    return table, slot_degrees_assignment(table, _parallelism(dp=world), shared_gpus)


def _rollout(assignment: Assignment, tp: int) -> list[Role]:
    return sorted(resource for resource in assignment.rollout if len(assignment.claims_of(resource)) == tp)


def test_pod_rejects_a_negative_index():
    with pytest.raises(ValueError):
        Resource(-1)


def test_pod_table_rejects_a_degree_that_does_not_divide_the_rollout_budget():
    with pytest.raises(ValueError, match="does not divide"):
        ResourceTable(n_resources=5, rollout_resources=4, tp_degrees=(3,))


def test_a_slot_is_an_aligned_window_of_its_degree():
    table = ResourceTable(n_resources=8, rollout_resources=8, tp_degrees=(1, 2, 4))
    assert table.slot(2, 4) == {Resource(4), Resource(5)}
    with pytest.raises(ValueError):
        table.slot(2, 3)  # 3 is not a multiple of 2
    with pytest.raises(ValueError):
        table.slot(4, 8)  # aligned, but pod 8 is past rollout_gpus
    with pytest.raises(ValueError):
        table.slot(3, 0)  # degree not configured


def test_is_slot_answers_without_raising_for_a_window_that_is_not_one():
    table = ResourceTable(n_resources=8, rollout_resources=8, tp_degrees=(1, 2, 4))
    assert table.is_slot(frozenset({Resource(2), Resource(3)}), 2)
    assert not table.is_slot(frozenset({Resource(1), Resource(3)}), 2), "an unaligned pair is not a slot"
    assert not table.is_slot(frozenset({Resource(8), Resource(9), Resource(10), Resource(11)}), 4), "a window past the budget"
    assert not table.is_slot(frozenset({Resource(0), Resource(1)}), 4), "a window of the wrong size"
    assert not table.is_slot(frozenset({Resource(0), Resource(1)}), 3), "a degree the table does not allow"


def test_static_assignment_reproduces_the_frozen_table_claims():
    table = ResourceTable(n_resources=6, rollout_resources=4, tp_degrees=(2,))
    assignment = static_assignment(table, [2, 2], _parallelism(tp=2, dp=2), shared_gpus=2)
    assert assignment.claims_of(Role(RoleKind.ROLLOUT, 0)) == {Resource(0), Resource(1)}
    assert assignment.claims_of(Role(RoleKind.ROLLOUT, 1)) == {Resource(2), Resource(3)}
    assert assignment.claims_of(Role(RoleKind.TRAINING, 0)) == {Resource(0), Resource(1), Resource(4), Resource(5)}


def test_slot_degrees_assignment_tiles_every_degree():
    table = ResourceTable(n_resources=8, rollout_resources=4, tp_degrees=(1, 2, 4))
    assignment = slot_degrees_assignment(table, _parallelism(tp=2, dp=2))
    # TP1 slots 0-3, TP2 slots 4-5, TP4 slot 6.
    assert len(assignment.rollout) == 4 + 2 + 1
    assert assignment.claims_of(Role(RoleKind.ROLLOUT, 6)) == {Resource(0), Resource(1), Resource(2), Resource(3)}
    assert assignment.claims_of(Role(RoleKind.TRAINING, 0)) == {Resource(4), Resource(5), Resource(6), Resource(7)}


# --- claims and overlap ---


def test_a_disaggregated_assignment_gives_every_side_its_own_pods():
    _, assignment = _static([2, 2], 4)
    assert assignment.claims_of(rid(0)) == {Resource(0), Resource(1)}
    assert assignment.claims_of(rid(1)) == {Resource(2), Resource(3)}
    assert assignment.claims_of(TRAINING) == frozenset({Resource(4), Resource(5), Resource(6), Resource(7)})
    assert assignment.conflicts_of(TRAINING) == frozenset()


def test_a_full_overlap_makes_every_instance_conflict_with_training():
    _, assignment = _static([2, 2], 4, shared_gpus=4)
    assert assignment.claims_of(TRAINING) == {Resource(0), Resource(1), Resource(2), Resource(3)}
    assert assignment.conflicts_of(TRAINING) == frozenset({rid(0), rid(1)})


def test_a_partial_overlap_conflicts_with_a_prefix_only():
    _, assignment = _static([1] * 6, 4, shared_gpus=2)
    assert assignment.claims_of(TRAINING) == {Resource(0), Resource(1), Resource(6), Resource(7)}
    assert assignment.conflicts_of(TRAINING) == frozenset({rid(0), rid(1)})


def test_shared_pods_cannot_exceed_either_side():
    with pytest.raises(ValueError, match="exceeds"):
        _static([2, 2], 8, shared_gpus=5)


def test_is_placement_valid_refuses_an_overlap():
    _, assignment = _static([1, 1], 1, shared_gpus=1)
    assert assignment.is_placement_valid({rid(0), rid(1)})
    assert not assignment.is_placement_valid({rid(0), TRAINING})
    assert not assignment.is_placement_valid({rid(5)})


# --- describe, which the transition stream embeds ---


def test_describe_separates_roles():
    _, assignment = _static([2, 2], 4)
    assert assignment.describe({rid(0), rid(1)}) == "2xTP2"
    assert assignment.describe({rid(0), rid(1), TRAINING}) == "rollout:2xTP2 + training:1xTP4"
    assert assignment.describe(set()) == "(nothing awake)"


def test_describe_formats_a_mixed_shape():
    table, assignment = _slots()
    tp2 = _rollout(assignment, 2)[0]
    tp1 = next(r for r in _rollout(assignment, 1) if not (assignment.claims_of(r) & assignment.claims_of(tp2)))
    assert assignment.describe(frozenset({tp2, tp1})) == "1xTP2 + 1xTP1"


# --- uniform_awake, the dynamic run's homogeneous baseline ---


def test_uniform_awake_is_pod_disjoint():
    _, assignment = _slots()
    awake = assignment.uniform_awake(1)
    assert len(awake) == 4
    assert assignment.is_placement_valid(awake)


def test_uniform_awake_refuses_a_degree_the_assignment_does_not_hold():
    _, assignment = _slots(tp_degrees=(1,))
    with pytest.raises(ValueError, match="No TP=2"):
        assignment.uniform_awake(2)


# --- refusals ---


def test_an_assignment_refuses_a_duplicate_tenant():
    with pytest.raises(ValueError):
        Assignment(
                        claims=(
                (Role(RoleKind.ROLLOUT, 0), frozenset({Resource(0)})),
                (Role(RoleKind.ROLLOUT, 0), frozenset({Resource(1)})),
                (Role(RoleKind.TRAINING, 0), frozenset({Resource(1)})),
            ),
            parallelism_of={Role(RoleKind.TRAINING, 0): _parallelism()},
        )


def test_an_assignment_refuses_a_tenant_with_no_pods():
    with pytest.raises(ValueError):
        Assignment(
                        claims=(
                (Role(RoleKind.ROLLOUT, 0), frozenset()),
                (Role(RoleKind.TRAINING, 0), frozenset({Resource(1)})),
            ),
            parallelism_of={Role(RoleKind.TRAINING, 0): _parallelism()},
        )


def test_an_assignment_refuses_a_training_width_that_disagrees_with_its_pods():
    with pytest.raises(ValueError):
        Assignment(
                        claims=(
                (Role(RoleKind.ROLLOUT, 0), frozenset({Resource(0)})),
                (Role(RoleKind.TRAINING, 0), frozenset({Resource(1), Resource(2)})),
            ),
            parallelism_of={Role(RoleKind.TRAINING, 0): _parallelism(tp=2, dp=2)},  # world_size 4, pods 2
        )


def test_validate_assignment_refuses_an_unaligned_rollout_window():
    """The refusal is `validate_assignment`'s own: `is_slot` answers False rather than raising."""
    table = ResourceTable(n_resources=8, rollout_resources=8, tp_degrees=(1, 2, 4))
    bad = Assignment(
                claims=(
            (Role(RoleKind.ROLLOUT, 0), frozenset({Resource(1), Resource(2)})),
            (Role(RoleKind.TRAINING, 0), frozenset({Resource(3)})),
        ),
        parallelism_of={Role(RoleKind.TRAINING, 0): _parallelism()},
    )
    assert not table.is_slot(bad.claims_of(rid(0)), 2)
    with pytest.raises(ValueError, match="legal slot window"):
        validate_assignment(table, bad)


def test_validate_assignment_refuses_a_pod_outside_the_budget():
    table = ResourceTable(n_resources=2, rollout_resources=2, tp_degrees=(1,))
    outside = Assignment(
                claims=(
            (Role(RoleKind.ROLLOUT, 0), frozenset({Resource(0)})),
            (Role(RoleKind.TRAINING, 0), frozenset({Resource(5)})),
        ),
        parallelism_of={Role(RoleKind.TRAINING, 0): _parallelism()},
    )
    with pytest.raises(ValueError, match="outside n_resources"):
        validate_assignment(table, outside)
