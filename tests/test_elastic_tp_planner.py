"""`ElasticTPPlanner`: merge drained sibling slots up a degree, split an overloaded one down."""

from __future__ import annotations

import pytest

from srl.component.coordinator import (
    Assignment,
    ResourceTable,
    Role,
    RoleKind,
    Placement,
    slot_degrees_assignment,
)
from srl.cost.training.base import TrainingParallelism
from srl.simulator.elastic import ElasticPlan, ElasticState, ElasticTPPlanner, build_elastic_planner

pytestmark = pytest.mark.core

ROLLOUT = RoleKind.ROLLOUT


def _slots(tp_degrees=(1, 2), n_gpus=2) -> tuple[ResourceTable, Assignment]:
    table = ResourceTable(n_resources=n_gpus + 1, rollout_resources=n_gpus, tp_degrees=tp_degrees)
    return table, slot_degrees_assignment(table, TrainingParallelism(tp=1))


def _rid(index: int) -> Role:
    return Role(ROLLOUT, index)


def _state(table, assignment, awake, residents=None, t=10.0, trigger="mid_round") -> ElasticState:
    return ElasticState(
        t=t,
        assignment=assignment,
        desired=Placement.from_roles(assignment, awake),
        residents=dict(residents or {}),
        trigger=trigger,
    )


def _planner(**kw) -> ElasticTPPlanner:
    base = dict(merge_below=2.0, split_above=8.0, min_dwell_s=0.0)
    base.update(kw)
    return ElasticTPPlanner(**base)


def test_split_above_must_exceed_merge_below():
    with pytest.raises(ValueError, match="must exceed merge_below"):
        ElasticTPPlanner(merge_below=5.0, split_above=5.0)


def test_no_plan_when_nothing_crosses_a_threshold():
    table, assignment = _slots()
    tp1 = sorted(assignment.uniform_awake(1))
    state = _state(table, assignment, assignment.uniform_awake(1), {r: 5 for r in tp1})
    assert _planner().plan(table, state) is None


def test_merge_folds_a_drained_sibling_pair_into_the_parent():
    table, assignment = _slots()
    tp1 = sorted(assignment.uniform_awake(1))
    tp2 = sorted(r for r in assignment.rollout if len(assignment.claims_of(r)) == 2)
    state = _state(table, assignment, frozenset(tp1), {r: 0 for r in tp1})
    plan = _planner().plan(table, state)
    assert isinstance(plan, ElasticPlan)
    assert plan.placement.roles == frozenset({tp2[0]})


def test_no_merge_unless_every_child_is_awake():
    table, assignment = _slots()
    tp1 = sorted(assignment.uniform_awake(1))
    # Only one of the pair is awake, so the parent cannot be formed.
    awake = frozenset({tp1[0]})
    state = _state(table, assignment, awake, {r: 0 for r in awake})
    plan = _planner().plan(table, state)
    assert plan is None


def test_no_merge_when_a_sibling_still_has_residents():
    table, assignment = _slots()
    tp1 = sorted(assignment.uniform_awake(1))
    residents = {tp1[0]: 5, tp1[1]: 0}
    state = _state(table, assignment, frozenset(tp1), residents)
    plan = _planner().plan(table, state)
    assert plan is None


def test_split_expands_an_overloaded_parent_back_to_its_children():
    table, assignment = _slots()
    tp2 = sorted(r for r in assignment.rollout if len(assignment.claims_of(r)) == 2)
    parent = tp2[0]
    children = frozenset(
        r for r in assignment.rollout if len(assignment.claims_of(r)) == 1
        and assignment.claims_of(r) <= assignment.claims_of(parent)
    )
    state = _state(table, assignment, frozenset({parent}), {parent: 50})
    plan = _planner().plan(table, state)
    assert plan is not None
    assert plan.placement.roles == children


def test_max_tp_caps_the_degree_a_merge_may_produce():
    table, assignment = _slots(tp_degrees=(1, 2), n_gpus=2)
    tp1 = sorted(assignment.uniform_awake(1))
    state = _state(table, assignment, frozenset(tp1), {r: 0 for r in tp1})
    assert _planner(max_tp=1).plan(table, state) is None


def test_min_dwell_s_suppresses_a_second_change():
    table, assignment = _slots()
    tp1 = sorted(assignment.uniform_awake(1))
    planner = _planner(min_dwell_s=5.0)
    first = _state(table, assignment, frozenset(tp1), {r: 0 for r in tp1}, t=10.0)
    assert planner.plan(table, first) is not None
    second = _state(table, assignment, frozenset(tp1), {r: 0 for r in tp1}, t=12.0)
    assert planner.plan(table, second) is None


def test_merge_is_tried_before_split_in_the_same_call():
    table, assignment = _slots(tp_degrees=(1, 2), n_gpus=4)
    tp1 = sorted(assignment.uniform_awake(1))
    tp2 = sorted(r for r in assignment.rollout if len(assignment.claims_of(r)) == 2)
    # Left pair drained (merge candidate) and right parent overloaded (split candidate).
    awake = frozenset({tp1[0], tp1[1], tp2[1]})
    residents = {tp1[0]: 0, tp1[1]: 0, tp2[1]: 50}
    state = _state(table, assignment, awake, residents)
    plan = _planner().plan(table, state)
    assert plan is not None
    assert tp2[0] in plan.placement.roles  # the merge won, not the split


def test_a_coarse_trigger_is_never_answered():
    table, assignment = _slots()
    tp1 = sorted(assignment.uniform_awake(1))
    for trigger in ("publish", "training_start", "commit"):
        state = _state(table, assignment, frozenset(tp1), {r: 0 for r in tp1}, trigger=trigger)
        assert _planner().plan(table, state) is None


def test_the_planner_is_registered_under_its_config_name():
    planner = build_elastic_planner("resident_threshold", merge_below=2.0, split_above=8.0)
    assert isinstance(planner, ElasticTPPlanner)


def test_unknown_planner_name_is_refused():
    with pytest.raises(ValueError, match="Unknown elastic planner"):
        build_elastic_planner("nope")
