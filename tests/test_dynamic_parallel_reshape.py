"""`ResidentThresholdPlanner` deciding target awake sets from occupancy snapshots."""

from __future__ import annotations

import pytest

from srl.component.coordinator import ResourceId, ResourceTable
from srl.simulator.dynamic_parallel import ResidentThresholdPlanner
from srl.simulator.dynamic_parallel.planner import ReshapeState


def _table(tp_degrees=(1, 2), n_gpus=4) -> ResourceTable:
    return ResourceTable.from_slot_degrees(tp_degrees, n_gpus, training_width=1)


def _rollout(table: ResourceTable, tp: int) -> list[ResourceId]:
    return sorted(
        (resource for resource in table.rollout if len(table.by_id[resource].gpus) == tp),
    )


def _slot(table: ResourceTable, tp: int, index: int = 0) -> ResourceId:
    return _rollout(table, tp)[index]


def _width(table: ResourceTable, resource: ResourceId) -> int:
    return len(table.by_id[resource].gpus)


def test_rejects_a_split_threshold_not_above_merge_threshold():
    with pytest.raises(ValueError, match="must exceed"):
        ResidentThresholdPlanner(merge_below=4.0, split_above=4.0)


def test_no_change_when_nothing_crosses_a_threshold():
    table = _table()
    planner = ResidentThresholdPlanner(merge_below=4.0, split_above=20.0, min_dwell_s=0.0)
    awake = table.uniform_awake(1)
    state = ReshapeState(t=0.0, awake=awake, residents={resource: 8 for resource in awake})
    assert planner.plan(table, state) is None


def test_merges_a_drained_sibling_pair_into_the_next_degree():
    table = _table()
    planner = ResidentThresholdPlanner(merge_below=4.0, split_above=20.0, min_dwell_s=0.0)
    awake = table.uniform_awake(1)
    tp1 = _rollout(table, 1)
    residents = {resource: 8 for resource in tp1}
    residents[tp1[0]] = 1
    residents[tp1[1]] = 2
    state = ReshapeState(t=0.0, awake=awake, residents=residents)
    result = planner.plan(table, state)
    assert result is not None
    merged_parent = next(
        resource
        for resource in _rollout(table, 2)
        if table.by_id[resource].gpus == table.by_id[tp1[0]].gpus | table.by_id[tp1[1]].gpus
    )
    assert merged_parent in result
    assert tp1[0] not in result and tp1[1] not in result
    # every other slot stays exactly as it was
    assert result - {merged_parent} == awake - {tp1[0], tp1[1]}


def test_does_not_merge_unless_every_sibling_is_below_threshold():
    table = _table(n_gpus=2)
    planner = ResidentThresholdPlanner(merge_below=4.0, split_above=20.0, min_dwell_s=0.0)
    awake = table.uniform_awake(1)
    tp1 = _rollout(table, 1)
    residents = {tp1[0]: 1, tp1[1]: 8}
    state = ReshapeState(t=0.0, awake=awake, residents=residents)
    assert planner.plan(table, state) is None


def test_splits_an_overloaded_merged_slot_back_down():
    table = _table(n_gpus=2)
    planner = ResidentThresholdPlanner(merge_below=4.0, split_above=20.0, min_dwell_s=0.0)
    awake = table.uniform_awake(2)
    tp2 = _slot(table, 2)
    state = ReshapeState(t=0.0, awake=awake, residents={tp2: 25})
    result = planner.plan(table, state)
    assert result is not None
    assert result == frozenset(_rollout(table, 1))


def test_a_merge_respects_the_max_tp_ceiling():
    table = _table(tp_degrees=(1, 2, 4), n_gpus=4)
    planner = ResidentThresholdPlanner(merge_below=4.0, split_above=20.0, min_dwell_s=0.0, max_tp=2)
    awake = table.uniform_awake(1)
    state = ReshapeState(t=0.0, awake=awake, residents={resource: 1 for resource in awake})
    result = planner.plan(table, state)
    assert result is not None
    assert all(_width(table, resource) <= 2 for resource in result)


def test_min_dwell_suppresses_a_second_change_too_soon():
    table = _table(n_gpus=2)
    planner = ResidentThresholdPlanner(merge_below=4.0, split_above=20.0, min_dwell_s=10.0)
    awake = table.uniform_awake(1)
    tp1 = _rollout(table, 1)
    residents = {tp1[0]: 1, tp1[1]: 1}
    state = ReshapeState(t=0.0, awake=awake, residents=residents)
    first = planner.plan(table, state)
    assert first is not None

    tp2 = _slot(table, 2)
    overloaded = ReshapeState(t=1.0, awake=frozenset({tp2}), residents={tp2: 25})
    assert planner.plan(table, overloaded) is None  # too soon after the first change

    later = ReshapeState(t=11.0, awake=frozenset({tp2}), residents={tp2: 25})
    assert planner.plan(table, later) is not None


def test_merge_is_tried_before_split_in_the_same_call():
    """A planner given both an overloaded slot and a drained pair elsewhere must not thrash:
    pick one change and let the next call see the other."""
    table = _table()
    planner = ResidentThresholdPlanner(merge_below=4.0, split_above=20.0, min_dwell_s=0.0)
    tp2 = _slot(table, 2, 0)
    tp1_drained = [
        resource
        for resource in _rollout(table, 1)
        if not (table.by_id[resource].gpus & table.by_id[tp2].gpus)
    ]
    awake = frozenset({tp2} | set(tp1_drained))
    residents = {tp2: 25, **{resource: 1 for resource in tp1_drained}}
    state = ReshapeState(t=0.0, awake=awake, residents=residents)
    result = planner.plan(table, state)
    assert result is not None
    # the drained pair merged; the overloaded TP2 slot is untouched by this call
    assert tp2 in result
