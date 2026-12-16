"""The group-ordered cycling container shared by both workload shapes."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from srl.workload.sequence import GroupedSequence


@dataclass(frozen=True)
class _Group:
    group_id: int
    prompt_len: int
    items: tuple[int, ...]


def _sequence() -> GroupedSequence[_Group, int]:
    return GroupedSequence(
        [_Group(0, 10, (1, 2)), _Group(1, 30, (3, 4))],
        payload_attr="items",
        unit_noun="items",
        owner_label="A test workload",
    )


def test_flattens_in_group_order_and_wraps_on_a_group_boundary():
    sequence = _sequence()
    assert [sequence.request(index) for index in range(5)] == [
        (0, 10, 1),
        (0, 10, 2),
        (1, 30, 3),
        (1, 30, 4),
        (0, 10, 1),
    ]


def test_properties_weight_groups_by_their_payload_count():
    sequence = _sequence()
    assert sequence.n_groups == 2
    assert sequence.n_requests == 4
    assert sequence.group_size == 2
    assert sequence.mean_prompt_len == 20.0


def test_empty_workload_raises():
    with pytest.raises(ValueError, match="at least one group"):
        GroupedSequence(
            [], payload_attr="items", unit_noun="items", owner_label="A test workload"
        )


def test_ragged_groups_raise():
    with pytest.raises(ValueError, match="same number of items"):
        GroupedSequence(
            [_Group(0, 10, (1,)), _Group(1, 20, (2, 3))],
            payload_attr="items",
            unit_noun="items",
            owner_label="A test workload",
        )


def test_zero_payload_group_raises():
    with pytest.raises(ValueError, match="same number of items"):
        GroupedSequence(
            [_Group(0, 10, ())],
            payload_attr="items",
            unit_noun="items",
            owner_label="A test workload",
        )
