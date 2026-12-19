"""Sticky keeps a resume inside one tensor-parallel degree."""

from __future__ import annotations

from srl.simulator.simulator import _sticky_continue_target


def test_a_resume_returns_to_its_origin_inside_one_degree():
    assert _sticky_continue_target(3, 5, {3: 1, 5: 1}) == 3


def test_a_target_on_another_degree_stands():
    """The scheduler priced the re-prefill a cross-degree move costs, so sticky must not
    send the session back."""
    assert _sticky_continue_target(3, 5, {3: 1, 5: 2}) == 5


def test_a_session_that_never_ran_keeps_the_scheduler_target():
    assert _sticky_continue_target(None, 5, {5: 2}) == 5


def test_an_unstated_degree_stays_sticky():
    """A fleet that does not model TP states no degree, and equal unstated degrees must not
    become an escape hatch."""
    assert _sticky_continue_target(3, 5, {3: 0, 5: 0}) == 3


def test_an_instance_missing_from_the_map_stays_sticky():
    assert _sticky_continue_target(3, 5, {}) == 3
