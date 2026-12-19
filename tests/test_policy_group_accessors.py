"""The policy's exact blocking and lookahead group sets."""

from __future__ import annotations

from srl.component.rollout.engine import Request
from srl.policy.base import SimState, StalenessPolicy
from srl.policy.psrl import PSRLPolicy


def _state(train_version: int) -> SimState:
    return SimState(
        train_version=train_version,
        rollout_version=train_version,
        batch_size=2,
        group_size=2,
        max_staleness=1,
    )


def _group(group_id: int, v_traj: int) -> list[Request]:
    return [
        Request(
            rid=group_id * 10 + index,
            prompt_len=100,
            target_len=50,
            v_traj=v_traj,
            group_id=group_id,
            group_index=index,
        )
        for index in range(2)
    ]


def test_a_policy_that_identifies_nothing_leaves_the_defaults():
    """A policy without the accessors must not claim to know the sets."""
    st = _state(1)
    assert StalenessPolicy.blocking_group_ids(None, st) == ()
    assert StalenessPolicy.lookahead_group_ids(None, st) == {}


def test_psrl_reports_the_reserved_groups_of_the_blocking_buffer():
    policy = PSRLPolicy()
    st = _state(1)
    policy.admit_quota(st)
    policy.on_admit(_group(7, v_traj=0), st)
    assert policy.blocking_group_ids(st) == (7,)


def test_psrl_reports_the_reserved_groups_of_the_lookahead_buffers():
    policy = PSRLPolicy()
    st = _state(1)
    policy.admit_quota(st)
    policy.on_admit(_group(9, v_traj=1), st)
    assert policy.blocking_group_ids(st) == ()
    assert policy.lookahead_group_ids(st) == {2: (9,)}


def test_the_lookahead_stops_at_the_staleness_horizon():
    policy = PSRLPolicy()
    st = _state(1)
    policy.admit_quota(st)
    policy.on_admit(_group(7, v_traj=0), st)
    policy.on_admit(_group(9, v_traj=1), st)
    assert set(policy.lookahead_group_ids(st)) == {2}


def test_an_uninitialised_policy_reports_nothing():
    policy = PSRLPolicy()
    st = _state(0)
    assert policy.blocking_group_ids(st) == ()
    assert policy.lookahead_group_ids(st) == {}
