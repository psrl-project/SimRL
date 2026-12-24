"""A request that was never given a prompt group must not read as a sibling of another one."""

from __future__ import annotations

import pytest

from srl.component.rollout.engine import NO_GROUP_ID, Request, same_group
from srl.cost.rollout import UnifiedRoofline
from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
from srl.policy.verl_v1 import VerlV1Policy
from srl.simulator import SimConfig, Simulator
from srl.telemetry.store import JsonlStore
from srl.workload.distributions import uniform
from srl.workload.grouped import GroupedWorkload

pytestmark = pytest.mark.core


def _request(rid: int, **fields) -> Request:
    return Request(rid=rid, prompt_len=8, target_len=8, v_traj=0, **fields)


def test_two_requests_that_were_never_given_a_group_are_not_siblings():
    assert not same_group(_request(0), _request(1))


def test_an_ungrouped_request_is_not_a_sibling_of_the_first_real_group():
    """Group zero is a real group the simulator mints, so it cannot double as the absent one."""
    assert not same_group(_request(0), _request(1, group_id=0))
    assert not same_group(_request(1, group_id=0), _request(0))


def test_two_responses_of_one_group_are_siblings():
    assert same_group(_request(0, group_id=7, group_index=0), _request(1, group_id=7, group_index=1))


def test_responses_of_two_different_groups_are_not_siblings():
    assert not same_group(_request(0, group_id=7), _request(1, group_id=8))


def test_the_absent_group_id_is_below_every_id_the_simulator_mints(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    sim = Simulator(
        rollout_cost=UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7),
        training_cost=TrainingCostModel(FixedTrainingLatency(1.0), FixedTrainingMemory(0)),
        policy=VerlV1Policy(num_warmup_batches=2.0),
        cfg=SimConfig(
            batch_size=1,
            n_versions=1,
            n_instances=1,
            workload=GroupedWorkload.from_lengths([128], uniform(64, 40, 200, seed=3)),
        ),
        store=store,
        backend="native",
    )

    first = sim._stage_one_group()
    second = sim._stage_one_group()

    assert {req.group_id for req in first} == {0}
    assert {req.group_id for req in second} == {1}
    assert NO_GROUP_ID < min(req.group_id for req in (*first, *second))
    store.close()
