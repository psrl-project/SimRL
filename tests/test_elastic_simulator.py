"""End-to-end: a `Simulator` wired with an elastic planner flips which declared roles serve,
and refuses a plan that disagrees with the frozen catalogue."""

from __future__ import annotations

import pytest

from srl.component.coordinator import (
    Placement,
    Resource,
    Role,
    RoleKind,
)
from srl.cost.rollout import UnifiedRoofline
from srl.cost.training import FixedTrainingMemory, TrainingCostModel
from srl.cost.training.base import TrainingLatencyModel, TrainingParallelism, TrainingWorkload
from srl.policy.verl_v1 import VerlV1Policy
from srl.simulator import SimConfig, Simulator
from srl.simulator.elastic import ElasticPlan
from srl.telemetry.store import JsonlStore
from srl.workload.distributions import uniform
from srl.workload.grouped import GroupedWorkload

pytestmark = pytest.mark.core

COST = UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7)

TRAINING = Role(RoleKind.TRAINING, 0)


def rid(index: int) -> Role:
    return Role(RoleKind.ROLLOUT, index)


class _FixedTrainingLatency(TrainingLatencyModel):
    def predict(self, workload: TrainingWorkload, parallelism: TrainingParallelism) -> float:
        return 1.0


class _OncePlan:
    """Answers with the placement its callable proposes the first time it is asked."""

    def __init__(self, propose) -> None:
        self._propose = propose
        self.calls = 0

    def plan(self, table, state):
        self.calls += 1
        if self.calls > 1:
            return None
        roles = self._propose(state)
        return ElasticPlan(Placement.from_roles(state.assignment, roles))


def _sim(planner, store: JsonlStore, n_versions: int = 4) -> Simulator:
    """Three TP1 rollout instances on resources 0 to 2, training at TP1 on resource 3."""
    sim = Simulator(
        rollout_cost=COST,
        training_cost=TrainingCostModel(_FixedTrainingLatency(), FixedTrainingMemory(0)),
        policy=VerlV1Policy(num_warmup_batches=2.0),
        cfg=SimConfig(
            batch_size=3,
            n_versions=n_versions,
            n_instances=3,
            training_tp=1,
            workload=GroupedWorkload.from_lengths([128], uniform(64, 40, 200, seed=3)),
        ),
        store=store,
        backend="native",
    )
    sim._elastic_planner = planner
    return sim


def _read(sim: Simulator, name: str) -> list[dict]:
    return list(sim.telemetry.store.iter(name))


def test_a_plan_sleeps_the_roles_it_drops_and_keeps_the_rest(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    sim = _sim(_OncePlan(lambda state: {rid(0), rid(2), TRAINING}), store=store)

    assert sim._maybe_elastic("commit") is True

    assert sim.coordinator.placement.roles == frozenset({rid(0), rid(2), TRAINING})
    assert sim.coordinator.lifecycle_of(rid(1)) is not None
    assert not sim.coordinator.is_awake(rid(1))
    transitions = [row for row in _read(sim, "transition") if row["reason"] == "reshape"]
    assert transitions and transitions[-1]["to_sleep"] == ["rollout:1"]
    store.close()


def test_a_plan_that_changes_nothing_is_not_a_transition(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    sim = _sim(_OncePlan(lambda state: state.desired.roles), store=store)

    assert sim._maybe_elastic("commit") is False
    assert not [row for row in _read(sim, "transition") if row["reason"] == "reshape"]
    store.close()


def test_a_plan_naming_a_role_outside_the_catalogue_is_refused(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    sim = _sim(_OncePlan(lambda state: {rid(0), rid(5), TRAINING}), store=store)

    with pytest.raises(ValueError, match="not in the assignment"):
        sim._maybe_elastic("commit")
    store.close()


def test_a_plan_that_gives_a_role_a_resource_it_does_not_claim_is_refused(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    sim = _sim(_OncePlan(lambda state: state.desired.roles), store=store)
    # Hand-build a placement where rollout:0 and rollout:1 hold each other's resource: every
    # resource is still disjointly covered, but neither role holds what it claims.
    by_resource = dict(sim.coordinator.placement.by_resource)
    by_resource[Resource(0)] = rid(1)
    by_resource[Resource(1)] = rid(0)
    swapped = Placement(by_resource)
    assert swapped.roles == sim.coordinator.placement.roles

    with pytest.raises(ValueError, match="not consistent"):
        sim._check_placement(swapped)
    store.close()


def test_no_planner_means_the_seam_is_never_consulted(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    sim = _sim(None, store=store)
    sim._elastic_planner = None

    assert sim._maybe_elastic("commit") is False
    store.close()
