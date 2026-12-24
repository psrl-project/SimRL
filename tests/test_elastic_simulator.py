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


def _colocated_sim(planner, store: JsonlStore) -> Simulator:
    """Three TP1 rollout instances and a TP3 training role claiming the same three resources."""
    sim = Simulator(
        rollout_cost=COST,
        training_cost=TrainingCostModel(_FixedTrainingLatency(), FixedTrainingMemory(0)),
        policy=VerlV1Policy(num_warmup_batches=2.0),
        cfg=SimConfig(
            batch_size=3,
            n_versions=4,
            n_instances=3,
            training_tp=3,
            shared_gpus=3,
            workload=GroupedWorkload.from_lengths([128], uniform(64, 40, 200, seed=3)),
        ),
        store=store,
        backend="native",
    )
    sim._elastic_planner = planner
    return sim


def _what_training_leaves_free(state) -> set[Role]:
    """The target a planner composes when it drops every proposed role training's claim touches."""
    assignment = state.assignment
    taken = assignment.claims_of(TRAINING)
    proposed = state.desired.roles | {TRAINING}
    keep = {role for role in proposed if not assignment.claims_of(role) & taken}
    return keep | {TRAINING}


class _AlwaysPlan:
    """Answers with the placement its callable proposes every time it is asked."""

    def __init__(self, propose) -> None:
        self._propose = propose

    def plan(self, table, state):
        return ElasticPlan(Placement.from_roles(state.assignment, self._propose(state)))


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


def test_a_plan_that_would_sleep_every_rollout_role_is_refused(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    sim = _colocated_sim(_OncePlan(_what_training_leaves_free), store=store)
    serving = sim.coordinator.placement.rollout_roles()
    assert serving == frozenset({rid(0), rid(1), rid(2)})

    with pytest.raises(ValueError, match="every rollout role"):
        sim._maybe_elastic("commit")

    assert sim.coordinator.placement.rollout_roles() == serving
    assert not [row for row in _read(sim, "transition") if row["reason"] == "reshape"]
    store.close()


def test_a_run_whose_planner_empties_the_rollout_fleet_fails_loudly(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    sim = _colocated_sim(_AlwaysPlan(_what_training_leaves_free), store=store)

    with pytest.raises(ValueError, match="every rollout role"):
        sim.run()
    store.close()


def test_a_colocated_training_step_may_still_sleep_every_rollout_role(tmp_path):
    """The training boundary's own take is not a plan, so the fleet still sleeps for a step."""
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    sim = _colocated_sim(None, store=store)
    transition = sim.coordinator.plan_serving(frozenset({TRAINING}))
    sim.coordinator.apply(transition, sim.t)

    sim._check_placement(Placement.from_roles(sim.coordinator.assignment, {TRAINING}))

    assert not sim.coordinator.placement.rollout_roles()
    store.close()
