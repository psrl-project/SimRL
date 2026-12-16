"""The multi-TP slot builder: one instance per slot, fixed identity, per-degree cost and KV."""

from __future__ import annotations

import pytest

from srl.component.coordinator import (
    Assignment,
    Coordinator,
    LifecycleCost,
    Resource,
    ResourceTable,
    Role,
    slot_degrees_assignment,
)
from srl.component.rollout.engine.state import InstanceLoad
from srl.component.rollout.router import Router
from srl.component.rollout.router.strategy import build_strategy
from srl.cost import UnifiedRoofline
from srl.cost.training.base import TrainingParallelism
from srl.simulator import SimConfig
from srl.simulator.elastic.fleet import build_slot_instances

pytestmark = pytest.mark.core


def _cost() -> UnifiedRoofline:
    return UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_d=1e-7)


def _slots(tp_degrees=(1, 2), n_gpus=4, training_width=1, shared_gpus=0) -> tuple[ResourceTable, Assignment]:
    table = ResourceTable(
        n_resources=n_gpus + training_width - shared_gpus,
        rollout_resources=n_gpus,
        tp_degrees=tp_degrees,
    )
    return table, slot_degrees_assignment(table, TrainingParallelism(dp=training_width), shared_gpus)


def _rollout(assignment: Assignment, tp: int) -> list[Role]:
    return sorted(
        resource for resource in assignment.rollout if len(assignment.claims_of(resource)) == tp
    )


def _coordinator(table, assignment, awake, wake_s: float = 0.0) -> Coordinator:
    return Coordinator(table, assignment, LifecycleCost(rollout_wake_s=wake_s), awake)


def _cfg(**kw) -> SimConfig:
    base = dict(token_budget=4096, block_size=16, enable_prefix_caching=True)
    base.update(kw)
    return SimConfig(**base)


# --- slot catalogue ---


def test_the_assignment_tiles_every_degree_disjointly():
    _, assignment = _slots()
    tp1 = sorted(assignment.claims_of(resource) for resource in _rollout(assignment, 1))
    tp2 = sorted(assignment.claims_of(resource) for resource in _rollout(assignment, 2))
    assert tp1 == [frozenset({Resource(0)}), frozenset({Resource(1)}), frozenset({Resource(2)}), frozenset({Resource(3)})]
    assert tp2 == [frozenset({Resource(0), Resource(1)}), frozenset({Resource(2), Resource(3)})]


def test_uniform_awake_holds_one_degree_at_a_time():
    _, assignment = _slots()
    assert assignment.uniform_awake(1) == frozenset(_rollout(assignment, 1))
    assert assignment.uniform_awake(2) == frozenset(_rollout(assignment, 2))


def test_get_load_propagates_tp():
    from srl.component.rollout.engine import PythonRolloutInstance

    inst = PythonRolloutInstance(cost=_cost(), token_budget=1000, kv_blocks=500, tp=2)
    assert inst.get_load().tp == 2


def test_tp_is_a_declared_field_on_the_instance_view():
    import dataclasses

    assert "tp" in {f.name for f in dataclasses.fields(InstanceLoad)}


# --- builder ---


def _build(table, assignment, awake, *, kv=None, **cfg_kw):
    coordinator = _coordinator(table, assignment, awake)
    instances = build_slot_instances(
        coordinator, {1: _cost(), 2: _cost()}, kv or {1: 2000, 2: 3000}, _cfg(**cfg_kw)
    )
    router = Router(
        strategy=build_strategy("request_num_balance"),
        instances=instances,
        routable=coordinator.is_routable,
    )
    return instances, coordinator, router


def test_the_builder_builds_one_instance_per_slot_never_just_the_awake_ones():
    table, assignment = _slots()
    instances, _, _ = _build(table, assignment, assignment.uniform_awake(1))
    assert len(instances) == len(assignment.rollout)
    assert {inst.instance_id for inst in instances} == {resource.index for resource in assignment.rollout}


def test_instance_positions_never_move():
    """Simulator indexes self.instances[event.instance_id] directly; a serving switch must not
    renumber or reorder the full list, which the builder guarantees by construction."""
    table, assignment = _slots()
    instances, _, _ = _build(table, assignment, assignment.uniform_awake(1))
    assert [(inst.instance_id, inst.tp) for inst in instances] == [
        (resource.index, len(assignment.claims_of(resource))) for resource in assignment.rollout
    ]


def test_router_holds_the_full_dense_list_across_a_serving_switch():
    table, assignment = _slots()
    instances, coordinator, router = _build(table, assignment, assignment.uniform_awake(1))
    assert {inst.instance_id for inst in router.instances} == {resource.index for resource in assignment.rollout}
    coordinator.apply(coordinator.plan(assignment.uniform_awake(2)), t=5.0)
    while coordinator.speculate(0) is not None:
        coordinator.commit()
    assert {inst.instance_id for inst in router.instances} == {resource.index for resource in assignment.rollout}


def test_sleeping_slots_are_present_in_instances_and_not_awake():
    table, assignment = _slots()
    instances, coordinator, _ = _build(table, assignment, assignment.uniform_awake(1))
    asleep_tp2 = {resource.index for resource in _rollout(assignment, 2)}
    assert asleep_tp2.isdisjoint({role.index for role in coordinator.placement.rollout_roles()})
    assert all(sid in {i.instance_id for i in instances} for sid in asleep_tp2)


def test_a_builder_needing_an_unsupplied_cost_model_is_refused():
    table, assignment = _slots(tp_degrees=(1, 2), n_gpus=2)
    coordinator = _coordinator(table, assignment, assignment.uniform_awake(1))
    with pytest.raises(ValueError, match="no cost model"):
        build_slot_instances(coordinator, {1: _cost()}, {1: 2000, 2: 3000}, _cfg())


def test_a_builder_needing_unsupplied_kv_capacity_is_refused():
    table, assignment = _slots(tp_degrees=(1, 2), n_gpus=2)
    coordinator = _coordinator(table, assignment, assignment.uniform_awake(1))
    with pytest.raises(ValueError, match="no KV capacity"):
        build_slot_instances(coordinator, {1: _cost(), 2: _cost()}, {1: 2000}, _cfg())


def test_eviction_strategy_reaches_every_slot():
    table, assignment = _slots(tp_degrees=(1,), n_gpus=2)
    coordinator = _coordinator(table, assignment, assignment.uniform_awake(1))
    instances = build_slot_instances(
        coordinator, {1: _cost()}, {1: 2000}, _cfg(eviction_strategy="vllm_lru")
    )
    assert all(inst.eviction is not None for inst in instances)


def test_every_slot_starts_at_time_zero():
    table, assignment = _slots(tp_degrees=(1,), n_gpus=2)
    coordinator = _coordinator(table, assignment, assignment.uniform_awake(1))
    instances = build_slot_instances(coordinator, {1: _cost()}, {1: 2000}, _cfg())
    assert all(inst.t_local == 0.0 for inst in instances)
