"""The dynamic-parallel package: `ResourceTable` slot invariants and `SlotFleet` reshapes.

A reshape is a coordinator transition, so the tests assert on lifecycle and readiness
rather than on clocks the fleet used to push forward itself.
"""

from __future__ import annotations

import sys

import pytest

from srl.component.coordinator import (
    Coordinator,
    Lifecycle,
    LifecycleCost,
    ResourceId,
    ResourceTable,
    Role,
)
from srl.component.rollout.engine import PythonRolloutInstance, Request
from srl.component.rollout.engine.state import InstanceLoad
from srl.component.rollout.router import Router
from srl.component.rollout.router.strategy import build_strategy
from srl.cost import UnifiedRoofline
from srl.simulator.dynamic_parallel import SlotFleet

_INSTANCE_CFG = dict(
    token_budget=4096,
    block_size=16,
    max_running=None,
    max_concurrency=None,
    reject_if_kv_full=True,
    reject_if_waiting=False,
    reject_if_running_full=False,
    enable_prefix_caching=True,
)


def _cost() -> UnifiedRoofline:
    return UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_d=1e-7)


def _req(v_traj: int, rid: int = 0) -> Request:
    return Request(rid=rid, prompt_len=50, target_len=100, v_traj=v_traj)


def _table(tp_degrees=(1, 2), n_gpus=4, training_width=1) -> ResourceTable:
    return ResourceTable.from_slot_degrees(tp_degrees, n_gpus, training_width)


def _rollout(table: ResourceTable, tp: int) -> list[ResourceId]:
    return sorted(
        (resource for resource in table.rollout if len(table.by_id[resource].gpus) == tp),
    )


def _coordinator(
    table: ResourceTable,
    awake: frozenset[ResourceId],
    wake_s: float = 0.0,
) -> Coordinator:
    return Coordinator(table, LifecycleCost(rollout_wake_s=wake_s), awake)


def _settle(coordinator: Coordinator) -> None:
    while coordinator.speculate(0) is not None:
        coordinator.commit()


# --- ResourceTable ---


def test_from_slot_degrees_tiles_every_degree_disjointly():
    table = _table()
    tp1 = sorted(table.by_id[resource].gpus for resource in _rollout(table, 1))
    tp2 = sorted(table.by_id[resource].gpus for resource in _rollout(table, 2))
    assert tp1 == [frozenset({0}), frozenset({1}), frozenset({2}), frozenset({3})]
    assert tp2 == [frozenset({0, 1}), frozenset({2, 3})]


def test_from_slot_degrees_rejects_a_degree_that_does_not_divide_n_gpus():
    with pytest.raises(ValueError, match="does not divide"):
        ResourceTable.from_slot_degrees((3,), n_gpus=4, training_width=1)


def test_uniform_awake_is_gpu_disjoint():
    table = _table()
    awake = table.uniform_awake(1)
    assert len(awake) == 4
    assert table.is_disjoint(awake)


def test_is_disjoint_rejects_overlap():
    table = _table()
    tp1 = _rollout(table, 1)
    tp2 = _rollout(table, 2)
    overlapping = next(
        resource for resource in tp2 if table.by_id[resource].gpus & table.by_id[tp1[0]].gpus
    )
    assert not table.is_disjoint(frozenset({tp1[0], overlapping}))


def test_describe_formats_the_awake_shape():
    table = _table()
    tp2 = _rollout(table, 2)[0]
    tp1 = next(
        resource for resource in _rollout(table, 1) if not (table.by_id[resource].gpus & table.by_id[tp2].gpus)
    )
    assert table.describe(frozenset({tp2, tp1})) == "1xTP2 + 1xTP1"


def test_a_claim_needs_at_least_one_gpu():
    with pytest.raises(ValueError, match="claims no GPUs"):
        from srl.component.coordinator import Claim

        Claim(resource=ResourceId(Role.ROLLOUT, 0), gpus=frozenset())


# --- TP on the load snapshot ---


def test_get_load_propagates_tp():
    inst = PythonRolloutInstance(cost=_cost(), token_budget=1000, kv_blocks=500, tp=2)
    assert inst.get_load().tp == 2


def test_tp_is_a_declared_field_on_the_instance_view():
    import dataclasses

    assert "tp" in {f.name for f in dataclasses.fields(InstanceLoad)}


# --- SlotFleet ---


def _fleet(
    table: ResourceTable,
    awake: frozenset[ResourceId],
    *,
    wake_s: float = 0.0,
    **kw,
) -> tuple[SlotFleet, Coordinator, Router]:
    coordinator = _coordinator(table, awake, wake_s=wake_s)
    fleet = SlotFleet(
        coordinator=coordinator,
        cost_models={1: _cost(), 2: _cost()},
        kv_blocks_per_tp=kw.get("kv", {1: 2000, 2: 3000}),
        instance_cfg=dict(_INSTANCE_CFG),
        t=kw.get("t", 0.0),
    )
    router = Router(
        strategy=build_strategy("request_num_balance"),
        instances=fleet.instances,
        routable=coordinator.is_routable,
    )
    return fleet, coordinator, router


def test_the_fleet_builds_one_instance_per_slot_never_just_the_awake_ones():
    table = _table()
    fleet, _, _ = _fleet(table, table.uniform_awake(1))
    assert len(fleet.instances) == len(table.rollout)
    assert {inst.instance_id for inst in fleet.instances} == {resource.index for resource in table.rollout}


def test_instance_positions_never_move_across_a_reshape():
    """Simulator indexes self.instances[event.instance_id] directly; a reshape must not
    renumber or reorder the full list."""
    table = _table()
    fleet, _, _ = _fleet(table, table.uniform_awake(1))
    before = [(inst.instance_id, inst.tp) for inst in fleet.instances]
    fleet.reshape(table.uniform_awake(2), t=5.0)
    after = [(inst.instance_id, inst.tp) for inst in fleet.instances]
    assert before == after


def test_router_only_sees_awake_instances():
    table = _table()
    fleet, coordinator, router = _fleet(table, table.uniform_awake(1))
    assert set(coordinator.awake_rollout()) == {resource.index for resource in table.uniform_awake(1)}
    assert {inst.instance_id for inst in router.instances} == {resource.index for resource in table.rollout}
    fleet.reshape(table.uniform_awake(2), t=5.0)
    _settle(coordinator)
    assert set(coordinator.awake_rollout()) == {resource.index for resource in table.uniform_awake(2)}
    # `router.instances` stays the full, dense list across every reshape.
    assert {inst.instance_id for inst in router.instances} == {resource.index for resource in table.rollout}


def test_sleeping_slots_are_excluded_by_awake_but_present_in_instances():
    table = _table()
    fleet, coordinator, router = _fleet(table, table.uniform_awake(1))
    asleep_tp2 = {resource.index for resource in _rollout(table, 2)}
    assert asleep_tp2.isdisjoint(set(coordinator.awake_rollout()))
    assert all(sid in {i.instance_id for i in router.instances} for sid in asleep_tp2)
    assert all(sid in {i.instance_id for i in fleet.instances} for sid in asleep_tp2)


def test_reshape_rejects_an_overlapping_awake_set():
    table = _table()
    fleet, _, _ = _fleet(table, table.uniform_awake(1))
    tp1_ids = set(_rollout(table, 1))
    tp2_ids = set(_rollout(table, 2))
    with pytest.raises(ValueError, match="not GPU-disjoint"):
        fleet.reshape(frozenset(tp1_ids | {next(iter(tp2_ids))}), t=1.0)


def test_reshape_preserves_history_on_slots_that_stay_awake():
    """Telemetry reads step_stats per instance; a slot that never leaves the awake set must
    keep it across an unrelated reshape elsewhere in the fleet."""
    table = _table(tp_degrees=(1,), n_gpus=4)
    fleet, _, _ = _fleet(table, table.uniform_awake(1), kv={1: 2000})
    for inst in fleet.instances:
        inst.step_stats.append(f"hist-{inst.instance_id}")
    fleet.reshape(table.uniform_awake(1), t=5.0)
    assert [inst.step_stats for inst in fleet.instances] == [[f"hist-{i}"] for i in range(4)]


def test_a_staying_slot_keeps_its_own_clock():
    """The fleet no longer pushes clocks on a reshape. A slot that is not touched keeps
    whatever its engine advanced to, even if that is ahead of the reshape time."""
    table = _table(tp_degrees=(1,), n_gpus=2)
    fleet, _, _ = _fleet(table, table.uniform_awake(1), kv={1: 2000})
    fleet.instances[0].t_local = 20.0
    fleet.reshape(table.uniform_awake(1), t=5.0)
    assert fleet.instances[0].t_local == 20.0


def test_reshape_charges_wake_time_to_the_woken_slots():
    table = _table(tp_degrees=(1, 2), n_gpus=2)
    fleet, coordinator, _ = _fleet(table, table.uniform_awake(1), wake_s=5.0)
    fleet.reshape(table.uniform_awake(2), t=10.0)
    tp2 = _rollout(table, 2)[0]
    assert coordinator.lifecycle_of(tp2) is Lifecycle.WAKING
    assert coordinator.ready_at(tp2) == pytest.approx(15.0)
    assert not coordinator.is_awake(tp2)


def test_reshape_does_not_charge_wake_time_to_a_slot_that_stays_awake():
    table = _table(tp_degrees=(1,), n_gpus=2)
    fleet, coordinator, _ = _fleet(table, table.uniform_awake(1), wake_s=5.0, kv={1: 2000})
    fleet.reshape(table.uniform_awake(1), t=10.0)
    assert coordinator.lifecycle_of(ResourceId(Role.ROLLOUT, 0)) is Lifecycle.AWAKE
    # An empty transition schedules nothing at all.
    assert coordinator.speculate(0) is None


def test_reshape_returns_work_from_leaving_slots_both_queues():
    table = _table(tp_degrees=(1, 2), n_gpus=2)
    fleet, _, _ = _fleet(table, table.uniform_awake(1))
    tp1 = _rollout(table, 1)
    running, waiting = _req(0, rid=1), _req(0, rid=2)
    fleet.instances[tp1[0].index].running.append(running)
    fleet.instances[tp1[1].index].waiting.append(waiting)
    aborted = fleet.reshape(table.uniform_awake(2), t=1.0).aborted
    assert {r.rid for r in aborted} == {1, 2}
    assert any(r is running for r in aborted)


def test_reshape_counts_heterogeneous_awakes():
    table = _table()
    fleet, _, _ = _fleet(table, table.uniform_awake(1))
    fleet.reshape(table.uniform_awake(1), t=1.0)
    tp2 = _rollout(table, 2)[0]
    untouched_tp1 = {
        resource for resource in _rollout(table, 1) if not (table.by_id[resource].gpus & table.by_id[tp2].gpus)
    }
    mixed = frozenset({tp2} | untouched_tp1)
    fleet.reshape(mixed, t=2.0)
    assert fleet.n_reshapes == 2
    assert fleet.n_heterogeneous_awakes == 1


def test_a_reshape_never_wakes_a_slot_training_holds():
    """The planner reasons about rollout alone, so a target it names can collide with training."""
    table = ResourceTable.from_slot_degrees((1, 2), n_gpus=2, training_width=1, shared_gpus=1)
    coordinator = _coordinator(table, table.uniform_awake(1))
    fleet = SlotFleet(
        coordinator=coordinator,
        cost_models={1: _cost(), 2: _cost()},
        kv_blocks_per_tp={1: 2000, 2: 3000},
        instance_cfg=dict(_INSTANCE_CFG),
    )
    # Give the GPUs to training, as a batch take would, and let the wake complete.
    coordinator.apply(coordinator.plan_serving(frozenset({table.training})), t=1.0)
    _settle(coordinator)
    slot2 = _rollout(table, 2)[0]
    fleet.reshape(frozenset({slot2}), t=2.0)
    assert coordinator.lifecycle_of(slot2) is Lifecycle.ASLEEP
    assert coordinator.is_awake(table.training)


def test_a_fleet_needing_an_unsupplied_cost_model_is_refused():
    table = _table(tp_degrees=(1, 2), n_gpus=2)
    coordinator = _coordinator(table, table.uniform_awake(1))
    with pytest.raises(ValueError, match="no cost model"):
        SlotFleet(
            coordinator=coordinator,
            cost_models={1: _cost()},
            kv_blocks_per_tp={1: 2000, 2: 3000},
            instance_cfg=dict(_INSTANCE_CFG),
        )


def test_a_fleet_needing_unsupplied_kv_capacity_is_refused():
    table = _table(tp_degrees=(1, 2), n_gpus=2)
    coordinator = _coordinator(table, table.uniform_awake(1))
    with pytest.raises(ValueError, match="no KV capacity"):
        SlotFleet(
            coordinator=coordinator,
            cost_models={1: _cost(), 2: _cost()},
            kv_blocks_per_tp={1: 2000},
            instance_cfg=dict(_INSTANCE_CFG),
        )


def test_eviction_strategy_reaches_every_slot():
    table = _table(tp_degrees=(1,), n_gpus=2)
    coordinator = _coordinator(table, table.uniform_awake(1))
    sentinel = object()
    cfg = dict(_INSTANCE_CFG, eviction=sentinel)
    fleet = SlotFleet(
        coordinator=coordinator,
        cost_models={1: _cost()},
        kv_blocks_per_tp={1: 2000},
        instance_cfg=cfg,
    )
    assert all(inst.eviction is sentinel for inst in fleet.instances)


# --- Isolation from the simulator ---


def test_the_package_is_importable_without_pulling_in_the_simulator_eagerly():
    """Importing `srl.simulator.dynamic_parallel` must not require `srl.simulator.simulator`
    to already be configured for it -- only a run that opts in via `SimConfig.dynamic_parallel`
    should touch this package."""
    for name in list(sys.modules):
        if "dynamic_parallel" in name:
            del sys.modules[name]
    import importlib

    import srl.simulator.dynamic_parallel as dp_module

    importlib.reload(dp_module)
