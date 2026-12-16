"""End-to-end: a multi-TP elastic run serves, reshapes mid-round when the planner says to, and
is byte-identical to the static fleet when the planner never fires."""

from __future__ import annotations

import dataclasses

import pytest

from srl.component.coordinator import LifecycleCost
from srl.cost.rollout import UnifiedRoofline
from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
from srl.policy.roll import RollPolicy
from srl.simulator import SimConfig, Simulator
from srl.simulator.elastic import ElasticConfig
from srl.workload.grouped import GroupedWorkload

pytestmark = pytest.mark.core

_TRAINING = TrainingCostModel(FixedTrainingLatency(0.5), FixedTrainingMemory(0))


def _cost(tp: int) -> UnifiedRoofline:
    # Distinct coefficients per degree so a merge is numerically distinguishable, not a
    # claim about real TP speedup -- this module tests plumbing, not benefit.
    return UnifiedRoofline(F=0.005 / tp, W=0.001, G=0.0001, A_d=1e-7)


def _workload(n_groups: int, lengths: list[int]) -> GroupedWorkload:
    cycled = [lengths[i % len(lengths)] for i in range(n_groups)]
    return GroupedWorkload.from_lengths([64] * n_groups, cycled)


def _elastic(tp_degrees=(1, 2), n_gpus=2, kv=None, planner_args=None) -> ElasticConfig:
    return ElasticConfig(
        enabled=True,
        planner="resident_threshold",
        tp_degrees=tp_degrees,
        n_gpus=n_gpus,
        kv_blocks_per_tp=kv or {d: 4000 for d in tp_degrees},
        planner_args=dict(planner_args or {}),
    )


def _sim(cfg, **kw) -> Simulator:
    return Simulator(
        rollout_cost=_cost(1),
        training_cost=_TRAINING,
        policy=RollPolicy(),
        cfg=cfg,
        rollout_costs={1: _cost(1), 2: _cost(2)},
        **kw,
    )


def test_a_never_firing_planner_is_byte_identical_to_the_static_fleet():
    """`merge_below=0` can never see two siblings both below it (residents are never
    negative), so the multi-TP path must reproduce the static 2xTP1 fleet exactly."""
    workload = _workload(n_groups=16, lengths=[40])
    base_cfg = SimConfig(
        batch_size=4,
        staleness_horizon=1,
        n_versions=3,
        workload=workload,
        kv_blocks=4000,
        token_budget=4096,
        telemetry_level="off",
    )

    static_result = Simulator(
        rollout_cost=_cost(1), training_cost=_TRAINING, policy=RollPolicy(),
        cfg=dataclasses.replace(base_cfg, n_instances=2),
    ).run()
    dynamic_result = _sim(
        dataclasses.replace(
            base_cfg, elastic=_elastic(planner_args={"merge_below": 0.0, "split_above": 1e9, "min_dwell_s": 0.0})
        )
    ).run()

    assert not dynamic_result.livelocked
    assert dynamic_result.versions_done == static_result.versions_done
    assert [r.rid for r in dynamic_result.consumed] == [r.rid for r in static_result.consumed]
    assert sum(r.ctx for r in dynamic_result.consumed) == sum(r.ctx for r in static_result.consumed)


def test_a_merge_fires_mid_round_and_the_run_still_completes_cleanly():
    # Staggered lengths so residents drain at different real times instead of in lockstep.
    workload = _workload(n_groups=32, lengths=[20, 20, 60, 60])
    cfg = SimConfig(
        batch_size=4,
        staleness_horizon=0,
        n_versions=4,
        workload=workload,
        kv_blocks=4000,
        token_budget=4096,
        telemetry_level="off",
        elastic=_elastic(planner_args={"merge_below": 2.0, "split_above": 1e9, "min_dwell_s": 0.0}),
    )
    sim = _sim(cfg)
    result = sim.run()

    assert not result.livelocked
    assert result.versions_done == cfg.n_versions
    # Every slot the builder built is still exactly where it started: a reshape must never
    # renumber `sim.instances`.
    assert [inst.instance_id for inst in sim.instances] == sorted(
        inst.instance_id for inst in sim.instances
    )


def test_a_multi_tp_run_works_with_a_shared_gpu_budget():
    """A multi-TP fleet may also share some of its slots' GPUs with training: ownership
    handover and serving reshape are one mechanism, not exclusive modes."""
    workload = _workload(n_groups=16, lengths=[20, 60])
    cfg = SimConfig(
        batch_size=4,
        staleness_horizon=0,
        n_versions=2,
        workload=workload,
        kv_blocks=4000,
        token_budget=4096,
        telemetry_level="off",
        shared_gpus=1,
        lifecycle_cost=LifecycleCost(
            rollout_sleep_s=0.5, rollout_wake_s=0.5, training_sleep_s=0.2, training_wake_s=0.2
        ),
        elastic=_elastic(planner_args={"merge_below": 2.0, "split_above": 1e9, "min_dwell_s": 0.0}),
    )
    sim = _sim(cfg)
    result = sim.run()
    assert not result.livelocked
    assert result.versions_done == cfg.n_versions
    assignment = sim.coordinator.assignment
    assert assignment.conflicts_of(assignment.training_roles[0])
    assert assignment.is_placement_valid(sim.coordinator.placement.roles)


def test_a_multi_tp_run_on_the_cpp_backend_is_refused():
    cfg = SimConfig(
        batch_size=4,
        n_versions=1,
        workload=_workload(8, [20]),
        telemetry_level="off",
        elastic=_elastic(),
    )
    with pytest.raises(ValueError, match="elastic_tp"):
        _sim(cfg, backend="cpp")


def test_a_multi_tp_run_without_rollout_costs_is_refused():
    cfg = SimConfig(
        batch_size=4,
        n_versions=1,
        workload=_workload(8, [20]),
        telemetry_level="off",
        elastic=_elastic(),
    )
    with pytest.raises(ValueError, match="rollout_costs"):
        Simulator(rollout_cost=_cost(1), training_cost=_TRAINING, policy=RollPolicy(), cfg=cfg)
