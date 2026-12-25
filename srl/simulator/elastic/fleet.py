"""Building every TP slot a multi-TP elastic run may serve from.

A slot's TP degree never changes, so every slot's `PythonRolloutInstance` is built once, in
`Assignment.rollout` order, and never discarded or renumbered. Per-instance telemetry history
(`step_stats`, `instance_id`) therefore lines up for the whole run --
`Simulator.instances[event.instance_id]` depends on that stability. A sleeping slot holds no
requests and produces no events, so its row stays flat at zero until it wakes.

What a wake costs in sim time is the coordinator's business: a wake moves the slot through
`WAKING` and the router cannot place on it until it is awake.
"""

from __future__ import annotations

from ...component.coordinator import Coordinator, Role
from ...component.rollout.engine import PythonRolloutInstance
from ...component.rollout.engine.eviction import build_eviction
from ...cost.rollout.base import RolloutCostModel


def build_slot_instances(
    coordinator: Coordinator,
    cost_models: dict[int, RolloutCostModel],
    kv_blocks_per_tp: dict[int, int],
    cfg,
    t: float = 0.0,
) -> list[PythonRolloutInstance]:
    """Build one instance per slot `coordinator`'s assignment declares.

    Args:
        coordinator: The authority on which slots exist. Its assignment is the slot catalogue,
            so this builder cannot disagree with it about pods or ids.
        cost_models: TP degree -> cost model, one per degree the assignment declares.
        kv_blocks_per_tp: TP degree -> KV capacity in blocks while a slot of that degree is
            awake. Sized by the caller for whatever memory model the run assumes.
        cfg: `SimConfig`, for the engine knobs every instance shares.
        t: Simulation time every instance starts at.

    Returns:
        The instances, position `i` always slot id `i`'s, fixed length and order forever.
    """
    assignment = coordinator.assignment
    widths = {len(assignment.claims_of(resource)) for resource in assignment.rollout}
    unknown = sorted(widths - set(cost_models))
    if unknown:
        raise ValueError(f"Slot assignment uses TP {unknown} but no cost model was supplied for it.")
    unknown_kv = sorted(widths - set(kv_blocks_per_tp))
    if unknown_kv:
        raise ValueError(f"Slot assignment uses TP {unknown_kv} but no KV capacity was supplied for it.")

    eviction = build_eviction(cfg.eviction_strategy)
    instances = [
        _new_instance(cfg, assignment, resource, cost_models, kv_blocks_per_tp, eviction)
        for resource in assignment.rollout
    ]
    for inst in instances:
        inst.t_local = t
    return instances


def _new_instance(
    cfg,
    assignment,
    resource: Role,
    cost_models: dict[int, RolloutCostModel],
    kv_blocks_per_tp: dict[int, int],
    eviction,
) -> PythonRolloutInstance:
    tp = len(assignment.claims_of(resource))
    return PythonRolloutInstance(
        cost=cost_models[tp],
        token_budget=cfg.token_budget,
        kv_blocks=kv_blocks_per_tp[tp],
        block_size=cfg.block_size,
        max_running=cfg.max_concurrent,
        max_concurrency=cfg.max_concurrency,
        instance_id=resource.index,
        tp=tp,
        reject_if_kv_full=cfg.reject_if_kv_full,
        reject_if_waiting=cfg.reject_if_waiting,
        reject_if_running_full=cfg.reject_if_running_full,
        enable_prefix_caching=cfg.enable_prefix_caching,
        mamba_cache_mode=cfg.mamba_cache_mode,
        eviction=eviction,
        scheduling_policy=cfg.scheduling_policy,
    )
