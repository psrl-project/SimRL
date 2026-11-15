"""A canonical summary of a simulation's live state.

Used to assert that pausing and continuing a run reproduces the run it would
have been, and later to check that a restored run landed on the state it
claimed. Request ids rather than object identities, because `id()` values are
not comparable across two processes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from srl.simulator.simulator import Simulator


def _rids(requests) -> list[int]:
    """Sorted ids, because membership is semantic in these containers and order is not."""
    return sorted(req.rid for req in requests)


def _grouped(groups: dict[int, list]) -> dict[int, list[int]]:
    return {group_id: _rids(reqs) for group_id, reqs in groups.items()}


def state_digest(sim: "Simulator") -> dict[str, Any]:
    """Everything that distinguishes one live simulation state from another.

    Args:
        sim: The simulator to read. Nothing is mutated.
    """
    inv = sim.inv
    return {
        "t": sim.t,
        "train_version": sim.train_version,
        "rollout_version": sim.rollout_version,
        "next_rid": sim.next_rid,
        "next_group_id": sim.next_group_id,
        "ingress_group_credits": sim._ingress_group_credits,
        "ingress_granted": sim._ingress_granted,
        "staged": _grouped(inv.staged),
        "inflight": _rids(inv.inflight),
        "pending": _grouped(inv.pending),
        "ready": _rids(inv.ready),
        "ready_groups": sorted(_rids(group) for group in inv.ready_groups),
        "consumed": _rids(inv.consumed),
        "dropped": _rids(inv.dropped),
        "trajectories": sorted(inv.trajectories),
        "instances": {
            inst.instance_id: {
                "t_local": inst.t_local,
                "waiting": _rids(inst.waiting),
                "running": _rids(inst.running),
                "free_blocks": inst.free_blocks(),
                "committed_blocks": inst.committed_blocks(),
                "n_step_stats": inst.n_step_stats,
            }
            for inst in sim.instances
        },
        "router_queue": [
            rid
            for version in sim.router.queue.versions()
            for rid in (entry[2].rid for entry in sim.router.queue._layers[version])
        ],
        "training_step": (
            None
            if sim.training_system.step is None
            else {
                "deadline": sim.training_system.step.deadline,
                "batch": _rids(sim.training_system.step.batch),
            }
        ),
    }
