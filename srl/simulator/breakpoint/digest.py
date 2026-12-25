"""A canonical summary of the simulator's live bookkeeping state.

This is one of several comparisons that show a paused-and-continued run matches
an uninterrupted one, not a complete state equality check. The others compare
the written telemetry streams and the gated values. What the digest does cover
is the clock, the record of a pause inside the engine loop, the version and
ingress counters, the inventory containers, the state of every request
reachable from them, each trajectory's content, each instance's queues and
counters, the router's dwell queue in priority order, every role's lifecycle
and readiness, a consumed batch waiting for training's GPUs, and the
in-progress training step. It also looks inside each instance's KV pool
(the free list's order read forward and backward, held blocks, cached counts,
the hash map, every block's reference count and hash, the counters) and at the
content of each step row rather than only their count.

What it does not cover, so a divergence in any of these is invisible to it:

- The agent proxy: pending, hung and parked sessions and the held request.
- Router internals: the group pins, the preempt loopbacks, the routed counter,
  the sequence counter and any strategy state.
- The policy's own state.
- The simulator's training deadline, its train timestamps, the route decision
  totals and the ledger.
- On the C++ backend: each instance's completed request list, the concurrency
  limits fixed at construction, the eviction strategy object and the cost model
  wrapper. These are pickled and rebuilt by the C++ extension itself, not read
  into this digest, and are covered instead by the dedicated tests in
  `tests/test_engine_cpp_pickle.py`.

Requests are identified by `rid` rather than object identity, because `id()`
values are not comparable across two processes.
"""

from __future__ import annotations

import dataclasses
import hashlib
from typing import TYPE_CHECKING, Any, Iterable

from srl.component.rollout.engine.state import StepStat

if TYPE_CHECKING:
    from srl.simulator.simulator import Simulator

_REQUEST_SCALARS = (
    "prompt_len",
    "target_len",
    "v_traj",
    "group_id",
    "group_index",
    "source_group_id",
    "instance_id",
    "admit_time",
    "dispatch_time",
    "arrival_time",
    "priority",
    "generated",
    "prefilled",
    "complete_time",
    "consume_version",
    "num_aborts",
    "num_preemptions",
    "num_reroutes",
    "router_enqueue_time",
    "reprefill_tokens",
    "prefix_hit_tokens",
    "shared_prefix_boundary",
)
"""Request fields read as they are. Every one exists on the Python `Request` and
the C++ one. `status` is read by name and `segments` as a list, below."""


def _rids(requests: Iterable) -> list[int]:
    """Sorted ids, for a container where membership is semantic and order is not."""
    return sorted(req.rid for req in requests)


def _ordered_rids(requests: Iterable) -> list[int]:
    """Ids in list order, for a container whose order decides what happens next.

    An instance decodes `running[:n_decode]` and walks `waiting` first to last,
    and a policy can take `ready_groups[:batch_size]`, so two states holding the
    same requests in a different order are different states.
    """
    return [req.rid for req in requests]


def _grouped(groups: dict[int, list]) -> dict[int, list[int]]:
    """Each group's sorted member ids, keyed by group id."""
    return {group_id: _rids(reqs) for group_id, reqs in groups.items()}


def _request_state(req) -> dict[str, Any]:
    """Everything one request carries that an event or the router can change.

    `segments` is read in full rather than as a length plus a tail, which is a
    superset of what the undo journal captures.
    """
    state = {name: getattr(req, name) for name in _REQUEST_SCALARS}
    state["status"] = req.status.name
    state["segments"] = [[seg.version, seg.tokens] for seg in req.segments]
    return state


def _trajectory_state(traj) -> dict[str, Any]:
    """A trajectory's own content. Its request is digested in the request table."""
    wait = traj.tool_wait
    return {
        "rid": traj.request.rid,
        "pending_turns": [[turn.tool_tokens, turn.tool_latency, turn.next_gen_len] for turn in traj.pending_turns],
        "tool_wait": None if wait is None else [wait.fire_time, wait.tool_tokens, wait.next_gen_len],
    }


def _router_queue(queue) -> list[list]:
    """The queue in the order it would dispatch, without draining it.

    Each layer is a heap, so its storage order is a layout detail. Sorting a copy
    on `(tie_break, seq)` gives the priority order, and the requests themselves
    are not comparable so they are left out of the sort key.
    """
    return [
        [version, tie_break, seq, req.rid]
        for version in queue.versions()
        for tie_break, seq, req in sorted(queue._layers[version], key=lambda entry: entry[:2])
    ]


def _hash_key(value) -> list | None:
    """A block hash as plain data. The native engine and C++ spell it differently, each kept as it is."""
    if value is None:
        return None
    return list(value) if isinstance(value, tuple) else [repr(value)]


def _kv_state(inst) -> dict[str, Any]:
    """One instance's whole KV pool as plain data, so a wrong order or hash is visible.

    Counters alone miss a reordered free list or a stale hash, which is how a hand
    written rebuild goes wrong while every count stays right. The free list is
    doubly linked and is read in both directions, because a rebuild that sets a
    block's `prev_free` wrong leaves the forward walk intact.
    """
    if hasattr(inst, "debug_kv_state"):
        raw = inst.debug_kv_state()
        return {
            "free_list": list(raw["free_list"]),
            "free_list_reverse": list(raw["free_list_reverse"]),
            "held": {rid: list(ids) for rid, ids in sorted(raw["held"].items())},
            "n_cached": dict(sorted(raw["n_cached"].items())),
            "hash_map": sorted([list(key), block_id] for key, block_id in raw["hash_map"].items()),
            "blocks": [[ref, _hash_key(h)] for ref, h in raw["blocks"]],
            "eviction_count": raw["eviction_count"],
            "queries": inst.kv_queries,
            "hits": inst.kv_hits,
        }
    kv = inst.kv
    pool = kv.pool
    return {
        "free_list": list(pool.free_list_ids()),
        "free_list_reverse": list(pool.free_list_ids_reversed()),
        "held": {rid: [b.block_id for b in blocks] for rid, blocks in sorted(kv._held.items())},
        "n_cached": dict(sorted(kv._n_cached.items())),
        "hash_map": sorted([_hash_key(key), block.block_id] for key, block in pool._hash_to_block.items()),
        "blocks": [[b.ref_cnt, _hash_key(b.block_hash)] for b in pool.blocks],
        "eviction_count": pool.eviction_count,
        "queries": kv.queries,
        "hits": kv.hits,
    }


STEP_FIELDS = tuple(f.name for f in dataclasses.fields(StepStat))
"""Every field of a step row, read from the native dataclass so a field added to
`StepStat` is digested without anyone remembering to list it. The C++ `CppStepStat`
must expose the same names, which the digest tests check."""


def _step_rows(inst) -> str:
    """A hash of every step row's content, since the row count alone cannot see a wrong duration."""
    rows = repr([tuple(getattr(s, name) for name in STEP_FIELDS) for s in inst.step_stats])
    return hashlib.sha256(rows.encode()).hexdigest()


def _all_requests(sim: "Simulator") -> Iterable:
    """Every request reachable from a digested container, possibly more than once."""
    inv = sim.inv
    for group in inv.staged.values():
        yield from group
    yield from inv.inflight
    for group in inv.pending.values():
        yield from group
    yield from inv.ready
    for group in inv.ready_groups:
        yield from group
    yield from inv.consumed
    yield from inv.dropped
    for req, _ in inv.dropped_reasons:
        yield req
    for traj in inv.trajectories.values():
        yield traj.request
    for inst in sim.instances:
        yield from inst.waiting
        yield from inst.running
    for layer in sim.router.queue._layers.values():
        for entry in layer:
            yield entry[2]
    step = sim.training_system.step
    if step is not None:
        yield from step.batch


def state_digest(sim: "Simulator") -> dict[str, Any]:
    """Summarize the bookkeeping state of `sim`, as listed in the module docstring.

    Args:
        sim: The simulator to read. Nothing is mutated.

    Returns:
        A dict of plain values that compares equal for two simulators in the same
        covered state. The `requests` entry maps each reachable `rid` to its full
        per-request state, and the other entries say where those requests sit.
    """
    inv = sim.inv
    step = sim.training_system.step
    return {
        "t": sim.t,
        "train_version": sim.train_version,
        "rollout_version": sim.rollout_version,
        "next_rid": sim.next_rid,
        "next_group_id": sim.next_group_id,
        "ingress_group_credits": sim._ingress_group_credits,
        "ingress_granted": sim._ingress_granted,
        "idle_rounds": sim._idle_rounds,
        "resume": (
            None
            if sim._resume is None
            else {"had_batch": sim._resume.had_batch, "before": list(sim._resume.before)}
        ),
        "paused_at": sim._paused_at,
        "requests": {req.rid: _request_state(req) for req in _all_requests(sim)},
        "staged": _grouped(inv.staged),
        "admitted_group_ids": sorted(inv.admitted_group_ids),
        "inflight": _rids(inv.inflight),
        "pending": _grouped(inv.pending),
        "ready": _ordered_rids(inv.ready),
        "ready_groups": [_ordered_rids(group) for group in inv.ready_groups],
        "consumed": _rids(inv.consumed),
        "dropped": _rids(inv.dropped),
        "dropped_reasons": sorted((req.rid, reason) for req, reason in inv.dropped_reasons),
        "n_admitted": inv.n_admitted,
        "n_consumed": inv.n_consumed,
        "trajectories": {rid: _trajectory_state(traj) for rid, traj in inv.trajectories.items()},
        "instances": {
            inst.instance_id: {
                "t_local": inst.t_local,
                "waiting": _ordered_rids(inst.waiting),
                "running": _ordered_rids(inst.running),
                "free_blocks": inst.free_blocks(),
                "committed_blocks": inst.committed_blocks(),
                "n_step_stats": inst.n_step_stats,
                "step_rows": _step_rows(inst),
                "kv": _kv_state(inst),
                "n_preemptions": inst.n_preemptions,
            }
            for inst in sim.instances
        },
        "router_queue": _router_queue(sim.router.queue),
        "coordinator": {
            "desired": sorted(str(role) for role in sim.coordinator.placement.roles),
            "resources": sim.coordinator.snapshot(),
        },
        "pending_step": (
            None
            if sim._pending_step is None
            else {
                "batch": [req.rid for req in sim._pending_step.batch],
                "taken_at": sim._pending_step.taken_at,
                "dropped_before": sim._pending_step.dropped_before,
                "n_interrupted": sim._pending_step.n_interrupted,
                "interrupted_reprefill_tokens": sim._pending_step.interrupted_reprefill_tokens,
            }
        ),
        "slept_for_training": sorted(str(resource) for resource in sim._slept_for_training),
        "woke_training": sim._woke_training,
        "training_step": (
            None
            if step is None
            else {
                "deadline": step.deadline,
                "started_at": step.started_at,
                "dropped_before": step.dropped_before,
                "train_time": step.train_time,
                "sync_time": step.sync_time,
                "recompute_time": step.recompute_time,
                "total_tokens": step.total_tokens,
                "batch": _rids(step.batch),
            }
        ),
    }
