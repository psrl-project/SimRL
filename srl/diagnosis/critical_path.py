"""Attribute each training step's wait to the request that bound it.

A step starts when its batch is complete, so the binding request of step `k`
is the last member of `k`'s batch to finish, and the step's idle time ends at
that completion. When it does not, the wait had another cause and is reported
as unexplained rather than attributed anyway.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..telemetry.offline import training_windows
from .pricer import SoloPricer
from .timeline import RequestTimeline

_TIME_EPS = 1e-6


def group_by_group_id(timelines: dict[int, RequestTimeline]) -> dict[int, list[RequestTimeline]]:
    """Return every timeline bucketed by `group_id`, the shape every caller here groups batches by."""
    by_group: dict[int, list[RequestTimeline]] = {}
    for line in timelines.values():
        by_group.setdefault(line.group_id, []).append(line)
    return by_group


@dataclass(frozen=True)
class StepWait:
    """One training step, its idle time, and the request that bound it."""

    version: int
    start: float
    end: float
    idle: float
    train_seconds: float
    group_ids: tuple[int, ...]
    binding_group_id: int | None
    binding_rid: int | None
    binding_complete_time: float | None
    wait_cause: str
    sibling_spread: float


@dataclass(frozen=True)
class Decomposition:
    """Where one request's wall-clock lifetime went.

    The components sum to `observed_seconds`. `tool_wait_seconds` is time the request spent parked while
    its tool ran, which a solo run pays too. `hang_seconds` and `recompute_seconds` are the two things a
    solo run would not pay: a scheduler holding the session back after its tool returned, and a resumed
    turn computing context that an instance had evicted while the session waited.
    `offline_seconds` is a colocated training step holding the request's GPUs, which a solo run on the
    same deployment pays too.
    """

    rid: int
    solo_seconds: float
    interference_seconds: float
    queue_seconds: float
    reprefill_seconds: float
    weight_load_seconds: float
    observed_seconds: float
    tool_wait_seconds: float = 0.0
    hang_seconds: float = 0.0
    recompute_seconds: float = 0.0
    offline_seconds: float = 0.0

    def shares(self) -> dict[str, float]:
        """Return each component as a fraction of the observed lifetime."""
        total = self.observed_seconds
        parts = {
            "solo": self.solo_seconds,
            "interference": self.interference_seconds,
            "queue": self.queue_seconds,
            "reprefill": self.reprefill_seconds,
            "weight_load": self.weight_load_seconds,
            "offline": self.offline_seconds,
            "tool_wait": self.tool_wait_seconds,
            "hang": self.hang_seconds,
            "recompute": self.recompute_seconds,
        }
        if total <= 0.0:
            return dict.fromkeys(parts, 0.0)
        return {name: seconds / total for name, seconds in parts.items()}


def steps(store, timelines: dict[int, RequestTimeline]) -> list[StepWait]:
    """
    Return one `StepWait` per training step, in version order.

    Args:
        store (JsonlStore): A finished run's log store.
        timelines (dict[int, RequestTimeline]): Output of `request_phases`.

    Returns:
        list[StepWait]: Steps with their idle time and binding request. A step
            whose batch holds no timeline (every member dropped) carries
            `binding_rid=None` and `wait_cause="unexplained"`.
    """
    by_group = group_by_group_id(timelines)

    consumed_at: dict[int, list[int]] = {}
    for rec in store.iter("request"):
        if rec["event"] == "consume":
            consumed_at.setdefault(rec["consume_version"], []).append(rec["group_id"])

    records = sorted(store.iter("train"), key=lambda rec: rec["version"])
    windows = {window.version: window for window in training_windows(store)}
    out: list[StepWait] = []
    previous_end = 0.0
    for rec in records:
        version = rec["version"]
        # A train record's version is the policy it produces, so the batch it
        # trained on is tagged with the version one below it.
        group_ids = tuple(sorted(set(consumed_at.get(version - 1, ()))))
        members = [line for gid in group_ids for line in by_group.get(gid, ())]
        # A colocated step holds the GPUs from the moment rollout gives them up, which is
        # before the train row starts and after it ends. Both handovers are fixed time,
        # not headroom, so the step's CPU-side wait starts at the take.
        window = windows.get(version)
        step_start = window.take if window is not None else rec["start"]
        step_end = window.rollout_ready if window is not None else rec["end"]
        idle = max(0.0, step_start - previous_end)
        train_seconds = rec["train_time"] + rec["sync_time"] + rec["recompute_time"]
        if window is not None:
            train_seconds += window.rollout_to_train_s + window.train_to_rollout_s
        binding = max(members, key=lambda line: line.complete_time) if members else None
        spread = 0.0
        cause = "no_wait" if idle <= _TIME_EPS else "unexplained"
        if binding is not None:
            siblings = [line for line in members if line.group_id == binding.group_id]
            spread = max(s.complete_time for s in siblings) - min(s.complete_time for s in siblings)
            if idle > _TIME_EPS and abs(binding.complete_time - rec["start"]) <= _TIME_EPS:
                cause = "completion"
        out.append(
            StepWait(
                version=version,
                start=rec["start"],
                end=rec["end"],
                idle=idle,
                train_seconds=train_seconds,
                group_ids=group_ids,
                binding_group_id=binding.group_id if binding else None,
                binding_rid=binding.rid if binding else None,
                binding_complete_time=binding.complete_time if binding else None,
                wait_cause=cause,
                sibling_spread=spread,
            )
        )
        previous_end = step_end
    return out


def decompose(
    line: RequestTimeline,
    pricer: SoloPricer,
    tp_by_instance: dict[int, int],
) -> Decomposition:
    """
    Split one request's lifetime into solo work and the things added to it.

    Solo work is the first prefill plus every decode segment priced at a batch
    of one. Interference is the observed time of those same phases minus their
    solo price, so it is exactly what co-residency cost. Re-prefill is charged
    whole, since a solo run would not have been interrupted.

    A request that parks between agent turns adds three more. Its tool waits are
    its own and a solo run pays them. A hang is a scheduler holding it back, which
    a solo run would not see. A resumed turn computes its whole context when the
    instance evicted it, and a solo run, whose cache nobody evicts, would compute
    only what the tool returned. The tokens beyond those are `recompute`, charged
    at the time the turn's own prefill took per token, and priced out of the solo
    work so they are not counted twice.

    Args:
        line (RequestTimeline): One request's reconstructed timeline.
        pricer (SoloPricer): Prices a phase at a batch of one.
        tp_by_instance (dict[int, int]): Tensor-parallel degree per instance id.

    Returns:
        Decomposition: Components that sum to the observed lifetime.
    """
    solo = observed_work = recompute = 0.0
    for phase in line.phases:
        if phase.kind not in ("prefill", "decode"):
            continue
        tp = tp_by_instance.get(phase.instance_id, 1)
        if phase.kind == "prefill":
            fresh = line.fresh_fraction(phase.turn) if phase.turn > 0 else 1.0
            solo += pricer.prefill_seconds(round(phase.tokens * fresh), tp)
            recompute += phase.duration * (1.0 - fresh)
            observed_work += phase.duration * fresh
        else:
            solo += pricer.decode_seconds(phase.ctx0, phase.tokens, tp)
            observed_work += phase.duration

    observed = line.complete_time - line.admit_time
    queue = line.seconds_in("router_queue") + line.seconds_in("engine_wait")
    reprefill = line.seconds_in("reprefill")
    weight_load = line.seconds_in("weight_load")
    offline = line.seconds_in("offline")
    tool_wait = line.seconds_in("tool_wait")
    hang = line.seconds_in("hang")
    # Solo price can exceed the observed time of a phase the engine batched
    # efficiently, so clamp rather than report negative interference.
    interference = max(0.0, observed_work - solo)
    solo = observed - interference - queue - reprefill - weight_load - offline - tool_wait - hang - recompute
    return Decomposition(
        rid=line.rid,
        solo_seconds=solo,
        interference_seconds=interference,
        queue_seconds=queue,
        reprefill_seconds=reprefill,
        weight_load_seconds=weight_load,
        observed_seconds=observed,
        tool_wait_seconds=tool_wait,
        hang_seconds=hang,
        recompute_seconds=recompute,
        offline_seconds=offline,
    )
