"""The request data model shared across the simulator.

A `Request` is the unit of work every component handles: the workload generator
creates it, the router places it, `PythonRolloutInstance` generates its tokens, the
staleness policy decides when it is consumed, and the trainer batches it. Its
`Segment` list records which weight version produced each stretch of tokens,
which is what the staleness metrics are computed from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ReqStatus(Enum):
    QUEUED = "queued"
    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    RECOMPUTING = "recomputing"
    DONE = "done"
    CONSUMED = "consumed"
    DROPPED = "dropped"


NO_GROUP_ID = -1
"""The `group_id` of a request that was never given one.

The simulator mints group ids from a counter that starts at zero and only increases, so no real
group can hold this value. Ask `same_group` rather than comparing ids, since two ungrouped
requests share it.
"""


@dataclass
class Segment:
    """
    One contiguous stretch of generation produced under a single weight version.
    """

    version: int
    tokens: int = 0


@dataclass(eq=False)
class Request:
    """
    A single inference request flowing through the RL pipeline.

    `eq=False` keeps the inherited identity-based `__eq__`/`__hash__`. A request
    is a mutable entity, not a value: the queues hold the same objects the
    simulator mutates, and `req in queue` / `queue.remove(req)` mean "this exact
    request". Generated equality would deep-compare every field including
    `segments` on each membership test, which dominated the engine loop.
    """

    rid: int
    prompt_len: int
    target_len: int
    v_traj: int
    group_id: int = NO_GROUP_ID
    """Monotonic key for the prompt group this response belongs to.

    Not the workload's own group id: a workload shorter than the run repeats, so
    its ids recur and two distinct groups would be treated as one. See
    `source_group_id` for the provenance.

    `NO_GROUP_ID` marks a request that was never given a group.
    """
    group_index: int = 0
    """Position within the group, `0..group_size-1`."""
    source_group_id: int = 0
    """The workload group the lengths came from. Provenance only."""
    instance_id: int | None = None
    """The instance most recently serving this request, None before first placement.

    Survives a reclaim, so a re-placement can be told apart as same-instance or
    cross-instance. SMG keeps the same thing as its `x-base-worker-id` hint.
    """
    admit_time: float = 0.0
    dispatch_time: float = 0.0
    priority: int = 0
    """Scheduling priority. Lower values are served first, matching vLLM's `Request.priority`."""
    arrival_time: float = 0.0
    """Arrival timestamp used to tie-break equal priorities, matching vLLM's `Request.arrival_time`."""
    segments: list[Segment] = field(default_factory=list)
    generated: int = 0
    prefilled: int = 0
    status: ReqStatus = ReqStatus.QUEUED
    complete_time: float | None = None
    consume_version: int | None = None
    num_aborts: int = 0
    num_preemptions: int = 0
    num_reroutes: int = 0
    """Times the router placed this request after its first placement.

    A weight update or a preemption overflow returns a request to the router,
    which may then send it somewhere else. In the matched run 58.5% of
    loopbacks landed on a different instance, so this is not a rare path.
    """
    router_enqueue_time: float = 0.0
    """When this request most recently entered the router queue."""
    reprefill_tokens: int = 0
    prefix_hit_tokens: int = 0
    """Prompt tokens this request skipped because the KV cache already held them.

    Accumulates across resumptions, so a request interrupted by a weight update
    and re-prefilled records what the cache saved each time.
    """
    shared_prefix_boundary: int = 0
    """Token position whose linear state must be snapshotted for later requests.

    vLLM's Marconi-style pinning (`vllm/v1/request.py:188`,
    `vllm/v1/core/kv_cache_manager.py:268`): when the attention group hit a longer
    prefix than the reconciled hybrid hit, the scheduler stops a prefill chunk
    here so the state at this position is cached and the next request sharing
    the prompt can resume from it. 0 means no junction to pin.
    """
    deadline_buffer: int = 0
    """The training buffer index this request's group must reach before its deadline.

    Stamped at admission by `inventory_deadline`'s `_commit_admission`. Zero for
    requests admitted by other strategies. Used by the `latest_deadline` eviction
    strategy to evict the least-urgent resident first.
    """

    @property
    def remaining(self) -> int:
        return self.target_len - self.generated

    @property
    def ctx(self) -> int:
        return self.prompt_len + self.generated

    @property
    def v_min(self) -> int:
        return min((s.version for s in self.segments), default=self.v_traj)

    @property
    def v_max(self) -> int:
        return max((s.version for s in self.segments), default=self.v_traj)

    def add_tokens(self, version: int, n: int) -> None:
        if n <= 0:
            return
        if not self.segments or self.segments[-1].version != version:
            self.segments.append(Segment(version=version))
        self.segments[-1].tokens += n
        self.generated += n

    def undo_tokens(self, n: int) -> None:
        """Take back the last `n` tokens `add_tokens` granted, within one event."""
        if n <= 0:
            return
        self.generated -= n
        remaining = n
        while remaining > 0:
            tail = self.segments[-1]
            taken = min(tail.tokens, remaining)
            tail.tokens -= taken
            remaining -= taken
            if tail.tokens == 0:
                self.segments.pop()

    def staleness_true(self) -> int:
        assert self.consume_version is not None, "Request was never consumed."
        return self.consume_version - self.v_min

    def staleness_reported(self) -> int:
        assert self.consume_version is not None, "Request was never consumed."
        return self.consume_version - self.v_max


def is_decoding(req: Request) -> bool:
    """Whether every token of `req`'s context has its KV computed.

    vLLM's `num_computed_tokens >= num_tokens` test. A request below it is
    mid-prefill even while it sits in the running queue next to the decode
    batch, which is where vLLM keeps it from the moment it is admitted.

    Lives with the data model rather than with the scheduler because the
    forecast projection and `traj_view` ask the same question, and
    `engine/state.py` cannot import the instance it is imported by.
    """
    return req.prefilled >= req.prompt_len + req.generated


def same_group(a: Request, b: Request) -> bool:
    """Whether two requests are responses to the same prompt.

    Reads only `group_id`, so it answers the same for the C++ engine's request, which shares
    the field but carries no method. Two requests that were never given a group are not
    siblings of each other.
    """
    return a.group_id != NO_GROUP_ID and a.group_id == b.group_id
