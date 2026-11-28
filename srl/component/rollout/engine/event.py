"""Discrete events emitted by an engine instance."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum

from .request import Request


class EventKind(Enum):
    """What an event did, not which code path produced it.

    There is one preemption kind because there is one preemption: a victim is
    evicted and its blocks are freed. The engine reaches that from a decode
    segment hitting the KV ceiling and from a step whose decode pass was
    refused a block, but the two are indistinguishable downstream and vLLM
    models them as one mechanism (`_preempt_request`).
    """

    ITERATION_DONE = "iteration_done"
    """One engine iteration advanced and nothing else happened.

    Not "a prefill step": the iteration decodes the running batch and prefills
    only what the token budget still allows, and on an oversubscribed pool
    98.7% of them admit nothing at all. It is emitted only when the iteration
    neither retired nor evicted anything, so it carries no payload and exists
    to tell the engine loop to seed the next one.

    A decode segment never emits this. A segment runs until something happens,
    so it always ends in `REQUEST_COMPLETE` or `PREEMPT`.
    """

    REQUEST_COMPLETE = "request_complete"
    PREEMPT = "preempt"


class ComponentKind(IntEnum):
    """Which kind of participant produced a shared-queue entry.

    Each member is named for the class that implements it.

    Ordering matters, not just identity: queue entries sort by
    `(t, kind, id)`, so on an exact-time tie this is the tie-break
    precedence. A rollout instance's own event is committed before the
    training system's, which is committed before the agent proxy's, which is
    committed before the coordinator's.

    The integer values cross into the C++ engine, which mirrors this enum
    internally (`engine_cpp/include/engine/instance.h`) and never hands a
    member back. Only the integer travels, so the two sides have to agree on
    the values and not the spellings.
    """

    ROLLOUT_INSTANCE = 0
    TRAINING_SYSTEM = 1
    AGENT_PROXY = 2
    COORDINATOR = 3


@dataclass
class EngineEvent:
    """
    A single discrete event produced by one `PythonRolloutInstance`.

    Attributes:
        kind: Category of state change this event represents. A step can both
            retire and evict, so `kind` reports the one the engine loop
            dispatches on and the two lists carry what actually happened.
        instance_id: Which instance produced this event.
        t: Value of `t_local` on that instance immediately after the event.
        completed: Requests that finished generation as part of this event.
            Non-empty only for `REQUEST_COMPLETE` events.
        preempted: Requests evicted as part of this event. A `REQUEST_COMPLETE`
            may carry these too: the step that retires a request can be the
            same one whose decode pass was refused a block.
    """

    kind: EventKind
    instance_id: int
    t: float
    completed: list[Request] = field(default_factory=list)
    preempted: list[Request] = field(default_factory=list)
