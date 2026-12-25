"""The multi-turn trajectory container.

A `Trajectory` is the full container for one response, across every turn it
takes -- the thing a `Request`'s `rid` identifies end to end. The rollout
engine (`component.rollout.engine`) never sees this type: it only ever
operates on a bare `Request`, one turn's worth of live state at a time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ...workload.agentic import ToolTurn
from ..rollout.engine import ReqStatus, Request


@dataclass
class PendingToolCall:
    """One simulated tool call currently in flight for a trajectory."""

    fire_time: float
    tool_tokens: int
    next_gen_len: int


@dataclass
class Trajectory:
    """One response's full multi-turn container.

    Every admitted response has exactly one of these, whether it takes a
    single turn (the common, non-agentic case, `pending_turns` always empty)
    or many.
    """

    request: Request
    pending_turns: list[ToolTurn] = field(default_factory=list)
    """Remaining turns after the current one. Agentic only."""
    tool_wait: PendingToolCall | None = None
    """Set while parked between turns, waiting for the simulated tool to
    return. None otherwise, including the entire time for a non-agentic
    trajectory."""

    @property
    def tid(self) -> int:
        return self.request.rid

    @property
    def has_next_turn(self) -> bool:
        """Whether a turn ending here is a handoff rather than a real completion.

        A query, so the caller can tell those two apart before changing
        anything. Whether the trajectory continues is the trajectory's own
        question to answer.
        """
        return bool(self.pending_turns)

    def begin_tool_call(self, now: float) -> None:
        """`request` just finished a turn: take the next one off the list and
        park waiting for its tool to return at an absolute `fire_time`.

        `prompt_len` stays frozen. The tool tokens and the next turn's budget
        both go into `generated`/`target_len` instead (in `resume`), which is
        what keeps every block this rid has ever cached addressable under the
        same `("r", rid, j)` key.

        `prefilled = 0` is load-bearing and easy to lose. `_retire` ran at the
        end of the turn and, unlike `_release`, does not clear it. A non-zero
        `prefilled` makes the next `add_request`'s prefix-hit lookup return
        early, so cross-turn KV reuse would quietly stop working through a
        second route than the one the frozen `prompt_len` protects.
        """
        assert self.pending_turns, "begin_tool_call() with no turn left -- check has_next_turn"
        turn = self.pending_turns.pop(0)
        self.request.status = ReqStatus.WAITING
        self.request.complete_time = None
        # A parked request is on no instance, so the dispatch instant of the turn
        # that just ended is stale here. Clearing it keeps eviction (which reads
        # it as an arrival key) and any telemetry row written between park and
        # re-placement from reporting a placement that is no longer true.
        self.request.dispatch_time = 0.0
        self.request.arrival_time = 0.0
        self.request.prefilled = 0
        self.tool_wait = PendingToolCall(
            fire_time=now + turn.tool_latency,
            tool_tokens=turn.tool_tokens,
            next_gen_len=turn.next_gen_len,
        )

    def resume(self) -> None:
        """The parked tool call returned: fold its output into `request` and
        clear the wait state. Does not touch routing -- where this goes next
        is the caller's decision.
        """
        pending = self.tool_wait
        assert pending is not None, "resume() called with no pending tool call"
        self.request.generated += pending.tool_tokens
        self.request.target_len += pending.tool_tokens + pending.next_gen_len
        self.tool_wait = None


def remaining_generation(request: Request) -> int:
    """The generation this request has left in its current turn.

    `target_len` is the turn's own budget and `generated` what it has already
    emitted, so the difference is what is still to run. Every turn's budget is
    written into `target_len` exactly once, by `begin_tool_call`'s `resume()`
    partner, which is what makes this the planned length of the turn rather than
    an estimate.

    Clamped at zero: a turn can run past its budget when the engine's
    length accounting and the plan disagree, and a negative reserve is not a
    thing a scheduler can use.
    """
    return max(0, request.target_len - request.generated)
