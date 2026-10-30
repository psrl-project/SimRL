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

    def park_for_next_turn(self, now: float) -> bool:
        """`request` just finished a turn.

        Parks for the next one and returns True if any remain -- the caller
        must not treat this as a real completion. Returns False, leaving
        everything untouched, if this was the last turn.
        """
        if not self.pending_turns:
            return False
        turn = self.pending_turns.pop(0)
        self.request.status = ReqStatus.WAITING
        self.request.complete_time = None
        self.request.prefilled = 0
        self.tool_wait = PendingToolCall(
            fire_time=now + turn.tool_latency,
            tool_tokens=turn.tool_tokens,
            next_gen_len=turn.next_gen_len,
        )
        return True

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
