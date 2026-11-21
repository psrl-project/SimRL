"""ThunderAgent's hang and continue, with the reservation priced per session.

The original reserves a flat `buffer_per_session` for every active program. On
the 9B SWE-Gym point that constant is the scheduler's dominant parameter -- the
same algorithm at 100 and at 3,072 differs by 1.79x in span, entirely through
prefill recompute -- which says the reserve is doing two jobs at once:

- **level**: how much of the pool to hold back so parked caches survive. This
  is a policy choice, and a per-session constant is a bad way to express it
  because its effect scales with however many sessions happen to be active.
- **per-session growth**: who is about to need more room. This is a prediction,
  and the flat constant is the degenerate version of one.

This scheduler separates them. `watermark` states the level directly, and
`_reserve_for` prices each session by what it will actually grow, using
`SessionInfo.remaining_gen` -- the workload plan's own next-turn length, exact
rather than predicted. `shadow_weight=0` collapses the second half back to the
flat constant and, with `watermark=1.0`, reproduces `thunder_agent_original`
decision for decision; that identity is what makes the pair a controlled
comparison rather than two algorithms compared by their best point.

What the shadow does not know is a tool output the session has not received
yet, so `buffer_per_env` remains the allowance for that. On the 9B trace that
is the larger half of a turn's growth, which is why this scheduler is not
expected to win by prediction alone: it wins, if it wins, by pricing the level
explicitly and by packing in footprint order instead of current-size order.

See `notes/thunder-buffer-sweep.zh-CN.md` for the measurements behind that.
"""

from __future__ import annotations

from collections import defaultdict

from .base import (
    STATUS_ENV,
    InstanceCapacity,
    SessionInfo,
    register_session_scheduler,
)
from .thunder_agent_original import ThunderAgentOriginalScheduler


@register_session_scheduler("shadow_length_agent")
class ShadowLengthAgentScheduler(ThunderAgentOriginalScheduler):
    """Exact per-session growth under an explicit occupancy watermark."""

    decides_tool_return = True
    """A tool return is the one moment a session's footprint is known in full:
    its tool output is already in `total_tokens` and its next turn's generation
    is `remaining_gen`. The engine's default would place it unconditionally,
    which is exactly the decision this scheduler can now make better.

    Off by default, and not because it is dangerous: measured on the 9B point it
    is worth 0.59x span against this scheduler without it, at a 41% hit rate.
    `admit_at_return` prices the session's whole remaining turn, while the
    reserve every other path uses is a margin until the next tick, so the gate
    holds sessions that would have been fine five seconds later and loses their
    cached prefixes while they wait. Kept as a knob so the measurement stays
    reproducible; a version priced against a tick horizon rather than a turn is
    the open question, not this one.
    """

    def __init__(
        self,
        check_interval_in_ms: float = 5000.0,
        env_token_weight: float = 1.0,
        buffer_per_session: int = 0,
        buffer_per_generate: int | None = None,
        buffer_per_env: int | None = None,
        continue_priority: str = "upstream",
        continue_on_miss: bool = True,
        filter_pending_hung: bool = True,
        watermark: float = 1.0,
        shadow_weight: float = 1.0,
        tool_allowance: int = 0,
        order_by: str = "footprint",
        return_gate: bool = False,
    ) -> None:
        if not 0.0 <= watermark <= 1.0:
            raise ValueError(f"Expected 0 <= watermark <= 1, got {watermark!r}.")
        if shadow_weight not in (0.0, 1.0):
            raise ValueError(f"Expected shadow_weight 0 or 1, got {shadow_weight!r}.")
        if order_by not in ("footprint", "tokens"):
            raise ValueError(f"Expected footprint or tokens, got {order_by!r}.")
        super().__init__(
            check_interval_in_ms=check_interval_in_ms,
            env_token_weight=env_token_weight,
            buffer_per_session=buffer_per_session,
            buffer_per_generate=buffer_per_generate,
            buffer_per_env=buffer_per_env,
            continue_priority=continue_priority,
            continue_on_miss=continue_on_miss,
            filter_pending_hung=filter_pending_hung,
        )
        self.watermark = watermark
        self.shadow_weight = shadow_weight
        self.tool_allowance = tool_allowance
        self.order_by = order_by
        self.return_gate = return_gate

    def _budget(self, cap: InstanceCapacity) -> float:
        """The share of the pool this scheduler is willing to commit.

        This is the level, stated once. It replaces a per-session constant whose
        aggregate effect was `buffer_per_session * n_active`, which drifts with
        concurrency and so does not transfer across batch sizes or fleets.
        """
        return self.watermark * cap.total_kv_tokens

    def _reserve_for(self, session: SessionInfo) -> int:
        """What this session still needs before it parks, priced per session.

        With `shadow_weight=0` this is exactly the parent's flat allowance, which
        is what makes the two schedulers a controlled pair.

        With `shadow_weight=1` the answer is the plan's own number and nothing
        else, except for the one quantity the plan cannot supply:

        - **generating** -- reserve the generation left in the turn now on the
          instance, and nothing more. The tool output that follows is not part of
          this session's growth: the turn retiring when it parks frees that KV,
          and the tool lands afterwards while the session is off an instance.
        - **hung, tool returned** -- reserve the generation the turn about to
          start will emit. The tool output is already folded into `total_tokens`
          by `Trajectory.resume`, so again nothing is unknown.
        - **parked with the tool still out** -- that tool output is genuinely
          unseen by a gen-only shadow, and `tool_allowance` is the only estimate
          left in the scheduler. It is one number for one unknown, instead of a
          constant that mixes the level with the prediction.

        `buffer_per_generate`/`buffer_per_env` are the parent's way of splitting
        the same constant and have no independent meaning here.
        """
        if self.shadow_weight == 0:
            return super()._reserve_for(session)
        unseen_tool = session.status == STATUS_ENV and not session.tool_returned
        return session.remaining_gen + (self.tool_allowance if unseen_tool else 0)

    def _order_key(self, session: SessionInfo) -> float:
        """Order candidates by where they will end up, not where they are.

        `tokens` is the parent's key and exists so the ablation can hold packing
        order fixed while the reserve changes.
        """
        if self.order_by == "tokens":
            return session.total_tokens
        return session.total_tokens + self._reserve_for(session)

    def admit_at_return(
        self,
        instances: list[InstanceCapacity],
        sessions: list[SessionInfo],
        session: SessionInfo,
    ) -> bool:
        """Admit the returning session only if its final footprint fits.

        The same test `_continue_global` applies to a hung session, asked at the
        earlier moment: here the session's own tool output is already counted in
        `total_tokens` and its next turn's length is known, so the check is
        against the size the turn will reach rather than the size it starts at.

        A session whose instance is no longer in the fleet is admitted: there is
        nothing to price it against, and holding it would strand it.
        """
        if not self.return_gate:
            return True
        cap = next((c for c in instances if c.instance_id == session.instance_id), None)
        if cap is None:
            return True
        by_instance: dict[int, list[SessionInfo]] = defaultdict(list)
        for other in sessions:
            if other.instance_id is not None:
                by_instance[other.instance_id].append(other)
        remaining = self._remaining_capacity(cap, by_instance.get(cap.instance_id, []), set())
        return session.total_tokens + self._reserve_for(session) <= remaining
