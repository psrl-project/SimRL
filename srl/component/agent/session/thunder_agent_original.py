"""The most faithful ThunderAgent port this architecture can express.

ThunderAgent's `MultiBackendRouter` is one component: it decides hang/continue
*and* where every trajectory goes, first placement included. This simulator
splits those layers, so faithfulness needs both a scheduler that decides first
placement and a router strategy that only executes what it decided. This module
is the scheduler half; `router/strategies/thunder_agent_original.py` is the
executor.

`_hang`, `_hang_order` and `_remaining_capacity` are inherited unchanged.
`continue_scope` and `hang_generate_mode` are fixed: resume is always the global
best-fit-decreasing pack, because a never-placed session has no home instance to
return to, and a hang is always deferred, because aborting a turn in flight goes
beyond what the original does.

This is an internal comparison arm, not a general-purpose scheduler.
"""

from __future__ import annotations

from collections import defaultdict

from .base import (
    SESSION_HUNG,
    InstanceCapacity,
    SessionInfo,
    register_session_scheduler,
)
from .thunder_agent import ThunderAgentScheduler


@register_session_scheduler("thunder_agent_original")
class ThunderAgentOriginalScheduler(ThunderAgentScheduler):
    """Global BFD resume, deferred hangs, and first placement of new work."""

    requires_agentic_workload = True
    """Every request must be a session, since sessions are the only thing this
    scheduler can see or place. `Simulator._stage_group` refuses a workload
    without tool turns rather than letting its requests sit unplaced forever."""

    def __init__(
        self,
        check_interval_in_ms: float = 5000.0,
        env_token_weight: float = 1.0,
        buffer_per_session: int = 100,
    ) -> None:
        super().__init__(
            check_interval_in_ms=check_interval_in_ms,
            env_token_weight=env_token_weight,
            buffer_per_session=buffer_per_session,
            continue_scope="global",
            hang_generate_mode="deferred",
        )

    def peek_wants_tick(
        self,
        instances: list[InstanceCapacity],
        sessions: list[SessionInfo],
    ) -> bool:
        """True when something is unplaced, on top of the inherited triggers.

        An unplaced session is neither hung nor crowding an instance, so the
        inherited filter can stay False for as long as it waits. Skipping every
        tick would then deadlock it: nothing else ever pins it, and the paired
        strategy places nothing it was not told to.
        """
        if any(s.instance_id is None for s in sessions):
            return True
        return super().peek_wants_tick(instances, sessions)

    def decide(
        self,
        instances: list[InstanceCapacity],
        sessions: list[SessionInfo],
    ) -> tuple[list[int], list[tuple[int, int]]]:
        cap_by_id = {c.instance_id: c for c in instances}
        by_instance: dict[int, list[SessionInfo]] = defaultdict(list)
        unplaced: list[SessionInfo] = []
        for s in sessions:
            if s.instance_id is None:
                unplaced.append(s)
            else:
                by_instance[s.instance_id].append(s)

        hung_now = {s.session_id for s in sessions if s.hang_state == SESSION_HUNG}
        to_hang = self._hang(cap_by_id, by_instance, hung_now)
        hung_now |= set(to_hang)

        to_continue = self._continue_global(
            cap_by_id,
            by_instance,
            hung_now,
            extra_candidates=unplaced,
        )
        return to_hang, to_continue
