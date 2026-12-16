"""The default session scheduler: hangs nothing."""

from __future__ import annotations

from .base import InstanceCapacity, SessionInfo, SessionScheduler, register_session_scheduler


@register_session_scheduler("passthrough")
class PassthroughScheduler(SessionScheduler):
    """Behaviour-preserving default. No tick, no session is ever hung."""

    check_interval_in_ms: float = 0.0

    def decide(
        self,
        instances: list[InstanceCapacity],
        sessions: list[SessionInfo],
    ) -> tuple[list[int], list[tuple[int, int]]]:
        return [], []

    def peek_wants_tick(
        self,
        instances: list[InstanceCapacity],
        sessions: list[SessionInfo],
    ) -> bool:
        """Never: this scheduler cannot act, so aligning the fleet for it would
        be pure cost."""
        return False
