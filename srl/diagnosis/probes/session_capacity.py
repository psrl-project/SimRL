"""Probe: for each hung session, whether its instance already had the room to continue it.

`session_hung` says which sessions the scheduler holds. It cannot say why a session is still held: capacity
that the scheduler is waiting on, or only the next tick. This probe reads the scheduler's own capacity rule
(`_remaining_capacity`, plus the `buffer_per_session` margin and the session's own size) at every
`dispatch_router`, which runs after every completion, tool return and acted tick, and records the set of
hung sessions that would individually fit on their own instance, and each time a tick ran.

A tick ran when `agent_proxy._next_tick` changed since the last event: only a tick re-arms it. A tick that
`peek_wants_tick` skipped never reaches `dispatch_router` and is not counted, which is the point, since only a
tick that acts pays the fleet alignment.

A session is hung for this probe once `agent_proxy.hung` holds it, that is after its tool returned. A session the
scheduler has flagged while its tool is still running counts for the scheduler's capacity arithmetic and not here.

Reads `agent_proxy`, `instances` and `_session_snapshot()` through `RunSnapshot.raw`, writes nothing through them.
Writes `probe/session_capacity`, one record per change in (hung set, fitting set) or per tick.
"""

from __future__ import annotations

from srl.component.agent.session.base import SESSION_HUNG
from srl.telemetry.probe import Probe, RunSnapshot, register_probe


@register_probe("session_capacity")
class SessionCapacity(Probe):
    """Hung sessions that fit now, one record per change."""

    events = ("dispatch_router",)

    def __init__(self) -> None:
        self._last_key: tuple | None = None
        self._last_tick: float | None = None

    def sample(self, event: str, snapshot: RunSnapshot, emit) -> None:
        sim = snapshot.raw
        proxy = sim.agent_proxy
        scheduler = proxy.scheduler
        ticked = proxy._next_tick != self._last_tick
        self._last_tick = proxy._next_tick
        if not proxy.hung and not ticked:
            if self._last_key is not None and self._last_key != ((), ()):
                self._last_key = ((), ())
                emit(
                    ticked=False,
                    n_hung=0,
                    hung_rids=[],
                    fit_rids=[],
                    remaining_by_instance={},
                    hangs_total=sim._session_hangs,
                    continues_total=sim._session_continues,
                )
            return
        instances, sessions = sim._session_snapshot()
        hung_now = {s.session_id for s in sessions if s.hang_state == SESSION_HUNG}
        by_instance: dict[int, list] = {}
        for s in sessions:
            if s.instance_id is not None:
                by_instance.setdefault(s.instance_id, []).append(s)
        remaining = {
            c.instance_id: scheduler._remaining_capacity(c, by_instance.get(c.instance_id, []), hung_now)
            for c in instances
        }
        held = set(proxy.hung)
        # The margin is asked of the scheduler, not read off a constant: a
        # scheduler may price each session differently, and `buffer_per_session`
        # is only one of the terms the incumbent's own margin is built from.
        fit = sorted(
            s.session_id
            for s in sessions
            if s.session_id in held
            and s.instance_id is not None
            and remaining[s.instance_id] > scheduler._reserve_for(s)
            and s.total_tokens + scheduler._reserve_for(s) <= remaining[s.instance_id]
        )
        key = (tuple(sorted(held)), tuple(fit))
        if key == self._last_key and not ticked:
            return
        self._last_key = key
        emit(
            ticked=ticked,
            n_hung=len(held),
            hung_rids=sorted(held),
            fit_rids=fit,
            remaining_by_instance={str(i): float(v) for i, v in sorted(remaining.items())},
            hangs_total=sim._session_hangs,
            continues_total=sim._session_continues,
        )
