"""Probe: which sessions the ThunderAgent scheduler is holding, and on which instance.

The built-in streams never say a session was hung. A `resume` row for a continued session is stamped
at the tick that continued it, so the hang looks like a long tool call. This probe records the hung
set each time it changes, read at `dispatch_router`, which runs right after both a tool return and a
session tick has been applied.

Reads `agent_proxy` through `RunSnapshot.raw` and never writes through it. Writes `probe/session_hung`.
"""

from __future__ import annotations

from srl.telemetry.probe import Probe, RunSnapshot, register_probe


@register_probe("session_hung")
class SessionHung(Probe):
    """The hung set, one record per change."""

    events = ("dispatch_router",)

    def __init__(self) -> None:
        self._last: frozenset[int] | None = None

    def sample(self, event: str, snapshot: RunSnapshot, emit) -> None:
        proxy = snapshot.raw.agent_proxy
        hung = frozenset(proxy.hung)
        if hung == self._last:
            return
        self._last = hung
        by_instance: dict[int, list[int]] = {}
        tokens: dict[int, int] = {}
        for rid, traj in proxy.hung.items():
            inst = traj.request.instance_id
            by_instance.setdefault(inst, []).append(rid)
            tokens[inst] = tokens.get(inst, 0) + proxy.sessions[rid].total_tokens
        rids = sorted(hung)
        emit(
            n_hung=len(hung),
            n_parked_waiting_tool=len(proxy.pending),
            hung_rids=rids,
            hung_tokens=[proxy.sessions[rid].total_tokens for rid in rids],
            hung_instance=[proxy.hung[rid].request.instance_id for rid in rids],
            hung_by_instance={str(k): len(v) for k, v in sorted(by_instance.items())},
            hung_tokens_by_instance={str(k): v for k, v in sorted(tokens.items())},
        )
