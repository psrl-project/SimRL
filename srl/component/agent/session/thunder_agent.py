"""ThunderAgent's capacity-driven hang and continue, ported from PSRL's own
`ThunderAgentScheduler` (`rollout_coordination/session/thunder_agent.py`).

A park already frees a trajectory's KV while keeping its hashes
(`component/agent/trajectory.py`), so hanging a session here is not a KV
release. It is an admission control: holding a session back, instead of
letting a new or returning one claim the blocks a held session's cache still
occupies.
"""

from __future__ import annotations

from collections import defaultdict

from .base import (
    SESSION_HUNG,
    STATUS_ENV,
    InstanceCapacity,
    SessionInfo,
    SessionScheduler,
    register_session_scheduler,
)


@register_session_scheduler("thunder_agent")
class ThunderAgentScheduler(SessionScheduler):
    """Per-instance KV-token capacity, with PSRL's own knob names."""

    def __init__(
        self,
        check_interval_in_ms: float = 1000.0,
        env_token_weight: float = 1.0,
        buffer_per_session: int = 100,
        continue_scope: str = "bucketed",
        continue_force_pin: bool = False,
        hang_generate_mode: str = "deferred",
    ) -> None:
        if continue_scope not in ("bucketed", "global"):
            raise ValueError(f"Expected bucketed or global, got {continue_scope!r}.")
        if hang_generate_mode not in ("deferred", "abort"):
            raise ValueError(f"Expected deferred or abort, got {hang_generate_mode!r}.")
        self.check_interval_in_ms = check_interval_in_ms
        self.env_token_weight = env_token_weight
        self.buffer_per_session = buffer_per_session
        self.continue_scope = continue_scope
        self.continue_force_pin = continue_force_pin
        self.hang_generate_mode = hang_generate_mode
        """deferred mirrors PSRL exactly: a generate-status session is marked and
        converts to hung at its own turn boundary, never aborted mid-turn. abort
        goes further than PSRL, preempting the running request immediately
        through `instance.cancel`, which pays a re-prefill on its eventual
        continue. Off by default so the faithful port is what runs unless this
        is asked for."""

    def peek_wants_tick(
        self,
        instances: list[InstanceCapacity],
        sessions: list[SessionInfo],
    ) -> bool:
        """True when some instance is over its reservation, or something is hung.

        A hung session always wants a look, because only `decide` can readmit
        it. An instance is over its reservation exactly when `decide` would
        start hanging, which is the other half of what a tick exists for.
        """
        if any(s.hang_state == SESSION_HUNG for s in sessions):
            return True
        cap_by_id = {c.instance_id: c for c in instances}
        by_instance: dict[int, list[SessionInfo]] = defaultdict(list)
        for s in sessions:
            if s.instance_id is not None:
                by_instance[s.instance_id].append(s)
        return any(
            self._remaining_capacity(cap, by_instance.get(iid, []), set()) < 0
            for iid, cap in cap_by_id.items()
        )

    def decide(
        self,
        instances: list[InstanceCapacity],
        sessions: list[SessionInfo],
    ) -> tuple[list[int], list[tuple[int, int]]]:
        cap_by_id = {c.instance_id: c for c in instances}
        by_instance: dict[int, list[SessionInfo]] = defaultdict(list)
        for s in sessions:
            if s.instance_id is not None:
                by_instance[s.instance_id].append(s)

        hung_now = {s.session_id for s in sessions if s.hang_state == SESSION_HUNG}
        to_hang = self._hang(cap_by_id, by_instance, hung_now)
        hung_now |= set(to_hang)

        if self.continue_scope == "bucketed":
            to_continue = self._continue_bucketed(cap_by_id, by_instance, hung_now)
        else:
            to_continue = self._continue_global(cap_by_id, by_instance, hung_now)
        return to_hang, to_continue

    def _remaining_capacity(
        self,
        cap: InstanceCapacity,
        running: list[SessionInfo],
        hung_now: set[int],
    ) -> float:
        """PSRL's `_remaining_capacity`.

        `shared`, the prefix-cache credit, is derived from the full running set
        and held fixed through one hang pass. `active` shrinks as `hung_now`
        grows during that same pass.
        """
        generate_tokens_full = sum(s.total_tokens for s in running if s.status != STATUS_ENV)
        shared = max(0, generate_tokens_full - cap.used_tokens)
        active_running = [s for s in running if s.session_id not in hung_now]
        generate_tokens = sum(s.total_tokens for s in active_running if s.status != STATUS_ENV)
        env_tokens = sum(s.total_tokens for s in active_running if s.status == STATUS_ENV)
        active = generate_tokens + self.env_token_weight * env_tokens
        buffer = self.buffer_per_session * len(active_running)
        used = active - shared + buffer
        return cap.total_kv_tokens - used

    @staticmethod
    def _hang_order(sessions: list[SessionInfo], hung_now: set[int]) -> list[int]:
        """Env status before generate status, smallest `total_tokens` first in
        each, PSRL's `_hang_order`."""
        candidates = [s for s in sessions if s.session_id not in hung_now]
        env = sorted((s for s in candidates if s.status == STATUS_ENV), key=lambda s: s.total_tokens)
        gen = sorted((s for s in candidates if s.status != STATUS_ENV), key=lambda s: s.total_tokens)
        return [s.session_id for s in (*env, *gen)]

    def _hang(
        self,
        cap_by_id: dict[int, InstanceCapacity],
        by_instance: dict[int, list[SessionInfo]],
        hung_now: set[int],
    ) -> list[int]:
        to_hang: list[int] = []
        for instance_id, cap in cap_by_id.items():
            running = by_instance.get(instance_id, [])
            local_hung = set(hung_now)
            if self._remaining_capacity(cap, running, local_hung) >= 0:
                continue
            for sid in self._hang_order(running, local_hung):
                local_hung.add(sid)
                to_hang.append(sid)
                if self._remaining_capacity(cap, running, local_hung) >= 0:
                    break
        return to_hang

    def _continue_bucketed(
        self,
        cap_by_id: dict[int, InstanceCapacity],
        by_instance: dict[int, list[SessionInfo]],
        hung_now: set[int],
    ) -> list[tuple[int, int]]:
        """PSRL's `_continue_pinned`. Stays on the session's own instance."""
        pairs: list[tuple[int, int]] = []
        for instance_id, cap in cap_by_id.items():
            running = by_instance.get(instance_id, [])
            remaining = self._remaining_capacity(cap, running, hung_now)
            if remaining <= self.buffer_per_session:
                continue
            hung_here = sorted(
                (s for s in running if s.session_id in hung_now),
                key=lambda s: s.total_tokens,
            )
            for s in hung_here:
                need = s.total_tokens + self.buffer_per_session
                if need > remaining:
                    break
                pairs.append((s.session_id, instance_id))
                remaining -= need
        return pairs

    def _continue_global(
        self,
        cap_by_id: dict[int, InstanceCapacity],
        by_instance: dict[int, list[SessionInfo]],
        hung_now: set[int],
        extra_candidates: list[SessionInfo] = (),
    ) -> list[tuple[int, int]]:
        """PSRL's `_continue_global_bfd`, a port of ThunderAgent's
        `_greedy_resume`: largest selected session onto the emptiest instance.

        `extra_candidates` is an additional, higher-priority tier for sessions
        that have no instance yet (never placed). ThunderAgent's `_greedy_resume`
        admits `new_program_group` before `acting_group`, which is exactly this
        order: the extra tier first, the hung tier second, tokens ascending
        within each. A caller with nothing to add leaves it empty and gets the
        hung-only order unchanged.
        """
        caps: list[list] = []
        for instance_id, cap in cap_by_id.items():
            remaining = self._remaining_capacity(cap, by_instance.get(instance_id, []), hung_now)
            if remaining > self.buffer_per_session:
                caps.append([instance_id, remaining])
        total_capacity = sum(remaining for _, remaining in caps)
        if not caps or total_capacity <= 0:
            return []

        all_sessions = [s for group in by_instance.values() for s in group]
        candidates = [*sorted(extra_candidates, key=lambda s: s.total_tokens)]
        candidates += sorted(
            (s for s in all_sessions if s.session_id in hung_now),
            key=lambda s: s.total_tokens,
        )

        selected: list[SessionInfo] = []
        cumulative = 0.0
        for s in candidates:
            need = s.total_tokens + self.buffer_per_session
            if cumulative + need > total_capacity:
                break
            selected.append(s)
            cumulative += need
        if not selected:
            return []

        selected.sort(key=lambda s: s.total_tokens, reverse=True)
        caps.sort(key=lambda c: c[1], reverse=True)
        min_need = selected[-1].total_tokens + self.buffer_per_session
        pairs: list[tuple[int, int]] = []
        for s in selected:
            need = s.total_tokens + self.buffer_per_session
            if not caps or min_need > caps[0][1]:
                break
            if need > caps[0][1]:
                continue
            pairs.append((s.session_id, caps[0][0]))
            caps[0][1] -= need
            if caps[0][1] <= self.buffer_per_session:
                caps.pop(0)
            else:
                caps.sort(key=lambda c: c[1], reverse=True)
        return pairs
