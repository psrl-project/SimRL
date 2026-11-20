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
        buffer_per_generate: int | None = None,
        buffer_per_env: int | None = None,
        continue_scope: str = "bucketed",
        continue_force_pin: bool = False,
        hang_generate_mode: str = "deferred",
        continue_priority: str = "upstream",
        continue_on_miss: bool = True,
        filter_pending_hung: bool = True,
    ) -> None:
        if continue_scope not in ("bucketed", "global"):
            raise ValueError(f"Expected bucketed or global, got {continue_scope!r}.")
        if hang_generate_mode not in ("deferred", "abort"):
            raise ValueError(f"Expected deferred or abort, got {hang_generate_mode!r}.")
        if continue_priority not in ("upstream", "legacy"):
            raise ValueError(
                f"Expected upstream or legacy continue priority, got {continue_priority!r}."
            )
        self.check_interval_in_ms = check_interval_in_ms
        self.env_token_weight = env_token_weight
        self.buffer_per_session = buffer_per_session
        # A generating session needs a tick's worth of decode headroom; a
        # parked one needs room for the tool output plus a tick's decode. They
        # are different quantities, so let a caller split them. Both fall back
        # to `buffer_per_session`, which keeps every existing arm unchanged.
        self.buffer_per_generate = (
            buffer_per_session if buffer_per_generate is None else buffer_per_generate
        )
        self.buffer_per_env = (
            buffer_per_session if buffer_per_env is None else buffer_per_env
        )
        self.continue_scope = continue_scope
        self.continue_force_pin = continue_force_pin
        self.hang_generate_mode = hang_generate_mode
        self.continue_priority = continue_priority
        self.continue_on_miss = continue_on_miss
        self.filter_pending_hung = filter_pending_hung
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

    def _reserve_for(self, session: SessionInfo) -> int:
        """The margin this session needs until the next scheduler tick.

        A generating session is on an instance and grows by decode; a parked
        (env) session is off an instance and its next request brings the tool
        output plus a turn's decode. `buffer_per_session` is the legacy single
        value; the split knobs default to it.

        This is the one place a subclass replaces the flat reserve with a
        per-session one. Everything downstream -- the hang test, the bucketed
        and global continue tests, and BFD's `need` -- prices a candidate
        through this method, so an override changes the decision and not its
        bookkeeping.
        """
        return (
            self.buffer_per_env
            if session.status == STATUS_ENV
            else self.buffer_per_generate
        )

    def _budget(self, cap: InstanceCapacity) -> float:
        """How much of this instance's pool the scheduler may commit against.

        The whole pool, unless a subclass holds a share of it back as a
        watermark. Kept separate from `_remaining_capacity` so a subclass can
        change the level without restating the demand and prefix-credit
        arithmetic, which is the part that decides whether a hold buys cache.
        """
        return cap.total_kv_tokens

    def _order_key(self, session: SessionInfo) -> float:
        """What BFD and the bucketed pack order candidates by, ascending.

        Current context by default. A subclass that knows how much each session
        will grow can order by the footprint a candidate will end at instead,
        which is the one thing a flat reserve cannot express: with a constant
        reserve the key is `total_tokens` shifted by a constant, so it never
        changes *which* candidate is served first.
        """
        return session.total_tokens

    def _min_reserve(self) -> int:
        """Smallest reserve any candidate could need; a backend below this is
        not worth keeping in the BFD capacity list."""
        return min(self.buffer_per_generate, self.buffer_per_env)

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

        The buffer is a sum of per-session reserves, not a count times a
        constant, so a subclass can price each session on its own terms.
        """
        generate_tokens_full = sum(s.total_tokens for s in running if s.status != STATUS_ENV)
        shared = max(0, generate_tokens_full - cap.used_tokens)
        active_running = [s for s in running if s.session_id not in hung_now]
        generate_tokens = sum(s.total_tokens for s in active_running if s.status != STATUS_ENV)
        env_tokens = sum(s.total_tokens for s in active_running if s.status == STATUS_ENV)
        active = generate_tokens + self.env_token_weight * env_tokens
        buffer = sum(self._reserve_for(s) for s in active_running)
        used = active - shared + buffer
        return self._budget(cap) - used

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

    def _continue_tier(self, session: SessionInfo, *, unplaced: bool = False) -> int:
        """Priority tier for a continue candidate; lower wins.

        `continue_priority="upstream"`:
        0. **Ready**: a hung session whose tool has returned, or an unplaced
           session that has run before (engine preemption). Both have a cache
           worth protecting and can run immediately.
        1. **New**: an unplaced session that has never run.
        2. **Not resumable**: hung but its tool call has not returned.

        `continue_priority="legacy"` reproduces the pre-fix order: every
        unplaced session before every hung one, with no tool/has-run split.
        """
        if self.continue_priority == "legacy":
            return 0 if unplaced else 1
        if unplaced:
            return 0 if session.has_run else 1
        return 0 if session.tool_returned else 2

    def _resumable(self, session: SessionInfo, *, unplaced: bool = False) -> bool:
        """Whether this candidate can actually be handed back to the router."""
        if unplaced:
            return True
        return session.tool_returned or not self.filter_pending_hung

    def _continue_bucketed(
        self,
        cap_by_id: dict[int, InstanceCapacity],
        by_instance: dict[int, list[SessionInfo]],
        hung_now: set[int],
    ) -> list[tuple[int, int]]:
        """PSRL's `_continue_pinned`. Stays on the session's own instance.

        Ready-hung sessions are considered first; a session whose tool has not
        returned is not a continue candidate at all (see `_continue_tier`).
        """
        pairs: list[tuple[int, int]] = []
        for instance_id, cap in cap_by_id.items():
            running = by_instance.get(instance_id, [])
            remaining = self._remaining_capacity(cap, running, hung_now)
            if remaining <= self.buffer_per_env:
                continue
            hung_here = sorted(
                (
                    s
                    for s in running
                    if s.session_id in hung_now and self._resumable(s)
                ),
                key=lambda s: (self._continue_tier(s), self._order_key(s)),
            )
            for s in hung_here:
                need = s.total_tokens + self._reserve_for(s)
                if need > remaining:
                    # Later candidates may belong to a lower tier and be
                    # smaller, so do not stop at the first one that misses.
                    if not self.continue_on_miss:
                        break
                    continue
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

        Candidates are ordered by `_continue_tier` first, then by ascending
        `total_tokens` inside a tier:

        1. ready-hung or preempted-unplaced (has run, cache worth keeping);
        2. never-run unplaced;
        3. not resumable (tool still running) -- filtered out.

        Selecting with `continue` rather than `break` mirrors upstream: a large
        high-priority candidate that does not fit must not stop a smaller
        lower-priority candidate from being resumed.
        """
        caps: list[list] = []
        for instance_id, cap in cap_by_id.items():
            remaining = self._remaining_capacity(cap, by_instance.get(instance_id, []), hung_now)
            if remaining > self._min_reserve():
                caps.append([instance_id, remaining])
        total_capacity = sum(remaining for _, remaining in caps)
        if not caps or total_capacity <= 0:
            return []

        all_sessions = [s for group in by_instance.values() for s in group]
        tagged: list[tuple[SessionInfo, bool]] = [
            (s, True) for s in extra_candidates if self._resumable(s, unplaced=True)
        ]
        tagged += [
            (s, False)
            for s in all_sessions
            if s.session_id in hung_now and self._resumable(s)
        ]
        tagged.sort(
            key=lambda pair: (
                self._continue_tier(pair[0], unplaced=pair[1]),
                self._order_key(pair[0]),
            )
        )

        selected: list[SessionInfo] = []
        cumulative = 0.0
        for s, _unplaced in tagged:
            need = s.total_tokens + self._reserve_for(s)
            if cumulative + need > total_capacity:
                # Skip this one; a smaller candidate in a lower tier may fit.
                if not self.continue_on_miss:
                    break
                continue
            selected.append(s)
            cumulative += need
        if not selected:
            return []

        selected.sort(key=self._order_key, reverse=True)
        caps.sort(key=lambda c: c[1], reverse=True)
        min_need = min(s.total_tokens + self._reserve_for(s) for s in selected)
        pairs: list[tuple[int, int]] = []
        for s in selected:
            need = s.total_tokens + self._reserve_for(s)
            if not caps or min_need > caps[0][1]:
                break
            if need > caps[0][1]:
                continue
            pairs.append((s.session_id, caps[0][0]))
            caps[0][1] -= need
            if caps[0][1] <= self._min_reserve():
                caps.pop(0)
            else:
                caps.sort(key=lambda c: c[1], reverse=True)
        return pairs
