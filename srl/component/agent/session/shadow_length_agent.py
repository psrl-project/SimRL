"""Hang and continue driven by a turn length that is only known once a turn starts.

The prediction this scheduler assumes is the one a serving stack can actually
produce: when a turn begins, the request's full context -- every earlier turn
plus the tool output just appended -- is sent to the model and an estimate of
how long this turn will generate comes back. Consequences:

- **Before admission nothing is known.** A new request, an unplaced one and a
  session whose tool just returned are all priced at their context alone.
- **Once a turn is running the length is known**, and that is the whole point:
  the scheduler can see who is about to grow, not just who is large now.

That asymmetry is why this scheduler is two thresholds rather than one budget:

- `admit_below` -- admit new work and resume held sessions only while the
  instance's held KV is under this share of the pool. Nothing about the admitted
  request's length is known at this point, so the only defence is headroom.
- `hang_above` -- hold sessions back once held KV **plus the shadow of the turns
  now running** crosses this share. Here the estimate is doing work no
  occupancy-only rule can do: it is a forecast of the overshoot rather than a
  reaction to it.

The band between them is dead space on purpose. Without it a session admitted at
`admit_below` that immediately grows would be hung at the next tick and resumed
the one after, and every one of those round trips costs the cached prefix that
the whole mechanism exists to protect.

`SessionInfo.remaining_gen` carries the plan's length for a running turn. A
scheduler that trusts it for a parked or held session is modelling a stack that
predicts ahead of the turn starting, which is not this one; `trust_parked_shadow`
makes that choice explicit and exists to measure what the extra information
would have been worth.

`shadow-then-hang` cannot fix a bad admission: a session admitted into a pool
with no room will simply be held again. The band is what buys the room, and its
width has to cover one tick of decode at the load the pool is running at. A
`hang_above` too close to `admit_below` turns the band into a metronome.

This module replaces an earlier design that priced every session by its shadow at
every decision, including admission. That version is an oracle under this
scheduler's information model; it was measured and its results are in
`workflow/validate/reports/2026-11-22-shadow-length-agent.md`.
"""

from __future__ import annotations

from collections import defaultdict

from .base import (
    SESSION_HUNG,
    STATUS_ENV,
    STATUS_GENERATE,
    InstanceCapacity,
    SessionInfo,
    SessionScheduler,
    register_session_scheduler,
)


@register_session_scheduler("shadow_length_agent")
class ShadowLengthAgentScheduler(SessionScheduler):
    """Two occupancy thresholds, with the shadow choosing whom to hold."""

    requires_agentic_workload = True
    """Every request must be a session: sessions are the only thing this
    scheduler can see or place, so a workload without tool turns would leave its
    requests unplaced forever."""

    def __init__(
        self,
        check_interval_in_ms: float = 5000.0,
        admit_below: float = 0.6,
        hang_above: float = 0.9,
        hang_order: str = "shadow",
        gate_returns: bool = False,
        trust_parked_shadow: bool = False,
        use_shadow: bool = True,
        occupancy: str = "physical",
    ) -> None:
        if not 0.0 < admit_below <= 1.0:
            raise ValueError(f"Expected 0 < admit_below <= 1, got {admit_below!r}.")
        if not 0.0 < hang_above <= 1.0:
            raise ValueError(f"Expected 0 < hang_above <= 1, got {hang_above!r}.")
        if admit_below > hang_above:
            raise ValueError(
                f"admit_below ({admit_below}) must not exceed hang_above ({hang_above}): "
                "that would hang a session the same tick admitted it."
            )
        if hang_order not in ("shadow", "context"):
            raise ValueError(f"Expected shadow or context, got {hang_order!r}.")
        if occupancy not in ("physical", "committed"):
            raise ValueError(f"Expected physical or committed, got {occupancy!r}.")
        self.check_interval_in_ms = check_interval_in_ms
        self.admit_below = admit_below
        self.hang_above = hang_above
        self.hang_order = hang_order
        self.gate_returns = gate_returns
        self.trust_parked_shadow = trust_parked_shadow
        self.use_shadow = use_shadow
        """False prices every session at its context alone, which is the band
        with no estimate at all. It exists to separate a failure of the
        estimate from a failure of the band: with a threshold, the estimate
        enters the hang forecast and the hold order, and nothing else."""
        self.occupancy = occupancy
        """Which quantity the two thresholds are read against. `physical` is
        the pool's held tokens plus the running shadows, which is what a serving
        stack can see and what the thresholds mean as occupancy. `committed`
        also counts every parked session's context, which is a forecast of what
        comes back rather than a reading of what is held."""

    # --- what the scheduler knows ------------------------------------------

    def _shadow(self, session: SessionInfo) -> int:
        """The growth this session is going to add, as far as the stack knows it.

        A running turn's estimate is real. A parked session's is a plan the
        serving stack could only read by predicting ahead of the turn, so it
        counts for zero unless the caller says otherwise.
        """
        if not self.use_shadow:
            return 0
        if session.status == STATUS_GENERATE or self.trust_parked_shadow:
            return session.remaining_gen
        return 0

    def _known(self, session: SessionInfo) -> bool:
        return session.status == STATUS_GENERATE or self.trust_parked_shadow

    # --- occupancy ---------------------------------------------------------

    def _projected(
        self,
        cap: InstanceCapacity,
        running: list[SessionInfo],
        hung_now: set[int],
    ) -> float:
        """Occupancy including what the turns now running will add.

        `occupancy="physical"` is the pool's own held-token count: what the
        engine is actually holding right now. Plus each running turn's shadow,
        that is the number the two thresholds are meant to be read against.

        `occupancy="committed"` adds the context of every parked session too, on
        the argument that each one is going to come back and hold that much
        again. It is kept because it was the first guess and it behaves very
        differently: on the 9B point it sits near 1.0 of the pool even when the
        physical occupancy is 0.8, because several hundred sessions are parked at
        any moment, so a 0.6 admission threshold against it admits nothing.

        `shared` is the prefix credit the incumbent subtracts. The pool's own
        held count is the measure of how much the per-session contexts
        double-count.
        """
        active = [s for s in running if s.session_id not in hung_now]
        growth = sum(self._shadow(s) for s in active)
        if self.occupancy == "physical":
            return cap.used_tokens + growth
        generate_total = sum(s.total_tokens for s in running if s.status != STATUS_ENV)
        shared = max(0, generate_total - cap.used_tokens)
        context = sum(s.total_tokens for s in active)
        return context - shared + growth

    def _footprint(self, session: SessionInfo) -> int:
        """What this session will occupy once its turn is under way."""
        return session.total_tokens + self._shadow(session)

    # --- decisions ---------------------------------------------------------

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
        to_continue = self._admit(cap_by_id, by_instance, unplaced, hung_now)
        return to_hang, to_continue

    def _hang(
        self,
        cap_by_id: dict[int, InstanceCapacity],
        by_instance: dict[int, list[SessionInfo]],
        hung_now: set[int],
    ) -> list[int]:
        """Hold sessions until the forecast fits under `hang_above`.

        Only a parked session's footprint can be subtracted while this pass
        runs. A running session that is marked keeps running its turn --
        `hang_generate_mode="deferred"` means the hold takes effect when it
        parks -- so deducting it would report room that has not been freed, and
        the next pass would admit work into it.
        """
        to_hang: list[int] = []
        for instance_id, cap in cap_by_id.items():
            budget = self.hang_above * cap.total_kv_tokens
            running = by_instance.get(instance_id, [])
            projected = self._projected(cap, running, hung_now)
            if projected <= budget:
                continue
            for session in self._hold_order(running, hung_now):
                to_hang.append(session.session_id)
                if session.status == STATUS_ENV:
                    projected -= self._footprint(session)
                if projected <= budget:
                    break
        return to_hang

    def _hold_order(
        self,
        running: list[SessionInfo],
        hung_now: set[int],
    ) -> list[SessionInfo]:
        """Whom to hold first: parked sessions, then the biggest footprint.

        Parked sessions come first for a bookkeeping reason and a mechanical
        one. Bookkeeping: holding one is the only hold whose effect is real
        immediately, because it is already off an instance and the hold simply
        keeps it off. Mechanical: the alternative is to mark a running session,
        which stops nothing until its turn ends.

        Within each group, `shadow` takes the largest footprint -- the session
        about to add the most, which is the one thing an occupancy reading
        cannot tell you -- and `context` takes the largest current context,
        which is the ablation for whether the estimate changes the choice.
        """
        candidates = [s for s in running if s.session_id not in hung_now]
        parked = [s for s in candidates if s.status == STATUS_ENV]
        running_now = [s for s in candidates if s.status != STATUS_ENV]
        key = self._footprint if self.hang_order == "shadow" else (lambda s: s.total_tokens)
        return sorted(parked, key=key, reverse=True) + sorted(running_now, key=key, reverse=True)

    def _admit(
        self,
        cap_by_id: dict[int, InstanceCapacity],
        by_instance: dict[int, list[SessionInfo]],
        unplaced: list[SessionInfo],
        hung_now: set[int],
    ) -> list[tuple[int, int]]:
        """Place new work and resume held sessions while there is room below
        `admit_below`.

        Room is per instance and shrinking as this pass fills it. Candidates are
        ordered the way upstream orders them: held sessions whose tool has
        returned and preempted sessions with a cache to preserve first, then
        sessions that have never run.
        """
        head = {
            instance_id: self.admit_below * cap.total_kv_tokens
            - self._projected(cap, by_instance.get(instance_id, []), hung_now)
            for instance_id, cap in cap_by_id.items()
        }
        held = [
            s
            for instance_id in cap_by_id
            for s in by_instance.get(instance_id, [])
            # Parked, tool returned, and held: the only kind of session
            # `apply_continue` can actually release. A session this pass just
            # marked is still generating (`hang_generate_mode="deferred"`), so
            # naming it would spend admission room on a no-op.
            if s.session_id in hung_now
            and s.status == STATUS_ENV
            and s.tool_returned
        ]
        candidates = [
            (s, 0) for s in held
        ] + [(s, 0 if s.has_run else 1) for s in unplaced if s.session_id not in hung_now]
        candidates.sort(key=lambda pair: (pair[1], pair[0].total_tokens))

        pairs: list[tuple[int, int]] = []
        for session, _tier in candidates:
            target = max(head, key=head.get, default=None)
            if target is None or self._footprint(session) > head[target]:
                continue
            pairs.append((session.session_id, target))
            head[target] -= self._footprint(session)
        return pairs

    def peek_wants_tick(
        self,
        instances: list[InstanceCapacity],
        sessions: list[SessionInfo],
    ) -> bool:
        """True when something is unplaced, something is held, or an instance's
        forecast is over the hang threshold.

        Unplaced work is the important one: nothing else would ever place it,
        since the strategy this pairs with places only what it is told.
        """
        if any(s.instance_id is None for s in sessions):
            return True
        if any(s.hang_state == SESSION_HUNG for s in sessions):
            return True
        by_instance: dict[int, list[SessionInfo]] = defaultdict(list)
        for s in sessions:
            if s.instance_id is not None:
                by_instance[s.instance_id].append(s)
        return any(
            self._projected(cap, by_instance.get(cap.instance_id, []), set())
            > self.hang_above * cap.total_kv_tokens
            for cap in instances
        )

    decides_tool_return = True
    """The return of a tool is an admission, and this scheduler has an opinion
    about admissions. It is off unless `gate_returns` is set: an active program
    returning to its own backend is upstream's rule, and gating it was measured
    at 0.59x span when the test was a whole-turn footprint rather than a
    threshold. With the threshold this is a different rule, so it stays a knob.
    """

    def admit_at_return(
        self,
        instances: list[InstanceCapacity],
        sessions: list[SessionInfo],
        session: SessionInfo,
    ) -> bool:
        """Whether a resumed session may go back out now.

        The test is `hang_above`, not `admit_below`, and the difference is what
        is known rather than a matter of taste. A returning session's context is
        exact -- its tool output is already in `total_tokens` -- so the
        uncertainty that forces new work down to `admit_below` does not apply to
        it. What is unknown is only its next turn's length, and that is bounded
        by the same margin the hang side works with.

        Gating it at `admit_below` instead turns the band into a trap: the
        pool sits above the low threshold while work is running, so every
        return is refused, and the sessions that would have finished and freed
        room are exactly the ones being held.
        """
        if not self.gate_returns:
            return True
        cap = next((c for c in instances if c.instance_id == session.instance_id), None)
        if cap is None:
            return True
        by_instance: dict[int, list[SessionInfo]] = defaultdict(list)
        for other in sessions:
            if other.instance_id is not None:
                by_instance[other.instance_id].append(other)
        projected = self._projected(cap, by_instance.get(cap.instance_id, []), set())
        return projected + session.total_tokens <= self.hang_above * cap.total_kv_tokens
