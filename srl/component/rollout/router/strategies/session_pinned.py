"""Execute placement decisions the paired session scheduler already made.

Every scheduler that decides first placement -- `thunder_agent_original` and
`shadow_length_agent` today -- decides where every trajectory goes, the way
ThunderAgent's `MultiBackendRouter` does. This strategy chooses nothing on its
own: it holds the scheduler's one-shot pin table and refuses every request the
scheduler did not name. The one exception is the run's very first placement,
which a run has to make before any tick has run.

The strategy is named for its role rather than for either algorithm: which
scheduler pinned a request is not something this half can or should know.

A pin's life:
- `set_pin` writes it during a session tick, or at a tool return for a session
  the scheduler never hung (an active program returns to its own backend).
- `pick_queued` offers the request to dispatch, skipping an unpinned heap head
  that would otherwise block every pinned request behind it.
- `narrow_candidates` consumes it on the one placement attempt that follows,
  returning the single candidate it names, or nothing when that instance is no
  longer a candidate. Consuming on the attempt, not on success, means a failed
  placement is re-decided at the next tick instead of being retried against a
  stale decision.
- `select` takes the only remaining candidate.

The pin deliberately does not live on `Request.instance_id`. That field records
the most recent placement and survives preemption and weight-update loopbacks on
purpose, because every other strategy's soft sticky pin relies on it. Reusing it
as a hard pin would send a preempted request straight back to the instance it
just overflowed.
"""

from __future__ import annotations

from ...engine import InstanceView, Request
from ..strategy import register_strategy


@register_strategy("session_pinned")
class SessionPinnedStrategy:
    """Place only what the paired session scheduler pinned."""

    name = "session_pinned"
    python_engine_only = False
    """The pin table is Python-side and the router runs in Python on both backends,
    so the C++ engine reproduces this arm rather than approximating it. Verified on
    the b16 cap=1280 arm: span, mean running, mean KV and peak KV match the Python
    engine exactly (7,712 s / 66.79 / 0.2621 / 0.5168) at about a thirteenth of the
    wall time. The flag was previously True on the assumption that the C++ request
    could not carry the pin state; it can, because every field the strategy reads is
    exported by the binding."""

    def __init__(self) -> None:
        self._pins: dict[int, int] = {}
        self._placed_anything = False

    def set_pin(self, rid: int, instance_id: int) -> None:
        """Record a placement the scheduler (or the active-program rule) chose."""
        self._pins[rid] = instance_id

    def has_pin(self, rid: int) -> bool:
        """Whether the scheduler explicitly named this request's next placement."""
        return rid in self._pins

    def pick_queued(
        self,
        window: list[Request],
        views: list[InstanceView],
    ) -> Request | None:
        """Offer the first queued request whose pin still names a live instance.

        Dispatch otherwise only inspects the heap head of a version layer, so an
        unpinned head would block every pinned request behind it indefinitely.

        The run's very first placement is the exception, and is offered without
        a pin: ThunderAgent admits a new program directly when nothing is
        queued for resume and a backend fits, and a run starts with an empty
        fleet and no scheduler state to honour. Every later placement waits for
        a tick, which is why only the first one takes this path -- the strategy
        cannot price the scheduler's reservations for a non-empty fleet.
        """
        if not self._placed_anything and window:
            return window[0]
        instance_ids = {view.instance_id for view in views}
        # With the router's trajectory-sticky on, the request's own last placement
        # *is* the decision, so offering it here hands the choice to the sticky
        # layer instead of to a pin written before routing. Without it, an
        # unpinned request has no target and must wait for a scheduler tick.
        sticky = getattr(self, "trajectory_sticky", False)
        for req in window:
            target = self._pins.get(req.rid)
            if target is None and sticky:
                target = req.instance_id
            if target is not None and target in instance_ids:
                return req
        return None

    def narrow_candidates(
        self,
        req: Request,
        candidates: list[InstanceView],
        _context,
    ) -> list[int]:
        """Confine a pinned request to its target; leave an unpinned one queued."""
        target = self._pins.pop(req.rid, None)
        if target is not None:
            return [i for i, view in enumerate(candidates) if view.instance_id == target]
        if candidates and not self._placed_anything:
            return list(range(len(candidates)))
        return []

    def select(self, req: Request, candidates: list[InstanceView]) -> int | None:
        """Take the only candidate `narrow_candidates` left."""
        if not candidates:
            return None
        self._placed_anything = True
        return 0

    def allow_version_bypass(self, _req: Request | None, _context) -> bool:
        """Yes: versions are bookkeeping here, not priority.

        A version whose head is unpinned must not hold back a pinned request in
        a newer layer, and a placement that fails must not stop the pass before
        it reaches one that fits. The scheduler's own candidate order already
        decided priority.
        """
        return True

    def validate_gate(self, gate) -> None:
        """Refuse to run behind a router-level admission cap.

        A scheduler that decides first placement has no such cap: its own
        capacity accounting is the only admission rule. Letting one stay enabled
        would silently turn this arm into a different algorithm.
        """
        if (
            gate.max_concurrent_seqs_per_instance
            or gate.reject_on_waiting
            or gate.reject_preempted_on_waiting
        ):
            raise ValueError(
                "session_pinned requires every AdmissionGate cap disabled: the "
                "paired scheduler's own capacity accounting is the only admission "
                "rule it has."
            )
