"""Where every response is, between the dataset and a training batch.

Six containers hold responses, and **which container a response is in is its
state**. There is no status field that means this; the containers *are* the
state machine:

    (dataset)
       | stage
       v
    staged ---- admit ----> inflight ---- retire ----> pending
                               |                          | release
                               |  (a parked turn stays    v
                               |   in inflight, see       ready
                               |   `parked_is_inside_inflight`)   | consume
                               |                                  v
                               +--------- drop --------->  dropped / consumed

This module owns the containers and the six transitions between them, and
**nothing else**. That boundary was measured rather than guessed: the writes to
these fields live in exactly six methods of the driver, and the container moves
inside them need no collaborators at all, while the policy calls, telemetry and
router work wrapped around them need fifteen. So the orchestration stays in the
driver and calls in here, instead of this module taking a `sim` argument and
becoming the driver under a different name.

The payoff is that `check()` can be a real invariant rather than a hope: a
caller cannot leave a response in two containers, because moving it is one
call. See `check()` for the four properties and the measurements behind them.
"""

from __future__ import annotations

from ..component.agent import Trajectory
from ..component.rollout.engine import ReqStatus, Request


class Inventory:
    """The six containers, and the only code that moves a response between them.

    Usage:
        inv = Inventory(group_size=cfg.group_size)
        inv.stage(group, trajectories)      # dataset -> staged
        group = inv.admit(group_id)         # staged -> inflight
        whole = inv.retire(req)             # inflight -> pending, group if complete
        inv.release(group)                  # pending -> ready
        inv.consume(batch, version)         # ready -> consumed
        inv.drop(reqs, reasons)             # anywhere -> dropped
        inv.check()                         # assert all four invariants
    """

    def __init__(self, group_size: int) -> None:
        self.group_size = group_size
        """How many responses make a consumable group. The only configuration
        this module needs, because a group is the unit of consumption."""

        self.staged: dict[int, list[Request]] = {}
        """group id -> group, for groups the router can see but has never
        placed. Admission is atomic with a group's first placement, so a group
        sits here across however many dispatch attempts that takes."""
        self.admitted_group_ids: set[int] = set()
        """Groups that have been admitted, ever. Not a container of responses:
        it is how a re-placement is told from a first placement, and it is
        never pruned, so a late `_discard` can still tell whether the group it
        is dropping had been admitted."""
        self.inflight: list[Request] = []
        """Admitted and not yet finished, including a turn parked for a tool
        call -- see `parked_is_inside_inflight`."""
        self.pending: dict[int, list[Request]] = {}
        """Finished responses whose group is not complete yet, by group id.

        A group is the unit of consumption, so a response waits here rather
        than entering `ready` where a policy could select it without its
        siblings.
        """
        self.ready: list[Request] = []
        self.ready_groups: list[list[Request]] = []
        """The same responses as `ready`, grouped. Two views of one set, which
        `check()` enforces: a drop has to leave both."""
        self.consumed: list[Request] = []
        self.dropped: list[Request] = []
        self.dropped_reasons: list[tuple[Request, str]] = []
        """Parallel to `dropped` by position, since the reason cannot live on
        the `Request`: a C++-backed request does not support new attributes."""
        self.trajectories: dict[int, Trajectory] = {}
        """rid -> the Trajectory wrapping that response, one entry per response
        ever staged, agentic or not. Here rather than on `Request` for the same
        reason as `dropped_reasons`.

        `component.rollout.engine` never reads this -- it is driver-level
        bookkeeping, the same layering `Trajectory` itself documents.
        """

        self.n_admitted = 0
        self.n_consumed = 0

    # --- the six transitions ---------------------------------------------

    def stage(self, group: list[Request], trajectories: list[Trajectory]) -> None:
        """A new group is visible to the router but not admitted."""
        assert len(group) == len(trajectories)
        for req, traj in zip(group, trajectories):
            self.trajectories[req.rid] = traj
        self.staged[group[0].group_id] = group

    def admit(self, group_id: int) -> list[Request]:
        """A staged group lands for the first time. Returns it, since the
        caller has to price and report the whole group, not the one member
        whose placement triggered this."""
        group = self.staged.pop(group_id)
        self.admitted_group_ids.add(group_id)
        self.inflight.extend(group)
        self.n_admitted += len(group)
        return group

    def is_admitted(self, group_id: int) -> bool:
        """Whether this group has ever been admitted, which is what tells a
        re-placement from a first placement."""
        return group_id in self.admitted_group_ids

    def retire(self, req: Request) -> list[Request] | None:
        """`req` finished generating. Moves it out of `inflight` and into its
        group's waiting room.

        Returns:
            The whole group, sorted by `group_index`, once its last member
            arrives -- and removes it from `pending` in the same step, so a
            group can only be released once. None while siblings are missing.
        """
        if req in self.inflight:
            self.inflight.remove(req)
        siblings = self.pending.setdefault(req.group_id, [])
        siblings.append(req)
        if len(siblings) < self.group_size:
            return None
        return sorted(self.pending.pop(req.group_id), key=lambda r: r.group_index)

    def release(self, group: list[Request]) -> None:
        """A complete group becomes selectable for training."""
        self.ready_groups.append(group)
        self.ready.extend(group)

    def consume(self, batch: list[Request], version: int) -> set[int]:
        """`batch` belongs to training now. Returns the group ids it covered,
        which the caller needs for the router's sticky pins and the ledger.

        Every container a batch member could still be reached through is
        cleared here. That is the point: afterwards nothing but `consumed`
        refers to it, so no later dispatch or batch attempt can select it
        twice.
        """
        group_ids = {req.group_id for req in batch}
        taken = {id(req) for req in batch}
        self.ready_groups = [
            group for group in self.ready_groups if group[0].group_id not in group_ids
        ]
        self.ready = [req for req in self.ready if id(req) not in taken]
        for req in batch:
            req.consume_version = version
            self.consumed.append(req)
            self.n_consumed += 1
        return group_ids

    def drop(self, reqs: list[Request], reasons: dict[int, str]) -> list[Request]:
        """Write `reqs` off for good, from wherever they currently are.

        Args:
            reqs: Responses to drop, already widened to whole groups by the
                caller -- which groups are implicated is a question about
                staged and in-flight state the caller already answers.
            reasons: group id -> drop reason, for the parallel `dropped_reasons`.

        Returns:
            The subset that was in `inflight`, which is exactly the set whose
            KV the caller still has to release on the instances. Nothing else
            here knows about instances.
        """
        group_ids = {req.group_id for req in reqs}
        for group_id in group_ids:
            self.pending.pop(group_id, None)
            self.staged.pop(group_id, None)
        self.ready_groups = [
            group for group in self.ready_groups if group[0].group_id not in group_ids
        ]

        was_inflight: list[Request] = []
        for req in reqs:
            if req in self.inflight:
                self.inflight.remove(req)
                was_inflight.append(req)
            if req in self.ready:
                self.ready.remove(req)
            # A request parked for a tool call is in neither list above, so
            # without this its Trajectory entry would outlive the drop and a
            # returning tool call would re-enqueue a response already written
            # off. Deregistering it with the agent proxy is the caller's job:
            # that is a component, not a container.
            self.trajectories.pop(req.rid, None)
            req.status = ReqStatus.DROPPED
            self.dropped.append(req)
            self.dropped_reasons.append((req, reasons.get(req.group_id, "l2_cancel")))
        return was_inflight

    # --- the contract ------------------------------------------------------

    def check(self, parked: set[int]) -> None:
        """Assert the four properties that make the containers a state machine.

        Measured before being written down: a probe checking these after every
        mutation saw 228 observations across three synthetic configurations and
        8,877 across the two calibration runs, with no violation. So this
        encodes an invariant the code already kept.

        Args:
            parked: rids the agent proxy is waiting on. Passed in rather than
                reached for, because the proxy is a component and this module
                knows only about containers.
        """
        piles = {
            "staged": {r.rid for group in self.staged.values() for r in group},
            "inflight": {r.rid for r in self.inflight},
            "pending": {r.rid for group in self.pending.values() for r in group},
            "ready": {r.rid for r in self.ready},
            "consumed": {r.rid for r in self.consumed},
            "dropped": {r.rid for r in self.dropped},
        }
        names = list(piles)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                overlap = piles[a] & piles[b]
                assert not overlap, (
                    f"response {sorted(overlap)[:4]} is in both `{a}` and `{b}`; "
                    "which container a response is in is its state, so it must be in one"
                )

        grouped = {r.rid for group in self.ready_groups for r in group}
        assert grouped == piles["ready"], (
            f"`ready` and `ready_groups` disagree: flat-only "
            f"{sorted(piles['ready'] - grouped)[:4]}, grouped-only "
            f"{sorted(grouped - piles['ready'])[:4]}"
        )

        assert parked <= piles["inflight"], (
            f"parked trajectory {sorted(parked - piles['inflight'])[:4]} is not in "
            "`inflight`; a handoff keeps its inflight slot, it does not move out of it"
        )

        assert len(self.dropped) == len(self.dropped_reasons), (
            f"`dropped` has {len(self.dropped)} entries but `dropped_reasons` has "
            f"{len(self.dropped_reasons)}; they are parallel by position"
        )

    @property
    def parked_is_inside_inflight(self) -> bool:
        """Documentation, in code, of the one asymmetry `check` allows.

        A turn parked for a tool call stays in `inflight` *and* is registered
        with the agent proxy, because the retire path returns early on a
        handoff before the removal. The proxy's keys are a subset of inflight,
        not a seventh container. I had this backwards when first describing the
        invariant; the probe corrected it.
        """
        return True
