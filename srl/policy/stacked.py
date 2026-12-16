"""Stacked staleness policy: AReaL L1 admission, optional ROLL L2 cancel, optional verl-v1 L3 filter."""

from __future__ import annotations

from ..component.rollout.engine import Request
from .base import (
    Cancel,
    CancelAction,
    CompleteAction,
    PauseMode,
    PolicyContext,
    SimState,
    StalenessPolicy,
)
from .rules import FIFO, OffPolicySpan, ProgressQuota


class StackedPolicy(StalenessPolicy):
    """
    The three control layers composed under one budget.

    L1 is AReaL's cumulative token bucket: at most
    `(budget + train_version + 1) * batch_size` groups may be admitted but
    unconsumed. It bounds in-flight work, not an individual group's age, so on
    its own it can exceed `budget`.

    L2 is ROLL's runtime cancel. At each publish, a group still generating whose
    admission is more than `budget` versions behind is cancelled and replaced.
    Finished groups are left to L3: their generation is already spent, so
    cancelling them here would only move the same discard earlier without
    saving any work.

    L3 is verl v1's done-group filter, re-checked immediately before every
    batch assembly. A finished group more than `budget` versions behind is
    dropped and replaced. With both layers on, L2 catches the groups still
    running at a publish and L3 catches those that had already finished by
    then.

    Both layers fire at the same age (`new_version - admit_version > budget`).
    `L3` uses verl v1's span threshold `budget + 1`, whose condition
    `new_version - admit_version + 1 > budget + 1` is the same inequality.
    """

    name = "stacked"

    def __init__(
        self,
        budget: int = 8,
        l2: bool = True,
        l3: bool = True,
        pause_mode: PauseMode = "abort",
        max_inflight: int | None = None,
    ):
        assert budget >= 0, "budget must be >= 0."
        self.budget = budget
        self.max_inflight = max_inflight
        self.pause = pause_mode
        self.accepted = 0
        self.running = 0
        self.l2_cancelled = 0
        self.l3_cancelled = 0
        self._l2 = l2
        self._l3 = OffPolicySpan(threshold=budget + 1, strategy="drop") if l3 else None

    def admit_quota(self, st: SimState) -> int:
        ctx = PolicyContext(state=st, accepted=self.accepted, running=self.running)
        capacity = ProgressQuota(ofp=self.budget).quota(ctx)
        if self.max_inflight is not None:
            capacity = min(capacity, self.max_inflight - self.running)
        return max(0, capacity) * st.group_size

    def on_admit(self, group: list[Request], st: SimState) -> None:
        self.running += 1

    def on_group_complete(self, group: list[Request], st: SimState) -> CompleteAction:
        self.running -= 1
        self.accepted += 1
        return CompleteAction.KEEP

    def on_publish(self, new_version: int, st: SimState) -> list[Cancel]:
        if not self._l2:
            return []
        floor = new_version - self.budget
        cancels = [
            Cancel(group.group_id, CancelAction.REPLACE, reason="l2_cancel")
            for group in st.groups
            if group.status != "done" and group.admit_version < floor
        ]
        self.l2_cancelled += len(cancels)
        return cancels

    def on_batch_attempt(self, st: SimState) -> list[Cancel]:
        if self._l3 is None:
            return []
        cancels = self._l3.on_publish(PolicyContext(state=st), st.train_version)
        self.l3_cancelled += len(cancels)
        return cancels

    def peek_batch(self, st: SimState) -> list[Request] | None:
        return FIFO().select(st.ready_groups, st.batch_size)

    def on_discard(self, reqs: list[Request], st: SimState) -> None:
        # `_discard` calls this before the ledger drops the group, so its status
        # is still readable. A cancel is widened to the whole group and every
        # member is passed here, so count each group once.
        status = {group.group_id: group.status for group in st.groups}
        for group_id in {req.group_id for req in reqs}:
            assert group_id in status, (
                f"discarded group {group_id} is not in the ledger; on_discard "
                "must run before the ledger drops the group"
            )
            if status[group_id] == "done":
                self.accepted -= 1
            else:
                self.running -= 1
        assert self.accepted >= 0 and self.running >= 0

    def pause_mode(self, st: SimState) -> PauseMode:
        return self.pause

    def check_invariants(self, st: SimState) -> None:
        non_done = sum(1 for group in st.groups if group.status != "done")
        done = len(st.groups) - non_done
        consumed_groups = st.n_consumed // st.group_size
        assert self.running == non_done, f"running={self.running} but {non_done} groups are unfinished."
        assert self.accepted == done + consumed_groups, (
            f"accepted={self.accepted} but {done} groups are done and "
            f"{consumed_groups} were consumed."
        )
        cap = (self.budget + st.train_version + 1) * st.batch_size
        assert self.accepted + self.running <= cap, (
            f"Token bucket violated: {self.accepted + self.running} > {cap}."
        )
        if self._l2:
            for group in st.groups:
                if group.status != "done":
                    assert st.train_version - group.admit_version <= self.budget, (
                        f"running group {group.group_id} is "
                        f"{st.train_version - group.admit_version} versions behind."
                    )
