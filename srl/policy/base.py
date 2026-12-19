"""Staleness policy plugin interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, TypeAlias

from ..component.rollout.engine import Request
from .ledger import GroupView


PauseMode: TypeAlias = Literal["abort", "in_place"]
"""What a weight publication does to in-flight generation.

`abort` interrupts every request and re-enqueues it, so its KV is lost and it re-prefills.
`in_place` leaves requests running, so they continue under the new weights with their KV retained.
"""


class CompleteAction(Enum):
    KEEP = "keep"
    DROP = "drop"


class CancelAction(Enum):
    DROP = "drop"
    REPLACE = "replace"
    RETRY_FROM_SCRATCH = "retry_from_scratch"


@dataclass(frozen=True)
class Cancel:
    """Cancel one live group at publication and choose how it is replaced."""

    group_id: int
    action: CancelAction
    reason: str | None = None
    """The primitive's own telemetry reason, when it is unambiguous regardless of
    the group's running/done status (e.g. VersionSpanCap's "span_cap"). None lets
    the simulator infer l2_cancel/l3_stale from whether the group is still running."""


@dataclass
class PolicyContext:
    """State a rule primitive needs, without exposing the whole policy."""

    state: SimState
    accepted: int = 0
    running: int = 0
    completed: int = 0


@dataclass
class SimState:
    """What a policy is allowed to see when making decisions."""

    now: float = 0.0
    train_version: int = 0
    rollout_version: int = 0
    batch_size: int = 0
    """Prompt groups per training batch. Responses is `batch_size * group_size`."""
    group_size: int = 1
    max_staleness: int = 0
    inflight: list[Request] = field(default_factory=list)
    ready: list[Request] = field(default_factory=list)
    """Responses awaiting consumption. Only members of complete groups appear."""
    ready_groups: list[list[Request]] = field(default_factory=list)
    """The same responses grouped, so a batch cannot be sliced mid-group."""
    n_admitted: int = 0
    n_consumed: int = 0
    n_instances: int = 1
    kv_capacity_tokens: int = 0
    """Total KV tokens across rollout instances. Zero when the fleet has none."""
    max_model_len: int = 0
    """Longest context one episode may hold. Zero when the run does not state it."""
    sync_in_progress: bool = False
    groups: tuple[GroupView, ...] = ()
    """Every live group. Order is ledger insertion, not recency."""

    @property
    def responses_per_batch(self) -> int:
        return self.batch_size * self.group_size


def take_complete_groups(
    ready: list[Request],
    n_groups: int,
    group_size: int,
) -> list[Request] | None:
    """
    Return the first `n_groups` fully-finished prompt groups, flattened.

    GRPO scores each response against its own group, so a group missing even one
    response is not trainable. Selecting by response count instead would favour
    short responses, whose long siblings are still generating.

    Groups are returned in the order their last response landed, so a batch is
    the oldest complete work rather than an arbitrary subset.

    Args:
        ready: Finished requests awaiting consumption.
        n_groups: Prompt groups required.
        group_size: Responses that make a group complete.

    Returns:
        `n_groups * group_size` requests, or None if too few groups are complete.
    """
    if n_groups < 1 or group_size < 1:
        raise ValueError(
            f"n_groups and group_size must be >= 1, got {n_groups} and {group_size}."
        )
    buckets: dict[int, list[Request]] = {}
    complete: list[list[Request]] = []
    for req in ready:
        bucket = buckets.setdefault(req.group_id, [])
        bucket.append(req)
        if len(bucket) == group_size:
            complete.append(bucket)
            if len(complete) == n_groups:
                return [req for group in complete for req in group]
    return None


class StalenessPolicy(ABC):
    """
    Base class for staleness control policies.
    """

    name: str = "base"

    @abstractmethod
    def admit_quota(self, st: SimState) -> int:
        """How many new responses may be admitted at this instant.

        Counted in responses, not groups, because the engine's capacity is what
        bounds it. The simulator rounds down to a whole group.
        """

    def on_admit(self, group: list[Request], st: SimState) -> None:
        """Commit policy state when a staged group first reaches an instance.

        Called exactly once per prompt group, immediately after its first
        response is placed. The whole group is admitted atomically. Siblings
        may remain staged in the router until instance capacity is available.
        """

    def on_route(self, req: Request, instance_id: int, st: SimState) -> None:
        """Hook for policies tracking which instance serves a request.

        Called every time the router places `req`, including the first
        placement and re-placements after a weight update or preemption.
        """

    def on_group_complete(self, group: list[Request], st: SimState) -> CompleteAction:
        """Decide whether a finished prompt group is kept for training.

        Called once, when the group's last response finishes. Returning `DROP`
        discards the whole group, since a partial group is not trainable.

        A policy whose drop has a cause more specific than the generic L3
        sampling-layer one (verl-legacy's queue overflow) may define an
        optional `drop_reason_for_complete(group) -> str` sibling method.
        The simulator probes for it via `getattr` rather than requiring it here.
        """
        return CompleteAction.KEEP

    @abstractmethod
    def peek_batch(self, st: SimState) -> list[Request] | None:
        """Return the next training batch without consuming policy state.

        The batch is `st.batch_size` complete groups, flattened: exactly
        `st.responses_per_batch` responses.
        """

    def take_batch(self, st: SimState) -> list[Request] | None:
        """Consume and return the next training batch."""
        return self.peek_batch(st)

    def blocking_group_ids(self, st: SimState) -> tuple[int, ...]:
        """Groups the next training batch is still waiting on, or an empty tuple.

        A policy that cannot identify them leaves the default, which keeps a group-aware
        scheduler limited to what it can infer from the versions it sees.
        """
        return ()

    def lookahead_group_ids(self, st: SimState) -> dict[int, tuple[int, ...]]:
        """Groups reserved for later training versions, keyed by version.

        A policy that cannot identify them leaves the default, which keeps scheduling limited
        to the batch that currently blocks training.
        """
        return {}

    def can_sample(self, st: SimState) -> bool:
        """Whether a training batch may be taken now. False keeps generation running."""
        return True

    def on_batch_unavailable(self, st: SimState) -> None:
        """Called when no training batch is currently available."""

    def on_batch_attempt(self, st: SimState) -> list[Cancel]:
        """Re-evaluate the ready pool immediately before a batch-assembly attempt.

        Called before every `peek_batch`/`take_batch`, the same event every
        real async-RL framework surveyed in this project couples its own L3
        staleness check to (check live, right as a batch is assembled),
        rather than a periodic sweep decoupled from consumption. Returned
        cancels run through the same machinery `on_publish` uses, so
        replacement credit and L2/L3 telemetry tagging are unchanged.
        """
        return []

    def on_publish(self, new_version: int, st: SimState) -> list[Cancel]:
        """Decide which live groups the newly published `new_version` makes worthless.

        Called after `train_version` advances and before the weights reach the
        rollout engines, so `st.train_version == new_version`.
        """
        return []

    def on_train_version_advance(self, train_version: int, st: SimState) -> None:
        """Called after training finishes and `train_version` is published."""

    def pause_mode(self, st: SimState) -> PauseMode:
        """What a weight publication does to in-flight generation."""
        return "abort"

    def will_sync_after_train(self, st: SimState) -> bool:
        """Whether the current training step ends with a rollout weight sync."""
        return True

    def on_interrupt(self, reqs: list[Request], st: SimState) -> None:
        """Called when in-flight generation is interrupted and will resume."""

    def on_discard(self, reqs: list[Request], st: SimState) -> None:
        """Called when requests are permanently removed from the simulator."""

    def replacement_groups_on_drop(
        self,
        groups: list[list[Request]],
        st: SimState,
    ) -> int:
        """Return dataset groups to stage after permanent policy drops."""
        return 0

    def rollout_version_after_train(self, st: SimState) -> int:
        """The weight version the rollout engine should serve after publish."""
        return st.train_version

    def check_invariants(self, st: SimState) -> None:
        """Assert this policy's own contract."""

    def validate(self, batch_size: int, group_size: int, n_instances: int) -> None:
        """Reject a configuration the policy can only judge once the run shape is known."""
