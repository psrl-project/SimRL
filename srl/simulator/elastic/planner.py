"""Deciding which declared roles should be awake.

A plan is one `Placement`: the roles that should serve after it lands. Nothing else — the
catalogue never changes, so a planner never proposes an assignment, a version, or a handover.
The same interface serves every strategy (TP switching today, anything that picks a disjoint
subset of declared roles tomorrow), selected by `SimConfig.elastic.planner`.

The planner never sleeps or wakes anything itself: it reads the catalogue and a snapshot, and
`Simulator` computes the diff and applies it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal, Protocol

from ...component.coordinator import (
    Assignment,
    Placement,
    ResourceTable,
    Role,
)

Trigger = Literal["mid_round", "publish", "training_start", "commit"]
"""Where the seam was consulted. A planner reads it first: a mid-round strategy acts only
there, and a coarse-point strategy only at the other three, so neither is disturbed by the
moment it was not written for."""


@dataclass(frozen=True)
class ElasticState:
    """What a planner sees when deciding which roles should be awake.

    Every field is a committed value. The seam is only called with the fleet's outstanding
    transitions settled, so `residents` counts requests that really sit on each instance rather
    than ones a later commit could undo.
    """

    t: float
    assignment: Assignment
    """The frozen catalogue every plan must be drawn from."""
    desired: Placement
    """The roles the coordinator wants awake, including ones still mid-wake."""
    residents: dict[Role, int]
    """Rollout role -> resident request count. A drained instance is the one safe to sleep, so
    the count is what a threshold planner reads."""
    trigger: Trigger = "commit"
    queue_depth: int = 0
    """Requests waiting in the router, unplaced."""
    train_version: int = 0
    n_pending_steps: int = 0
    """Training steps taken whose work has not started, 0 or 1."""
    since_publish: float = 0.0
    """Simulated seconds since the last weight publish."""


@dataclass(frozen=True)
class ElasticPlan:
    """The roles that should be awake after this plan lands.

    `placement` must be drawn from the catalogue in `ElasticState.assignment`, resource-disjoint
    (which `Placement` guarantees) and consistent with each role's declared claim (which the
    executor checks).
    """

    placement: Placement


class ElasticPlanner(Protocol):
    def plan(self, table: ResourceTable, state: ElasticState) -> ElasticPlan | None:
        """Return a plan, or None to leave the awake set alone."""
        ...


class NoElasticPlanner:
    """Declines every plan. Keeps the seam wired and inert."""

    name = "none"

    def plan(self, table: ResourceTable, state: ElasticState) -> ElasticPlan | None:
        return None


def _width(assignment: Assignment, role: Role) -> int:
    return len(assignment.claims_of(role))


def _children(assignment: Assignment, parent: Role, child_tp: int) -> list[Role]:
    """Rollout roles of `child_tp` whose resources are a subset of `parent`'s.

    The catalogue lays every degree's windows out as aligned, nested ranges, so a higher-degree
    slot's resource set is always exactly tiled by some slots of any smaller degree that divides
    it. This lookup is a filter, not a search for an approximate cover.
    """
    parent_resources = assignment.claims_of(parent)
    return sorted(
        role
        for role in assignment.rollout
        if _width(assignment, role) == child_tp and assignment.claims_of(role) <= parent_resources
    )


class ElasticTPPlanner:
    """Merge drained same-degree slot pairs into the next TP degree up; split them back when
    the merged slot's own load climbs back past a (higher) threshold.

    This is the "roofline-driven" trigger: a slot's own resident count crossing a threshold,
    not a fleet-wide average and not raw idleness. `merge_below` must be comfortably under the
    decode-cost crossover for the TP degrees in play, or every merge pays more in lost per-GPU
    throughput than it gains in latency.

    Only a `mid_round` consultation decides: a reshape is a within-pool switch, and the coarse
    points are where a coarser strategy would act, so this planner stays inert there.
    """

    name = "resident_threshold"

    def __init__(
        self,
        merge_below: float,
        split_above: float,
        min_dwell_s: float = 5.0,
        max_tp: int | None = None,
    ) -> None:
        """
        Args:
            merge_below: Merge two same-degree sibling slots once both have fewer residents
                than this.
            split_above: Split a merged slot back down once its own resident count exceeds this.
                Must be greater than `merge_below`: equal or lower thresholds thrash every
                completion, paying a reconfig and a re-prefill tax each time.
            min_dwell_s: Minimum simulated seconds between two reshapes. Without this, a fleet
                sitting near the threshold reshapes on single-request arrival/departure noise.
            max_tp: Largest TP degree a merge may produce. None means the catalogue's own
                largest degree is the ceiling.
        """
        if not split_above > merge_below:
            raise ValueError(
                f"split_above ({split_above}) must exceed merge_below ({merge_below}), "
                "or every reshape would immediately reverse itself."
            )
        self.merge_below = float(merge_below)
        self.split_above = float(split_above)
        self.min_dwell_s = float(min_dwell_s)
        self.max_tp = max_tp
        self._last_change_t: float | None = None

    def plan(self, table: ResourceTable, state: ElasticState) -> ElasticPlan | None:
        if state.trigger != "mid_round":
            return None
        if self._last_change_t is not None and state.t - self._last_change_t < self.min_dwell_s:
            return None
        assignment = state.assignment
        awake = state.desired.roles
        degrees = sorted({_width(assignment, role) for role in assignment.rollout})
        ceiling = self.max_tp if self.max_tp is not None else degrees[-1]

        for lower, higher in zip(degrees, degrees[1:]):
            if higher > ceiling:
                break
            for parent in (r for r in assignment.rollout if _width(assignment, r) == higher):
                children = _children(assignment, parent, lower)
                if not all(child in awake for child in children):
                    continue
                if any(state.residents.get(child, 0) >= self.merge_below for child in children):
                    continue
                self._last_change_t = state.t
                return ElasticPlan(self._replace_awake(assignment, awake, children, {parent}))

        for lower, higher in zip(degrees, degrees[1:]):
            for parent in (r for r in assignment.rollout if _width(assignment, r) == higher):
                if parent not in awake:
                    continue
                if state.residents.get(parent, 0) <= self.split_above:
                    continue
                children = _children(assignment, parent, lower)
                self._last_change_t = state.t
                return ElasticPlan(self._replace_awake(assignment, awake, {parent}, children))

        return None

    @staticmethod
    def _replace_awake(
        assignment: Assignment,
        awake: frozenset[Role],
        leaving: Iterable[Role],
        entering: Iterable[Role],
    ) -> Placement:
        """The placement that drops `leaving` and adds `entering`, keeping every other awake role.

        Carries non-rollout roles through untouched, so a TP merge never sleeps training.
        """
        return Placement.from_roles(assignment, (awake - set(leaving)) | set(entering))


@dataclass(frozen=True)
class ElasticConfig:
    """Whether an elastic planner decides the awake set, and which one.

    Disabled by default. While disabled the seam is never consulted and the single-TP static
    fleet is what always ran. When `tp_degrees` is set the run is a multi-TP fleet: the
    simulator pre-builds every slot and the planner picks which ones serve.
    """

    enabled: bool = False
    planner: str = "none"
    planner_args: dict = field(default_factory=dict)
    tp_degrees: tuple[int, ...] | None = None
    """Every TP degree in play. None keeps the single-TP static fleet: no slot catalogue is
    built and `n_gpus`/`kv_blocks_per_tp`/`initial_tp` are unused."""
    n_gpus: int | None = None
    """GPU budget the slot catalogue tiles. Required when `tp_degrees` is set."""
    kv_blocks_per_tp: dict[int, int] = field(default_factory=dict)
    """TP degree -> KV capacity in blocks while a slot of that degree is awake."""
    initial_tp: int | None = None
    """Homogeneous degree every slot starts awake at. None uses the smallest configured degree."""

    @property
    def multi_tp(self) -> bool:
        """Whether this run pre-builds a slot catalogue rather than a static fleet."""
        return self.enabled and self.tp_degrees is not None


_PLANNERS: dict[str, type] = {
    "none": NoElasticPlanner,
    "resident_threshold": ElasticTPPlanner,
}


def build_elastic_planner(name: str, **kwargs) -> ElasticPlanner:
    """Build a planner by its registry name."""
    try:
        cls = _PLANNERS[name]
    except KeyError:
        raise ValueError(f"Unknown elastic planner {name!r}, expected one of {sorted(_PLANNERS)}.") from None
    return cls(**kwargs)
