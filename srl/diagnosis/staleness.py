"""Which staleness level produced each part of a run's generation throughput.

Reduces the `request` stream into one stacked bar's worth of numbers: tokens
consumed at each observed `staleness_true`, tokens generated and then discarded
keyed by the reason, and the span they were produced in. Every segment over the
span sums to the fleet's full generation throughput, so tightening a staleness
bound shows up as tokens moving from a consumed level into a discard bucket
rather than disappearing from the accounting.

`span` is the later of `max(t)` over the request stream and the last training
step's `end`, matching what `SimResult.sim_time` reaches once the clock is
force-aligned to a training deadline after rollout has drained, so a rate
computed here is comparable with `sim_time`-based rates.

`length_bias` reduces the same stream to the target lengths of the consumed and
the dropped trajectories, to show whether dropping favours long ones.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..telemetry.store import JsonlStore

# A discard row whose path supplies no reason still carries tokens that were
# really spent.
_UNKNOWN_REASON = "unknown"

_CONSUMED = "consumed"
_DROPPED = "dropped"


def _fate(row: Mapping) -> str | None:
    """Where a `request` row says its trajectory ended up.

    A `consume` row with no recorded `staleness_true` has no fate here, so
    every reducer in this module skips it the same way. Rows of any other event
    are lifecycle steps rather than outcomes.

    Args:
        row (Mapping): One row of the `request` stream.

    Returns:
        str | None: `"consumed"`, `"dropped"`, or None for a row that is not an outcome.
    """
    event = row.get("event")
    if event == "consume":
        return _CONSUMED if row.get("staleness_true") is not None else None
    if event == "drop":
        return _DROPPED
    return None


@dataclass(frozen=True)
class StalenessBreakdown:
    """One finished run, reduced to its staleness-by-throughput composition.

    Args:
        span (float): Latest wall-clock instant the run reached, combining the
            request and train streams. The denominator of every rate below.
        n_consumed (int): Trajectories that reached a training batch.
        consumed_tokens (dict[int, int]): `staleness_true` to generated tokens.
        wasted_tokens (dict[str, int]): `drop_reason` to generated tokens that
            never reached a training batch.
        reprefill_tokens (int): Tokens re-computed after a preemption or abort,
            over the consumed trajectories. Reported rather than stacked,
            because this is recomputation of tokens already counted once in
            `consumed_tokens` and adding it to the stack would double count.
        n_versions (int): Training steps the run finished, counted as distinct
            `version` values in its `train` stream. Zero for a run that
            finished none. Compared across a comparison's points, because a
            rate computed over a run that stopped early is not commensurable
            with one that ran to completion.
    """

    span: float
    n_consumed: int
    consumed_tokens: dict[int, int]
    wasted_tokens: dict[str, int]
    reprefill_tokens: int
    n_versions: int

    @property
    def max_staleness(self) -> int:
        """Highest staleness any consumed trajectory reached."""
        return max(self.consumed_tokens) if self.consumed_tokens else 0

    @property
    def total_consumed_tokens(self) -> int:
        return sum(self.consumed_tokens.values())

    @property
    def total_wasted_tokens(self) -> int:
        return sum(self.wasted_tokens.values())

    @property
    def throughput(self) -> float:
        """Full generation throughput in tokens per second, trained on or not."""
        return (self.total_consumed_tokens + self.total_wasted_tokens) / self.span

    def scg(self, s: int) -> float:
        """Staleness-constrained goodput: consumed tokens at staleness <= `s`, per second.

        Defined for every `s`. Saturates at the consumed rate once nothing is
        excluded, so an `s` above this run's own maximum equals the value below it.
        """
        kept = sum(n for staleness, n in self.consumed_tokens.items() if staleness <= s)
        return kept / self.span


def staleness_breakdown(store: JsonlStore) -> StalenessBreakdown:
    """Reduce one run's `request` stream.

    Args:
        store (JsonlStore): A finished run's log store.

    Returns:
        StalenessBreakdown: The run's staleness composition.

    Raises:
        ValueError: If the stream holds no consumed trajectory with a recorded
            staleness, or if its span is not positive. Both make every rate
            meaningless, so they are refused rather than reported as zero.
    """
    span = 0.0
    consumed: dict[int, int] = {}
    wasted: dict[str, int] = {}
    n_consumed = 0
    reprefill = 0

    for row in store.iter("request"):
        span = max(span, float(row.get("t", 0.0) or 0.0))
        fate = _fate(row)
        if fate == _CONSUMED:
            n_consumed += 1
            level = int(row["staleness_true"])
            consumed[level] = consumed.get(level, 0) + int(row.get("generated", 0) or 0)
            reprefill += int(row.get("reprefill_tokens", 0) or 0)
        elif fate == _DROPPED:
            reason = row.get("drop_reason") or _UNKNOWN_REASON
            wasted[reason] = wasted.get(reason, 0) + int(row.get("generated", 0) or 0)

    # The last training step force-advances the clock to its own end even when
    # rollout has already drained and writes no further request row, so the
    # request stream alone can understate the run's true span.
    versions: set[int] = set()
    for row in store.iter("train"):
        span = max(span, float(row.get("end", 0.0) or 0.0))
        version = row.get("version")
        if version is not None:
            versions.add(int(version))

    if not n_consumed:
        raise ValueError(f"Run at {store.root!s} has no consumed trajectories with a recorded staleness.")
    if span <= 0.0:
        raise ValueError(f"Run at {store.root!s} has a non-positive span of {span!r}.")

    return StalenessBreakdown(
        span=span,
        n_consumed=n_consumed,
        consumed_tokens=consumed,
        wasted_tokens=wasted,
        reprefill_tokens=reprefill,
        n_versions=len(versions),
    )


def check_same_consumption(points: Sequence[tuple[str, StalenessBreakdown]]) -> None:
    """Refuse a comparison whose points did not finish the same training work.

    Throughput is a rate, so a point that ended early scores arbitrarily well.
    Consumed *tokens* may still differ between points, because a tighter bound
    resamples a different set of trajectories. That difference is real and is
    reported on the figure, so only the trajectory count and the training-version
    count are gated here. Points are compared against each other, so a set whose
    members all stopped equally early passes the comparison. Only a point that
    finished no training version at all is refused outright.

    Args:
        points (Sequence[tuple[str, StalenessBreakdown]]): Labelled points.

    Raises:
        ValueError: If any point finished no training version, if the consumed
            trajectory counts disagree, or if the points finished different
            numbers of training versions. The last catches a livelocked point
            among finishers, which stops early and so earns its rate over a
            shorter span.
    """
    for label, bd in points:
        if bd.n_versions == 0:
            raise ValueError(f"Point {label!r} finished no training version.")
    counts = {bd.n_consumed for _, bd in points}
    if len(counts) > 1:
        detail = ", ".join(f"{label}: {bd.n_consumed}" for label, bd in points)
        raise ValueError(f"Points consumed different trajectory counts: {detail}.")
    version_counts = {bd.n_versions for _, bd in points}
    if len(version_counts) > 1:
        detail = ", ".join(f"{label}: {bd.n_versions}" for label, bd in points)
        raise ValueError(
            f"Points finished different training version counts: {detail}. "
            "A point that finished fewer versions stopped early, so it earned its rate over a shorter span."
        )


def consumed_by_step(store: JsonlStore) -> dict[int, dict[int, int]]:
    """Each training batch's staleness composition, in trajectory counts.

    The per-batch counterpart of `staleness_breakdown`: where that reduces a
    whole run to one stacked bar of token rates, this keeps one bar per
    training step and counts trajectories, so a bound that holds on average
    but is violated by individual batches is visible.

    A `consume` row with no recorded `staleness_true` is skipped rather than
    counted at zero, matching `staleness_breakdown`. Discards are excluded by
    event type: they never entered a training batch.

    Args:
        store (JsonlStore): A finished run's log store.

    Returns:
        dict[int, dict[int, int]]: `consume_version` to `staleness_true` to
            the number of trajectories consumed at that level in that batch.
    """
    per_step: dict[int, dict[int, int]] = {}
    for row in store.iter("request"):
        if _fate(row) != _CONSUMED:
            continue
        level = per_step.setdefault(int(row["consume_version"]), {})
        staleness = int(row["staleness_true"])
        level[staleness] = level.get(staleness, 0) + 1
    return per_step


@dataclass(frozen=True)
class LengthBias:
    """One finished run's trajectory lengths, split by whether training consumed them.

    Lengths are the *target* length, the full length a trajectory was going to
    generate. A cancelled trajectory only generated a prefix, so its generated
    length would understate how long it was and hide exactly the bias this
    reduction exists to show.

    Args:
        consumed_target_len (tuple[int, ...]): Target length of each trajectory
            that reached a training batch.
        dropped_target_len (tuple[int, ...]): Target length of each trajectory
            that finished or was cancelled and never reached one.
    """

    consumed_target_len: tuple[int, ...]
    dropped_target_len: tuple[int, ...]

    @property
    def n_consumed(self) -> int:
        return len(self.consumed_target_len)

    @property
    def n_dropped(self) -> int:
        return len(self.dropped_target_len)

    @property
    def mean_consumed(self) -> float:
        """Mean target length of consumed trajectories."""
        return float(np.mean(self.consumed_target_len))

    @property
    def mean_dropped(self) -> float:
        """Mean target length of dropped trajectories, NaN when nothing was dropped."""
        return float(np.mean(self.dropped_target_len)) if self.dropped_target_len else float("nan")

    @property
    def ratio(self) -> float:
        """Mean dropped length over mean consumed length."""
        return self.mean_dropped / self.mean_consumed

    @property
    def top_decile_cut(self) -> int:
        """Shortest length that belongs to the longest decile of trajectories that reached an outcome.

        The decile holds the longest `n // 10` trajectories, so the cut is the
        element at 0-based rank `ceil(0.9 * n)` of the sorted lengths. A
        rank-interpolating percentile would put the cut between two observed
        lengths and change which trajectories sit at or above it.
        """
        lengths = sorted((*self.consumed_target_len, *self.dropped_target_len))
        rank = (9 * len(lengths) + 9) // 10
        return lengths[min(rank, len(lengths) - 1)]

    @property
    def top_decile_dropped_pct(self) -> float:
        """Percent of the trajectories at or above `top_decile_cut` that were dropped."""
        cut = self.top_decile_cut
        dropped = sum(length >= cut for length in self.dropped_target_len)
        consumed = sum(length >= cut for length in self.consumed_target_len)
        return 100.0 * dropped / (dropped + consumed)

    @property
    def overall_dropped_pct(self) -> float:
        """Percent of trajectories that reached an outcome that were dropped."""
        return 100.0 * self.n_dropped / (self.n_dropped + self.n_consumed)

    @property
    def enrichment(self) -> float:
        """How many times likelier a top-decile trajectory is to be dropped than an average resolved one.

        One means length plays no part in who is dropped. NaN for a run that
        dropped nothing, where the question has no answer.
        """
        if not self.n_dropped:
            return float("nan")
        return self.top_decile_dropped_pct / self.overall_dropped_pct


def length_bias(store: JsonlStore) -> LengthBias:
    """Split one run's trajectories by fate and report each side's target lengths.

    Fate is the one `staleness_breakdown` uses: a `consume` row reached a
    training batch, a `drop` row never did.

    Args:
        store (JsonlStore): A finished run's log store.

    Returns:
        LengthBias: The run's target lengths, consumed and dropped.

    Raises:
        ValueError: If the stream holds no consumed trajectory, because the
            dropped side then has nothing to be compared against.
    """
    consumed: list[int] = []
    dropped: list[int] = []
    for row in store.iter("request"):
        fate = _fate(row)
        if fate == _CONSUMED:
            consumed.append(int(row["target_len"]))
        elif fate == _DROPPED:
            dropped.append(int(row["target_len"]))

    if not consumed:
        raise ValueError(f"Run at {store.root!s} has no consumed trajectories with a recorded staleness.")
    return LengthBias(consumed_target_len=tuple(consumed), dropped_target_len=tuple(dropped))
