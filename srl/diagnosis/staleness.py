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
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..telemetry.store import JsonlStore

# A discard row whose path supplies no reason still carries tokens that were
# really spent.
_UNKNOWN_REASON = "unknown"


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
        event = row.get("event")
        if event == "consume":
            staleness = row.get("staleness_true")
            if staleness is None:
                continue
            n_consumed += 1
            level = int(staleness)
            consumed[level] = consumed.get(level, 0) + int(row.get("generated", 0) or 0)
            reprefill += int(row.get("reprefill_tokens", 0) or 0)
        elif event == "drop":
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
    count are gated here.

    Args:
        points (Sequence[tuple[str, StalenessBreakdown]]): Labelled points.

    Raises:
        ValueError: If the consumed trajectory counts disagree, or if the
            points finished different numbers of training versions. The
            second catches a livelocked point, which stops early and so
            earns its rate over a shorter span.
    """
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
        if row.get("event") != "consume":
            continue
        staleness = row.get("staleness_true")
        if staleness is None:
            continue
        level = per_step.setdefault(int(row["consume_version"]), {})
        level[int(staleness)] = level.get(int(staleness), 0) + 1
    return per_step
