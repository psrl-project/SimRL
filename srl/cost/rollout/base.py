"""Interfaces and workload vocabulary for rollout latency models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeAlias, TypeVar

from . import advance

# How a model prices the quadratic prefill term. `mean_extent` uses the sum of
# squared extents, the feature every fitted artifact was regressed against. `chunk_work`
# uses twice the causal chunk work, which equals that sum when no key comes from the cache.
_PREFILL_ATTENTION_MODES = frozenset({"mean_extent", "chunk_work"})


@dataclass(frozen=True)
class RolloutWorkload:
    """Describe one inference engine iteration."""

    phase: str
    n_tokens: float
    sum_l2: float
    ctxsum: float
    request_count: int
    prefill_ctx: float = 0.0
    """Sum of the attention extents of the prefilling requests.

    A chunk attends over the keys already written for its request, so its extent
    is `prefilled + chunk` rather than `chunk`. With `sum_l2` holding the squares
    of the same extents, the pair fixes the prefilling set's shape independently
    of how many requests are decoding alongside it. Zero means the caller did not
    separate the two, and `n_tokens` stands in.
    """

    prefill_work: float = 0.0
    """Causal attention work performed by the prefilling requests.

    One request contributes `chunk * (prefilled + chunk / 2)`: its chunk rows
    attend over the keys already written plus their own causal half. Zero means
    the caller did not separate computed tokens from cached ones, and the
    consumer may assume no prefix.
    """

    prefill_reqs: int = 0
    """Requests that ran a context kernel in this step.

    Zero means the caller did not supply the count, and the consumer derives it
    from `sum_l2` and `prefill_ctx` instead.
    """

    def __post_init__(self) -> None:
        if self.phase not in {"prefill", "decode", "mixed"}:
            raise ValueError(f"Unsupported rollout phase {self.phase!r}.")
        if self.n_tokens < 0 or self.sum_l2 < 0 or self.ctxsum < 0 or self.request_count < 0:
            raise ValueError("Rollout workload values must be non-negative.")
        if self.prefill_ctx < 0 or self.prefill_work < 0 or self.prefill_reqs < 0:
            raise ValueError("Rollout workload values must be non-negative.")

    @classmethod
    def from_step(
        cls,
        n_tokens,
        sum_l2,
        ctxsum,
        request_count: int,
        prefill_ctx: float = 0.0,
        prefill_work: float = 0.0,
        prefill_reqs: int = 0,
    ) -> RolloutWorkload:
        """Infer the phase for the simulator's compact step interface."""
        if sum_l2 > 0 and ctxsum > 0:
            phase = "mixed"
        elif sum_l2 > 0:
            phase = "prefill"
        else:
            phase = "decode"
        return cls(
            phase=phase,
            n_tokens=n_tokens,
            sum_l2=sum_l2,
            ctxsum=ctxsum,
            request_count=request_count,
            prefill_ctx=prefill_ctx,
            prefill_work=prefill_work,
            prefill_reqs=prefill_reqs,
        )


class RolloutCostModel(ABC):
    """Shared workload queries for diagnostics, plotting and standalone pricing.

    Engines select the aggregate or scheduled contract once per instance. A
    standalone scalar query cannot advance an instance's submission history.
    """

    # Default for a model built outside `build_rollout_cost`, which applies the
    # configured value to every model it returns.
    _prefill_attention: str = "chunk_work"

    @property
    def prefill_attention(self) -> str:
        """Return the feature the quadratic prefill term is priced against."""
        return self._prefill_attention

    @prefill_attention.setter
    def prefill_attention(self, mode: str) -> None:
        if mode not in _PREFILL_ATTENTION_MODES:
            raise ValueError(
                f"Unknown prefill_attention {mode!r}. "
                f"Known: {', '.join(sorted(_PREFILL_ATTENTION_MODES))}."
            )
        self._prefill_attention = mode

    def prefill_attention_feature(self, workload: RolloutWorkload) -> float:
        """
        Return the quantity the prefill-attention coefficient multiplies.

        `mean_extent` returns `sum_l2`, the sum of squared extents every fitted
        artifact was regressed against. `chunk_work` returns twice the causal chunk work, which equals
        `sum_l2` when no key is cached, so the two agree on prefix-free data. A
        workload that did not separate chunks from extents also returns `sum_l2`.
        """
        if self._prefill_attention == "mean_extent" or workload.prefill_work <= 0:
            return workload.sum_l2
        return 2.0 * workload.prefill_work

    @abstractmethod
    def predict(self, workload: RolloutWorkload):
        """Predict strictly positive wall-clock latency in seconds."""

    def step_time(
        self,
        n_tokens,
        t2,
        ctxsum,
        n_reqs=0,
        prefill_ctx=0.0,
        prefill_work=0.0,
        prefill_reqs=0,
    ):
        """Adapt the simulator's compact step arguments to `RolloutWorkload`."""
        return self.predict(
            RolloutWorkload.from_step(
                n_tokens,
                t2,
                ctxsum,
                n_reqs,
                prefill_ctx,
                prefill_work,
                prefill_reqs,
            )
        )

    def saturated(self, n_tokens, t2, ctxsum, n_reqs=0) -> bool:
        """Return whether the workload is above a fitted low-load floor."""
        return False


class AggregateCostModel(RolloutCostModel):
    """Engines pass aggregate scalars to step_time and may skip whole decode segments."""

    @abstractmethod
    def decode_coeffs(self, n_d: int, ctxsum) -> tuple:
        """Return floor, intercept, and slope for a pure-decode segment."""

    def decode_segment_time(self, n_d: int, ctxsum: float, k: int) -> float:
        """Return the wall-clock seconds of k decode steps over a fixed batch."""
        floor, alpha, beta = self.decode_coeffs(n_d, ctxsum)
        return advance.elapsed(floor, alpha, beta, k)

    def decode_steps_within(self, n_d: int, ctxsum: float, budget: float) -> int:
        """Return the largest step count whose segment time fits inside `budget`."""
        floor, alpha, beta = self.decode_coeffs(n_d, ctxsum)
        return advance.steps_within(floor, alpha, beta, budget)

    def decode_saturated_steps(self, n_d: int, ctxsum: float, k: int) -> int:
        """Return how many of k steps run above the low-load floor."""
        floor, alpha, beta = self.decode_coeffs(n_d, ctxsum)
        return k - advance.crossing_step(floor, alpha, beta, k_cap=k)


# (request id, computed tokens, prompt boundary, query tokens), in scheduler order.
ScheduledRequest: TypeAlias = tuple[int, int, int, int]
History = TypeVar("History")


class ScheduledCostModel(RolloutCostModel, Generic[History]):
    """Price one discrete iteration from its request rows and an instance-local history."""

    @abstractmethod
    def new_step_history(self, tp: int) -> History:
        """Create independent non-null state for one engine with the given deployment."""

    @abstractmethod
    def scheduled_time(self, requests: Sequence[ScheduledRequest], history: History) -> tuple[float, History]:
        """Return seconds and successor state without modifying the input, even on failure.

        An empty schedule costs zero. Only an executed iteration installs the
        successor. Lookahead and counterfactual prices discard it.
        """

    def cpp_step_pricer(self) -> Callable[[Sequence[ScheduledRequest], History], tuple[float, History]]:
        """Bind the same quote contract once for a fleet of C++ instances."""
        return self.scheduled_time
