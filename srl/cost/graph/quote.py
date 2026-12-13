"""The three measurement axes a kernel price depends on, and the quote that binds them.

A measured latency is not a function of shape alone. The experiments that forced this
refactor showed three independent axes that each move the price of the same physical
call, so a quote carries all three rather than folding them into an opaque
implementation string:

- `ReplayMode`: whether the call is captured into a CUDA graph and replayed, which
  decides whether the host dispatch cost is paid. The eager all-reduce table priced
  the host gap between launches; the `vllm_graph` table priced the replay.
- `TimingWindow`: which region of the device timeline the latency covers. A kernel
  union excludes the gaps a back-to-back loop inserts between kernels; a span includes
  them.
- `OperandSet`: which distinct operands the step touches. A GEMM that re-reads one
  weight hits L2 every call; one that cycles through 24 weights reads every one from
  DRAM. Shape alone cannot tell the two apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ReplayMode(Enum):
    """How the engine executes the priced region."""

    NONE = "none"
    FULL = "full"
    PIECEWISE = "piecewise"


class TimingWindow(Enum):
    """Which region of the device timeline the latency covers."""

    KERNEL_UNION = "kernel_union"
    SPAN = "span"
    HOST_SYNC = "host_sync"


class QuoteSource(Enum):
    """Where a latency number came from."""

    MEASURED = "measured"
    INTERPOLATED = "interpolated"
    EXTRAPOLATED = "extrapolated"


class UnpricedError(LookupError):
    """No price exists for a query, so the node is scheduled unpriced and reported."""


class QuoteMethod(Enum):
    """Whether the table distinguished the operand-reuse axis.

    The single-axis tables repeat one weight every call, so the weight stays in cache. A real
    step cycles through one weight per layer. When no reuse-specific table exists, the price
    is the single-axis one and this records that it understates the reuse.
    """

    ROTATED = "rotated"
    SINGLE = "single"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class OperandSet:
    """The distinct operands a step touches, which decides cache reuse.

    Args:
        identity (str): The operand family this step reads or writes, such as a
            weight tensor or a recurrent-state slot.
        distinct (int): The number of distinct tensors or slots the step cycles
            through, which is what the cache actually sees.
    """

    identity: str
    distinct: int

    def __post_init__(self) -> None:
        if not self.identity:
            raise ValueError("Operand identity must be a non-empty string.")
        if self.distinct <= 0:
            raise ValueError(f"Operand distinct count must be positive, got {self.distinct!r}.")


@dataclass(frozen=True)
class PricingAxes:
    """The three measurement axes a price is selected under.

    Each axis is optional: a single-axis table does not distinguish the axis, so a request that
    leaves one unset falls back to whatever that table holds. A caller that sets an axis is
    asking for a price measured under that condition.

    Args:
        replay (ReplayMode | None): How the engine executes the region.
        window (TimingWindow | None): Which region of the timeline the latency covers.
        operands (OperandSet | None): The distinct operands the region touches.
    """

    replay: ReplayMode | None = None
    window: TimingWindow | None = None
    operands: OperandSet | None = None


@dataclass(frozen=True)
class CostQuote:
    """One physical execution region's price with its three measurement axes.

    The axes are optional: a quote resolved from a single-axis table leaves the axes it did not
    distinguish as `None`, so a consumer can tell a three-axis measurement apart from a fallback.

    Args:
        replay (ReplayMode | None): How the engine executes the region.
        window (TimingWindow | None): Which region of the timeline the latency covers.
        operands (OperandSet | None): The distinct operands the region touches.
        latency_s (float): The resolved per-call latency in seconds.
        hardware (str): The GPU the latency was measured or interpolated for.
        table_version (str): The kernel table revision the latency came from.
        source (QuoteSource): Measured, interpolated or extrapolated.
        covered_ops (tuple[str, ...]): The logical operators this price covers,
            kept so a fused kernel still reports every logical source.
        unattributed_s (float): Observed time not attributable to any covered op.
        method (QuoteMethod): Whether the table distinguished the operand-reuse axis. A
            single-axis fallback for a rotated operand set is not a reuse price, and a
            diagnosis must be able to see that.
        covers_kernels (int): How many physical kernels the measurement spanned. A price
            measured across a launch loop covers one kernel. A single measured call that the
            backend split covers two.
    """

    replay: ReplayMode | None
    window: TimingWindow | None
    operands: OperandSet | None
    latency_s: float
    hardware: str
    table_version: str
    source: QuoteSource
    covered_ops: tuple[str, ...]
    unattributed_s: float = 0.0
    method: QuoteMethod = QuoteMethod.UNKNOWN
    covers_kernels: int = 1

    def __post_init__(self) -> None:
        if self.latency_s < 0.0:
            raise ValueError(f"Cost quote latency must be non-negative, got {self.latency_s!r}.")
        if not self.hardware:
            raise ValueError("Cost quote hardware must be a non-empty string.")
        if not self.table_version:
            raise ValueError("Cost quote table version must be a non-empty string.")
        if self.unattributed_s < 0.0:
            raise ValueError(f"Cost quote unattributed time must be non-negative, got {self.unattributed_s!r}.")

    @property
    def reuse_matched(self) -> bool:
        """Return whether the price reflects the operands the step actually touched.

        A price from a single-axis table for an operand set of one is matched. The same price
        for a set of many is a lower bound, because the table re-read one weight.
        """
        if self.operands is None or self.method is QuoteMethod.UNKNOWN:
            return True
        return self.method is QuoteMethod.ROTATED or self.operands.distinct == 1
