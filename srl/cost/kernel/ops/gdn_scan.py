"""
Megatron's gated-delta-net core: the causal convolution plus fla's chunked delta rule.

The Megatron layer runs projection GEMMs, then this core, then a gated norm and the output
projection. The projections and the norm are priced by the `gemm` and `elementwise` tables; this
family prices the core itself, which is what the layer's `causal_conv1d_fn` and
`chunk_gated_delta_rule` calls launch. The calibration deliberately excludes these kernels from
its unnamed population, so the two halves cannot double-count them.

The rollout `gdn_context` table is a *different* kernel: vLLM's fused scan replayed from a
captured graph. Timing Megatron from it under-prices the core by about 30% because fla's chunked
implementation and vLLM's fused one are not the same code.

`gdn_scan` has its own `fla` backend directory and floors. The one axis is `total_tokens`: the
cells this prices are one sequence per rank, so there is no batch axis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..hardware import GpuSpec
from ..sol import SolComponents, gdn_context_sol
from .base import register_op

# The implementations this family covers: fla's chunked scan is what Megatron dispatches.
GDN_SCAN_BACKENDS: tuple[str, ...] = ("fla",)

_SLICE_COLUMNS = (
    "num_key_heads",
    "num_value_heads",
    "head_dim",
    "attn_dtype",
    "chunk_size",
)
_AXIS_COLUMNS = ("total_tokens",)

# The backward recomputes the recurrence and writes a gradient per input, so it does more than
# one forward pass. Declared rather than derived; the fitted utility absorbs the remainder, as
# for `gdn_training` and `attention_hf`.
_BACKWARD_FLOP_MULTIPLIER = 2.5


def _gdn_scan_sol(
    spec: GpuSpec,
    *,
    slice_key: tuple[Any, ...],
    total_tokens: int,
    flop_multiplier: float,
    floor_s: float,
) -> SolComponents:
    """Return the linear-in-tokens roofline of one conv + scan call, scaled by direction."""
    num_key_heads, num_value_heads, head_dim, attn_dtype, chunk_size = slice_key
    base = gdn_context_sol(
        spec,
        total_tokens=total_tokens,
        num_key_heads=int(num_key_heads),
        num_value_heads=int(num_value_heads),
        head_dim=int(head_dim),
        attn_dtype=str(attn_dtype),
        chunk_size=int(chunk_size),
    )
    return SolComponents(
        math_s=flop_multiplier * base.math_s,
        memory_s=flop_multiplier * base.memory_s,
        floor_s=floor_s,
    )


@dataclass(frozen=True)
class _GdnScanOp:
    """Shared table shape and sweep for the two directions of the Megatron GDN core."""

    family = "gdn_scan"
    slice_columns = _SLICE_COLUMNS
    axis_columns = _AXIS_COLUMNS
    fits_floor = True
    # Training runs no CUDA graphs, so every launch cost is on the critical path.
    graph_replayed = False
    # Kernel device time, not wall: the consumer also pays a measured dispatch-idle term, and
    # an event-bracketed composite call would charge the same inter-launch gaps twice.
    device_timed = True

    @property
    def flop_multiplier(self) -> float:
        """Return this direction's work relative to one forward pass."""
        raise NotImplementedError

    def sol(
        self,
        spec: GpuSpec,
        *,
        slice_key: tuple[Any, ...],
        coords: tuple[float, ...],
        floor_s: float = 0.0,
    ) -> SolComponents:
        """Return the roofline of one conv + scan call in this direction."""
        return _gdn_scan_sol(
            spec,
            slice_key=slice_key,
            total_tokens=int(coords[0]),
            flop_multiplier=self.flop_multiplier,
            floor_s=floor_s,
        )

    def parse_sweep(self, value: dict[str, Any]) -> Any:
        """Parse the `gdn_scan:` sweep subtree."""
        # Imported lazily: the cost path prices kernels from parquet and must not load the
        # profiler package to do it.
        from ....profiler.kernel.sweep.gdn_scan import GdnScanSweep

        return GdnScanSweep.from_dict(value)

    def measure(self, model: Any, config: Any, *, writer_factory: Any) -> tuple[Any, ...]:
        """Time both directions in one sweep and write both tables."""
        from ....profiler.kernel.runner.gdn_scan import GdnScanRunner

        return GdnScanRunner(model, config).run(writer_factory=writer_factory)

    def table_columns(self) -> tuple[str, ...]:
        """Return this op's non-provenance table columns, latency last."""
        return self.slice_columns + self.axis_columns + ("latency_s",)


@dataclass(frozen=True)
class GdnScanForwardOp(_GdnScanOp):
    """One Megatron GDN core forward."""

    name = "gdn_scan_forward"

    @property
    def flop_multiplier(self) -> float:
        """Return 1.0: this is the reference direction."""
        return 1.0


@dataclass(frozen=True)
class GdnScanBackwardOp(_GdnScanOp):
    """The backward of the same core, isolated from the forward by subtraction."""

    name = "gdn_scan_backward"

    @property
    def flop_multiplier(self) -> float:
        """Return the backward's work relative to the forward."""
        return _BACKWARD_FLOP_MULTIPLIER


GDN_SCAN_FORWARD_OP = GdnScanForwardOp()
GDN_SCAN_BACKWARD_OP = GdnScanBackwardOp()
register_op(GDN_SCAN_FORWARD_OP)
register_op(GDN_SCAN_BACKWARD_OP)
