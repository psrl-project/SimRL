"""
GDN training: the HuggingFace gated-delta-net layer, both directions, through `fla` or `eager`.

The FSDP path calls the `transformers` layer, which runs `fla`'s chunked delta rule when it is
installed and a pure torch fallback otherwise. That is a different kernel on a different host
path than the vLLM fused GDN `gdn_context` times from a captured graph, so this is its own
family with its own `hf` backend directory and floors.

`gdn_impl` is a slice column because `fla` and `eager` are different kernels that share axes.
The one axis is `total_tokens`: a packed sequence is one row, so there is no batch dimension.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..hardware import GpuSpec
from ..sol import SolComponents, gdn_context_sol
from .base import register_op

# `fla` is the chunked delta rule kernel, `eager` is the pure torch fallback.
GDN_TRAINING_IMPLS: tuple[str, ...] = ("fla", "eager")

_SLICE_COLUMNS = (
    "num_key_heads",
    "num_value_heads",
    "head_dim",
    "attn_dtype",
    "chunk_size",
    "gdn_impl",
)
_AXIS_COLUMNS = ("total_tokens",)

# Backward recomputes the chunked recurrence and produces a gradient per input, so it does more
# than one forward pass. Declared rather than derived, and the fitted utility absorbs the
# remainder, as it does for `attention_hf`.
_BACKWARD_FLOP_MULTIPLIER = 2.5


def _gdn_training_sol(
    spec: GpuSpec,
    *,
    slice_key: tuple[Any, ...],
    total_tokens: int,
    flop_multiplier: float,
    floor_s: float,
) -> SolComponents:
    """Return the linear-in-tokens roofline of one HF GDN call, scaled by the direction.

    The work is the same recurrence `gdn_context_sol` prices, so the forward reuses it as is.
    The implementation does not change the work, only how well the hardware executes it.
    """
    num_key_heads, num_value_heads, head_dim, attn_dtype, chunk_size, gdn_impl = slice_key
    if gdn_impl not in GDN_TRAINING_IMPLS:
        known = ", ".join(GDN_TRAINING_IMPLS)
        raise ValueError(f"Unknown GDN training implementation {gdn_impl!r}. Known implementations: {known}.")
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
class _GdnTrainingOp:
    """Shared table shape and sweep for the two directions of the HF GDN layer.

    `sol()` lives on the base so the forward and backward differ only in their FLOP
    multiplier and cannot drift in how they bind onto the roofline.
    """

    family = "gdn_training"
    slice_columns = _SLICE_COLUMNS
    axis_columns = _AXIS_COLUMNS
    fits_floor = True
    # HF training runs no CUDA graphs, so every launch cost here is on the critical path.
    graph_replayed = False
    # A layer pass runs for seconds at the deployment's token counts, so the mean over a
    # loop lets one thermal excursion move the row; take a per-call median instead.
    median_timed = True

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
        """
        Return the roofline of one HF GDN call in this direction.

        Args:
            spec (GpuSpec): Hardware the roofline is evaluated against.
            slice_key (tuple[Any, ...]): This op's `slice_columns` values.
            coords (tuple[float, ...]): `(total_tokens,)`.
            floor_s (float): Fitted dispatch floor in seconds, applied inside the `max`.

        Returns:
            SolComponents: Compute, memory, and dispatch-floor components in seconds.

        Raises:
            ValueError: If any dimension is not positive or the implementation is unknown.
        """
        return _gdn_training_sol(
            spec,
            slice_key=slice_key,
            total_tokens=int(coords[0]),
            flop_multiplier=self.flop_multiplier,
            floor_s=floor_s,
        )

    def parse_sweep(self, value: dict[str, Any]) -> Any:
        """Parse the `gdn_training:` sweep subtree."""
        # Imported lazily: the cost path prices kernels from parquet and must not load the
        # profiler package to do it.
        from ....profiler.kernel.sweep.gdn_training import GdnTrainingSweep

        return GdnTrainingSweep.from_dict(value)

    def measure(self, model: Any, config: Any, *, writer_factory: Any) -> tuple[Any, ...]:
        """Time both directions in one sweep and write both tables.

        One call for the family so both directions run against the same layer and the same
        pinned implementation.
        """
        from ....profiler.kernel.runner.gdn_training import GdnTrainingRunner

        return GdnTrainingRunner(model, config).run(writer_factory=writer_factory)

    def table_columns(self) -> tuple[str, ...]:
        """Return this op's non-provenance table columns, latency last."""
        return self.slice_columns + self.axis_columns + ("latency_s",)


@dataclass(frozen=True)
class GdnTrainingForwardOp(_GdnTrainingOp):
    """One HF GDN layer forward."""

    name = "gdn_training_forward"

    @property
    def flop_multiplier(self) -> float:
        """Return 1.0: this is the reference direction."""
        return 1.0


@dataclass(frozen=True)
class GdnTrainingBackwardOp(_GdnTrainingOp):
    """The backward of the same layer, isolated from the forward by subtraction."""

    name = "gdn_training_backward"

    @property
    def flop_multiplier(self) -> float:
        """Return the backward's work relative to the forward."""
        return _BACKWARD_FLOP_MULTIPLIER


GDN_TRAINING_FORWARD_OP = GdnTrainingForwardOp()
GDN_TRAINING_BACKWARD_OP = GdnTrainingBackwardOp()
register_op(GDN_TRAINING_FORWARD_OP)
register_op(GDN_TRAINING_BACKWARD_OP)
