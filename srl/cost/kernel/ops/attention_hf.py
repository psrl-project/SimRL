"""
HF attention: the `flash_attn` kernels HuggingFace `flash_attention_2` runs, both directions.

An FSDP model built on `transformers` calls `flash_attn_func` for a BSHD batch and
`flash_attn_varlen_func` for a THD pack. Those are different entry points than the
Transformer Engine `DotProductAttention` that `attention_training` measures, so this is its
own family with its own `hf` backend directory and floors.

`layout` is a slice column because the two entry points are different kernels, and `batch_size`
is an axis because a BSHD batch is a real dimension. A THD row is one sequence from a
`cu_seqlens` pack, so it is measured at `batch_size == 1` with `seq_len` that sequence's
length. A multi-sequence pack is priced per sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..hardware import GpuSpec, dtype_bytes
from ..sol import SolComponents
from .base import register_op

# `bshd` is `flash_attn_func`, `thd` is `flash_attn_varlen_func`.
HF_ATTENTION_LAYOUTS: tuple[str, ...] = ("bshd", "thd")

_SLICE_COLUMNS = (
    "num_key_value_heads",
    "head_dim",
    "attn_dtype",
    "layout",
)
_AXIS_COLUMNS = ("num_heads", "batch_size", "seq_len")

# Backward computes dQ, dK and dV against the forward's single output and recomputes the
# probability matrix instead of storing it. Declared rather than derived, and the fitted
# utility absorbs the remainder, as it does for `attention_training`.
_BACKWARD_FLOP_MULTIPLIER = 2.5


def _unpack(slice_key: tuple[Any, ...]) -> dict[str, Any]:
    """Return the slice fields both directions share."""
    num_kv_heads, head_dim, attn_dtype, layout = slice_key
    if layout not in HF_ATTENTION_LAYOUTS:
        known = ", ".join(HF_ATTENTION_LAYOUTS)
        raise ValueError(f"Unknown HF attention layout {layout!r}. Known layouts: {known}.")
    return dict(num_kv_heads=int(num_kv_heads), head_dim=int(head_dim), attn_dtype=str(attn_dtype))


def _hf_attention_sol(
    spec: GpuSpec,
    *,
    num_heads: int,
    batch_size: int,
    seq_len: int,
    num_kv_heads: int,
    head_dim: int,
    attn_dtype: str,
    flop_multiplier: float,
    floor_s: float,
) -> SolComponents:
    """Return the causal roofline of one HF attention call.

    `total_tokens` is every query row in the call. The attended span is per sequence, because
    attention never crosses a batch row or a `cu_seqlens` boundary, so the FLOPs are linear in
    `batch_size` and quadratic in `seq_len`. A THD query is one sequence of `seq_len` tokens.
    """
    if min(num_heads, batch_size, seq_len, num_kv_heads, head_dim) <= 0:
        raise ValueError(
            f"HF attention needs positive dimensions, got num_heads={num_heads!r}, "
            f"batch_size={batch_size!r}, seq_len={seq_len!r}, num_kv_heads={num_kv_heads!r}, "
            f"head_dim={head_dim!r}."
        )
    total_tokens = batch_size * seq_len
    attended = seq_len * 0.5
    # QK^T and PV, each 2 * h * rows * attended * d FLOP, times the direction's multiplier.
    math_s = (
        flop_multiplier
        * 2.0
        * (2.0 * num_heads * total_tokens * attended * head_dim)
        / spec.flops_for(attn_dtype)
    )
    element_bytes = dtype_bytes(attn_dtype)
    query_and_output = 2 * element_bytes * total_tokens * num_heads * head_dim
    key_and_value = 2 * element_bytes * total_tokens * num_kv_heads * head_dim
    memory_s = flop_multiplier * (query_and_output + key_and_value) / (
        spec.memory_bandwidth_bytes_per_s
    )
    return SolComponents(math_s=math_s, memory_s=memory_s, floor_s=floor_s)


@dataclass(frozen=True)
class _HfAttentionOp:
    """Shared table shape and sweep for the two directions of HF attention.

    `sol()` lives on the base so the forward and backward differ only in their FLOP
    multiplier and cannot drift in how they bind onto the roofline.
    """

    family = "attention_hf"
    slice_columns = _SLICE_COLUMNS
    axis_columns = _AXIS_COLUMNS
    fits_floor = True
    # HF training runs no CUDA graphs, so every launch cost here is on the critical path.
    graph_replayed = False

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
        Return the roofline of one HF attention call in this direction.

        Args:
            spec (GpuSpec): Hardware the roofline is evaluated against.
            slice_key (tuple[Any, ...]): `(num_key_value_heads, head_dim, attn_dtype, layout)`.
            coords (tuple[float, ...]): `(num_heads, batch_size, seq_len)`.
            floor_s (float): Fitted dispatch floor in seconds, applied inside the `max`.

        Returns:
            SolComponents: Compute, memory, and dispatch-floor components in seconds.

        Raises:
            ValueError: If any dimension is not positive or the layout is unknown.
        """
        return _hf_attention_sol(
            spec,
            num_heads=int(coords[0]),
            batch_size=int(coords[1]),
            seq_len=int(coords[2]),
            flop_multiplier=self.flop_multiplier,
            floor_s=floor_s,
            **_unpack(slice_key),
        )

    def parse_sweep(self, value: dict[str, Any]) -> Any:
        """Parse the `attention_hf:` sweep subtree."""
        from ....profiler.kernel.sweep import HfAttentionSweep

        return HfAttentionSweep.from_dict(value)

    def measure(self, model: Any, config: Any, *, writer_factory: Any) -> tuple[Any, ...]:
        """Time both directions in one sweep and write both tables.

        One call for the family so both directions run against the same tensors and the same
        selected kernel.
        """
        from ....profiler.kernel.runner.attention_hf import HfAttentionRunner

        return HfAttentionRunner(model, config).run(writer_factory=writer_factory)

    def table_columns(self) -> tuple[str, ...]:
        """Return this op's non-provenance table columns, latency last."""
        return self.slice_columns + self.axis_columns + ("latency_s",)


@dataclass(frozen=True)
class HfAttentionForwardOp(_HfAttentionOp):
    """One HF attention forward, through `flash_attn_func` or `flash_attn_varlen_func`."""

    name = "hf_attention_forward"

    @property
    def flop_multiplier(self) -> float:
        """Return 1.0: this is the reference direction."""
        return 1.0


@dataclass(frozen=True)
class HfAttentionBackwardOp(_HfAttentionOp):
    """The backward of the same call, computing dQ, dK and dV."""

    name = "hf_attention_backward"

    @property
    def flop_multiplier(self) -> float:
        """Return the backward's work relative to the forward."""
        return _BACKWARD_FLOP_MULTIPLIER


HF_ATTENTION_FORWARD_OP = HfAttentionForwardOp()
HF_ATTENTION_BACKWARD_OP = HfAttentionBackwardOp()
register_op(HF_ATTENTION_FORWARD_OP)
register_op(HF_ATTENTION_BACKWARD_OP)
