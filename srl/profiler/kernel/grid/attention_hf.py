"""
Enumerate the HF attention shapes to measure, both layouts and both directions.

The KV head derivation is the one piece of arithmetic here that is not a plain cross product:

    num_kv_heads = max(num_heads * total_kv_heads // total_heads, 1)

The sweep declares query head counts, and a GQA model's KV heads must be sharded in the same
ratio or the measured slice is one no query can reach. The `max(..., 1)` floor matters at the
small end: Qwen3-8B has 32 query heads to 8 KV heads, so a 2-head point integer-divides to 0.

A `thd` point is one packed row, so it is enumerated once per `(num_heads, seq_len)` at batch size
1 rather than once per configured batch size. Points are ordered layout-major, then head-major,
then batch-major, then sequence-major.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...schema import ModelDescriptor, ProfileValidationError
from ..sweep.attention_hf import HfAttentionSweep
from ..utils.model_dims import model_head_dim


@dataclass(frozen=True)
class HfAttentionPoint:
    """One HF attention shape to measure, forward and backward against the same tensors."""

    layout: str
    num_heads: int
    num_kv_heads: int
    head_dim: int
    batch_size: int
    seq_len: int


def hf_attention_points(
    model: ModelDescriptor,
    sweep: HfAttentionSweep,
) -> tuple[HfAttentionPoint, ...]:
    """
    Enumerate every `(layout, num_heads, batch_size, seq_len)` point with its derived KV heads.

    Args:
        model (ModelDescriptor): Architecture read for `head_dim` and the full head counts
            the GQA ratio is derived from.
        sweep (HfAttentionSweep): Layouts, query head counts, batch sizes and sequence lengths.

    Returns:
        tuple[HfAttentionPoint, ...]: Points in layout-major, head-major, batch-major,
            sequence-major order. `thd` points carry `batch_size=1`.

    Raises:
        ProfileValidationError: If the architecture is missing `num_attention_heads`.
    """
    if model.num_attention_heads is None:
        raise ProfileValidationError("Model is missing num_attention_heads.")
    head_dim = model_head_dim(model)
    total_heads = int(model.num_attention_heads)
    total_kv_heads = int(model.num_query_groups or total_heads)

    points: list[HfAttentionPoint] = []
    for layout in sweep.layouts:
        batch_sizes = (1,) if layout == "thd" else sweep.batch_sizes
        for num_heads in sweep.num_heads:
            num_kv_heads = max(num_heads * total_kv_heads // total_heads, 1)
            for batch_size in batch_sizes:
                for seq_len in sweep.seq_lens:
                    points.append(
                        HfAttentionPoint(
                            layout=layout,
                            num_heads=num_heads,
                            num_kv_heads=num_kv_heads,
                            head_dim=head_dim,
                            batch_size=int(batch_size),
                            seq_len=int(seq_len),
                        )
                    )
    return tuple(points)
