"""
Enumerate the training attention shapes to measure, both directions and both layouts.

The KV head derivation is the one piece of arithmetic here that is not a plain cross product:

    num_kv_heads = max(num_heads * total_kv_heads // total_heads, 1)

The sweep declares query head counts, and a GQA model's KV heads must be sharded in the same
ratio or the measured slice is one no query can reach. `rank_head_counts` shards both by the
same `tensor_parallel` on the cost side, so a sweep that pinned `num_kv_heads` to the full
model value would write rows keyed on a head count that only exists at tp=1. The `max(..., 1)`
floor matters at the small end: Qwen3-8B has 32 query heads to 8 KV heads, so a 2-head sweep
point integer-divides to 0 KV heads, which TE rejects.

Points are ordered layout-major, then mask-major, then head-major, matching the order the
runner builds `DotProductAttention` instances in: one module per `(layout, mask_type,
num_heads)` triple, reused across every shape, because constructing it is the expensive part.

A BSHD batch is measured with `causal`: that is the mask Megatron's GPT path passes when the
dataset supplies no attention mask, which is the campaign's configuration.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...schema import ModelDescriptor, ProfileValidationError
from ..sweep.attention_training import TrainingAttentionSweep
from ..utils.model_dims import model_head_dim

BSHD_MASK_TYPE = "causal"


@dataclass(frozen=True)
class TrainingAttentionPoint:
    """One attention shape to measure, forward and backward against the same tensors."""

    layout: str
    mask_type: str
    num_heads: int
    num_kv_heads: int
    head_dim: int
    batch_size: int
    seq_len: int


def training_attention_points(
    model: ModelDescriptor,
    sweep: TrainingAttentionSweep,
) -> tuple[TrainingAttentionPoint, ...]:
    """
    Enumerate every `(layout, mask_type, num_heads, batch_size, seq_len)` point.

    Args:
        model (ModelDescriptor): Architecture read for `head_dim` and the full head counts
            the GQA ratio is derived from.
        sweep (TrainingAttentionSweep): Layouts, masks, head counts and shape grids.

    Returns:
        tuple[TrainingAttentionPoint, ...]: Points in layout-major, mask-major, head-major
            order, matching how the runner reuses one attention module per configuration.

    Raises:
        ProfileValidationError: If the architecture is missing `num_attention_heads`.
    """
    if model.num_attention_heads is None:
        raise ProfileValidationError("Model is missing num_attention_heads.")
    head_dim = model_head_dim(model)
    total_heads = int(model.num_attention_heads)
    total_kv_heads = int(model.num_query_groups or total_heads)

    points: list[TrainingAttentionPoint] = []
    for layout in sweep.layouts:
        if layout == "thd":
            shapes = [(1, int(tokens)) for tokens in sweep.total_tokens]
            masks = sweep.mask_types
        else:
            shapes = [
                (int(batch), int(seq_len))
                for batch in sweep.batch_sizes
                for seq_len in sweep.seq_lens
            ]
            masks = (BSHD_MASK_TYPE,)
        for mask_type in masks:
            for num_heads in sweep.num_heads:
                num_kv_heads = max(num_heads * total_kv_heads // total_heads, 1)
                for batch_size, seq_len in shapes:
                    points.append(
                        TrainingAttentionPoint(
                            layout=layout,
                            mask_type=mask_type,
                            num_heads=num_heads,
                            num_kv_heads=num_kv_heads,
                            head_dim=head_dim,
                            batch_size=batch_size,
                            seq_len=seq_len,
                        )
                    )
    return tuple(points)
