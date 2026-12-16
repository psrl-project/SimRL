"""
Enumerate the HF gated-delta-net shapes to measure, one per packed token count and implementation.

The layer runs on a rank's full heads, so the head counts come from the checkpoint with no
tensor-parallel split. Points are ordered implementation-major, then token-major, because the
runner pins an implementation once and walks every token count under it.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...schema import ModelDescriptor
from ..sweep.gdn_training import GdnTrainingSweep
from .gdn import gdn_head_counts


@dataclass(frozen=True)
class GdnTrainingPoint:
    """One HF GDN shape to measure, forward and backward against the same tensors."""

    num_key_heads: int
    num_value_heads: int
    head_dim: int
    total_tokens: int
    gdn_impl: str


def gdn_training_points(
    model: ModelDescriptor,
    sweep: GdnTrainingSweep,
) -> tuple[GdnTrainingPoint, ...]:
    """
    Enumerate every `(gdn_impl, total_tokens)` point with the model's GDN heads.

    Args:
        model (ModelDescriptor): Architecture read for the GDN key heads, value heads and head
            dimension.
        sweep (GdnTrainingSweep): Packed token counts and implementations.

    Returns:
        tuple[GdnTrainingPoint, ...]: Points in implementation-major, token-major order.

    Raises:
        ProfileValidationError: If the architecture lacks the GDN fields.
    """
    num_key_heads, num_value_heads, head_dim = gdn_head_counts(model, tensor_parallel=1)
    return tuple(
        GdnTrainingPoint(
            num_key_heads=num_key_heads,
            num_value_heads=num_value_heads,
            head_dim=head_dim,
            total_tokens=int(total_tokens),
            gdn_impl=gdn_impl,
        )
        for gdn_impl in sweep.gdn_impls
        for total_tokens in sweep.total_tokens
    )
