"""Enumerate the Megatron gated-delta-net core's shapes, one per token count.

The layer runs on this rank's heads, so the counts come from the checkpoint divided by the
config's tensor-parallel degree, the same division `MegatronTrainingOps` applies on the query
side.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...schema import ModelDescriptor
from ..sweep.gdn_scan import GdnScanSweep
from .gdn import gdn_head_counts


@dataclass(frozen=True)
class GdnScanPoint:
    """One conv + scan shape to measure, forward and backward against the same tensors."""

    num_key_heads: int
    num_value_heads: int
    head_dim: int
    total_tokens: int


def gdn_scan_points(
    model: ModelDescriptor,
    sweep: GdnScanSweep,
    *,
    tensor_parallel: int = 1,
) -> tuple[GdnScanPoint, ...]:
    """
    Enumerate every token count with this rank's GDN head counts.

    Args:
        model (ModelDescriptor): Architecture read for the GDN key heads, value heads and head
            dimension.
        sweep (GdnScanSweep): Packed token counts.
        tensor_parallel (int): The config's tensor-parallel degree, which divides the heads.

    Returns:
        tuple[GdnScanPoint, ...]: Points in token-major order.

    Raises:
        ProfileValidationError: If the architecture lacks the GDN fields or a head count is
            not divisible by `tensor_parallel`.
    """
    num_key_heads, num_value_heads, head_dim = gdn_head_counts(
        model, tensor_parallel=tensor_parallel
    )
    return tuple(
        GdnScanPoint(
            num_key_heads=num_key_heads,
            num_value_heads=num_value_heads,
            head_dim=head_dim,
            total_tokens=int(total_tokens),
        )
        for total_tokens in sweep.total_tokens
    )
