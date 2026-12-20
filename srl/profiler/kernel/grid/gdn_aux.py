"""Per-rank dimensions and sweep points for the gated-delta-net layer's auxiliary kernels.

Lives in `grid/` rather than beside the measurement loop so the dimension arithmetic stays in
the torch-free layer, which `tests/test_kernel_package_imports.py` gates per module, and so the
sweep and the runner read one geometry.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...schema import ModelDescriptor
from ..sweep.gdn_aux import GdnAuxSweep
from .gdn import gdn_conv_width, gdn_head_counts


@dataclass(frozen=True)
class GdnAuxDims:
    """The per-rank dimensions the three auxiliary kernels are sized from."""

    num_key_heads: int
    num_value_heads: int
    head_dim: int
    conv_width: int

    @property
    def conv_dim(self) -> int:
        """Return the channel count of the packed `[q, k, v]` convolution input."""
        return (
            2 * self.num_key_heads * self.head_dim + self.num_value_heads * self.head_dim
        )


@dataclass(frozen=True)
class GdnConvPoint:
    """One causal convolution update to measure."""

    batch_size: int


@dataclass(frozen=True)
class GdnNormPoint:
    """One gated RMS normalisation call to measure."""

    num_tokens: int


@dataclass(frozen=True)
class GdnStatePoint:
    """One prefill state preparation to measure."""

    num_requests: int


def gdn_aux_dims(model: ModelDescriptor, *, tensor_parallel: int = 1) -> GdnAuxDims:
    """
    Read this rank's GDN head geometry and convolution width.

    Args:
        model (ModelDescriptor): Architecture read from the checkpoint.
        tensor_parallel (int): Ranks the layer is sharded across.

    Returns:
        GdnAuxDims: Key heads, value heads, head dimension and convolution width.

    Raises:
        ProfileValidationError: If the architecture lacks the GDN fields or a head count is
            not divisible by `tensor_parallel`.
    """
    num_key_heads, num_value_heads, head_dim = gdn_head_counts(
        model, tensor_parallel=tensor_parallel
    )
    return GdnAuxDims(
        num_key_heads=num_key_heads,
        num_value_heads=num_value_heads,
        head_dim=head_dim,
        conv_width=gdn_conv_width(model),
    )


def gdn_conv_points(sweep: GdnAuxSweep) -> tuple[GdnConvPoint, ...]:
    """Return one point per decode batch size in the sweep."""
    return tuple(GdnConvPoint(batch_size=int(value)) for value in sweep.batch_sizes)


def gdn_norm_points(sweep: GdnAuxSweep) -> tuple[GdnNormPoint, ...]:
    """Return one point per token total in the sweep."""
    return tuple(GdnNormPoint(num_tokens=int(value)) for value in sweep.token_counts)


def gdn_state_points(sweep: GdnAuxSweep) -> tuple[GdnStatePoint, ...]:
    """Return one point per prefilling request count in the sweep."""
    return tuple(GdnStatePoint(num_requests=int(value)) for value in sweep.num_requests)
