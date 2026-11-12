"""Packed token counts to measure the Megatron gated-delta-net core at.

The core is the causal convolution plus fla's chunked delta rule, the part Megatron's
`GatedDeltaNet` runs after its projections. One axis: the layer sees a `(batch, sequence)` pair
and the cells this prices are one sequence, so the cost is linear in the token total.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...schema import ProfileValidationError
from ..utils.validators import positive_int_tuple


@dataclass(frozen=True)
class GdnScanSweep:
    """Packed token counts to measure the conv + scan core at, both directions."""

    total_tokens: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.total_tokens:
            raise ProfileValidationError("gdn_scan.total_tokens must not be empty.")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> GdnScanSweep:
        """
        Parse the `gdn_scan:` subtree of a kernel profile config.

        Args:
            value (dict[str, Any]): The `gdn_scan:` block.

        Returns:
            GdnScanSweep: The parsed grid.

        Raises:
            ProfileValidationError: If `total_tokens` is empty or holds a non-positive entry.
        """
        return cls(
            total_tokens=positive_int_tuple(
                value["total_tokens"], field="gdn_scan.total_tokens"
            )
        )
