"""Grids to measure the gated-delta-net layer's auxiliary kernels at.

Three axes, one per op. The convolution update is swept over the decode batch because it runs
once per decoding request and its cost does not depend on history depth. The gated norm is
swept over the step's token total because it runs over every token of the packed batch. The
state preparation is swept over the prefilling request count because it gathers and writes
back one recurrent state per prefilling sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..utils.validators import positive_int_tuple


@dataclass(frozen=True)
class GdnAuxSweep:
    """Decode batch sizes, token totals and prefilling request counts for the GDN auxiliaries."""

    batch_sizes: tuple[int, ...]
    token_counts: tuple[int, ...]
    num_requests: tuple[int, ...]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> GdnAuxSweep:
        """
        Parse the `gdn_aux:` subtree of a kernel profile config.

        Args:
            value (dict[str, Any]): The `gdn_aux:` block.

        Returns:
            GdnAuxSweep: The parsed grid.

        Raises:
            ProfileValidationError: If any list is empty or holds a non-positive entry.
        """
        return cls(
            batch_sizes=positive_int_tuple(
                value["batch_sizes"], field="gdn_aux.batch_sizes"
            ),
            token_counts=positive_int_tuple(
                value["token_counts"], field="gdn_aux.token_counts"
            ),
            num_requests=positive_int_tuple(
                value["num_requests"], field="gdn_aux.num_requests"
            ),
        )
