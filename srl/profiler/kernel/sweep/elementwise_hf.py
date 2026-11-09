"""Element counts to measure every HF elementwise kernel at."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..utils.validators import positive_int_tuple


@dataclass(frozen=True)
class HfElementwiseSweep:
    """Element counts of one operand to measure every HF elementwise kind at."""

    n_elements: tuple[int, ...]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> HfElementwiseSweep:
        """
        Parse the `elementwise_hf:` subtree of a kernel profile config.

        Args:
            value (dict[str, Any]): The `elementwise_hf:` block.

        Returns:
            HfElementwiseSweep: The parsed grid.

        Raises:
            ProfileValidationError: If `n_elements` is empty or holds a non-positive entry.
        """
        return cls(
            n_elements=positive_int_tuple(value["n_elements"], field="elementwise_hf.n_elements")
        )
