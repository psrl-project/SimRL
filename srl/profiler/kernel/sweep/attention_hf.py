"""Batch sizes, sequence lengths and head counts to measure HF attention at."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...schema import ProfileValidationError
from ..utils.validators import positive_int_tuple


def _validate_layouts(layouts: Any) -> None:
    """Raise unless `layouts` is a non-empty sequence of known layout names."""
    from ....cost.kernel.ops.attention_hf import HF_ATTENTION_LAYOUTS

    known = ", ".join(HF_ATTENTION_LAYOUTS)
    if not isinstance(layouts, (list, tuple)) or not layouts:
        raise ProfileValidationError(
            f"attention_hf.layouts must be a non-empty list drawn from: {known}."
        )
    unknown = sorted(set(layouts) - set(HF_ATTENTION_LAYOUTS))
    if unknown:
        raise ProfileValidationError(
            f"attention_hf.layouts holds unknown values {unknown}. Known layouts: {known}."
        )


@dataclass(frozen=True)
class HfAttentionSweep:
    """Batch sizes, sequence lengths and head counts to measure HF attention at, both directions.

    `batch_sizes` applies to `bshd` only. A `thd` point is one sequence from a `cu_seqlens`
    pack, so it is measured at batch size 1 with `seq_lens` as that sequence's length and the
    configured batches do not multiply it.
    """

    batch_sizes: tuple[int, ...]
    seq_lens: tuple[int, ...]
    num_heads: tuple[int, ...]
    layouts: tuple[str, ...] = ("bshd", "thd")

    def __post_init__(self) -> None:
        _validate_layouts(self.layouts)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> HfAttentionSweep:
        """
        Parse the `attention_hf:` subtree of a kernel profile config.

        Args:
            value (dict[str, Any]): The `attention_hf:` block.

        Returns:
            HfAttentionSweep: The parsed grid.

        Raises:
            ProfileValidationError: If an integer list is empty or holds a non-positive entry,
                or if `layouts` is empty or names a layout `flash_attn` has no entry point for.
        """
        layouts = value.get("layouts", ("bshd", "thd"))
        _validate_layouts(layouts)
        return cls(
            batch_sizes=positive_int_tuple(value["batch_sizes"], field="attention_hf.batch_sizes"),
            seq_lens=positive_int_tuple(value["seq_lens"], field="attention_hf.seq_lens"),
            num_heads=positive_int_tuple(value["num_heads"], field="attention_hf.num_heads"),
            layouts=tuple(str(item) for item in layouts),
        )
