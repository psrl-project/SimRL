"""Shapes to measure training attention at, in both layouts.

A THD microbatch is one packed row, so its axis is the pack length. A BSHD microbatch is a
padded `(batch, seq)` tensor, so its axis is the pair. The two layouts are separate kernels
(TE dispatches varlen attention for the first and a fixed-length call for the second), which
is why `layout` is a slice column and why the family measures both rather than pricing one
from the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...schema import ProfileValidationError
from ..utils.validators import positive_int_tuple


@dataclass(frozen=True)
class TrainingAttentionSweep:
    """Shapes to measure training attention at.

    Args:
        total_tokens: Pack lengths for THD, one query per segment.
        num_heads: Per-rank query head counts. The KV count is derived from the model's GQA
            ratio.
        mask_types: THD mask types. Transformer Engine requires a padding mask for a packed
            input, so plain `causal` is rejected.
        layouts: ``"thd"``, ``"bshd"`` or both.
        batch_sizes: BSHD batch sizes. Ignored for THD, which is always batch one.
        seq_lens: BSHD row lengths.

    Raises:
        ProfileValidationError: If a requested layout does not have a grid, or a THD mask
            type can never be measured.
    """

    total_tokens: tuple[int, ...]
    num_heads: tuple[int, ...]
    mask_types: tuple[str, ...] = ("padding_causal",)
    layouts: tuple[str, ...] = ("thd",)
    batch_sizes: tuple[int, ...] = (1,)
    seq_lens: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        from ....cost.kernel.ops.attention_training import (
            TRAINING_ATTENTION_LAYOUTS,
            TRAINING_MASK_TYPES,
        )

        unknown = sorted(set(self.mask_types) - set(TRAINING_MASK_TYPES))
        if unknown:
            known = ", ".join(TRAINING_MASK_TYPES)
            raise ProfileValidationError(
                f"attention_training.mask_types holds unknown values {unknown}. "
                f"Known types: {known}."
            )
        unknown = sorted(set(self.layouts) - set(TRAINING_ATTENTION_LAYOUTS))
        if unknown:
            known = ", ".join(TRAINING_ATTENTION_LAYOUTS)
            raise ProfileValidationError(
                f"attention_training.layouts holds unknown values {unknown}. Known: {known}."
            )
        if "thd" in self.layouts and any("padding" not in item for item in self.mask_types):
            raise ProfileValidationError(
                "A THD training attention call requires a padding mask; Transformer Engine "
                "rejects plain 'causal' for qkv_format='thd'."
            )
        if "bshd" in self.layouts and not self.seq_lens:
            raise ProfileValidationError(
                "attention_training.layouts includes 'bshd' but seq_lens is empty."
            )
        if "bshd" in self.layouts and not self.batch_sizes:
            raise ProfileValidationError(
                "attention_training.layouts includes 'bshd' but batch_sizes is empty."
            )

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> TrainingAttentionSweep:
        """
        Parse the `attention_training:` subtree of a kernel profile config.

        Args:
            value (dict[str, Any]): The `attention_training:` block.

        Returns:
            TrainingAttentionSweep: The parsed grid.

        Raises:
            ProfileValidationError: If a required list is empty or holds a non-positive
                entry, a mask type or layout is unknown, or a requested layout has no grid.
        """
        return cls(
            total_tokens=positive_int_tuple(
                value["total_tokens"], field="attention_training.total_tokens"
            ),
            num_heads=positive_int_tuple(
                value["num_heads"], field="attention_training.num_heads"
            ),
            mask_types=tuple(
                str(item) for item in value.get("mask_types", ("padding_causal",))
            ),
            layouts=tuple(str(item) for item in value.get("layouts", ("thd",))),
            batch_sizes=positive_int_tuple(
                value.get("batch_sizes", [1]), field="attention_training.batch_sizes"
            ),
            seq_lens=(
                positive_int_tuple(value["seq_lens"], field="attention_training.seq_lens")
                if value.get("seq_lens")
                else ()
            ),
        )
