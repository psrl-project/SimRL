"""Packed token counts and implementations to measure the HF gated-delta-net layer at."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...schema import ProfileValidationError
from ..utils.validators import positive_int_tuple


def _validate_impls(gdn_impls: Any) -> None:
    """Raise unless `gdn_impls` is a non-empty sequence of known implementation names."""
    from ....cost.kernel.ops.gdn_training import GDN_TRAINING_IMPLS

    known = ", ".join(GDN_TRAINING_IMPLS)
    if not isinstance(gdn_impls, (list, tuple)) or not gdn_impls:
        raise ProfileValidationError(
            f"gdn_training.gdn_impls must be a non-empty list drawn from: {known}."
        )
    unknown = sorted(set(gdn_impls) - set(GDN_TRAINING_IMPLS))
    if unknown:
        raise ProfileValidationError(
            f"gdn_training.gdn_impls holds unknown values {unknown}. Known implementations: {known}."
        )


@dataclass(frozen=True)
class GdnTrainingSweep:
    """Packed token counts and implementations to measure the HF GDN layer at, both directions.

    One axis, as for the rollout GDN sweep: a packed sequence is one row behind `cu_seqlens`,
    so there is no batch dimension and the cost is linear in the token total.
    """

    total_tokens: tuple[int, ...]
    gdn_impls: tuple[str, ...] = ("fla", "eager")

    def __post_init__(self) -> None:
        _validate_impls(self.gdn_impls)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> GdnTrainingSweep:
        """
        Parse the `gdn_training:` subtree of a kernel profile config.

        Args:
            value (dict[str, Any]): The `gdn_training:` block.

        Returns:
            GdnTrainingSweep: The parsed grid.

        Raises:
            ProfileValidationError: If `total_tokens` is empty or holds a non-positive entry,
                or if `gdn_impls` is empty or names an implementation with no kernel here.
        """
        gdn_impls = value.get("gdn_impls", ("fla", "eager"))
        _validate_impls(gdn_impls)
        return cls(
            total_tokens=positive_int_tuple(value["total_tokens"], field="gdn_training.total_tokens"),
            gdn_impls=tuple(str(item) for item in gdn_impls),
        )
