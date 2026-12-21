"""What a prefix-cache lookup returns for a hybrid attention/linear model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .block import KvBlock


@dataclass(frozen=True)
class PrefixHit:
    """Attention blocks `[0, k)`, the state snapshot at block `k-1`, and `k*B` tokens."""

    attention_blocks: tuple["KvBlock", ...] = ()
    state_block: "KvBlock | None" = None
    tokens: int = 0


EMPTY_HIT = PrefixHit()
