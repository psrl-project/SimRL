"""What a prefix-cache lookup returns for a hybrid attention/linear model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .block import KvBlock


@dataclass(frozen=True)
class PrefixHit:
    """Attention blocks `[0, k)`, the state snapshot at block `k-1`, `k*B` tokens
    the request may resume from, and how far the attention group reached alone."""

    attention_blocks: tuple["KvBlock", ...] = ()
    state_block: "KvBlock | None" = None
    tokens: int = 0
    attention_tokens: int = 0
    """Tokens the attention group alone could serve, before the state group
    truncated the hit. vLLM's `longest_hit_length`: the scheduler pins a chunk
    stop here so the state at that position gets cached for later requests
    (`vllm/v1/core/kv_cache_manager.py:268`). Equals `tokens` when the two groups
    agree, and may be non-zero while `tokens` is 0.
    """

    # The state snapshot this hit would have taken was published earlier in the
    # same scheduler step, so vLLM refuses to schedule the request at all
    # (`vllm/v1/core/single_type_kv_cache_manager.py:1430`). It still reports
    # what the scan matched, because vLLM counts the hit in `get_computed_blocks`
    # before `allocate_slots` can refuse it (`vllm/v1/core/kv_cache_manager.py:273`).
    # `state_block` stays None, and `allocate` rejects such a hit outright.
    deferred: bool = False


EMPTY_HIT = PrefixHit()
