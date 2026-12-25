"""Per-instance KV cache manager: the engine's view of the block pool.

Mirrors vLLM v1's `KVCacheManager`. `PythonRolloutInstance` talks to this and never to
`BlockPool` directly, so occupancy accounting and hit lookup stay in one place.

Every mutator takes a `recorder`, defaulting to `NULL_RECORDER` so that tests
and committed paths need not pass one. `BlockPool`'s equivalents require it:
the pool is internal and should never be called without a decision about
rollback, while this is the engine-facing surface.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..undo import NULL_RECORDER, Recorder
from .block import KvBlock
from .hit import EMPTY_HIT, PrefixHit
from .lineage import block_hashes
from .linear_state import LinearStateManager
from .pool import BlockPool

if TYPE_CHECKING:
    from ..request import Request


def _blocks_for(n_tokens: int, block_size: int) -> int:
    """Blocks needed to hold `n_tokens`, rounding up."""
    return (n_tokens + block_size - 1) // block_size


class KvCacheManager:
    """Allocation and prefix lookup for one engine instance.

    Args:
        num_blocks: Pool capacity.
        block_size: Tokens per block.
        enable_caching: When False no hash is recorded, so nothing hits.
        mamba_cache_mode: `"off"` for a pure-attention model, otherwise the
            linear-state group's lifecycle: `"none"` (one state block per
            request, no prefix reuse) or `"align"` (a snapshot per block
            boundary, so a hit needs attention and state both cached).

    Attributes:
        linear: The linear-state group, or None when `mamba_cache_mode` is `"off"`.
        queries: Blocks looked up since construction, counted per block to
            match vLLM's `vllm:prefix_cache_queries`.
        hits: Blocks found, matching `vllm:prefix_cache_hits`.

    Raises:
        ValueError: If `block_size` is not positive or `mamba_cache_mode` is
            not `"off"`, `"none"` or `"align"`.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int = 16,
        enable_caching: bool = True,
        mamba_cache_mode: str = "off",
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"Expected block_size > 0, got {block_size!r}.")
        if mamba_cache_mode not in ("off", "none", "align"):
            raise ValueError(
                f"Expected mamba_cache_mode 'off', 'none' or 'align', got {mamba_cache_mode!r}."
            )
        self.block_size = int(block_size)
        self.enable_caching = bool(enable_caching)
        self.mamba_cache_mode = mamba_cache_mode
        self.pool = BlockPool(num_blocks, enable_caching=enable_caching)
        self.linear = (
            None
            if mamba_cache_mode == "off"
            else LinearStateManager(self.pool, self.block_size, mamba_cache_mode, enable_caching)
        )
        self._held: dict[int, list[KvBlock]] = {}
        self._n_cached: dict[int, int] = {}
        self.queries = 0
        self.hits = 0

    def new_step_starts(self) -> None:
        """Open a scheduler step, as vLLM's `KVCacheManager.new_step_starts`.

        Snapshots hashed during the previous step become adoptable here, which
        is the only way a deferred hit ever clears.
        """
        if self.linear is not None:
            self.linear.new_step_starts()

    @property
    def num_used_blocks(self) -> int:
        return self.pool.num_used_blocks

    @property
    def num_free_blocks(self) -> int:
        return self.pool.num_free_blocks

    @property
    def usage(self) -> float:
        return self.pool.usage

    def blocks_held(self, req: "Request") -> int:
        """How many blocks this request currently holds, attention plus state."""
        state = self.linear.blocks_held(req) if self.linear is not None else 0
        return self._attention_held(req) + state

    def _attention_held(self, req: "Request") -> int:
        return len(self._held.get(req.rid, ()))

    def _hit_state_index(self, hit: PrefixHit) -> int | None:
        """Block index of the hit's state snapshot. `hit.tokens` is always `k * B`."""
        if hit.state_block is None:
            return None
        return hit.tokens // self.block_size - 1

    def preview_hit(self, req: "Request") -> PrefixHit:
        """The longest prefix every group can serve, as the cache holds it now.

        A read-only question about cache contents, answered by the pool alone.
        The scheduling rule that a state snapshot published in this same step
        cannot be resumed from yet belongs to `get_computed_blocks`, so a
        router or a forecast reading this sees the same answer whether or not
        a step is in flight.

        This peeks a hit without recording a query, so it must not move the
        counters that `vllm:prefix_cache_queries` is compared against.

        Args:
            req: The request being routed, estimated, or admitted.

        Returns:
            The hit, formed as `_lookup_hit` describes, never deferred.
        """
        return self._lookup_hit(req, defer_same_step=False)

    def _lookup_hit(self, req: "Request", *, defer_same_step: bool) -> PrefixHit:
        """The longest prefix every group can serve.

        The attention group yields the longest chain of cached blocks. When a
        linear-state group is present, the hit shrinks to the rightmost block
        boundary `k` whose state snapshot is also cached, because resuming at
        `k * B` needs both the KV of blocks `[0, k)` and the recurrent state
        after block `k - 1`. In `none` mode no snapshot is ever cached, so a
        hybrid model cannot reuse a prefix at all.

        The full-hit edge case is ported verbatim from vLLM
        (`vllm_v1_engine_replica_scheduler.py:1393-1399`): on a *full* hit the
        last block is handed back, because the model must forward at least one
        token to produce the next logits. This fires for real whenever a
        group's `prompt_len` is a whole number of blocks.

        Args:
            req: The request being admitted, re-prefilled, or estimated.
            defer_same_step: Whether a snapshot published in this step defers
                the hit instead of being adopted, as `find_hit` describes.

        Returns:
            The hit. `tokens` is 0 when nothing can be reused. In every mode
            whose snapshots are cacheable at all, `attention_tokens` still
            reports how far the attention group alone reached, which is the
            junction the scheduler pins; `none` mode and caching-off report 0,
            having no position worth snapshotting.
        """
        if not self.enable_caching:
            return EMPTY_HIT

        # A hash carries chained semantics, so the walk stops at the first miss.
        hit: list[KvBlock] = []
        for block_hash in block_hashes(req, self.block_size):
            block = self.pool.cached_block(block_hash)
            if block is None:
                break
            hit.append(block)

        # A full hit must still leave one block of work to do.
        if hit and len(hit) * self.block_size >= req.prompt_len + req.generated:
            hit.pop()

        attention_tokens = len(hit) * self.block_size
        if self.linear is None:
            return PrefixHit(tuple(hit), None, attention_tokens, attention_tokens)
        # No snapshot is ever cached in `none` mode, and vLLM does not run the
        # aligned split there either (`vllm/v1/core/sched/scheduler.py:307`), so
        # there is no junction worth pinning.
        if self.linear.mode == "none":
            return PrefixHit((), None, 0, 0)
        found = self.linear.find_hit(req, len(hit), defer_same_step=defer_same_step)
        if found is None:
            return PrefixHit((), None, 0, attention_tokens)
        k = found.index + 1
        if found.deferred:
            # The scan matched, and vLLM counts that match in
            # `get_computed_blocks` (`vllm/v1/core/kv_cache_manager.py:273`)
            # before `allocate_slots` refuses the request. `state_block` stays
            # None so the deferred snapshot can never be allocated.
            return PrefixHit(
                tuple(hit[:k]), None, k * self.block_size, attention_tokens, True
            )
        return PrefixHit(
            tuple(hit[:k]), found.block, k * self.block_size, attention_tokens
        )

    def get_computed_blocks(
        self, req: "Request", recorder: Recorder = NULL_RECORDER
    ) -> PrefixHit:
        """The longest cached prefix of this request's context, with counters.

        vLLM's `KVCacheManager.get_computed_blocks`
        (`vllm/v1/core/kv_cache_manager.py:207`): the lookup half of an
        admission, whose answer the caller hands to `allocate_slots`.

        Being the scheduling lookup, this is the one query that consults the
        step epoch: a hit landing on a state snapshot published since
        `new_step_starts` comes back deferred rather than falling back to an
        older snapshot. It still reports the prefix the scan matched, with no
        `state_block`, so the counters see what vLLM's counters see.

        Args:
            req: The request being admitted or re-prefilled.
            recorder: Where to register the counters for rollback.

        Returns:
            The `PrefixHit`, formed as `_lookup_hit` describes.
        """
        if not self.enable_caching:
            return EMPTY_HIT
        hashes = block_hashes(req, self.block_size)
        hit = self._lookup_hit(req, defer_same_step=True)
        recorder.record_attrs_once(("counters", id(self)), self, "queries", "hits")
        self.queries += len(hashes)
        self.hits += len(hit.attention_blocks)
        return hit

    def peek_hit_tokens(self, req: "Request") -> int:
        """Tokens the cache can serve this request, without recording a query."""
        return self.preview_hit(req).tokens

    def _new_blocks_needed(
        self,
        req: "Request",
        n_tokens: int,
        hit_blocks: tuple[KvBlock, ...] | list[KvBlock],
    ) -> int:
        """Attention blocks to allocate on top of what is held and what hit."""
        computed = req.prefilled + len(hit_blocks) * self.block_size
        required = _blocks_for(computed + n_tokens, self.block_size)
        return required - self._attention_held(req) - len(hit_blocks)

    def _blocks_to_allocate(
        self, req: "Request", n_tokens: int, hit: PrefixHit = EMPTY_HIT
    ) -> int:
        """Free blocks `n_tokens` more of this request would consume, net.

        vLLM's `KVCacheCoordinator.get_num_blocks_to_allocate`, which its
        `allocate_slots` compares against the free-block count
        (`vllm/v1/core/kv_cache_manager.py:462`). Private because
        `allocate_slots` is the only thing that may ask: a scheduler pricing
        capacity for itself is a second formula that will drift from this one.

        Hit blocks that are currently free do not consume new capacity, so they
        are charged back rather than charged twice. Stale state blocks the
        allocation would prune are credited only when their release actually
        returns them to the free list: a snapshot shared with another request
        loses only this request's reference.

        Args:
            req: The request.
            n_tokens: Tokens about to be computed.
            hit: The `PrefixHit` this allocation would adopt.

        Returns:
            Blocks to compare against `num_free_blocks`. May be negative, when
            pruning returns more than the allocation takes.
        """
        needed = self._new_blocks_needed(req, n_tokens, hit.attention_blocks)
        revivable = sum(1 for b in hit.attention_blocks if b.ref_cnt == 0)
        freed = 0
        if self.linear is not None:
            start = req.prefilled + hit.tokens
            plan = self.linear.plan(
                req,
                start,
                start + n_tokens,
                self._hit_state_index(hit),
                hit.state_block,
            )
            needed += plan.new_count
            revivable += plan.revivable
            freed = plan.freed
        return needed + revivable - freed

    def allocate_slots(
        self,
        req: "Request",
        n_tokens: int,
        hit: PrefixHit = EMPTY_HIT,
        *,
        full_sequence_must_fit: bool,
        recorder: Recorder = NULL_RECORDER,
    ) -> list[KvBlock] | None:
        """Reserve room for `n_tokens` more of this request, or refuse.

        The single admission entry, ported from vLLM's
        `KVCacheManager.allocate_slots` (`vllm/v1/core/kv_cache_manager.py:285`).
        In vLLM's order: refuse a deferred hit, gate the full sequence, gate the
        increment, then adopt the hit, allocate state and attention, and cache
        whatever blocks the increment filled. Pruning stale state blocks is part
        of the allocation rather than of the gate, so a refusal leaves the pool
        and the request exactly as it found them and the caller may try the next
        request on an unchanged pool.

        Args:
            req: The request.
            n_tokens: Tokens about to be computed. Zero is allowed only to adopt
                a hit, which computes nothing.
            hit: The `PrefixHit` from `get_computed_blocks`, adopted here.
            full_sequence_must_fit: Whether the whole of `prompt_len +
                generated` must fit before the increment is granted. vLLM's
                admission gate for the waiting queue, which stops chunked
                prefill from admitting a request only its first chunk fits.
            recorder: Where to register old values for rollback.

        Returns:
            The newly allocated attention blocks, empty when the hit already
            covered the increment, or None when capacity refuses.

        Raises:
            ValueError: If a hit is passed while caching is disabled, which
                would mean a caller invented a hit.
        """
        if hit.attention_blocks and not self.enable_caching:
            raise ValueError("Hit blocks passed while prefix caching is disabled.")
        # A deferred hit names blocks the scan matched so the counters can see
        # them, but vLLM refuses the request rather than scheduling it
        # (`vllm/v1/core/single_type_kv_cache_manager.py:1430`).
        if hit.deferred:
            return None
        start = req.prefilled + hit.tokens
        if full_sequence_must_fit:
            whole = max(0, req.prompt_len + req.generated - start)
            if self._blocks_to_allocate(req, whole, hit) > self.num_free_blocks:
                return None
        if self._blocks_to_allocate(req, n_tokens, hit) > self.num_free_blocks:
            return None

        hit_blocks = list(hit.attention_blocks)
        # Measure the tail before touching `hit_blocks`: after the touch the
        # request's held list already names them, and `_new_blocks_needed`
        # subtracts the hit from the pre-allocation held count.
        needed = self._new_blocks_needed(req, n_tokens, hit_blocks)

        recorder.record_once(
            ("held", id(self), req.rid),
            lambda: _HeldBlocks.capture(self, req.rid),
        )
        # Reserve the attention hit blocks before the linear group allocates,
        # or `new_blocks` could pop a free hit block off the free-list head and
        # hand it to the new state, aliasing the two groups and evicting its
        # attention hash.
        self.pool.touch(hit_blocks, recorder)
        held = self._held.setdefault(req.rid, [])
        held.extend(hit_blocks)

        if self.linear is not None:
            self.linear.allocate(
                req,
                start,
                start + n_tokens,
                self._hit_state_index(hit),
                hit.state_block,
                recorder,
            )

        fresh = self.pool.new_blocks(needed, recorder) if needed > 0 else []
        held.extend(fresh)

        if self.enable_caching:
            self._cache_full_blocks(req, held, len(hit_blocks), n_tokens, recorder)
        return fresh

    def _cache_full_blocks(
        self,
        req: "Request",
        held: list[KvBlock],
        n_hit_blocks: int,
        n_tokens: int,
        recorder: Recorder,
    ) -> None:
        """Hash every attention block the increment just filled.

        vLLM's `cache_blocks` (`vllm/v1/core/kv_cache_manager.py:502`), run last
        so a block is addressable only once its tokens are really computed.
        """
        computed = req.prefilled + n_hit_blocks * self.block_size
        n_full = (computed + n_tokens) // self.block_size
        n_cached = self._n_cached.get(req.rid, n_hit_blocks)
        # Only blocks `[n_cached, n_full)` can gain a hash here, so only their
        # hashes are built. Asking for the whole context would rebuild every id
        # of a 30k-token request on each decode step, which is O(context) work
        # per token and the single largest cost in the loop.
        if n_cached < n_full:
            self.pool.cache_full_blocks(
                held,
                block_hashes(req, self.block_size, start=n_cached, stop=n_full),
                n_cached=n_cached,
                n_full=n_full,
                hash_offset=n_cached,
                recorder=recorder,
            )
        self._n_cached[req.rid] = n_full

    def free(self, req: "Request", recorder: Recorder = NULL_RECORDER) -> None:
        """Release every block this request holds, keeping their hashes.

        The hashes survive deliberately: a released block stays addressable, so
        a sibling or a later round can still hit it.
        """
        recorder.record_once(
            ("held", id(self), req.rid),
            lambda: _HeldBlocks.capture(self, req.rid),
        )
        held = self._held.pop(req.rid, [])
        if held:
            self.pool.free_blocks(reversed(held), recorder)
        self._n_cached.pop(req.rid, None)
        if self.linear is not None:
            self.linear.free(req, recorder)

    def reset_hashes(self, recorder: Recorder = NULL_RECORDER) -> None:
        """Empty the hash map. This is vLLM's `reset_prefix_cache`."""
        recorder.record(_CachedCounts(self, dict(self._n_cached)))
        if self.linear is not None:
            self.linear.reset_hashes(recorder)
        self.pool.reset_hashes(recorder)
        self._n_cached.clear()


class _HeldBlocks:
    """Restores one request's held-block list and cached-block count.

    Both are per-request dict entries rather than attributes, so neither
    `AttrSnapshot` nor `MappingKeysAdded` fits: the entry may be created,
    extended, or removed within one event.
    """

    __slots__ = ("_manager", "_rid", "_blocks", "_n_cached", "_existed")

    def __init__(self, manager: "KvCacheManager", rid: int) -> None:
        self._manager = manager
        self._rid = rid
        self._existed = rid in manager._held
        self._blocks = list(manager._held.get(rid, ()))
        self._n_cached = manager._n_cached.get(rid)

    @classmethod
    def capture(cls, manager: "KvCacheManager", rid: int) -> "_HeldBlocks":
        return cls(manager, rid)

    def restore(self) -> None:
        if self._existed:
            self._manager._held[self._rid] = self._blocks
        else:
            self._manager._held.pop(self._rid, None)
        if self._n_cached is None:
            self._manager._n_cached.pop(self._rid, None)
        else:
            self._manager._n_cached[self._rid] = self._n_cached


class _CachedCounts:
    """Restores the per-request cached-block counts after a `reset_hashes`."""

    __slots__ = ("_manager", "_counts")

    def __init__(self, manager: "KvCacheManager", counts: dict[int, int]) -> None:
        self._manager, self._counts = manager, counts

    def restore(self) -> None:
        self._manager._n_cached.update(self._counts)
