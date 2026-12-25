"""The linear-attention (GDN/mamba) state group: per-request state blocks and snapshots.

Mirrors vLLM's `MambaManager` in `align` and `none` modes over the shared
`BlockPool`. Block index `j` holds the state after token `(j+1)*B`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Hashable

from ..undo import NULL_RECORDER, Recorder
from .block import KvBlock
from .lineage import state_block_hash_at

if TYPE_CHECKING:
    from ..request import Request


def _blocks_for(n_tokens: int, block_size: int) -> int:
    return (n_tokens + block_size - 1) // block_size


@dataclass(frozen=True)
class StatePlan:
    """What one allocation would prune, free, allocate and revive."""

    prunable: tuple[int, ...]
    freed: int
    new_count: int
    revivable: int


@dataclass(frozen=True)
class StateHit:
    """Where a snapshot lookup landed: a block to adopt, or a deferral.

    `deferred` means the snapshot at `index` was published earlier in this same
    scheduler step, so it carries no `block` and the request cannot run yet.
    """

    index: int
    block: KvBlock | None
    deferred: bool


class LinearStateManager:
    """Per-request state blocks in a shared pool.

    Args:
        pool: The shared `BlockPool`.
        block_size: Unified block size, matching the attention group.
        mode: `"none"` (one block per request, no snapshots) or `"align"`
            (vLLM align mode: one running block, snapshotted only when a step
            ends on a block boundary, rightmost hit).
        enable_caching: When False no snapshot hash is recorded, so nothing hits.
    """

    def __init__(
        self,
        pool,
        block_size: int,
        mode: str,
        enable_caching: bool = True,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"Expected block_size > 0, got {block_size!r}.")
        if mode not in ("none", "align"):
            raise ValueError(f"Expected mode 'none' or 'align', got {mode!r}.")
        self.pool = pool
        self.block_size = int(block_size)
        self.mode = mode
        self.enable_caching = bool(enable_caching)
        self._held: dict[int, dict[int, KvBlock]] = {}
        self._cached: dict[int, int] = {}
        # NOTE(claude): Mirrors vLLM's `MambaManager.cached_blocks_this_step`
        # (`single_type_kv_cache_manager.py:1240`). Only the scheduling lookup
        # reads it, inside the step that emptied it, so it needs no undo entry.
        self._cached_this_step: set[Hashable] = set()

    def new_step_starts(self) -> None:
        """Open a scheduler step, making the previous step's snapshots adoptable."""
        self._cached_this_step.clear()

    def blocks_held(self, req: "Request") -> int:
        return len(self._held.get(req.rid, {}))

    def held_indices(self, req: "Request") -> tuple[int, ...]:
        """Held state block indices, ascending."""
        return tuple(sorted(self._held.get(req.rid, ())))

    def held_blocks(self, req: "Request") -> tuple[KvBlock, ...]:
        """Held state blocks, ordered by their index."""
        held = self._held.get(req.rid, {})
        return tuple(held[j] for j in sorted(held))

    def has_state(self, req: "Request") -> bool:
        return bool(self._held.get(req.rid))

    def prune_threshold(self, start_tokens: int) -> int:
        """Indices below this are older than the running block."""
        if start_tokens <= 0:
            return 0
        # This equals `cdiv(start_tokens, block_size) - 1`, the index of the
        # running block, so pruning everything strictly below it is vLLM's
        # `remove_skipped_blocks` over `get_num_skipped_tokens`
        # (`single_type_kv_cache_manager.py:598`, `:1612`).
        return (start_tokens - 1) // self.block_size

    def freed_by_prune(self, req: "Request", start_tokens: int) -> int:
        """Held blocks the next allocation would return to the free list."""
        held = self._held.get(req.rid, {})
        return sum(
            1 for j in self._prunable(req, start_tokens) if held[j].ref_cnt == 1
        )

    def prunable_blocks(self, req: "Request", start_tokens: int) -> tuple[KvBlock, ...]:
        """Held state blocks the next allocation would prune, in index order."""
        held = self._held.get(req.rid, {})
        return tuple(held[j] for j in self._prunable(req, start_tokens))

    def _prunable(self, req: "Request", start_tokens: int) -> list[int]:
        if self.mode == "none":
            return []
        held = self._held.get(req.rid, {})
        threshold = self.prune_threshold(start_tokens)
        return sorted(j for j in held if j < threshold)

    def _new_indices(
        self, req: "Request", end_tokens: int, hit_state_index: int | None
    ) -> list[int]:
        """Block indices this allocation materializes, at most one.

        Only the running state block is real. Every index below it is a null
        block in vLLM: the state is copied forward into the newest block each
        step, so no earlier index holds anything a later request could read
        (`single_type_kv_cache_manager.py:1500` `MambaManager.allocate_new_blocks`).

        `hit_state_index` is the snapshot this allocation is about to adopt. It
        counts as held even though it is not in the map yet, because `plan` asks
        before the adoption and `allocate` after it; without it the two disagree
        by one block whenever the adopted snapshot *is* the running block, which
        is every `n_tokens == 0` hit adoption.
        """
        if self.mode == "none":
            return [] if self.has_state(req) else [0]
        required = _blocks_for(end_tokens, self.block_size)
        if required <= 0:
            return []
        running = required - 1
        if running == hit_state_index or running in self._held.get(req.rid, {}):
            return []
        return [running]

    def plan(
        self,
        req: "Request",
        start_tokens: int,
        end_tokens: int,
        hit_state_index: int | None = None,
        hit_state_block: KvBlock | None = None,
    ) -> StatePlan:
        prunable = tuple(self._prunable(req, start_tokens))
        held = self._held.get(req.rid, {})
        freed = sum(1 for j in prunable if held[j].ref_cnt == 1)
        new_count = len(
            self._new_indices(
                req,
                end_tokens,
                hit_state_index if hit_state_block is not None else None,
            )
        )
        revivable = 1 if (hit_state_block is not None and hit_state_block.ref_cnt == 0) else 0
        return StatePlan(
            prunable=prunable,
            freed=freed,
            new_count=new_count,
            revivable=revivable,
        )

    def allocate(
        self,
        req: "Request",
        start_tokens: int,
        end_tokens: int,
        hit_state_index: int | None,
        hit_state_block: KvBlock | None,
        recorder: Recorder = NULL_RECORDER,
    ) -> list[KvBlock]:
        """Prune, touch the hit snapshot, allocate new blocks, cache snapshots."""
        if hit_state_block is not None and (
            hit_state_index is None or hit_state_index < 0
        ):
            raise ValueError(
                "A hit state block needs a non-negative hit_state_index, got "
                f"{hit_state_index!r}."
            )
        recorder.record_once(
            ("linear_held", id(self), req.rid),
            lambda: _HeldState.capture(self, req.rid),
        )
        held = self._held.setdefault(req.rid, {})
        for j in self._prunable(req, start_tokens):
            block = held.pop(j)
            self.pool.free_blocks([block], recorder)

        if hit_state_block is not None:
            self.pool.touch([hit_state_block], recorder)
            held[hit_state_index] = hit_state_block
            self._cached[req.rid] = max(
                self._cached.get(req.rid, 0), hit_state_index + 1
            )

        indices = self._new_indices(req, end_tokens, hit_state_index)
        fresh = self.pool.new_blocks(len(indices), recorder) if indices else []
        for j, block in zip(indices, fresh):
            held[j] = block

        self._cache_snapshots(req, end_tokens, recorder)
        return fresh

    def free(self, req: "Request", recorder: Recorder = NULL_RECORDER) -> None:
        recorder.record_once(
            ("linear_held", id(self), req.rid),
            lambda: _HeldState.capture(self, req.rid),
        )
        held = self._held.pop(req.rid, {})
        if held:
            ordered = [held[j] for j in sorted(held, reverse=True)]
            self.pool.free_blocks(ordered, recorder)
        self._cached.pop(req.rid, None)

    def find_hit(
        self, req: "Request", max_blocks: int, *, defer_same_step: bool
    ) -> StateHit | None:
        """Rightmost state snapshot with index `< max_blocks`, deferred or cached.

        `defer_same_step` is what separates a scheduling question from a
        read-only one. A snapshot hashed since `new_step_starts` cannot be
        resumed from in this same step, so vLLM refuses the request outright
        rather than falling back to an older snapshot
        (`single_type_kv_cache_manager.py:1430`). That is a decision about what
        may be scheduled now, so only an admission asks for it. A query about
        what the cache holds scans the pool alone, which is why vLLM has no
        routing-side lookup that consults `cached_blocks_this_step`.

        When the step epoch is consulted, one right-to-left scan decides both
        whether a snapshot is reusable and whether it was published too
        recently, so the two answers about which index this request resumes
        from can never disagree.

        Args:
            req: The request looking for a prefix to resume from.
            max_blocks: One past the highest snapshot index to consider, which
                is how far the attention group reached.
            defer_same_step: Whether a snapshot published in this step defers
                the request instead of being read.

        Returns:
            The first index from the right whose hash is cached, or was
            published this step when `defer_same_step` asks about it, this
            step winning a tie. None when nothing matches anywhere.
        """
        if self.mode != "align" or not self.enable_caching:
            return None
        for j in range(max_blocks - 1, -1, -1):
            block_hash = state_block_hash_at(req, self.block_size, j)
            if defer_same_step and block_hash in self._cached_this_step:
                return StateHit(j, None, True)
            block = self.pool.cached_block(block_hash)
            if block is not None:
                return StateHit(j, block, False)
        return None

    def snapshot_hash_at_end(self, req: "Request", end_tokens: int) -> Hashable | None:
        """Hash of the snapshot an allocation ending at `end_tokens` publishes.

        None when this mode caches nothing, or when `end_tokens` does not land
        on a block boundary: the running state then covers a partial block,
        which vLLM never hashes.
        """
        if self.mode != "align" or not self.enable_caching:
            return None
        if end_tokens <= 0 or end_tokens % self.block_size != 0:
            return None
        return state_block_hash_at(
            req, self.block_size, end_tokens // self.block_size - 1
        )

    def reset_hashes(self, recorder: Recorder = NULL_RECORDER) -> None:
        recorder.record_once(
            ("linear_cached", id(self)),
            lambda: _AllCached.capture(self),
        )
        self._cached.clear()

    def _cache_snapshots(
        self, req: "Request", end_tokens: int, recorder: Recorder
    ) -> None:
        if self.mode != "align" or not self.enable_caching:
            return
        n_full = end_tokens // self.block_size
        if self._cached.get(req.rid, 0) >= n_full:
            return
        # The one real block this request owns is the running state, and it
        # answers for a whole number of blocks only when the allocation ends on
        # a boundary. A chunk ending mid-block holds the state of a later token
        # than any boundary it crossed, so no hash of those boundaries is
        # serviceable. vLLM never reaches that case, because its scheduler
        # splits prefill on the block grid (`sched/scheduler.py:355`,
        # `single_type_kv_cache_manager.py:1620`).
        block_hash = self.snapshot_hash_at_end(req, end_tokens)
        if block_hash is not None:
            block = self._held.get(req.rid, {}).get(n_full - 1)
            if block is not None and block.block_hash is None:
                self.pool.cache_full_blocks(
                    [block],
                    [block_hash],
                    n_cached=0,
                    n_full=1,
                    recorder=recorder,
                    hash_offset=0,
                )
                # Where vLLM's `MambaManager.cache_blocks` marks the hash it
                # wrote (`single_type_kv_cache_manager.py:1643`).
                self._cached_this_step.add(block_hash)
        self._cached[req.rid] = n_full


class _HeldState:
    """Restores one request's state block map and cached count."""

    __slots__ = ("_mgr", "_rid", "_held", "_cached", "_existed")

    def __init__(self, mgr: LinearStateManager, rid: int) -> None:
        self._mgr = mgr
        self._rid = rid
        self._existed = rid in mgr._held
        self._held = dict(mgr._held.get(rid, {}))
        self._cached = mgr._cached.get(rid)

    @classmethod
    def capture(cls, mgr: LinearStateManager, rid: int) -> "_HeldState":
        return cls(mgr, rid)

    def restore(self) -> None:
        if self._existed:
            self._mgr._held[self._rid] = self._held
        else:
            self._mgr._held.pop(self._rid, None)
        if self._cached is None:
            self._mgr._cached.pop(self._rid, None)
        else:
            self._mgr._cached[self._rid] = self._cached


class _AllCached:
    __slots__ = ("_mgr", "_cached")

    def __init__(self, mgr: LinearStateManager) -> None:
        self._mgr = mgr
        self._cached = dict(mgr._cached)

    @classmethod
    def capture(cls, mgr: LinearStateManager) -> "_AllCached":
        return cls(mgr)

    def restore(self) -> None:
        self._mgr._cached = self._cached
