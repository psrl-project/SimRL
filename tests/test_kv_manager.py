"""`KvCacheManager`'s single admission entry, `allocate_slots`.

Every expected number below is derived from block arithmetic in the comment or
docstring beside it, never read off the implementation. `B` is the block size
and `cdiv` is the ceiling division `_blocks_for` performs.
"""

from __future__ import annotations

import pytest

from srl.component.rollout.engine.kv import KvBlock, KvCacheManager, PrefixHit
from srl.component.rollout.engine.request import Request

pytestmark = pytest.mark.core

B = 16


def _req(
    rid: int,
    prompt_len: int = 64,
    target_len: int = 64,
    prefilled: int = 0,
    generated: int = 0,
    group: int = 7,
) -> Request:
    req = Request(
        rid=rid,
        prompt_len=prompt_len,
        target_len=target_len,
        v_traj=0,
        source_group_id=group,
    )
    req.prefilled = prefilled
    req.generated = generated
    return req


class TestRefusal:
    """A refused admission must leave the pool and the request exactly as it was."""

    def test_a_refusal_leaves_the_pool_and_the_request_untouched(self):
        # A 48-token prompt is cdiv(48, 16) = 3 blocks, so one fits in a pool of
        # 4 and the second needs 3 of the 1 block left over.
        kv = KvCacheManager(num_blocks=4, block_size=B, enable_caching=False)
        first = _req(1, prompt_len=3 * B, target_len=0)
        assert kv.allocate_slots(first, 3 * B, full_sequence_must_fit=False) is not None
        assert kv.num_free_blocks == 1

        other = _req(2, prompt_len=3 * B, target_len=0)
        assert kv.allocate_slots(other, 3 * B, full_sequence_must_fit=False) is None
        assert kv.num_free_blocks == 1, "the refusal must not have taken a block"
        assert kv.blocks_held(other) == 0, "the refused request must hold nothing"

    def test_a_deferred_hit_is_refused_without_mutation(self):
        kv = KvCacheManager(num_blocks=8, block_size=B, enable_caching=False)
        req = _req(1, prompt_len=2 * B, target_len=0)
        deferred = PrefixHit((), None, B, B, True)
        assert kv.allocate_slots(req, B, deferred, full_sequence_must_fit=False) is None
        assert kv.num_free_blocks == 8
        assert kv.blocks_held(req) == 0

    def test_a_hit_handed_to_a_cacheless_manager_is_a_programming_error(self):
        kv = KvCacheManager(num_blocks=8, block_size=B, enable_caching=False)
        invented = PrefixHit((KvBlock(block_id=0),), None, B, B)
        with pytest.raises(ValueError, match="prefix caching is disabled"):
            kv.allocate_slots(_req(1), B, invented, full_sequence_must_fit=False)


class TestCapacity:
    def test_no_double_charge_across_sequential_allocations(self):
        """A pool of 8 blocks admits exactly four 2-block requests, not fewer.

        Each request is a 32-token prompt, cdiv(32, 16) = 2 attention blocks and
        no state group, so 8 // 2 = 4 of the six attempts are granted and the
        pool ends with nothing free.
        """
        kv = KvCacheManager(num_blocks=8, block_size=B, enable_caching=False)
        admitted = 0
        for rid in range(6):
            req = _req(rid, prompt_len=2 * B, target_len=2 * B)
            if kv.allocate_slots(req, 2 * B, full_sequence_must_fit=True) is not None:
                admitted += 1
        assert admitted == 4
        assert kv.num_free_blocks == 0

    def test_an_admission_onto_an_empty_pool_is_still_capacity_checked(self):
        """An 80-token prompt is 5 blocks and can never fit a pool of 4.

        The chunk offered is one block, which fits on its own. Only the
        full-sequence gate can see that the request as a whole cannot.
        """
        kv = KvCacheManager(num_blocks=4, block_size=B, enable_caching=False)
        big = _req(1, prompt_len=5 * B, target_len=0)
        assert kv.allocate_slots(big, B, full_sequence_must_fit=True) is None
        assert kv.num_free_blocks == 4

    def test_full_sequence_must_fit_prices_prompt_plus_generated(self):
        # prompt 16 + generated 64 is 80 tokens, cdiv(80, 16) = 5 blocks against
        # a pool of 4, while the 16-token chunk alone is cdiv(16, 16) = 1 block.
        kv = KvCacheManager(num_blocks=4, block_size=B, enable_caching=False)
        req = _req(1, prompt_len=B, target_len=5 * B, generated=4 * B)
        assert kv.allocate_slots(req, B, full_sequence_must_fit=True) is None
        assert kv.num_free_blocks == 4
        assert kv.allocate_slots(req, B, full_sequence_must_fit=False) is not None
        assert kv.num_free_blocks == 3, "the chunk alone is one block"

    def test_a_grant_that_needs_nothing_new_is_an_empty_list(self):
        """Adopting a hit that covers the whole chunk allocates no block.

        A 64-token prompt caches 4 blocks, the full-hit rule hands the last one
        back, so a sibling resumes at 3 * 16 = 48 tokens and a zero-token
        allocation needs cdiv(48, 16) - 3 = 0 new blocks.
        """
        kv = KvCacheManager(num_blocks=16, block_size=B)
        first = _req(1, prompt_len=4 * B, target_len=0)
        assert kv.allocate_slots(first, 4 * B, full_sequence_must_fit=False) is not None

        sibling = _req(2, prompt_len=4 * B, target_len=0)
        hit = kv.get_computed_blocks(sibling)
        assert hit.tokens == 3 * B and len(hit.attention_blocks) == 3
        granted = kv.allocate_slots(sibling, 0, hit, full_sequence_must_fit=False)
        assert granted == [], "a success with nothing new is an empty list, not None"


class TestStepEpoch:
    """`new_step_starts` is the only thing that makes a snapshot readable."""

    def test_a_snapshot_published_this_step_defers_until_the_next_one(self):
        # 64 tokens end on boundary 4, so the allocation hashes the state
        # snapshot at block index 3 and marks it published in this step.
        kv = KvCacheManager(num_blocks=16, block_size=B, mamba_cache_mode="align")
        first = _req(1, prompt_len=4 * B, target_len=0)
        assert kv.allocate_slots(first, 4 * B, full_sequence_must_fit=False) is not None

        # A longer context than the prefix it hits, so the full-hit rule does not
        # pop the very block whose snapshot was just published.
        sibling = _req(2, prompt_len=4 * B, target_len=B, generated=5)
        pending = kv.get_computed_blocks(sibling)
        assert pending.deferred and pending.tokens == 4 * B
        assert pending.state_block is None, "a snapshot published this step is unreadable"
        assert kv.allocate_slots(sibling, B, pending, full_sequence_must_fit=False) is None

        kv.new_step_starts()
        readable = kv.get_computed_blocks(sibling)
        assert not readable.deferred and readable.tokens == 4 * B
        assert readable.state_block is not None

    def test_a_read_only_lookup_never_sees_the_step_epoch(self):
        """The step epoch is a scheduling rule, not a fact about the cache.

        vLLM consults `cached_blocks_this_step` inside
        `get_num_blocks_to_allocate` and has no routing-side query that reads
        it, so a snapshot published this step must look exactly as cached to
        `preview_hit` as it does in the step after.
        """
        kv = KvCacheManager(num_blocks=16, block_size=B, mamba_cache_mode="align")
        first = _req(1, prompt_len=4 * B, target_len=0)
        assert kv.allocate_slots(first, 4 * B, full_sequence_must_fit=False) is not None

        sibling = _req(2, prompt_len=4 * B, target_len=B, generated=5)
        same_step = kv.preview_hit(sibling)
        peeked = kv.peek_hit_tokens(sibling)
        kv.new_step_starts()
        next_step = kv.preview_hit(sibling)

        assert same_step == next_step, "the step epoch leaked into a read-only lookup"
        assert not same_step.deferred
        assert same_step.state_block is not None
        assert peeked == next_step.tokens == 4 * B


class TestPruneAndGate:
    """Pruning is a consequence of a grant, never of a refusal."""

    @staticmethod
    def _with_two_snapshots(num_blocks: int):
        """An align request holding state blocks 0 and 1 and 2 attention blocks.

        Two 16-token chunks: the first takes attention block 0 plus state block
        0, the second attention block 1 plus state block 1, since
        `prune_threshold(16)` is (16 - 1) // 16 = 0 and prunes nothing. So four
        of `num_blocks` are in use.
        """
        kv = KvCacheManager(
            num_blocks=num_blocks,
            block_size=B,
            enable_caching=False,
            mamba_cache_mode="align",
        )
        req = _req(1, prompt_len=4 * B, target_len=4 * B)
        for _ in range(2):
            assert kv.allocate_slots(req, B, full_sequence_must_fit=False) is not None
            req.prefilled += B
        assert kv.num_free_blocks == num_blocks - 4
        assert kv.linear.held_indices(req) == (0, 1)
        return kv, req

    def test_a_refused_allocation_prunes_nothing(self):
        """The stale snapshot stays held, so `num_free_blocks` does not move.

        The chunk asks for 48 more tokens from 32: cdiv(80, 16) - 2 held = 3 new
        attention blocks plus the running state block 4, so 4 blocks, less the
        1 that pruning stale state block 0 would return, is 3 against 2 free.
        """
        kv, req = self._with_two_snapshots(num_blocks=6)
        assert kv.linear.freed_by_prune(req, 2 * B) == 1
        assert kv.allocate_slots(req, 3 * B, full_sequence_must_fit=False) is None
        assert kv.num_free_blocks == 2, "a refusal must not return the stale block"
        assert kv.linear.held_indices(req) == (0, 1)

    def test_a_granted_allocation_prunes_the_stale_snapshot(self):
        """The same chunk one block richer: 3 required against 3 free.

        Pruning state block 0 frees one, the 3 new attention blocks and the new
        running state block 4 take four, so the pool of 7 ends full and the
        request holds state blocks 1 and 4.
        """
        kv, req = self._with_two_snapshots(num_blocks=7)
        assert kv.allocate_slots(req, 3 * B, full_sequence_must_fit=False) is not None
        assert kv.num_free_blocks == 0
        assert kv.linear.held_indices(req) == (1, 4)
        assert kv.blocks_held(req) == 5 + 2, "cdiv(80, 16) attention plus 2 state"
