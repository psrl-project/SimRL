"""The linear-attention state group: hash namespace, lifecycle, snapshots, hits."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from srl.component.rollout.engine import PythonRolloutInstance, Request, is_decoding
from srl.component.rollout.engine.kv import (
    EMPTY_HIT,
    BlockPool,
    KvCacheManager,
    LinearStateManager,
    PrefixHit,
    state_block_hash_at,
    state_block_hashes,
)
from srl.component.rollout.engine.undo import NULL_RECORDER, UndoLog
from srl.cost.rollout import ScheduledCostModel, UnifiedRoofline

pytestmark = pytest.mark.core

B = 16


def _req(rid: int, prompt_len: int, group: int, generated: int = 0) -> Request:
    req = Request(rid=rid, prompt_len=prompt_len, target_len=4096, v_traj=0, source_group_id=group)
    req.generated = generated
    return req


def _mgr(mode: str = "align", num_blocks: int = 100, caching: bool = True):
    pool = BlockPool(num_blocks=num_blocks, enable_caching=caching)
    return pool, LinearStateManager(pool, block_size=B, mode=mode, enable_caching=caching)


class TestStateHashes:
    def test_prompt_blocks_key_on_the_group(self):
        req = _req(1, prompt_len=40, group=7)
        assert state_block_hash_at(req, B, 0) == ("sp", 7, 0)
        assert state_block_hash_at(req, B, 1) == ("sp", 7, 1)
        assert state_block_hash_at(req, B, 2) == ("sr", 1, 2), "the block straddling the prompt end is private"

    def test_siblings_agree_on_shared_state_hashes(self):
        a = state_block_hash_at(_req(1, 40, 7), B, 1)
        b = state_block_hash_at(_req(2, 40, 7), B, 1)
        assert a == b
        assert state_block_hash_at(_req(1, 40, 7), B, 0)[0] == "sp"
        assert state_block_hash_at(_req(1, 40, 7), B, 2)[0] == "sr"

    def test_state_block_hashes_cover_the_full_block_range(self):
        req = _req(1, 40, 7, generated=9)
        assert state_block_hashes(req, B) == [
            ("sp", 7, 0),
            ("sp", 7, 1),
            ("sr", 1, 2),
        ]
        assert state_block_hashes(req, B, start=1, stop=3) == [
            ("sp", 7, 1),
            ("sr", 1, 2),
        ]
        assert state_block_hashes(req, B, start=3, stop=3) == []
        with pytest.raises(ValueError, match="block_size"):
            state_block_hashes(req, 0)


class TestPrefixHit:
    def test_empty_hit_defaults(self):
        assert EMPTY_HIT == PrefixHit((), None, 0, 0)
        assert PrefixHit(tokens=16).tokens == 16

    def test_the_junction_is_the_last_field(self):
        # Positional construction is what the engine and both backends use, so
        # the field order is part of the contract.
        assert PrefixHit((), None, 32, 48).attention_tokens == 48
        assert PrefixHit((), None, 32).attention_tokens == 0


class TestAlignLifecycle:
    def test_a_multi_block_chunk_takes_exactly_one_state_block(self):
        pool, mgr = _mgr("align")
        req = _req(1, 40, 7)
        mgr.allocate(req, 0, 40, None, None, NULL_RECORDER)
        assert mgr.blocks_held(req) == 1, "everything below the running state is a null block"
        assert mgr.held_indices(req) == (2,), "cdiv(40, 16) - 1"
        assert pool.num_used_blocks == 1

    def test_a_multi_block_chunk_caches_only_its_end_boundary(self):
        pool, mgr = _mgr("align")
        req = _req(1, 4 * B, 7)
        mgr.allocate(req, 0, 4 * B, None, None, NULL_RECORDER)
        assert pool.cached_block(state_block_hash_at(req, B, 3)) is not None
        for j in (0, 1, 2):
            assert pool.cached_block(state_block_hash_at(req, B, j)) is None, (
                f"index {j} is a null block and holds no state"
            )

    def test_a_chunk_ending_mid_block_caches_nothing(self):
        pool, mgr = _mgr("align")
        req = _req(1, 3 * B + 5, 7)
        mgr.allocate(req, 0, 3 * B + 5, None, None, NULL_RECORDER)
        for j in range(4):
            assert pool.cached_block(state_block_hash_at(req, B, j)) is None

    def test_a_boundary_crossed_mid_chunk_is_never_cacheable_later(self):
        pool, mgr = _mgr("align")
        req = _req(1, 3 * B, 7)
        mgr.allocate(req, 0, 2 * B + 5, None, None, NULL_RECORDER)
        mgr.allocate(req, 2 * B + 5, 3 * B, None, None, NULL_RECORDER)
        assert pool.cached_block(state_block_hash_at(req, B, 2)) is not None
        for j in (0, 1):
            assert pool.cached_block(state_block_hash_at(req, B, j)) is None, (
                f"boundary {j} was crossed mid-chunk, so it is cached-but-skipped forever"
            )

    def test_a_stale_running_block_is_not_hashed_under_a_later_boundary(self):
        # The one case where the boundary guard is load-bearing: two chunks that
        # both end mid-block leave a *real* block below the running one. Its
        # state is at token 37, while index 2's hash claims token 48, so hashing
        # it would hand a later request the wrong state.
        pool, mgr = _mgr("align")
        req = _req(1, 60, 7)
        mgr.allocate(req, 0, 37, None, None, NULL_RECORDER)
        mgr.allocate(req, 37, 53, None, None, NULL_RECORDER)
        assert mgr.held_indices(req) == (2, 3)
        assert pool.cached_block(state_block_hash_at(req, B, 2)) is None

    def test_a_decode_token_mid_block_takes_nothing(self):
        pool, mgr = _mgr("align")
        req = _req(1, 40, 7)
        mgr.allocate(req, 0, 40, None, None, NULL_RECORDER)
        mgr.allocate(req, 40, 41, None, None, NULL_RECORDER)
        assert mgr.blocks_held(req) == 1, "blocks 0 and 1 pruned. Only the running block 2 remains."

    def test_crossing_a_boundary_takes_a_new_block_and_the_next_allocation_prunes_the_old_one(self):
        pool, mgr = _mgr("align")
        req = _req(1, 40, 7)
        mgr.allocate(req, 0, 40, None, None, NULL_RECORDER)
        # 40 is mid-block (blocks 0,1 pruned at start=40, block 2 running).
        mgr.allocate(req, 40, 49, None, None, NULL_RECORDER)
        assert mgr.blocks_held(req) == 2, "running block 2 plus the new block 3"
        mgr.allocate(req, 49, 50, None, None, NULL_RECORDER)
        assert mgr.blocks_held(req) == 1, "only block 3 remains"
        assert pool.num_used_blocks == 1

    def test_snapshots_are_hashed_and_hittable_from_the_right(self):
        pool, mgr = _mgr("align")
        first = _req(1, 40, 7)
        mgr.allocate(first, 0, 32, None, None, NULL_RECORDER)
        mgr.new_step_starts()
        sibling = _req(2, 40, 7)
        found = mgr.find_hit(sibling, max_blocks=2, defer_same_step=True)
        assert found is not None and not found.deferred
        assert found.index == 1, "the chunk ended on boundary 2, so its running block 1 is the snapshot."
        assert found.block.block_hash == ("sp", 7, 1)

    def test_a_snapshot_published_this_step_defers_rather_than_falling_back(self):
        pool, mgr = _mgr("align")
        first = _req(1, 40, 7)
        mgr.allocate(first, 0, 16, None, None, NULL_RECORDER)
        # Only snapshot 1 is published in the step the lookups below run in.
        mgr.new_step_starts()
        mgr.allocate(first, 16, 32, None, None, NULL_RECORDER)
        sibling = _req(2, 40, 7)
        found = mgr.find_hit(sibling, max_blocks=2, defer_same_step=True)
        assert found is not None and found.deferred, (
            "a snapshot published this step must defer the request."
        )
        assert found.index == 1 and found.block is None
        assert mgr.find_hit(sibling, max_blocks=1, defer_same_step=True).index == 0, (
            "below the deferred index the older snapshot still hits."
        )
        mgr.new_step_starts()
        assert mgr.find_hit(sibling, max_blocks=2, defer_same_step=True).index == 1, (
            "both snapshots are readable once the next step opens."
        )

    def test_the_step_epoch_is_invisible_without_defer_same_step(self):
        """Only a scheduling lookup asks whether a snapshot is too recent.

        A read-only lookup answers what the pool holds, which is what vLLM's
        `cached_blocks_this_step` never touches outside
        `get_num_blocks_to_allocate`.
        """
        pool, mgr = _mgr("align")
        first = _req(1, 40, 7)
        mgr.allocate(first, 0, 32, None, None, NULL_RECORDER)
        sibling = _req(2, 40, 7)
        found = mgr.find_hit(sibling, max_blocks=2, defer_same_step=False)
        assert found is not None and not found.deferred
        assert found.index == 1 and found.block is not None

    def test_find_hit_returns_none_when_no_snapshot_is_cached(self):
        pool, mgr = _mgr("align")
        req = _req(1, 40, 7)
        assert mgr.find_hit(req, max_blocks=2, defer_same_step=True) is None


class TestNoneMode:
    def test_one_block_for_the_lifetime_and_no_hits(self):
        pool, mgr = _mgr("none")
        req = _req(1, 40, 7)
        mgr.allocate(req, 0, 40, None, None, NULL_RECORDER)
        mgr.allocate(req, 40, 80, None, None, NULL_RECORDER)
        assert mgr.blocks_held(req) == 1
        assert mgr.find_hit(_req(2, 40, 7), max_blocks=2, defer_same_step=True) is None


class TestPlanAndFree:
    def test_plan_reports_prunable_and_new_counts(self):
        pool, mgr = _mgr("align")
        req = _req(1, 40, 7)
        mgr.allocate(req, 0, 40, None, None, NULL_RECORDER)
        mgr.allocate(req, 40, 49, None, None, NULL_RECORDER)
        plan = mgr.plan(req, 49, 65, None)
        assert plan.prunable == (2,), "block 2 stopped being the running block at 49"
        assert plan.freed == 1, "the stale snapshot is private and returns to the free list"
        assert plan.new_count == 1, "only the new running block is materialized"
        assert plan.revivable == 0

    def test_plan_freed_excludes_a_shared_snapshot(self):
        pool, mgr = _mgr("align")
        first = _req(1, 40, 7)
        mgr.allocate(first, 0, 32, None, None, NULL_RECORDER)
        mgr.allocate(first, 32, 40, None, None, NULL_RECORDER)
        mgr.new_step_starts()
        found = mgr.find_hit(_req(2, 40, 7), max_blocks=2, defer_same_step=True)
        assert found is not None
        j, block = found.index, found.block
        sibling = _req(2, 40, 7)
        mgr.allocate(sibling, 32, 32, j, block, NULL_RECORDER)
        assert block.ref_cnt == 2, "the sibling shares the first request's snapshot."
        plan = mgr.plan(first, 40, 49, None)
        assert plan.prunable == (1,)
        assert plan.freed == 0, "the shared snapshot only loses a reference."
        assert mgr.freed_by_prune(first, 40) == 0

    def test_free_releases_every_state_block(self):
        pool, mgr = _mgr("align")
        req = _req(1, 40, 7)
        mgr.allocate(req, 0, 40, None, None, NULL_RECORDER)
        mgr.free(req, NULL_RECORDER)
        assert mgr.blocks_held(req) == 0
        assert pool.num_used_blocks == 0

    def test_plan_matches_what_adopting_a_hit_actually_takes(self):
        # `_apply_prefix_hit` allocates with `n_tokens == 0`, so the adopted
        # snapshot *is* the running block. `plan` asks before the adoption and
        # `allocate` after it, and the two must still agree: an over-prediction
        # makes the admission gate refuse an allocation the pool could fund.
        pool, mgr = _mgr("align")
        first = _req(1, 40, 7)
        mgr.allocate(first, 0, 32, None, None, NULL_RECORDER)
        mgr.new_step_starts()
        found = mgr.find_hit(_req(2, 40, 7), max_blocks=2, defer_same_step=True)
        assert found is not None
        j, block = found.index, found.block
        sibling = _req(2, 40, 7)
        plan = mgr.plan(sibling, 32, 32, j, block)
        fresh = mgr.allocate(sibling, 32, 32, j, block, NULL_RECORDER)
        assert plan.new_count == len(fresh) == 0

    def test_plan_counts_nothing_for_an_empty_allocation(self):
        pool, mgr = _mgr("align")
        assert mgr.plan(_req(1, 40, 7), 0, 0, None).new_count == 0

    def test_plan_reports_a_revivable_hit_snapshot(self):
        pool, mgr = _mgr("align")
        first = _req(1, 40, 7)
        mgr.allocate(first, 0, 32, None, None, NULL_RECORDER)
        mgr.free(first, NULL_RECORDER)
        mgr.new_step_starts()
        found = mgr.find_hit(_req(2, 40, 7), max_blocks=2, defer_same_step=True)
        assert found is not None
        j, block = found.index, found.block
        plan = mgr.plan(_req(2, 40, 7), 32, 48, j, block)
        assert plan.revivable == 1


class TestReadOnlyAccessors:
    def test_held_accessors_and_prune_threshold(self):
        pool, mgr = _mgr("align")
        req = _req(1, 40, 7)
        mgr.allocate(req, 0, 40, None, None, NULL_RECORDER)
        assert mgr.held_indices(req) == (2,)
        blocks = mgr.held_blocks(req)
        assert len(blocks) == 1
        assert all(block.ref_cnt == 1 for block in blocks)
        assert len({block.block_id for block in blocks}) == 1
        assert mgr.prune_threshold(0) == 0
        assert mgr.prune_threshold(17) == 1
        assert mgr.prune_threshold(40) == 2
        assert mgr.held_indices(_req(9, 40, 8)) == ()
        assert mgr.held_blocks(_req(9, 40, 8)) == ()


class TestUndo:
    def test_allocate_and_free_roll_back(self):
        pool, mgr = _mgr("align")
        req = _req(1, 40, 7)
        log = UndoLog()
        mgr.allocate(req, 0, 40, None, None, log)
        log.rollback()
        assert mgr.blocks_held(req) == 0
        assert pool.num_used_blocks == 0

        log = UndoLog()
        mgr.allocate(req, 0, 40, None, None, log)
        log2 = UndoLog()
        mgr.free(req, log2)
        log2.rollback()
        assert mgr.blocks_held(req) == 1


def _mgr_c(mode: str, num_blocks: int = 100, caching: bool = True) -> KvCacheManager:
    return KvCacheManager(
        num_blocks=num_blocks, block_size=B, enable_caching=caching, mamba_cache_mode=mode
    )


class TestCoordinator:
    def test_align_counts_state_blocks_in_occupancy(self):
        mgr = _mgr_c("align")
        req = _req(1, 40, 7)
        mgr.allocate_slots(req, 40, full_sequence_must_fit=False)
        assert mgr.blocks_held(req) == 3 + 1, "3 attention + 1 running state block"
        assert mgr.num_used_blocks == 4

    def test_none_mode_blocks_a_hybrid_prefix_hit(self):
        mgr = _mgr_c("none")
        first = _req(1, 40, 7)
        mgr.allocate_slots(first, 40, full_sequence_must_fit=False)
        hit = mgr.get_computed_blocks(_req(2, 40, 7))
        assert hit.tokens == 0 and not hit.attention_blocks and hit.state_block is None
        assert mgr.blocks_held(first) == 3 + 1, "3 attention + 1 state block"

    def test_align_hit_requires_both_groups(self):
        mgr = _mgr_c("align")
        first = _req(1, 40, 7)
        mgr.allocate_slots(first, 32, full_sequence_must_fit=False)
        mgr.new_step_starts()
        sibling = _req(2, 40, 7)
        hit = mgr.get_computed_blocks(sibling)
        assert hit.tokens == 32, "the chunk ended on boundary 2, caching both groups there"
        assert len(hit.attention_blocks) == 2
        assert hit.state_block is not None
        assert hit.state_block.block_hash == ("sp", 7, 1)

    def test_a_hit_needs_the_state_snapshot_too(self):
        mgr = _mgr_c("align")
        mgr.allocate_slots(_req(1, 40, 7), 32, full_sequence_must_fit=False)
        mgr.new_step_starts()
        # Drop only the state snapshot hashes; the attention hashes stay cached.
        pool = mgr.pool
        for key in [k for k in pool._hash_to_block if k[0] == "sp"]:
            block = pool._hash_to_block.pop(key)
            block.reset_hash()
        hit = mgr.get_computed_blocks(_req(2, 40, 7))
        assert hit.tokens == 0, "attention blocks are cached but no state snapshot is"

    def test_admission_does_not_credit_a_shared_snapshot(self):
        mgr = _mgr_c("align", num_blocks=6)
        first = _req(1, 40, 7)
        mgr.allocate_slots(first, 32, full_sequence_must_fit=False)
        first.prefilled = 32
        mgr.new_step_starts()
        sibling = _req(2, 40, 7)
        hit = mgr.get_computed_blocks(sibling)
        assert hit.tokens == 32 and hit.state_block is not None
        assert mgr.allocate_slots(sibling, 0, hit, full_sequence_must_fit=False) is not None
        sibling.prefilled = hit.tokens
        assert hit.state_block.ref_cnt == 2, "the sibling shares the snapshot."
        assert mgr.allocate_slots(first, 8, full_sequence_must_fit=False) is not None
        first.prefilled = 40
        assert mgr.linear.held_indices(first) == (1, 2), "the shared snapshot is now stale"
        assert mgr.allocate_slots(first, 24, full_sequence_must_fit=False) is None, (
            "the shared snapshot cannot fund the chunk, since pruning it frees nothing."
        )

    def test_free_releases_attention_and_state(self):
        mgr = _mgr_c("align")
        req = _req(1, 40, 7)
        mgr.allocate_slots(req, 40, full_sequence_must_fit=False)
        mgr.free(req)
        assert mgr.num_used_blocks == 0

    def test_peek_matches_computed_blocks_without_moving_counters(self):
        mgr = _mgr_c("align")
        mgr.allocate_slots(_req(1, 40, 7), 32, full_sequence_must_fit=False)
        mgr.new_step_starts()
        before = (mgr.queries, mgr.hits)
        assert mgr.peek_hit_tokens(_req(2, 40, 7)) == 32
        assert (mgr.queries, mgr.hits) == before


class TestJunction:
    def test_an_attention_only_hit_reports_the_junction(self):
        mgr = _mgr_c("align")
        # 40 is mid-block, so the chunk caches attention blocks 0 and 1 but no snapshot.
        mgr.allocate_slots(_req(1, 40, 7), 40, full_sequence_must_fit=False)
        hit = mgr.preview_hit(_req(2, 40, 7))
        assert hit.tokens == 0 and hit.state_block is None
        assert hit.attention_tokens == 32, "the junction the scheduler must pin"

    def test_a_truncated_hit_reports_both_lengths(self):
        # The case the junction exists for: attention reaches further than the
        # rightmost snapshot, so the hit resumes at 16 while 32 is the position
        # whose state the next request needs cached.
        mgr = _mgr_c("align")
        first = _req(1, 40, 7)
        mgr.allocate_slots(first, 16, full_sequence_must_fit=False)
        first.prefilled = 16
        # Ends mid-block: it caches attention block 1 but no second snapshot.
        mgr.allocate_slots(first, 24, full_sequence_must_fit=False)
        mgr.new_step_starts()
        hit = mgr.preview_hit(_req(2, 40, 7))
        assert hit.tokens == 16 and hit.state_block is not None
        assert hit.attention_tokens == 32

    def test_a_pure_attention_model_reports_the_same_length_twice(self):
        mgr = _mgr_c("off")
        mgr.allocate_slots(_req(1, 40, 7), 40, full_sequence_must_fit=False)
        hit = mgr.preview_hit(_req(2, 40, 7))
        assert hit.tokens == 32
        assert hit.attention_tokens == hit.tokens

    def test_none_mode_reports_no_junction(self):
        mgr = _mgr_c("none")
        mgr.allocate_slots(_req(1, 40, 7), 40, full_sequence_must_fit=False)
        hit = mgr.preview_hit(_req(2, 40, 7))
        assert hit.tokens == 0
        assert hit.attention_tokens == 0, "no snapshot is ever cached, so nothing to pin"


def _inst(mode: str, kv_blocks: int = 1000, **kw):
    return PythonRolloutInstance(
        cost=UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7),
        token_budget=kw.pop("token_budget", 4096),
        kv_blocks=kv_blocks,
        block_size=B,
        mamba_cache_mode=mode,
        **kw,
    )


def _drain(inst):
    for _ in range(10000):
        if inst.advance_one_event(version=0) is None:
            return
    raise AssertionError("did not drain")


def _ereq(rid: int, prompt_len: int, group: int, target_len: int) -> Request:
    return Request(rid=rid, prompt_len=prompt_len, target_len=target_len, v_traj=0, source_group_id=group)


class TestDeferredLookup:
    """A deferral means not adoptable this step, not nothing found.

    vLLM records the hit in `get_computed_blocks` before `allocate_slots` can
    refuse the request (`vllm/v1/core/kv_cache_manager.py:273`), so the scan's
    match still counts against `vllm:prefix_cache_hits`.
    """

    @staticmethod
    def _primed(same_step: bool = True):
        """An align manager holding a 64-token prefix.

        Its snapshot at block index 3 is published inside the current step, so
        a sibling's lookup defers unless the caller opens the next step.
        """
        mgr = _mgr_c("align")
        mgr.allocate_slots(_req(1, 64, 7), 64, full_sequence_must_fit=False)
        if not same_step:
            mgr.new_step_starts()
        return mgr

    @staticmethod
    def _sibling():
        # A longer context than the prefix it hits, so the full-hit rule does
        # not pop the very block whose snapshot is deferred.
        return _req(2, 64, 7, generated=5)

    def test_a_deferred_lookup_reports_the_prefix_it_matched(self):
        mgr = self._primed()
        hit = mgr.get_computed_blocks(self._sibling())
        assert hit.deferred
        assert hit.tokens == 64 and len(hit.attention_blocks) == 4
        assert hit.state_block is None, "the deferred snapshot must not be handed out."

    def test_a_deferred_lookup_moves_the_counters_like_a_taken_one(self):
        taken = self._primed(same_step=False)
        deferred = self._primed()
        assert (taken.queries, taken.hits) == (deferred.queries, deferred.hits)
        taken.get_computed_blocks(self._sibling())
        deferred.get_computed_blocks(self._sibling())
        assert taken.hits == 4, "the fixture must produce a real hit to compare against."
        assert (deferred.queries, deferred.hits) == (taken.queries, taken.hits)

    def test_a_deferred_hit_is_refused_rather_than_allocated(self):
        mgr = self._primed()
        hit = mgr.get_computed_blocks(self._sibling())
        assert hit.deferred
        granted = mgr.allocate_slots(
            self._sibling(), 0, hit, full_sequence_must_fit=False
        )
        assert granted is None

    def test_a_deferred_hit_is_never_credited_to_the_request(self):
        inst = _inst("align")
        inst.kv.allocate_slots(_req(1, 64, 7), 64, full_sequence_must_fit=False)
        sibling = _ereq(2, 64, 7, target_len=96)
        sibling.generated = 5
        hit = inst.kv.get_computed_blocks(sibling)
        assert hit.deferred and hit.attention_tokens == hit.tokens
        assert inst.kv.allocate_slots(sibling, 1, hit, full_sequence_must_fit=False) is None
        assert sibling.prefilled == 0

    def test_the_step_counts_a_deferred_lookup_and_admits_nothing(self):
        inst = _inst("align")
        first = _ereq(1, 64, 7, target_len=96)
        sibling = _ereq(2, 64, 7, target_len=96)
        sibling.generated = 5
        inst.add_request(first, t=0.0)
        inst.add_request(sibling, t=1.0)
        inst.advance_one_event(version=0)
        assert sibling.prefilled == 0 and sibling in inst.waiting, (
            "the snapshot was published in this same step, so the sibling waits."
        )
        assert sibling.shared_prefix_boundary == 0, (
            "both groups reached 64, so vLLM's `num_uncached` is 0 and it pins nothing."
        )
        assert (inst.kv.queries, inst.kv.hits) == (8, 4), (
            "4 cold queries for the first request, then 4 queries and 4 hits for "
            "the deferred lookup."
        )


class TestSpeculationInvisibility:
    """Between events the read-only hit query must not show a speculated step.

    `peek_hit_tokens` is read by the router (`component/rollout/router/router.py`)
    and by the forecast snapshot (`forecast/snapshot.py`) while an event is
    undecided, so an `advance_one_event` that is rolled back has to leave it
    exactly as it was.
    """

    def test_an_undone_event_leaves_peek_hit_tokens_as_it_was(self):
        inst = _inst("align", kv_blocks=100)
        # The step prefills all 64 tokens, so attention blocks 0 to 3 are hashed
        # while the only state snapshot hashed is the running one at index 3.
        inst.add_request(_ereq(1, 64, 7, target_len=64), t=0.0)
        assert inst.advance_one_event(version=0) is not None
        inst.commit_last_event()

        # 48 tokens are 3 attention blocks and the full-hit rule hands the last
        # one back, so this probe scans snapshot indices 1 and 0 only.
        probe = _ereq(3, 48, 7, target_len=200)
        assert inst.peek_hit_tokens(probe) == 0, (
            "no snapshot below index 2 is hashed, so there is nothing to resume from."
        )

        # This step admits the sibling, whose chunk stops at the junction 32 and
        # publishes the snapshot at index 1.
        inst.add_request(_ereq(2, 48, 7, target_len=32), t=1.0)
        assert inst.advance_one_event(version=0) is not None
        assert inst.peek_hit_tokens(probe) == 32, (
            "the fixture no longer admits the sibling or publishes its snapshot, "
            "so this test no longer exercises the leak it was written to catch."
        )
        inst.undo_last_event()
        assert inst.peek_hit_tokens(probe) == 0, (
            "the rollback took back the snapshot hash the step published."
        )


class TestEngineStateBlocks:
    def test_a_running_request_holds_its_state_blocks(self):
        inst = _inst("align", kv_blocks=100)
        inst.add_request(_ereq(1, 40, 7, target_len=1), t=0.0)
        inst.advance_one_event(version=0)
        assert inst.blocks_used() == 2 + 1, (
            "the chunk stops on the 32-token boundary: 2 attention + 1 running state block"
        )
        inst.commit_last_event()
        inst.advance_one_event(version=0)
        assert inst.blocks_used() == 3 + 2, (
            "the unaligned tail adds a block, and the snapshot at 32 is not stale yet"
        )
        assert inst.completed == [] or inst.completed[0].prefix_hit_tokens == 0

    def test_a_tight_pool_preempts_when_the_state_block_cannot_be_funded(self):
        inst = _inst("align", kv_blocks=12)
        inst.add_request(_ereq(1, 40, 1, target_len=100), t=0.0)
        inst.add_request(_ereq(2, 40, 2, target_len=100), t=1.0)
        _drain(inst)
        assert inst.n_preemptions > 0

    @pytest.mark.parametrize("kv_blocks", [9, 11])
    def test_a_tight_align_pool_drains_at_boundary_cost_two(self, kv_blocks):
        inst = _inst("align", kv_blocks=kv_blocks)
        for rid in (1, 2, 3):
            inst.add_request(_ereq(rid, 16, rid, target_len=96), t=float(rid - 1))
        for _ in range(5000):
            if inst.advance_one_event(version=0) is None:
                break
        else:
            pytest.fail(f"align pool kv_blocks={kv_blocks} did not drain in 5000 events.")
        assert len(inst.completed) == 3
        assert inst.blocks_used() == 0

    def test_a_shared_snapshot_does_not_overcredit_a_tight_pool(self):
        inst = _inst("align", kv_blocks=16)
        inst.add_request(_ereq(1, 32, 7, target_len=96), t=0.0)
        inst.add_request(_ereq(2, 192, 7, target_len=16), t=0.5)
        for _ in range(5000):
            if inst.advance_one_event(version=0) is None:
                break
        else:
            pytest.fail("shared-snapshot siblings did not drain in 5000 events.")
        assert len(inst.completed) == 2
        assert inst.blocks_used() == 0

    def test_exhaustion_steps_matches_brute_force(self):
        from srl.component.rollout.engine.kv.decode_bound import decode_segment_bound
        from srl.component.rollout.engine.undo import NULL_RECORDER

        for mode in ("off", "none", "align"):
            for kv_blocks in (12, 16, 24, 40):
                inst = _inst(mode, kv_blocks=kv_blocks)
                inst.add_request(_ereq(1, 40, 1, target_len=80), t=0.0)
                inst.add_request(_ereq(2, 55, 2, target_len=80), t=1.0)
                inst.advance_one_event(version=0)
                if not inst.running:
                    continue
                steps = decode_segment_bound(inst.kv, inst.running, inst.block_size)
                if steps is None:
                    continue
                probe = _inst(mode, kv_blocks=kv_blocks)
                probe.add_request(_ereq(1, 40, 1, target_len=80), t=0.0)
                probe.add_request(_ereq(2, 55, 2, target_len=80), t=1.0)
                probe.advance_one_event(version=0)
                first = None
                for s in range(1, 200):
                    ok = True
                    for r in list(probe.running):
                        if probe.kv.allocate_slots(r, 1, full_sequence_must_fit=False, recorder=NULL_RECORDER) is None:
                            ok = False
                            break
                    if not ok:
                        first = s
                        break
                    for r in probe.running:
                        r.add_tokens(0, 1)
                        r.prefilled += 1
                assert steps == first, f"{mode} kv={kv_blocks}: analytic {steps} vs brute {first}"


def _chunk(inst, req, prefilled: int, budget: int, boundary: int = 0):
    """Size one prefill chunk. Capacity is `allocate_slots`'s question, not this one."""
    req.shared_prefix_boundary = boundary
    return inst._prefill_chunk(req, prefilled, budget)


# 200 tokens is 12 blocks plus an 8-token tail, so the last cacheable boundary
# is 192 and every test below can be read off the block grid.
_UNALIGNED_PROMPT = 200


class TestChunkAlignment:
    def test_a_mid_prefill_chunk_lands_on_the_block_grid(self):
        inst = _inst("align")
        req = _ereq(1, _UNALIGNED_PROMPT, 7, target_len=8)
        assert _chunk(inst, req, 0, 100) == 96, "100 floored to 6 blocks"

    def test_the_chunk_stops_at_the_last_boundary_then_takes_the_tail(self):
        inst = _inst("align")
        req = _ereq(1, _UNALIGNED_PROMPT, 7, target_len=8)
        assert _chunk(inst, req, 96, 4096) == 96, "96 to 192"
        assert _chunk(inst, req, 192, 4096) == 8, "the unaligned tail"

    def test_a_budget_below_a_block_starves_the_chunk(self):
        inst = _inst("align")
        req = _ereq(1, _UNALIGNED_PROMPT, 7, target_len=8)
        assert _chunk(inst, req, 0, B - 1) == 0

    def test_a_junction_inside_the_chunk_stops_it_block_floored(self):
        inst = _inst("align")
        req = _ereq(1, _UNALIGNED_PROMPT, 7, target_len=8)
        assert _chunk(inst, req, 0, 4096, boundary=100) == 96
        assert _chunk(inst, req, 0, 4096) == 192, "no junction to pin"

    @pytest.mark.parametrize("mode", ["off", "none"])
    def test_the_other_modes_are_unquantized(self, mode):
        inst = _inst(mode)
        req = _ereq(1, _UNALIGNED_PROMPT, 7, target_len=8)
        assert _chunk(inst, req, 0, 100) == 100

    def test_a_starved_request_is_skipped_rather_than_ending_the_running_loop(self):
        # One decode token leaves 15 of the budget, which cannot reach a
        # boundary for the first in-flight prefill but covers the second's tail.
        # Both are in `running`: an admitted prefill belongs to the loop that
        # skips a zero chunk, not to the one that breaks on it.
        inst = _inst("align", kv_blocks=200, token_budget=B)
        running = _ereq(0, B, 1, target_len=50)
        starved = _ereq(1, _UNALIGNED_PROMPT, 2, target_len=8)
        tail = _ereq(2, 192, 3, target_len=8)
        for req, prefilled in ((running, B), (starved, B), (tail, 184)):
            inst.kv.allocate_slots(req, n_tokens=prefilled, full_sequence_must_fit=False)
            req.prefilled = prefilled
            req.dispatch_time = float(req.rid)
        inst.running = [running, starved, tail]

        inst._open_log()
        inst._engine_step(0)
        assert starved.prefilled == B, "the starved request took no tokens"
        assert tail.prefilled == 192, "the request behind it still got its chunk"
        inst.undo_last_event()

    def test_a_starved_admission_stops_the_waiting_loop(self):
        """The other half of the same rule: the waiting loop breaks instead.

        A fresh admission the budget cannot align belongs to vLLM's waiting
        loop, where a zero chunk is a `break`. Skipping it there would let a
        request behind it jump the queue. The 8-token request would be admitted
        on its own, which the swapped order below proves, so only the break
        keeps it out.
        """
        starved_spec = (1, _UNALIGNED_PROMPT, 2)
        admissible_spec = (2, 8, 3)

        def step(order):
            # One decode token leaves 15 of the 16-token budget, below the block
            # a 200-token prompt would have to reach.
            inst = _inst("align", kv_blocks=200, token_budget=B)
            running = _ereq(0, B, 1, target_len=50)
            inst.kv.allocate_slots(running, n_tokens=B, full_sequence_must_fit=False)
            running.prefilled = B
            inst.running = [running]
            inst.waiting = type(inst.waiting)(
                _ereq(rid, prompt, group, target_len=8) for rid, prompt, group in order
            )
            inst._open_log()
            inst._engine_step(0)
            return inst

        inst = step((starved_spec, admissible_spec))
        assert [r.prefilled for r in inst.waiting] == [0, 0], (
            "the starved admission stopped the loop, so the 8-token prompt waited too"
        )
        assert inst.running == inst.running[:1], "nothing joined the batch"
        inst.undo_last_event()

        inst = step((admissible_spec, starved_spec))
        assert [r.rid for r in inst.running] == [0, 2], "the 8-token prompt fits on its own"
        assert [r.prefilled for r in inst.running] == [B + 1, 8]
        inst.undo_last_event()

    def test_align_needs_a_budget_of_at_least_one_block(self):
        with pytest.raises(ValueError, match="token_budget"):
            _inst("align", token_budget=B - 1)
        with pytest.raises(ValueError, match="chunk_cap"):
            _inst("align", chunk_cap=B - 1)
        assert _inst("align", token_budget=B, chunk_cap=B) is not None
        assert _inst("none", token_budget=B - 1, chunk_cap=B - 1) is not None


class TestEngineStateAccounting:
    def test_the_state_peak_follows_the_mode(self):
        for mode, peak in (("off", 0), ("none", 1), ("align", 2)):
            assert _inst(mode)._state_peak() == peak, f"{mode} state peak."

    def test_an_unknown_mode_is_rejected(self):
        with pytest.raises(ValueError, match="mamba_cache_mode"):
            _inst("bogus")

    def test_add_request_reserves_the_state_peak(self):
        # 160 tokens is 10 attention blocks.
        for mode, peak in (("off", 0), ("none", 1), ("align", 2)):
            exact = _inst(mode, kv_blocks=10 + peak)
            assert exact.add_request(_ereq(1, 128, 1, target_len=32), t=0.0)
            tight = _inst(mode, kv_blocks=9 + peak)
            with pytest.raises(ValueError):
                tight.add_request(_ereq(1, 128, 1, target_len=32), t=0.0)

    def test_committed_blocks_counts_one_state_block_per_request(self):
        for mode, state in (("off", 0), ("none", 1), ("align", 1)):
            inst = _inst(mode)
            inst.add_request(_ereq(1, 40, 1, target_len=1), t=0.0)
            assert inst.committed_blocks() == 3 + state, f"{mode} committed blocks."

    def test_exhaustion_steps_account_for_state_shared_with_a_waiting_sibling(self):
        from srl.component.rollout.engine.kv.decode_bound import decode_segment_bound
        from srl.component.rollout.engine.undo import NULL_RECORDER

        # Four siblings of one prompt. The second stops at its junction and
        # caches the snapshot the third and fourth then share.
        specs = [
            (0, 64, 7, 96),
            (1, 64, 7, 96),
            (2, 128, 7, 96),
            (3, 128, 7, 96),
        ]

        def build():
            inst = _inst("align", kv_blocks=30)
            for rid, prompt, group, target in specs:
                inst.add_request(_ereq(rid, prompt, group, target), t=float(rid))
            for _ in range(3):
                inst.advance_one_event(version=0)
                inst.commit_last_event()
            return inst

        inst = build()
        # The sharing sibling is in `running` and still mid-prefill, which is
        # where vLLM keeps an admitted request until its last chunk lands.
        assert any(
            block.ref_cnt > 1
            for req in inst.running
            if not is_decoding(req)
            for block in inst.kv.linear.held_blocks(req)
        ), "No sibling still prefilling shares a snapshot, so the fixture proves nothing."
        steps = decode_segment_bound(inst.kv, inst.running, inst.block_size)
        probe = build()
        first = None
        for s in range(1, 200):
            ok = True
            for r in list(probe.running):
                if probe.kv.allocate_slots(r, 1, full_sequence_must_fit=False, recorder=NULL_RECORDER) is None:
                    ok = False
                    break
            if not ok:
                first = s
                break
            for r in probe.running:
                r.add_tokens(0, 1)
                r.prefilled += 1
        # 33 is the brute-force answer above: the first step at which the pool
        # refuses a token to one of the running requests. It was 47 while an
        # admission had to clear a watermark, which held two of the four
        # siblings out of the batch for longer.
        assert steps == first == 33, f"analytic {steps!r} vs brute {first!r}."

    def test_an_align_decode_segment_prunes_snapshots_as_it_goes(self):
        inst = _inst("align", kv_blocks=30)
        for rid in range(4):
            inst.add_request(_ereq(rid, 16, rid + 1, target_len=100), t=float(rid))
        inst.advance_one_event(version=0)
        inst.commit_last_event()
        assert len(inst.running) == 4
        inst.advance_one_event(version=0)
        inst.commit_last_event()
        assert inst.running, "the decode segment should stop before completion."
        assert inst.running[0].prefilled > 16 + B
        for r in inst.running:
            assert inst.kv.linear.blocks_held(r) <= 2, (
                f"request {r.rid} holds {inst.kv.linear.blocks_held(r)} state "
                f"blocks after a decode segment."
            )

    def test_a_collapsed_decode_segment_caches_what_a_per_step_loop_does(self):
        def prefilled_pair():
            inst = _inst("align", kv_blocks=200)
            for rid in range(2):
                inst.add_request(_ereq(rid, 2 * B, rid + 1, target_len=120), t=float(rid))
            while inst.waiting:
                inst.advance_one_event(version=0)
                inst.commit_last_event()
            return inst

        def snapshots(inst):
            return (
                sorted(h for h in inst.kv.pool._hash_to_block if h[0] in ("sp", "sr")),
                dict(inst.kv.linear._cached),
            )

        collapsed = prefilled_pair()
        collapsed._decode_segment(0, 40)
        stepwise = prefilled_pair()
        for _ in range(40):
            stepwise._decode_segment(0, 1)
        assert snapshots(collapsed) == snapshots(stepwise)
        assert len(snapshots(collapsed)[0]) > 2, (
            "the segment crossed no boundary, so the comparison proves nothing."
        )

    def test_an_align_decode_segment_undoes(self):
        inst = _inst("align", kv_blocks=30)
        for rid in range(4):
            inst.add_request(_ereq(rid, 16, rid + 1, target_len=100), t=float(rid))
        inst.advance_one_event(version=0)
        inst.commit_last_event()
        before = (
            inst.blocks_used(),
            inst.kv.pool.free_list_ids(),
            [(r.rid, r.prefilled, r.generated) for r in inst.running],
            [inst.kv.linear.held_indices(r) for r in inst.running],
        )
        assert inst.advance_one_event(version=0) is not None
        inst.undo_last_event()
        after = (
            inst.blocks_used(),
            inst.kv.pool.free_list_ids(),
            [(r.rid, r.prefilled, r.generated) for r in inst.running],
            [inst.kv.linear.held_indices(r) for r in inst.running],
        )
        assert after == before


class TestSharedPrefixJunction:
    """Marconi pinning: a sibling stops where the next one can resume."""

    def _siblings(self):
        # A chunk cap of four blocks makes the first sibling prefill its eight
        # blocks in two chunks, so the second one has a snapshot to hit.
        inst = _inst("align", kv_blocks=200, chunk_cap=4 * B)
        sibs = [_ereq(rid, 8 * B, 7, target_len=8) for rid in range(3)]
        for req in sibs:
            inst.add_request(req, t=float(req.rid))
        return inst, sibs

    def _step(self, inst):
        inst.advance_one_event(version=0)
        inst.commit_last_event()

    def test_a_sibling_stops_at_the_junction_so_the_next_one_resumes_there(self):
        inst, (first, second, third) = self._siblings()
        for _ in range(3):
            self._step(inst)
        assert first.prefix_hit_tokens == 0, "nothing was cached when it started"
        assert second.prefix_hit_tokens == 4 * B, "the snapshot the first chunk left"
        assert second.shared_prefix_boundary == 7 * B, (
            "the attention group reached three blocks further than the state group"
        )
        assert third.prefix_hit_tokens == 7 * B, (
            "the second sibling stopped at the junction, so the whole attention hit resumes"
        )

    def test_a_snapshot_written_this_step_is_invisible_until_the_next(self):
        inst, (first, second, _) = self._siblings()
        self._step(inst)
        assert first.prefilled == 4 * B
        assert inst.kv.pool.cached_block(state_block_hash_at(second, B, 3)) is not None, (
            "the snapshot the second sibling would hit is in the pool"
        )
        assert second.prefilled == 0 and second.prefix_hit_tokens == 0, (
            "a snapshot hashed in this step cannot be scheduled against"
        )
        self._step(inst)
        assert second.prefix_hit_tokens == 4 * B, "the next step reuses it"

    def test_an_undone_step_restores_the_junction(self):
        inst, (_, second, _) = self._siblings()
        self._step(inst)
        assert inst.advance_one_event(version=0) is not None
        assert second.shared_prefix_boundary == 7 * B
        inst.undo_last_event()
        assert second.shared_prefix_boundary == 0, (
            "a discarded event must not leave a junction that clips the next chunk"
        )


# --- C++ mirror parity -----------------------------------------------------


def _load_cpp():
    return pytest.importorskip("srl._engine_cpp")


def _norm_hash(tag, *rest):
    """A Python hash tuple as the C++ four-tuple `(is_shared, id, index, is_state)`."""
    return (tag in ("p", "sp"), rest[0], rest[1], tag in ("sp", "sr"))


def _py_debug_state(inst):
    kv = inst.kv
    pool = kv.pool
    linear_held = {}
    linear_cached = {}
    if kv.linear is not None:
        for rid, held in kv.linear._held.items():
            linear_held[rid] = sorted((j, b.block_id) for j, b in held.items())
        linear_cached = dict(kv.linear._cached)

    def norm(h):
        return None if h is None else _norm_hash(*h)

    return {
        "free_list": pool.free_list_ids(),
        "free_list_reverse": pool.free_list_ids_reversed(),
        "held": {rid: [b.block_id for b in blocks] for rid, blocks in kv._held.items()},
        "n_cached": dict(kv._n_cached),
        "hash_map": {_norm_hash(*h): b.block_id for h, b in pool._hash_to_block.items()},
        "blocks": [(b.ref_cnt, norm(b.block_hash)) for b in pool.blocks],
        "eviction_count": pool.eviction_count,
        "linear_held": {rid: sorted(items) for rid, items in linear_held.items()},
        "linear_cached": linear_cached,
    }


def _cpp_debug_state(inst):
    raw = inst.debug_kv_state()
    shared = raw["hash_map"]
    out = dict(raw)
    out["hash_map"] = {tuple(k): v for k, v in shared.items()}
    out["blocks"] = [(ref, None if h is None else tuple(h)) for ref, h in raw["blocks"]]
    out["linear_held"] = {
        rid: sorted(tuple(item) for item in items) for rid, items in raw["linear_held"].items()
    }
    out["linear_cached"] = dict(raw["linear_cached"])
    return out


def _full_state(inst, *, cpp: bool):
    debug = _cpp_debug_state(inst) if cpp else _py_debug_state(inst)
    return {
        "t_local": inst.t_local,
        "waiting": [r.rid for r in inst.waiting],
        "running": [r.rid for r in inst.running],
        "n_completed": len(inst.completed),
        "n_preemptions": inst.n_preemptions,
        "blocks_used": inst.blocks_used(),
        "free_blocks": inst.free_blocks(),
        "queries": inst.kv_queries if cpp else inst.kv.queries,
        "hits": inst.kv_hits if cpp else inst.kv.hits,
        "reqs": sorted(
            (
                r.rid,
                r.prefilled,
                r.generated,
                r.num_preemptions,
                r.prefix_hit_tokens,
                r.shared_prefix_boundary,
            )
            for r in (*inst.waiting, *inst.running)
        ),
        "kv": debug,
    }


def _cpp_instance(mode, kv_blocks, caching=True, token_budget=4096, max_concurrency=64):
    cpp = _load_cpp()
    return cpp.CppRolloutInstance(
        cost=cpp.PyWrappedCostModel(UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7)),
        token_budget=token_budget,
        kv_blocks=kv_blocks,
        block_size=B,
        max_concurrency=max_concurrency,
        enable_prefix_caching=caching,
        mamba_cache_mode=mode,
    )


def _add_pair(inst, req, t, cpp):
    if cpp:
        inst.add_request(
            _load_cpp().CppRequest(
                rid=req.rid,
                prompt_len=req.prompt_len,
                target_len=req.target_len,
                v_traj=req.v_traj,
                group_id=req.group_id,
                source_group_id=req.source_group_id,
            ),
            t=float(t),
        )
    else:
        inst.add_request(req, t=float(t))


def _event_shape(inst, ev):
    if ev is None:
        return None
    return (
        ev.kind.name,
        ev.t,
        sorted(r.rid for r in ev.completed),
        sorted(r.rid for r in ev.preempted),
    )


@pytest.mark.parametrize("mode", ["off", "none", "align"])
@pytest.mark.parametrize("caching", [True, False])
@pytest.mark.parametrize("kv_blocks", [14, 24, 60])
def test_cpp_matches_python_state_in_every_mode(mode, caching, kv_blocks):
    py_inst = _inst(
        mode,
        kv_blocks=kv_blocks,
        max_concurrency=64,
        enable_prefix_caching=caching,
    )
    cpp_inst = _cpp_instance(
        mode, kv_blocks, caching=caching, max_concurrency=64
    )
    specs = [
        (0, 32, 7, 96),
        (1, 32, 7, 64),
        (2, 112, 7, 48),
        (3, 48, 3, 80),
        (4, 80, 5, 64),
        (5, 16, 7, 120),
    ]
    for rid, prompt, group, target in specs:
        _add_pair(py_inst, _ereq(rid, prompt, group, target), rid, cpp=False)
        cpp_req = _load_cpp().CppRequest(
            rid=rid,
            prompt_len=prompt,
            target_len=target,
            v_traj=0,
            group_id=group,
            source_group_id=group,
        )
        cpp_inst.add_request(cpp_req, t=float(rid))

    steps = 0
    for step in range(400):
        py_ev = py_inst.advance_one_event(version=step % 3)
        cpp_ev = cpp_inst.advance_one_event(version=step % 3)
        if py_ev is None:
            assert cpp_ev is None, f"step {step}: Python idle, C++ not."
            break
        assert cpp_ev is not None, f"step {step}: C++ idle, Python not."
        assert _event_shape(py_inst, py_ev) == _event_shape(cpp_inst, cpp_ev), (
            f"step {step}: events differ: {_event_shape(py_inst, py_ev)} vs "
            f"{_event_shape(cpp_inst, cpp_ev)}."
        )
        py_inst.commit_last_event()
        cpp_inst.commit_last_event()
        py_state = _full_state(py_inst, cpp=False)
        cpp_state = _full_state(cpp_inst, cpp=True)
        assert py_state == cpp_state, (
            f"step {step}: state diverged.\nPython: {py_state}\nC++: {cpp_state}"
        )
        steps += 1
        if not py_inst.running and not py_inst.waiting:
            break
    assert steps > 2, "The fixture finished too quickly to exercise the engine."


@pytest.mark.parametrize("mode", ["none", "align"])
def test_cpp_matches_python_undo_in_state_modes(mode):
    py_inst = _inst(mode, kv_blocks=18, max_concurrency=64)
    cpp_inst = _cpp_instance(mode, 18, max_concurrency=64)
    for rid, prompt, group, target in [(0, 32, 7, 96), (1, 32, 7, 64), (2, 80, 7, 48), (3, 16, 3, 80)]:
        py_inst.add_request(_ereq(rid, prompt, group, target), t=float(rid))
        cpp_inst.add_request(
            _load_cpp().CppRequest(
                rid=rid,
                prompt_len=prompt,
                target_len=target,
                v_traj=0,
                group_id=group,
                source_group_id=group,
            ),
            t=float(rid),
        )

    undone = 0
    for step in range(120):
        py_before = _full_state(py_inst, cpp=False)
        cpp_before = _full_state(cpp_inst, cpp=True)
        py_ev = py_inst.advance_one_event(version=0)
        cpp_ev = cpp_inst.advance_one_event(version=0)
        if py_ev is None:
            assert cpp_ev is None
            break
        py_inst.undo_last_event()
        cpp_inst.undo_last_event()
        undone += 1
        assert _full_state(py_inst, cpp=False) == py_before, f"Python undo diverged at step {step}."
        assert _full_state(cpp_inst, cpp=True) == cpp_before, f"C++ undo diverged at step {step}."

        py_inst.advance_one_event(version=0)
        cpp_inst.advance_one_event(version=0)
        py_inst.commit_last_event()
        cpp_inst.commit_last_event()
        assert _full_state(py_inst, cpp=False) == _full_state(cpp_inst, cpp=True), (
            f"state diverged after replay at step {step}."
        )
        if not py_inst.running and not py_inst.waiting:
            break
    assert undone > 2, f"Expected at least 2 undone events, got {undone}."


@pytest.mark.parametrize("mode", ["none", "align"])
def test_a_pickled_cpp_instance_carries_linear_state(mode):
    import pickle

    cpp_inst = _cpp_instance(mode, 40, max_concurrency=64)
    for rid, prompt, group, target in [(0, 32, 7, 96), (1, 32, 7, 64), (2, 48, 7, 48)]:
        cpp_inst.add_request(
            _load_cpp().CppRequest(
                rid=rid,
                prompt_len=prompt,
                target_len=target,
                v_traj=0,
                group_id=group,
                source_group_id=group,
            ),
            t=float(rid),
        )
    for _ in range(3):
        assert cpp_inst.advance_one_event(version=0) is not None
        cpp_inst.commit_last_event()
    raw = cpp_inst.debug_kv_state()
    assert raw["linear_held"], "No linear state was held, so the pickle would prove nothing."
    if mode == "align":
        assert raw["linear_cached"], "No snapshot was cached, so the pickle would prove nothing."

    clone = pickle.loads(pickle.dumps(cpp_inst))
    assert clone.mamba_cache_mode == mode
    assert clone.debug_kv_state() == raw

    for inst in (cpp_inst, clone):
        for step in range(400):
            ev = inst.advance_one_event(version=step % 3)
            if ev is None:
                break
            inst.commit_last_event()
    assert _full_state(clone, cpp=True) == _full_state(cpp_inst, cpp=True)
    assert clone.blocks_used() == 0


class TestHitAliasing:
    def test_a_hit_block_is_reserved_before_state_allocation(self):
        mgr = KvCacheManager(num_blocks=16, block_size=B, mamba_cache_mode="align")
        a = _req(1, 80, 1)
        assert mgr.allocate_slots(a, n_tokens=80, full_sequence_must_fit=False) is not None
        mgr.free(a)
        c = _req(2, 48, 2)
        assert mgr.allocate_slots(c, n_tokens=48, full_sequence_must_fit=False) is not None
        mgr.free(c)

        mgr.new_step_starts()
        b = _req(3, 96, 1)
        hit = mgr.preview_hit(b)
        assert hit.tokens == 80 and hit.state_block is not None
        attn_hashes = [blk.block_hash for blk in hit.attention_blocks]
        state_hash = hit.state_block.block_hash
        assert mgr.allocate_slots(
            b, n_tokens=96 - hit.tokens, hit=hit, full_sequence_must_fit=False
        ) is not None

        attn_ids = {blk.block_id for blk in mgr._held[b.rid]}
        state_ids = {blk.block_id for blk in mgr.linear.held_blocks(b)}
        assert attn_ids.isdisjoint(state_ids), "A block belongs to both groups."
        assert [blk.block_hash for blk in hit.attention_blocks] == attn_hashes
        assert hit.state_block.block_hash == state_hash

    def test_an_align_hit_allocation_undoes(self):
        mgr = KvCacheManager(num_blocks=16, block_size=B, mamba_cache_mode="align")
        a = _req(1, 80, 1)
        mgr.allocate_slots(a, n_tokens=80, full_sequence_must_fit=False)
        mgr.free(a)
        c = _req(2, 48, 2)
        mgr.allocate_slots(c, n_tokens=48, full_sequence_must_fit=False)
        mgr.free(c)
        mgr.new_step_starts()
        b = _req(3, 96, 1)
        hit = mgr.preview_hit(b)

        def snap():
            return (
                mgr.pool.num_free_blocks,
                mgr.pool.free_list_ids(),
                mgr.pool.free_list_ids_reversed(),
                [(blk.ref_cnt, blk.block_hash) for blk in mgr.pool.blocks],
                {h: blk.block_id for h, blk in mgr.pool._hash_to_block.items()},
                {rid: [blk.block_id for blk in blks] for rid, blks in mgr._held.items()},
                {
                    rid: sorted((j, blk.block_id) for j, blk in held.items())
                    for rid, held in mgr.linear._held.items()
                },
                dict(mgr.linear._cached),
                mgr.pool.eviction_count,
            )

        before = snap()
        log = UndoLog()
        assert mgr.allocate_slots(
            b, n_tokens=96 - hit.tokens, hit=hit, full_sequence_must_fit=False, recorder=log
        ) is not None
        log.rollback()
        assert snap() == before


class TestPruneCrediting:
    def test_a_crossing_non_oldest_request_credits_pruned_state(self):
        inst, cost = _row_inst(7)
        old = _ereq(1, 64, 1, target_len=64)
        # `new` is a decoder sitting exactly on its second block boundary, so
        # its next token needs a block and its stale snapshot funds it.
        new = _ereq(2, 32, 2, target_len=64)
        old.dispatch_time = 0.0
        new.dispatch_time = 1.0
        inst.kv.allocate_slots(old, n_tokens=10, full_sequence_must_fit=False)
        old.prefilled = 10
        # Two chunks, so block 0 stopped being the running state and is prunable.
        inst.kv.allocate_slots(new, n_tokens=16, full_sequence_must_fit=False)
        new.prefilled = 16
        inst.kv.allocate_slots(new, n_tokens=16, full_sequence_must_fit=False)
        new.prefilled = 32
        inst.running = [old, new]
        assert inst.free_blocks() == 1
        assert inst.kv.linear.freed_by_prune(new, 32) == 1

        rows = _step_rows(inst, cost)
        assert (2, 32, 32, 1) in rows, "The crossing request did not decode."

    def test_shared_snapshot_pruned_by_two_holders_frees_once(self):
        inst, cost = _row_inst(9)
        first = _ereq(1, 64, 7, target_len=64)
        second = _ereq(2, 64, 7, target_len=64)
        waiting = _ereq(3, 16, 3, target_len=1)
        first.dispatch_time = 0.0
        second.dispatch_time = 1.0
        # The snapshot at boundary 2 exists only because a chunk ended there.
        inst.kv.allocate_slots(first, n_tokens=32, full_sequence_must_fit=False)
        first.prefilled = 32
        inst.kv.allocate_slots(first, n_tokens=1, full_sequence_must_fit=False)
        first.prefilled = 33
        inst.kv.new_step_starts()
        hit = inst.kv.preview_hit(second)
        assert hit.tokens == 32 and hit.state_block is not None
        inst.kv.allocate_slots(second, n_tokens=0, hit=hit, full_sequence_must_fit=False)
        second.prefilled = hit.tokens
        inst.kv.allocate_slots(second, n_tokens=1, full_sequence_must_fit=False)
        second.prefilled = 33
        inst.running = [first, second]
        inst.waiting = type(inst.waiting)([waiting])
        assert inst.free_blocks() == 2
        shared = inst.kv.linear.held_blocks(first)[0]
        assert shared.ref_cnt == 2
        assert inst.kv.linear.held_blocks(second)[0] is shared

        rows = _step_rows(inst, cost)
        assert any(row[0] == 3 for row in rows), "The waiting request was not admitted."


class TestLinearStateGuards:
    def test_block_size_must_be_positive(self):
        pool = BlockPool(10)
        with pytest.raises(ValueError, match="block_size"):
            LinearStateManager(pool, 0, "align")

    def test_a_hit_state_block_needs_a_non_negative_index(self):
        pool, mgr = _mgr("align")
        req = _req(1, 40, 7)
        block = pool.new_blocks(1, NULL_RECORDER)[0]
        with pytest.raises(ValueError, match="hit_state_index"):
            mgr.allocate(req, 0, 16, None, block, NULL_RECORDER)
        with pytest.raises(ValueError, match="hit_state_index"):
            mgr.allocate(req, 0, 16, -1, block, NULL_RECORDER)


class _RowSchedule(ScheduledCostModel[tuple]):
    parallelism = SimpleNamespace(tp=1)
    reject = None

    def __init__(self):
        self.rows = []

    def predict(self, workload):
        raise AssertionError("A scheduled model received a scalar query.")

    def new_step_history(self, tp):
        return ()

    def scheduled_time(self, requests, history):
        rows = tuple(requests)
        self.rows.append(rows)
        if not rows:
            return 0.0, history
        return 1.0, history + (rows,)


def _row_inst(kv_blocks: int):
    cost = _RowSchedule()
    inst = PythonRolloutInstance(
        cost=cost,
        token_budget=4096,
        kv_blocks=kv_blocks,
        block_size=B,
        max_concurrency=64,
        enable_prefix_caching=True,
        mamba_cache_mode="align",
    )
    return inst, cost


def _step_rows(inst, cost):
    cost.rows.clear()
    inst._open_log()
    inst._engine_step(0)
    rows = cost.rows[0] if cost.rows else ()
    inst.undo_last_event()
    return rows
