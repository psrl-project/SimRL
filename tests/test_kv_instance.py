"""Tests for prefix caching inside the rollout engine instance."""

from __future__ import annotations

import random

import pytest

from srl.component.rollout.engine import PythonRolloutInstance, Request, is_decoding
from srl.component.rollout.engine.eviction import build_eviction
from srl.component.rollout.engine.kv.decode_bound import decode_segment_bound
from srl.cost.rollout import UnifiedRoofline

pytestmark = pytest.mark.core


def _inst(**kwargs) -> PythonRolloutInstance:
    defaults = dict(
        cost=UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7),
        token_budget=8192,
        kv_blocks=1000,
        block_size=16,
    )
    defaults.update(kwargs)
    return PythonRolloutInstance(**defaults)


def _req(rid: int, prompt_len: int, source_group_id: int, target_len: int = 64) -> Request:
    return Request(
        rid=rid,
        prompt_len=prompt_len,
        target_len=target_len,
        v_traj=0,
        group_id=source_group_id,
        source_group_id=source_group_id,
    )


class TestOccupancyComesFromThePool:
    def test_an_idle_instance_holds_nothing(self):
        inst = _inst()
        assert inst.blocks_used() == 0
        assert inst.free_blocks() == 1000

    def test_admitting_then_prefilling_charges_blocks(self):
        inst = _inst()
        assert inst.add_request(_req(rid=1, prompt_len=150, source_group_id=1), t=0.0)
        inst.advance_one_event(version=0)
        assert inst.blocks_used() > 0
        assert inst.blocks_used() + inst.free_blocks() == 1000

    def test_the_pool_and_the_instance_agree_after_a_full_run(self):
        inst = _inst()
        for rid in range(4):
            assert inst.add_request(_req(rid=rid, prompt_len=150, source_group_id=rid), t=0.0)
        for _ in range(200):
            if inst.advance_one_event(version=0) is None:
                break
        assert len(inst.completed) == 4
        assert inst.blocks_used() == 0, "every retired request released its blocks"

    def test_the_pool_is_the_source_of_truth_for_occupancy(self):
        """Not a sum derived from `prefilled`. The distinction matters once
        blocks are shared: two requests holding one block must be counted once,
        which a per-request sum cannot do."""
        inst = _inst()
        assert inst.add_request(_req(rid=1, prompt_len=150, source_group_id=1), t=0.0)
        inst.advance_one_event(version=0)
        assert inst.blocks_used() == inst.kv.num_used_blocks
        assert inst.free_blocks() == inst.kv.num_free_blocks


def _instance_state(inst) -> tuple:
    """Everything an undo must restore, pool included.

    Occupancy alone is too weak: a block returned to the wrong free-list slot
    keeps `blocks_used()` correct while rewriting LRU order, which then decides
    every later eviction.
    """
    return (
        inst.t_local,
        [r.rid for r in inst.waiting],
        [r.rid for r in inst.running],
        len(inst.completed),
        len(inst.step_stats),
        inst.n_preemptions,
        inst.blocks_used(),
        inst.kv.pool.free_list_ids(),
        inst.kv.pool.eviction_count,
        inst.kv.queries,
        inst.kv.hits,
        [
            (r.rid, r.prefilled, r.generated, r.prefix_hit_tokens)
            for r in (*inst.waiting, *inst.running)
        ],
    )


class TestUndoRestoresThePool:
    def test_undoing_an_event_restores_the_whole_instance(self):
        """simulator.py:358 undoes every speculatively advanced event that does
        not commit, so this is a live path rather than a safety net."""
        inst = _inst()
        assert inst.add_request(_req(rid=1, prompt_len=150, source_group_id=1), t=0.0)
        inst.advance_one_event(version=0)
        before = _instance_state(inst)

        inst.advance_one_event(version=0)
        inst.undo_last_event()
        assert _instance_state(inst) == before

    def test_undoing_restores_the_free_list_order_not_just_the_count(self):
        inst = _inst()
        # Staggered target_len: each closed-form decode segment retires one
        # request, so work stays in flight across many events.
        for rid in range(8):
            assert inst.add_request(
                _req(rid=rid, prompt_len=150, source_group_id=rid, target_len=64 * (rid + 1)),
                t=0.0,
            )
        for _ in range(3):
            inst.advance_one_event(version=0)
        order_before = inst.kv.pool.free_list_ids()

        assert inst.advance_one_event(version=0) is not None, "needs a live event"
        inst.undo_last_event()
        assert inst.kv.pool.free_list_ids() == order_before

    def test_undoing_restores_hit_bookkeeping(self):
        """queries and hits are compared against vllm:prefix_cache_* counters,
        so an uncommitted event must not inflate them."""
        inst = _inst()
        for rid in range(4):
            assert inst.add_request(_req(rid=rid, prompt_len=150, source_group_id=7), t=0.0)
        inst.advance_one_event(version=0)
        before = (inst.kv.queries, inst.kv.hits)

        inst.advance_one_event(version=0)
        inst.undo_last_event()
        assert (inst.kv.queries, inst.kv.hits) == before

    def test_repeated_advance_and_undo_does_not_drift(self):
        """Twenty speculative advances, each rolled back. The driver does this
        every iteration: it advances every instance and keeps only one."""
        inst = _inst()
        for rid in range(8):
            assert inst.add_request(
                _req(rid=rid, prompt_len=150, source_group_id=rid, target_len=64 * (rid + 1)),
                t=0.0,
            )
        for _ in range(3):
            inst.advance_one_event(version=0)
        baseline = _instance_state(inst)
        for _ in range(20):
            assert inst.advance_one_event(version=0) is not None, "needs a live event"
            inst.undo_last_event()
        assert _instance_state(inst) == baseline

    def test_a_decode_segment_is_undoable_too(self):
        """A decode segment advances every running request by k tokens at once,
        touching up to the whole pool. It must reverse like any other event."""
        inst = _inst()
        assert inst.add_request(
            _req(rid=1, prompt_len=150, source_group_id=1, target_len=512), t=0.0
        )
        for _ in range(20):
            inst.advance_one_event(version=0)
            if not inst.waiting:
                break
        before = _instance_state(inst)

        inst.advance_one_event(version=0)
        inst.undo_last_event()
        assert _instance_state(inst) == before

    def test_an_idle_instance_drops_its_stale_snapshot(self):
        """A snapshot must exist exactly while an uncommitted event is in
        flight. Otherwise an undo after an idle call rewinds to whichever event
        came before, which is a silent corruption rather than a no-op."""
        inst = _inst()
        assert inst.add_request(_req(rid=1, prompt_len=150, source_group_id=1), t=0.0)
        while inst.advance_one_event(version=0) is not None:
            pass
        assert inst._log is None

    def test_committed_advancement_leaves_no_snapshot(self):
        """`advance_to` commits as it goes and passes NULL_RECORDER, so it pays
        nothing for recording and leaves nothing behind to undo."""
        inst = _inst()
        assert inst.add_request(_req(rid=1, prompt_len=150, source_group_id=1), t=0.0)
        inst.advance_to(t_limit=1e9, version=0)
        assert inst._log is None


class TestWithinGroupPromptReuse:
    def test_siblings_pay_for_the_shared_prompt_once(self):
        """The limitation in docs/reference/limitations.md: 'When a prompt has n
        sampled responses, the simulator charges prefill n times.' At
        prompt_len=150 with block_size=16 the shared part is 9 full blocks over
        144 tokens, so seven of eight siblings skip 144 tokens each."""
        inst = _inst()
        for rid in range(8):
            assert inst.add_request(_req(rid=rid, prompt_len=150, source_group_id=99), t=0.0)
        for _ in range(500):
            if inst.advance_one_event(version=0) is None:
                break

        assert len(inst.completed) == 8
        saved = sum(r.prefix_hit_tokens for r in inst.completed)
        assert saved == 7 * 144

    def test_prompt_prefill_drops_to_the_predicted_token_count(self):
        inst = _inst()
        for rid in range(8):
            assert inst.add_request(_req(rid=rid, prompt_len=150, source_group_id=99), t=0.0)
        for _ in range(500):
            if inst.advance_one_event(version=0) is None:
                break

        prompt_work = sum(s.n_prefill_computed for s in inst.step_stats)
        assert prompt_work == 150 + 7 * 6, "150 cold, then six private tokens each"

    def test_different_prompts_share_nothing(self):
        inst = _inst()
        for rid in range(8):
            assert inst.add_request(_req(rid=rid, prompt_len=150, source_group_id=rid), t=0.0)
        for _ in range(500):
            if inst.advance_one_event(version=0) is None:
                break
        assert sum(r.prefix_hit_tokens for r in inst.completed) == 0

    def test_disabling_prefix_caching_restores_the_old_cost(self):
        inst = _inst(enable_prefix_caching=False)
        for rid in range(8):
            assert inst.add_request(_req(rid=rid, prompt_len=150, source_group_id=99), t=0.0)
        for _ in range(500):
            if inst.advance_one_event(version=0) is None:
                break
        assert sum(r.prefix_hit_tokens for r in inst.completed) == 0
        assert sum(s.n_prefill_computed for s in inst.step_stats) == 8 * 150

    def test_a_shared_block_is_counted_once_in_occupancy(self):
        """The reason occupancy had to move into the pool: a per-request sum
        would charge each sibling for the blocks they share."""
        inst = _inst()
        for rid in range(8):
            assert inst.add_request(_req(rid=rid, prompt_len=150, source_group_id=99), t=0.0)
        inst.advance_one_event(version=0)
        # 9 shared prompt blocks plus one private tail block per sibling.
        assert inst.blocks_used() == 9 + 8


class TestWeightSyncClearsHashes:
    def test_abort_all_frees_blocks_and_clears_the_hash_map(self):
        """PSRL's pause_for_sync aborts every request, then pull_model calls
        reset_prefix_cache. Both steps, in that order."""
        inst = _inst()
        for rid in range(4):
            assert inst.add_request(_req(rid=rid, prompt_len=160, source_group_id=5), t=0.0)
        for _ in range(50):
            inst.advance_one_event(version=0)

        inst.abort_all()
        assert inst.blocks_used() == 0
        assert inst.kv.pool.cached_block(("p", 5, 0)) is None

    def test_a_resumed_group_still_hits_on_the_shared_prompt(self):
        """The post-sync hit rate is not zero: the first sibling repopulates
        the prompt hashes and the rest hit them. This is the mechanism behind
        the 9% measured in outputs/simulate/SMG_LOOPBACK_FIX.md."""
        inst = _inst(kv_blocks=4000)
        for rid in range(4):
            assert inst.add_request(
                _req(rid=rid, prompt_len=160, source_group_id=5, target_len=512), t=0.0
            )
        for _ in range(3):
            inst.advance_one_event(version=0)
        inst.abort_all()
        saved_before = sum(r.prefix_hit_tokens for r in inst.waiting)

        for _ in range(200):
            if inst.advance_one_event(version=1) is None:
                break
        saved_after = sum(
            r.prefix_hit_tokens for r in (*inst.waiting, *inst.running, *inst.completed)
        )
        assert saved_after > saved_before, "siblings hit the repopulated prompt blocks"

    def test_an_agentic_round_boundary_keeps_hashes(self):
        """`cancel(keep_tokens=True)` is the agentic round boundary: free the
        blocks, keep the hashes, so the next round hits. This is the interface
        the agentic spec builds on, and the reason free and reset are separate."""
        inst = _inst()
        req = _req(rid=1, prompt_len=160, source_group_id=5)
        assert inst.add_request(req, t=0.0)
        inst.advance_one_event(version=0)

        inst.cancel([req], keep_tokens=True)
        assert inst.blocks_used() == 0
        assert inst.kv.pool.cached_block(("p", 5, 0)) is not None


class TestThePoolNeverOvercommits:
    """The pool is authoritative, so `prefilled` must never run past it.

    The old accounting derived occupancy from `prefilled`, so a step could
    advance into blocks it had not reserved and detect the overflow afterwards.
    With a real pool that silently desynchronises the two: a request reports a
    2000-token context while holding blocks for 600, and every occupancy number
    downstream is wrong. These tests pin the invariant at the three places a
    step can advance: a prefill chunk, a per-token decode inside a prefill step,
    and a closed-form decode segment.
    """

    @staticmethod
    def _derived_blocks(inst) -> int:
        """What occupancy would be if each request held its context privately."""
        from srl.component.rollout.engine import blocks_for

        return sum(
            blocks_for(r.prefilled, inst.block_size)
            for r in (*inst.waiting, *inst.running)
        )

    def test_held_blocks_cover_every_context_under_moderate_pressure(self):
        """The shape that actually catches an unreserved advance.

        With caching off nothing is shared, so the pool's occupancy must equal
        the per-request sum at every step. Reverting either the prefill or the
        decode guard makes this drift by 9 blocks. The 8-request shapes happen to
        be immune, which is why the count and capacity matter here.
        """
        inst = _inst(kv_blocks=500, max_concurrency=1024, enable_prefix_caching=False)
        for rid in range(32):
            assert inst.add_request(
                _req(rid=rid, prompt_len=200, source_group_id=rid, target_len=500), t=0.0
            )
        for _ in range(1500):
            if inst.advance_one_event(version=0) is None:
                break
            assert inst.blocks_used() == self._derived_blocks(inst)
            assert inst.blocks_used() <= inst.kv_blocks

    def test_held_blocks_cover_every_context_at_the_baseline_shape(self):
        """64 requests of the aligned baseline's own length, squeezed. Drifts by
        21 blocks without the guards."""
        inst = _inst(kv_blocks=1000, max_concurrency=1024, enable_prefix_caching=False)
        for rid in range(64):
            assert inst.add_request(
                _req(rid=rid, prompt_len=137, source_group_id=rid, target_len=10240),
                t=0.0,
            )
        for _ in range(1500):
            if inst.advance_one_event(version=0) is None:
                break
            assert inst.blocks_used() == self._derived_blocks(inst)
            assert inst.blocks_used() <= inst.kv_blocks

    def test_occupancy_never_exceeds_capacity_when_far_oversubscribed(self):
        """8 requests of 137+2000 tokens need 1072 blocks against a 200 cap, so
        the pool must refuse and preempt rather than overcommit."""
        inst = _inst(kv_blocks=200, max_concurrency=1024)
        for rid in range(8):
            assert inst.add_request(
                _req(rid=rid, prompt_len=137, source_group_id=rid, target_len=2000), t=0.0
            )
        for _ in range(2000):
            if inst.advance_one_event(version=0) is None:
                break
            assert inst.blocks_used() <= inst.kv_blocks

    def test_a_feasible_workload_still_completes(self):
        """The refusal path must not turn into a livelock when the work fits.
        Staggered lengths so decode segments are interrupted and blocks grow."""
        inst = _inst(kv_blocks=4000, max_concurrency=1024)
        for rid in range(8):
            assert inst.add_request(
                _req(
                    rid=rid,
                    prompt_len=137,
                    source_group_id=rid,
                    target_len=200 * (rid + 1),
                ),
                t=0.0,
            )
        for _ in range(5000):
            if inst.advance_one_event(version=0) is None:
                break
        assert len(inst.completed) == 8
        assert inst.n_preemptions == 0, "ample capacity should need no preemption"
        assert inst.blocks_used() == 0

    def test_advance_to_also_respects_capacity(self):
        """`advance_to` is the committed path and shares the decode logic, so it
        needs the same guarantee."""
        inst = _inst(kv_blocks=200, max_concurrency=1024, enable_prefix_caching=False)
        for rid in range(8):
            assert inst.add_request(
                _req(rid=rid, prompt_len=137, source_group_id=rid, target_len=2000), t=0.0
            )
        for _ in range(50):
            inst.advance_to(t_limit=inst.t_local + 0.5, version=0)
            assert inst.blocks_used() <= inst.kv_blocks
            assert inst.blocks_used() == self._derived_blocks(inst)


class TestExhaustionAccountsForSharing:
    """`decode_segment_bound` must measure growth, not an absolute sum.

    Its increments are residue-bucketed differences of `blocks_for`, which stay
    correct under sharing because decode only ever grows *private* blocks. Its
    intercept has to come from the pool. Summing `blocks_for(prefilled)` instead
    over-counts a shared prompt by the group size (896 against a real 134 for
    eight siblings), which reports exhaustion immediately, preempts, lets the
    request back in, and livelocks with the pool nearly empty.
    """

    @staticmethod
    def _exact(inst) -> int | None:
        """Brute force: first k whose pool occupancy would exceed capacity.

        The pool after k steps is `pool(0)` plus each running request's private
        growth, since sharing is fixed at the prompt.
        """
        from srl.component.rollout.engine import blocks_for

        cap = max((r.remaining for r in inst.running), default=0)
        if cap == 0:
            return None
        base = inst.blocks_used()
        for k in range(0, cap + 1):
            grown = base + sum(
                blocks_for(r.prefilled + k, inst.block_size)
                - blocks_for(r.prefilled, inst.block_size)
                for r in inst.running
            )
            if grown > inst.kv_blocks:
                return k
        return None

    def test_matches_brute_force_when_siblings_share_a_prompt(self):
        inst = _inst(kv_blocks=1000)
        for rid in range(8):
            inst.add_request(
                _req(rid=rid, prompt_len=2048, source_group_id=99, target_len=400), t=0.0
            )
        assert len(inst.waiting) == 8, "admission queues every request"
        for _ in range(6):
            if inst.advance_one_event(version=0) is None:
                break
            assert decode_segment_bound(inst.kv, inst.running, inst.block_size) == self._exact(inst)

    def test_matches_brute_force_without_sharing(self):
        inst = _inst(kv_blocks=1000)
        for rid in range(8):
            inst.add_request(
                _req(rid=rid, prompt_len=300, source_group_id=rid, target_len=400), t=0.0
            )
        assert len(inst.waiting) == 8, "short prompts all fit"
        for _ in range(6):
            if inst.advance_one_event(version=0) is None:
                break
            assert decode_segment_bound(inst.kv, inst.running, inst.block_size) == self._exact(inst)

    def test_a_group_with_room_to_spare_never_preempts(self):
        """The livelock guard. Eight siblings of a 2048-token prompt fit in 1000
        blocks with hundreds to spare, so preemption here is spurious."""
        inst = _inst(kv_blocks=1000)
        for rid in range(8):
            inst.add_request(
                _req(rid=rid, prompt_len=2048, source_group_id=99, target_len=400), t=0.0
            )
        for _ in range(2000):
            if inst.advance_one_event(version=0) is None:
                break
        assert inst.n_preemptions == 0, "the pool was never short of blocks"
        assert len(inst.completed) == 8, "every sibling runs to completion"

    def test_sharing_never_makes_the_estimate_optimistic(self):
        """The intercept must never be below the pool's true occupancy, or the
        estimate would authorise a step the pool cannot fund."""
        from srl.component.rollout.engine import blocks_for

        inst = _inst(kv_blocks=4000)
        for rid in range(8):
            assert inst.add_request(
                _req(rid=rid, prompt_len=2048, source_group_id=99, target_len=400), t=0.0
            )
        for _ in range(6):
            if inst.advance_one_event(version=0) is None:
                break
        derived = sum(
            blocks_for(r.prefilled, inst.block_size)
            for r in (*inst.waiting, *inst.running)
        )
        assert inst.blocks_used() <= derived, "sharing only ever lowers occupancy"


class TestAFullPoolStillMakesProgress:
    """A workload larger than the pool must run in waves, not stall.

    Two mechanisms have to agree for this, and each one alone looks fine:

    1. The step serves `running` before `waiting`, as vLLM does. Prefilling
       first takes the blocks decode then needs, so the step overflows and
       preempts the request it just admitted.
    2. A step that had to preempt admits no new work, which is vLLM's
       `if not preempted_reqs:` guard. Without it an admission takes back the
       blocks the eviction just freed and the instance oscillates.

    Capacity allows roughly 61 residents here, and the real engine's measured
    median running on this workload is 59, so the wave size is right too.
    """

    @staticmethod
    def _oversubscribed(inst) -> int:
        """Admit 128 requests of ~11k tokens each. Returns how many landed."""
        admitted = 0
        for rid in range(128):
            # Lengths near the real trace's median: prompt ~140, output ~11k.
            if inst.add_request(
                _req(rid=rid, prompt_len=140, source_group_id=rid // 8, target_len=11000),
                t=0.0,
            ):
                admitted += 1
        return admitted

    def test_an_oversubscribed_batch_drains_completely(self):
        inst = _inst(kv_blocks=31294, token_budget=12800, max_concurrency=1024)
        admitted = self._oversubscribed(inst)
        for _ in range(200_000):
            if inst.advance_one_event(version=0) is None:
                break
        assert len(inst.completed) == admitted, (
            f"stalled with {len(inst.running)} running and {len(inst.waiting)} waiting. "
            f"A pool-bound workload must run in waves rather than deadlock"
        )

    def test_the_batch_never_collapses_to_a_single_request(self):
        """The failure signature: preemption drains the batch to one request
        that holds the pool while everyone else waits forever."""
        inst = _inst(kv_blocks=31294, token_budget=12800, max_concurrency=1024)
        self._oversubscribed(inst)
        for _ in range(4000):
            if inst.advance_one_event(version=0) is None:
                break
            # Once the pool is full there should still be a real batch resident.
            if inst.free_blocks() == 0 and inst.waiting:
                assert len(inst.running) > 1, (
                    "pool full with a single resident request: the rest can never "
                    "be re-admitted, so the instance is deadlocked"
                )

    def test_an_eviction_leaves_the_batch_able_to_decode(self):
        """Preemption must clear the stall it was called for.

        Not a bound on how often preemption happens: an oversubscribed pool
        preempts often and that is correct. What must hold is that the pool can
        fund one decode token per resident afterwards, so the engine advances
        instead of re-entering the same stall with nothing changed.
        """
        inst = _inst(kv_blocks=31_294, token_budget=12_800, max_concurrency=1024)
        for rid in range(188):
            # Staggered lengths: equal-length requests retire together and
            # release in bulk, which never exercises the stall.
            req = _req(rid=rid, prompt_len=140, source_group_id=rid, target_len=11_300)
            req.generated = 9_000 + 37 * rid if rid < 60 else 100 + rid % 80
            inst.add_request(req, t=0.0)
        for _ in range(400):
            inst.advance_to(t_limit=inst.t_local + 50.0, version=0)
            if not inst.running and not inst.waiting:
                break
            if inst.free_blocks() == 0 and inst.running:
                # `advance_to` can return between a full step and the preemption it
                # forces, so run the next attempt before judging the pool.
                inst.advance_one_event(version=0)
                inst.commit_last_event()
                boundary = sum(
                    1 for r in inst.running if (r.prefilled % inst.block_size) == 0
                )
                assert inst.free_blocks() >= boundary, (
                    "The pool cannot fund one decode token per resident after the next attempt."
                )
        assert len(inst.completed) == 188, (
            f"only {len(inst.completed)} of 188 finished. A pool-bound batch must "
            f"drain in waves rather than stall"
        )

    @staticmethod
    def _full_pool_mid_block():
        """Two requests filling a 6-block pool exactly, both mid-block.

        40 prompt tokens is `ceil(40 / 16) = 3` blocks, so two of them hold all
        6. `40 % 16 == 8`, so the next decode token writes into a block each
        already holds and asks the pool for nothing.
        """
        inst = _inst(kv_blocks=6, block_size=16, enable_prefix_caching=False)
        for rid in range(2):
            assert inst.add_request(
                _req(rid=rid, prompt_len=40, source_group_id=rid, target_len=56), t=float(rid)
            )
        inst.advance_one_event(version=0)
        inst.commit_last_event()
        assert inst.free_blocks() == 0, "the fixture must fill the pool exactly"
        assert [r.prefilled for r in inst.running] == [40, 40]
        return inst

    def test_a_full_pool_alone_is_not_a_stall(self):
        """Preemption needs a refused allocation, not merely a full pool.

        Asking whether any resident *could* need a block reads a full pool as
        stalled whenever one sits on a block boundary, which at 175 running has
        probability 1.0. On the matched run that fired on 96% of a plateau's
        prefill steps, every one of which decoded 93-182 tokens. Now the pool
        itself is asked, so a mid-block batch decodes on regardless.
        """
        inst = self._full_pool_mid_block()
        event = inst.advance_one_event(version=0)
        assert event is not None and not event.preempted
        assert inst.n_preemptions == 0
        # 40 is 8 tokens into the third block, so 8 more tokens fit before
        # position 48 would need a fourth the pool cannot give.
        assert [r.generated for r in inst.running] == [8, 8]

    def test_a_refused_allocation_preempts_inside_the_step(self):
        """The converse: a resident really out of blocks evicts, in that step.

        Moving one request onto its block boundary (48 is exactly the 3 blocks
        it holds) makes its next token need a 4th block that the full pool
        cannot give, so the step evicts the back of the running queue and
        retries the same allocation.
        """
        inst = self._full_pool_mid_block()
        first, second = inst.running
        first.prefilled = 48
        event = inst.advance_one_event(version=0)
        assert event is not None
        assert event.preempted == [second], "the back of the running queue pays"
        assert list(inst.waiting) == [second] and second.prefilled == 0
        assert first.prefilled == 49, "the retry granted the block the eviction freed"

    def test_a_genuine_stall_is_still_broken_by_preemption(self):
        """The other side of the same rule: the escape must survive.

        With the deadlock path removed this workload ends at running=49,
        waiting=139 and completes nothing, so the predicate cannot simply be
        dropped once its false positives are gone.
        """
        inst = _inst(kv_blocks=31_294, token_budget=12_800, max_concurrency=1024)
        for rid in range(188):
            req = _req(rid=rid, prompt_len=140, source_group_id=rid, target_len=11_300)
            req.generated = 9_000 + 37 * rid if rid < 60 else 100 + rid % 80
            inst.add_request(req, t=float(rid))
        # Draining this batch takes ~6100 simulated seconds.
        for _ in range(2000):
            inst.advance_to(t_limit=inst.t_local + 5.0, version=0)
            if not inst.running and not inst.waiting:
                break
        assert inst.n_preemptions > 0, "a pool-bound batch has to preempt to advance"
        assert len(inst.completed) == 188, (
            f"only {len(inst.completed)} of 188 finished. The stall was never broken"
        )

    def test_a_pool_with_room_admits_everything_at_once(self):
        """The control: no admission gate may throttle a batch that fits.

        200_000 blocks against 64 prompts of 140 tokens (9 blocks each, 576
        in all) leaves `allocate_slots` nothing to refuse, so neither the
        `full_sequence_must_fit` reservation nor `max_concurrency` has any
        say and the whole batch is admitted in the first event.
        """
        inst = _inst(kv_blocks=200_000, token_budget=12800, max_concurrency=1024)
        for rid in range(64):
            assert inst.add_request(
                _req(rid=rid, prompt_len=140, source_group_id=rid // 8, target_len=2000),
                t=0.0,
            )
        inst.advance_one_event(version=0)
        assert len(inst.running) == 64, "ample capacity should admit the whole batch"
        assert inst.n_preemptions == 0


class TestTheRunningQueueHoldsInFlightPrefills:
    """vLLM appends a request to `running` the moment it is admitted.

    `waiting` then means only un-admitted and preempted, and the decode batch is
    `is_decoding`, not list membership. Every number below is read off block and
    budget arithmetic, never off the engine.
    """

    def test_an_in_flight_prefill_sits_in_running(self):
        """A 64-token prompt against a 16-token budget takes four steps.

        The first step admits the request, chunks 16 of its 64 prompt tokens,
        and leaves it in `running` owing 48 more.
        """
        inst = _inst(token_budget=16, kv_blocks=64, enable_prefix_caching=False)
        req = _req(rid=1, prompt_len=64, source_group_id=1, target_len=32)
        assert inst.add_request(req, t=0.0)
        inst.advance_one_event(version=0)
        inst.commit_last_event()

        assert [r.rid for r in inst.running] == [1]
        assert not inst.waiting
        assert req.prefilled == 16 and not is_decoding(req)
        assert inst.step_stats[-1].n_running_after == 1, "vLLM counts it as running"

    def test_an_in_flight_prefill_resumes_from_the_running_loop(self):
        """Steps two to four chunk 16 more each, then decoding starts.

        64 prompt tokens at 16 per step is exactly four chunks, so after the
        fourth `prefilled == 64 == ctx` and the fifth step is the first decode.
        """
        inst = _inst(token_budget=16, kv_blocks=64, enable_prefix_caching=False)
        req = _req(rid=1, prompt_len=64, source_group_id=1, target_len=32)
        assert inst.add_request(req, t=0.0)
        for step in range(1, 5):
            inst.advance_one_event(version=0)
            inst.commit_last_event()
            assert req.prefilled == 16 * step, f"chunk {step} of 4"
            assert [r.rid for r in inst.running] == [1]
        assert is_decoding(req) and req.generated == 0, "prefill done, nothing decoded yet"

        # With the prefill done and nothing queued, the step loop hands over to
        # the closed-form decode segment, which runs the whole 32 tokens: the
        # 96-token context needs 6 of the 64 blocks, so the pool never binds.
        inst.advance_one_event(version=0)
        inst.commit_last_event()
        assert req.generated == 32 and len(inst.completed) == 1

    def test_admission_on_an_empty_instance_is_capacity_checked(self):
        """An empty instance still checks capacity before admitting anything.

        Each 16-token prompt is exactly one block against a 4-block pool, so an
        empty instance may admit four and no more, whatever the token budget
        allows.
        """
        inst = _inst(token_budget=8192, kv_blocks=4, block_size=16, enable_prefix_caching=False)
        for rid in range(6):
            assert inst.add_request(
                _req(rid=rid, prompt_len=16, source_group_id=rid, target_len=16), t=float(rid)
            )
        assert inst.free_blocks() == 4 and not inst.running

        inst.advance_one_event(version=0)
        inst.commit_last_event()
        assert [r.rid for r in inst.running] == [0, 1, 2, 3]
        assert [r.rid for r in inst.waiting] == [4, 5]
        assert inst.free_blocks() == 0

    def test_a_step_that_preempted_admits_nothing_new(self):
        """vLLM's `if not preempted_reqs:` guard, pinned on the step that evicts.

        Two 16-token prompts and one 64-token prompt fill a 6-block pool
        exactly (1 + 1 + 4), leaving a fourth request queued. Every resident
        then sits on a block boundary, so the first request to decode needs a
        block the pool has not got and the back of the queue pays: evicting the
        64-token resident returns 4 blocks where the retry wanted 1. Two of them
        are still free when the waiting loop is reached, and the guard is the
        only reason they are not handed straight back.
        """
        inst = _inst(token_budget=8192, kv_blocks=6, block_size=16, enable_prefix_caching=False)
        for rid, prompt_len in enumerate((16, 16, 64, 16)):
            assert inst.add_request(
                _req(rid=rid, prompt_len=prompt_len, source_group_id=rid, target_len=16),
                t=float(rid),
            )
        inst.advance_one_event(version=0)
        inst.commit_last_event()
        assert [r.rid for r in inst.running] == [0, 1, 2]
        assert [r.rid for r in inst.waiting] == [3] and inst.free_blocks() == 0

        event = inst.advance_one_event(version=0)
        inst.commit_last_event()
        assert event is not None and [r.rid for r in event.preempted] == [2]
        assert [r.rid for r in inst.waiting] == [2, 3], "the victim leads the queue"
        assert [r.rid for r in inst.running] == [0, 1], "nothing was admitted in its place"
        assert [r.generated for r in inst.running] == [1, 1]
        # 4 freed, one each to requests 0 and 1 for their 17th token.
        assert inst.free_blocks() == 2

    def test_the_victim_comes_from_the_back_of_the_running_queue(self):
        """vLLM's FCFS victim is `running.pop()`, so the newest admission pays.

        Four 16-token prompts fill a 4-block pool and all four sit on a block
        boundary. Request 0's 17th token needs a second block, so request 3 is
        evicted to fund it. Request 1 then needs one too, so request 2 goes. The
        eviction order is the queue read right to left, and the oldest request
        is never reached.
        """
        inst = _inst(token_budget=8192, kv_blocks=4, block_size=16, enable_prefix_caching=False)
        for rid in range(4):
            assert inst.add_request(
                _req(rid=rid, prompt_len=16, source_group_id=rid, target_len=16), t=float(rid)
            )
        inst.advance_one_event(version=0)
        inst.commit_last_event()
        assert [r.rid for r in inst.running] == [0, 1, 2, 3]

        event = inst.advance_one_event(version=0)
        inst.commit_last_event()
        assert event is not None
        assert [r.rid for r in event.preempted] == [3, 2], "newest admission first"
        assert [r.rid for r in inst.running] == [0, 1]
        assert [r.rid for r in inst.waiting] == [2, 3], "each victim is prepended"

    def test_a_victim_already_granted_tokens_is_preempted_not_retired(self):
        """A finished decoder may be the victim a later request's refusal picks.

        `longest_ctx` ranks the whole running queue, which includes requests
        this step already granted a token. Picking one must not both preempt and
        retire it: request 0 completes on its 17th token, and request 1's next
        token is refused, so request 0 is evicted mid-step and its single decode
        token is withdrawn.

        The withdrawal step: both requests reach `ctx == 32` (`generated ==
        16`), exactly 2 of their 5-block pool. Request 0 decodes first and is
        granted a 3rd block (1 still free), reaching `ctx == 33`. Request 1
        decodes next and also needs a 3rd block, but the pool is now full
        (5 of 5), so its allocation fails. `longest_ctx` then picks the longer
        of the two residents, request 0 at `ctx == 33`, which is the request
        this very step already granted. Withdrawing that grant must leave only
        request 1's token priced (`n_decode == 1`, `n_tokens == 1`, the sum
        actually scheduled once request 0's budget is handed back) and must
        put request 0's `generated` back at 16, not 17.
        """
        inst = _inst(
            token_budget=8192,
            kv_blocks=5,
            block_size=16,
            enable_prefix_caching=False,
            eviction=build_eviction("longest_ctx"),
        )
        for rid, target in enumerate((17, 56)):
            assert inst.add_request(
                _req(rid=rid, prompt_len=16, source_group_id=rid, target_len=target),
                t=float(rid),
            )
        withdrawal_checked = False
        for _ in range(500):
            event = inst.advance_one_event(version=0)
            if event is None:
                break
            completed = {r.rid for r in event.completed}
            preempted = {r.rid for r in event.preempted}
            assert not completed & preempted, (
                f"Request(s) {completed & preempted} were both retired and preempted in one step."
            )
            if not withdrawal_checked and 0 in preempted:
                victim = next(r for r in event.preempted if r.rid == 0)
                assert victim.generated == 16, "the withdrawn token must not stick to `generated`"
                step = inst.step_stats[-1]
                assert step.n_decode == 1, "only request 1's token is still priced this step"
                assert step.n_tokens == 1, "the step's total is the sum actually scheduled"
                withdrawal_checked = True
            inst.commit_last_event()
        assert withdrawal_checked, "the fixture never reached the withdrawal step"
        completed_rids = [r.rid for r in inst.completed]
        assert sorted(completed_rids) == [0, 1], "A request completed more than once."


class TestUndoJournalComposesOverManyMutations:
    """The free list rolls back by replaying inverse operations rather than by
    snapshotting node links, so an event that mutates the same node repeatedly
    must unwind through every step. These drive a pool under real pressure,
    where one event preempts several requests and each eviction both unlinks and
    appends, which is the case a single keyed capture per node could get wrong.
    """

    def test_a_preempting_event_restores_the_pool_exactly(self):
        # A pool too small for the batch, so events preempt and each preemption
        # frees a long context: many list mutations inside one event.
        inst = _inst(kv_blocks=200, token_budget=2048)
        for rid in range(12):
            inst.add_request(
                _req(rid=rid, prompt_len=400, source_group_id=rid, target_len=600),
                t=float(rid),
            )
        undone = 0
        for _ in range(200):
            if inst.advance_one_event(version=0) is None:
                break
            inst.commit_last_event()
            before = _instance_state(inst)
            if inst.advance_one_event(version=0) is None:
                break
            inst.undo_last_event()
            assert _instance_state(inst) == before
            undone += 1
            inst.advance_one_event(version=0)
            inst.commit_last_event()
        assert undone > 20, f"only {undone} events were undone"

    def test_undo_after_an_abort_restores_free_list_order(self):
        """`abort_all` frees every resident request and resets the hash map, so
        it is the largest single-event mutation the list sees."""
        inst = _inst(kv_blocks=400)
        for rid in range(10):
            inst.add_request(
                _req(rid=rid, prompt_len=300, source_group_id=rid, target_len=400),
                t=float(rid),
            )
        for _ in range(5):
            if inst.advance_one_event(version=0) is None:
                break
            inst.commit_last_event()
        before = _instance_state(inst)

        inst._open_log()
        inst.abort_all(requeue=True)
        inst.undo_last_event()
        assert _instance_state(inst) == before

    def test_randomised_events_round_trip(self):
        rng = random.Random(1234)
        inst = _inst(kv_blocks=300, token_budget=4096)
        for rid in range(16):
            req = _req(
                rid=rid,
                prompt_len=rng.choice([160, 320, 800]),
                source_group_id=rid // 4,
                target_len=rng.choice([200, 500, 900]),
            )
            inst.add_request(req, t=float(rid))
        checked = 0
        for _ in range(300):
            before = _instance_state(inst)
            event = inst.advance_one_event(version=0)
            if event is None:
                break
            if rng.random() < 0.5:
                inst.undo_last_event()
                assert _instance_state(inst) == before, "undo did not round-trip"
                checked += 1
                event = inst.advance_one_event(version=0)
                if event is None:
                    break
            inst.commit_last_event()
        assert checked > 40, f"only {checked} undos were exercised"


class TestPriorityPolicy:
    """`SchedulingPolicy.PRIORITY`, wired through `RequestQueue` and `_choose_victim`."""

    def test_priority_policy_preempts_the_lowest_priority_request(self):
        """A 4-block pool, two 16-token prompts, priority 5 versus priority 0.

        Event 0: the waiting loop drains the priority queue by `(priority,
        arrival_time, rid)`, so `hi` (priority 0) is admitted before `lo`
        (priority 5) despite arriving a second later. Each prompt is exactly
        one block (16 / 16), so both fit in the 4-block pool: 2 used, 2 free.
        Both land on a block boundary (`prefilled == 16 == prompt_len`), so
        both are already `is_decoding`.

        Event 1: `waiting` is now empty and every resident decodes, so the
        closed form runs a whole decode segment. The next block boundary is
        16 decode tokens away (position 32), and that is exactly what the
        2 free blocks fund: `decode_segment_bound` returns 17, the segment
        runs `k = 16`, and the pool lands at 0 free blocks.

        Event 2: both residents need a 3rd block for their 17th decode token
        and the pool has none. `lo` outranks nobody in `priority`, vLLM's
        PRIORITY branch evicts the worst ranked resident regardless of
        queue position, and `lo` (priority 5) loses to `hi` (priority 0).
        `lo` goes back to `waiting` with `num_preemptions == 1`, freeing the
        block `hi`'s retry then spends.
        """
        inst = _inst(token_budget=4096, kv_blocks=4, enable_prefix_caching=False, scheduling_policy="priority")
        lo = _req(rid=1, prompt_len=16, source_group_id=1, target_len=32)
        lo.priority = 5
        hi = _req(rid=2, prompt_len=16, source_group_id=2, target_len=32)
        hi.priority = 0
        inst.add_request(lo, t=0.0)
        inst.add_request(hi, t=1.0)
        for _ in range(4):
            ev = inst.advance_one_event(version=0)
            assert ev is not None
            inst.commit_last_event()
        victims = [r for r in (*inst.waiting.list(), *inst.running) if r.num_preemptions > 0]
        assert victims and all(r.rid == 1 for r in victims)

    def test_priority_overrides_both_position_and_a_configured_eviction_strategy(self):
        """The resident ranked worst by priority pays even when it leads
        `running` rather than trailing it, which is where the FCFS tail rule
        and a configured `longest_ctx` eviction would both look instead.
        """
        inst = _inst(kv_blocks=64, scheduling_policy="priority", eviction=build_eviction("longest_ctx"))
        worst = _req(rid=1, prompt_len=16, source_group_id=1)
        worst.priority = 5
        worst.arrival_time = 0.0
        worst.generated = 0
        best = _req(rid=2, prompt_len=16, source_group_id=2)
        best.priority = 0
        best.arrival_time = 1.0
        best.generated = 100
        inst.running = [worst, best]
        assert inst._choose_victim(worst) is worst


class TestQueueSnapshotRoundTrips:
    """The `_QueueSnapshot` undo entry, exercised directly for both policies
    rather than only incidentally through the general undo tests above, none
    of which construct a `priority` queue.
    """

    @pytest.mark.parametrize("policy", ["fcfs", "priority"])
    def test_undo_restores_waiting_in_the_same_order(self, policy):
        inst = _inst(kv_blocks=4, block_size=16, enable_prefix_caching=False, scheduling_policy=policy)
        for rid in range(6):
            req = _req(rid=rid, prompt_len=16, source_group_id=rid, target_len=16)
            req.priority = 6 - rid
            assert inst.add_request(req, t=float(rid))
        before = inst.waiting.list()
        assert inst.advance_one_event(version=0) is not None
        # The pool only holds 4 of the 6 one-block prompts, so this event
        # actually drains the queue rather than leaving it untouched.
        assert inst.waiting.list() != before
        inst.undo_last_event()
        assert inst.waiting.list() == before
