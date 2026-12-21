"""The linear-attention state group: hash namespace, lifecycle, snapshots, hits."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from srl.component.rollout.engine import PythonRolloutInstance, Request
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
        assert EMPTY_HIT == PrefixHit((), None, 0)
        assert PrefixHit(tokens=16).tokens == 16


class TestAlignLifecycle:
    def test_first_chunk_takes_one_state_block_per_boundary_crossed(self):
        pool, mgr = _mgr("align")
        req = _req(1, 40, 7)
        mgr.allocate(req, 0, 40, None, None, NULL_RECORDER)
        assert mgr.blocks_held(req) == 3, "ceil(40/16) state blocks"
        assert pool.num_used_blocks == 3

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
        mgr.allocate(first, 0, 40, None, None, NULL_RECORDER)
        sibling = _req(2, 40, 7)
        found = mgr.find_hit(sibling, max_blocks=2)
        assert found is not None
        j, block = found
        assert j == 1, "blocks 0 and 1 are full. The rightmost cached snapshot is index 1."
        assert block.block_hash == ("sp", 7, 1)

    def test_find_hit_returns_none_when_no_snapshot_is_cached(self):
        pool, mgr = _mgr("align")
        req = _req(1, 40, 7)
        assert mgr.find_hit(req, max_blocks=2) is None


class TestNoneMode:
    def test_one_block_for_the_lifetime_and_no_hits(self):
        pool, mgr = _mgr("none")
        req = _req(1, 40, 7)
        mgr.allocate(req, 0, 40, None, None, NULL_RECORDER)
        mgr.allocate(req, 40, 80, None, None, NULL_RECORDER)
        assert mgr.blocks_held(req) == 1
        assert mgr.find_hit(_req(2, 40, 7), max_blocks=2) is None


class TestPlanAndFree:
    def test_plan_reports_prunable_and_new_counts(self):
        pool, mgr = _mgr("align")
        req = _req(1, 40, 7)
        mgr.allocate(req, 0, 40, None, None, NULL_RECORDER)
        plan = mgr.plan(req, 40, 49, None)
        assert len(plan.prunable) == 2, "blocks 0 and 1 are older than the running block 2"
        assert plan.freed == 2, "both stale snapshots are private and return to the free list"
        assert plan.new_count == 1
        assert plan.revivable == 0

    def test_plan_freed_excludes_a_shared_snapshot(self):
        pool, mgr = _mgr("align")
        first = _req(1, 40, 7)
        mgr.allocate(first, 0, 40, None, None, NULL_RECORDER)
        found = mgr.find_hit(_req(2, 40, 7), max_blocks=2)
        assert found is not None
        j, block = found
        sibling = _req(2, 40, 7)
        mgr.allocate(sibling, 32, 32, j, block, NULL_RECORDER)
        assert block.ref_cnt == 2, "the sibling shares the first request's snapshot."
        plan = mgr.plan(first, 40, 49, None)
        assert plan.prunable == (0, 1)
        assert plan.freed == 1, "only the private snapshot returns to the free list."
        assert mgr.freed_by_prune(first, 40) == 1

    def test_free_releases_every_state_block(self):
        pool, mgr = _mgr("align")
        req = _req(1, 40, 7)
        mgr.allocate(req, 0, 40, None, None, NULL_RECORDER)
        mgr.free(req, NULL_RECORDER)
        assert mgr.blocks_held(req) == 0
        assert pool.num_used_blocks == 0

    def test_plan_reports_a_revivable_hit_snapshot(self):
        pool, mgr = _mgr("align")
        first = _req(1, 40, 7)
        mgr.allocate(first, 0, 40, None, None, NULL_RECORDER)
        mgr.free(first, NULL_RECORDER)
        found = mgr.find_hit(_req(2, 40, 7), max_blocks=2)
        assert found is not None
        j, block = found
        plan = mgr.plan(_req(2, 40, 7), 32, 48, j, block)
        assert plan.revivable == 1


class TestReadOnlyAccessors:
    def test_held_accessors_and_prune_threshold(self):
        pool, mgr = _mgr("align")
        req = _req(1, 40, 7)
        mgr.allocate(req, 0, 40, None, None, NULL_RECORDER)
        assert mgr.held_indices(req) == (0, 1, 2)
        blocks = mgr.held_blocks(req)
        assert len(blocks) == 3
        assert all(block.ref_cnt == 1 for block in blocks)
        assert len({block.block_id for block in blocks}) == 3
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
        assert mgr.blocks_held(req) == 3


def _mgr_c(mode: str, num_blocks: int = 100, caching: bool = True) -> KvCacheManager:
    return KvCacheManager(
        num_blocks=num_blocks, block_size=B, enable_caching=caching, mamba_cache_mode=mode
    )


class TestCoordinator:
    def test_align_counts_state_blocks_in_occupancy(self):
        mgr = _mgr_c("align")
        req = _req(1, 40, 7)
        mgr.allocate(req, 40, EMPTY_HIT)
        assert mgr.blocks_held(req) == 3 + 3, "3 attention + 3 state blocks"
        assert mgr.num_used_blocks == 6

    def test_none_mode_blocks_a_hybrid_prefix_hit(self):
        mgr = _mgr_c("none")
        first = _req(1, 40, 7)
        mgr.allocate(first, 40, EMPTY_HIT)
        hit = mgr.computed_blocks(_req(2, 40, 7))
        assert hit.tokens == 0 and not hit.attention_blocks and hit.state_block is None
        assert mgr.blocks_held(first) == 3 + 1, "3 attention + 1 state block"

    def test_align_hit_requires_both_groups(self):
        mgr = _mgr_c("align")
        first = _req(1, 40, 7)
        mgr.allocate(first, 40, EMPTY_HIT)
        sibling = _req(2, 40, 7)
        hit = mgr.computed_blocks(sibling)
        assert hit.tokens == 32, "2 full blocks; the third is partial"
        assert len(hit.attention_blocks) == 2
        assert hit.state_block is not None
        assert hit.state_block.block_hash == ("sp", 7, 1)

    def test_a_hit_needs_the_state_snapshot_too(self):
        mgr = _mgr_c("align")
        mgr.allocate(_req(1, 40, 7), 40, EMPTY_HIT)
        # Drop only the state snapshot hashes; the attention hashes stay cached.
        pool = mgr.pool
        for key in [k for k in pool._hash_to_block if k[0] == "sp"]:
            block = pool._hash_to_block.pop(key)
            block.reset_hash()
        hit = mgr.computed_blocks(_req(2, 40, 7))
        assert hit.tokens == 0, "attention blocks are cached but no state snapshot is"

    def test_can_allocate_does_not_credit_a_shared_snapshot(self):
        mgr = _mgr_c("align", num_blocks=8)
        first = _req(1, 40, 7)
        mgr.allocate(first, 40, EMPTY_HIT)
        first.prefilled = 40
        sibling = _req(2, 40, 7)
        hit = mgr.computed_blocks(sibling)
        assert hit.tokens == 32 and hit.state_block is not None
        assert mgr.allocate(sibling, 0, hit) is not None
        sibling.prefilled = hit.tokens
        assert hit.state_block.ref_cnt == 2, "the sibling shares the snapshot."
        assert not mgr.can_allocate(first, 40, EMPTY_HIT), (
            "the shared snapshot cannot fund a chunk that needs four blocks."
        )

    def test_free_releases_attention_and_state(self):
        mgr = _mgr_c("align")
        req = _req(1, 40, 7)
        mgr.allocate(req, 40, EMPTY_HIT)
        mgr.free(req)
        assert mgr.num_used_blocks == 0

    def test_peek_matches_computed_blocks_without_moving_counters(self):
        mgr = _mgr_c("align")
        mgr.allocate(_req(1, 40, 7), 40, EMPTY_HIT)
        before = (mgr.queries, mgr.hits)
        assert mgr.peek_hit_tokens(_req(2, 40, 7)) == 32
        assert (mgr.queries, mgr.hits) == before


def _inst(mode: str, kv_blocks: int = 1000, **kw):
    return PythonRolloutInstance(
        cost=UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7),
        token_budget=4096,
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


class TestEngineStateBlocks:
    def test_a_running_request_holds_its_state_blocks(self):
        inst = _inst("align", kv_blocks=100)
        inst.add_request(_ereq(1, 40, 7, target_len=1), t=0.0)
        inst.advance_one_event(version=0)
        assert inst.blocks_used() == 3 + 3, "3 attention + 3 state blocks for 40 tokens"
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
        from srl.component.rollout.engine.kv import EMPTY_HIT
        from srl.component.rollout.engine.undo import NULL_RECORDER

        for mode in ("off", "none", "align"):
            for kv_blocks in (12, 16, 24, 40):
                inst = _inst(mode, kv_blocks=kv_blocks)
                inst.add_request(_ereq(1, 40, 1, target_len=80), t=0.0)
                inst.add_request(_ereq(2, 55, 2, target_len=80), t=1.0)
                inst.advance_one_event(version=0)
                if not inst.running:
                    continue
                steps = inst._kv_exhaustion_steps()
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
                        if probe.kv.allocate(r, 1, EMPTY_HIT, recorder=NULL_RECORDER) is None:
                            ok = False
                            break
                    if not ok:
                        first = s
                        break
                    for r in probe.running:
                        r.add_tokens(0, 1)
                        r.prefilled += 1
                assert steps == first, f"{mode} kv={kv_blocks}: analytic {steps} vs brute {first}"


def _priced(inst):
    """The step arguments the twin and the real step hand the cost model."""
    captured = []
    inner = inst.cost

    class Spy:
        def __getattr__(self, name):
            return getattr(inner, name)

        def step_time(
            self,
            n_tokens,
            t2,
            ctxsum,
            n_reqs=0,
            prefill_ctx=0.0,
            prefill_work=0.0,
            prefill_reqs=0,
        ):
            captured.append((n_tokens, prefill_work, prefill_reqs))
            return inner.step_time(
                n_tokens,
                t2,
                ctxsum,
                n_reqs,
                prefill_ctx,
                prefill_work,
                prefill_reqs,
            )

    inst.cost = Spy()
    try:
        inst._step_time_estimate()
        inst._open_log()
        inst._engine_step(0)
        inst.undo_last_event()
    finally:
        inst.cost = inner
    return captured[0], captured[1]


class TestEngineStateAccounting:
    def test_helpers_report_the_mode_costs(self):
        for mode, peak, cost in (
            ("off", 0, 1),
            ("none", 1, 1),
            ("align", 2, 2),
        ):
            inst = _inst(mode)
            assert inst._state_peak() == peak, f"{mode} state peak."
            assert inst._boundary_cost() == cost, f"{mode} boundary cost."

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
        from srl.component.rollout.engine.kv import EMPTY_HIT
        from srl.component.rollout.engine.undo import NULL_RECORDER

        specs = [
            (0, 40, 2, 110, 23),
            (1, 40, 11, 187, 11),
            (2, 40, 1, 154, 8),
            (3, 80, 1, 218, 25),
        ]

        def build():
            inst = _inst("align", kv_blocks=30)
            for rid, prompt, group, target, gen in specs:
                req = _ereq(rid, prompt, group, target)
                req.generated = gen
                inst.add_request(req, t=float(rid))
            inst.advance_one_event(version=0)
            inst.commit_last_event()
            return inst

        inst = build()
        steps = inst._kv_exhaustion_steps()
        probe = build()
        first = None
        for s in range(1, 200):
            ok = True
            for r in list(probe.running):
                if probe.kv.allocate(r, 1, EMPTY_HIT, recorder=NULL_RECORDER) is None:
                    ok = False
                    break
            if not ok:
                first = s
                break
            for r in probe.running:
                r.add_tokens(0, 1)
                r.prefilled += 1
        assert steps == first == 33, f"analytic {steps!r} vs brute {first!r}."

    @pytest.mark.parametrize("mode", ["none", "align"])
    def test_the_twin_prices_the_same_step_in_state_modes(self, mode):
        rng = random.Random(60)
        inst = _inst(
            mode,
            kv_blocks=300,
            max_concurrency=1024,
            enable_prefix_caching=False,
        )
        for rid in range(25):
            prompt = rng.choice([16, 40, 140, 256])
            target = rng.choice([80, 160, 320])
            req = _ereq(rid, prompt, rid // 4, target_len=target)
            req.generated = rng.randint(0, target - 1)
            inst.add_request(req, t=float(rid))
        probed = 0
        for _ in range(80):
            if inst.waiting:
                twin, real = _priced(inst)
                assert twin == real, f"twin priced {twin}, the step did {real}."
                probed += 1
            if inst.advance_one_event(version=0) is None:
                break
            inst.commit_last_event()
        assert probed > 10, f"only {probed} states exercised the prefill path."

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
            (r.rid, r.prefilled, r.generated, r.num_preemptions, r.prefix_hit_tokens)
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
        assert mgr.allocate(a, n_tokens=80, hit=EMPTY_HIT) is not None
        mgr.free(a)
        c = _req(2, 48, 2)
        assert mgr.allocate(c, n_tokens=48, hit=EMPTY_HIT) is not None
        mgr.free(c)

        b = _req(3, 96, 1)
        hit = mgr.preview_hit(b)
        assert hit.tokens == 80 and hit.state_block is not None
        attn_hashes = [blk.block_hash for blk in hit.attention_blocks]
        state_hash = hit.state_block.block_hash
        assert mgr.allocate(b, n_tokens=96 - hit.tokens, hit=hit) is not None

        attn_ids = {blk.block_id for blk in mgr._held[b.rid]}
        state_ids = {blk.block_id for blk in mgr.linear.held_blocks(b)}
        assert attn_ids.isdisjoint(state_ids), "A block belongs to both groups."
        assert [blk.block_hash for blk in hit.attention_blocks] == attn_hashes
        assert hit.state_block.block_hash == state_hash

    def test_an_align_hit_allocation_undoes(self):
        mgr = KvCacheManager(num_blocks=16, block_size=B, mamba_cache_mode="align")
        a = _req(1, 80, 1)
        mgr.allocate(a, n_tokens=80, hit=EMPTY_HIT)
        mgr.free(a)
        c = _req(2, 48, 2)
        mgr.allocate(c, n_tokens=48, hit=EMPTY_HIT)
        mgr.free(c)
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
        assert mgr.allocate(b, n_tokens=96 - hit.tokens, hit=hit, recorder=log) is not None
        log.rollback()
        assert snap() == before


class TestPruneCrediting:
    def test_a_crossing_non_oldest_request_credits_pruned_state(self):
        inst, cost = _row_inst(7)
        old = _ereq(1, 64, 1, target_len=64)
        new = _ereq(2, 64, 2, target_len=64)
        old.dispatch_time = 0.0
        new.dispatch_time = 1.0
        inst.kv.allocate(old, n_tokens=10, hit=EMPTY_HIT)
        old.prefilled = 10
        inst.kv.allocate(new, n_tokens=32, hit=EMPTY_HIT)
        new.prefilled = 32
        inst.running = [old, new]
        assert inst.free_blocks() == 1
        assert inst.kv.linear.freed_by_prune(new, 32) == 1

        twin, real = _twin_and_step_rows(inst, cost)
        assert twin == real
        assert (2, 32, 64, 1) in twin, "The crossing request decoded in neither path."

    def test_shared_snapshot_pruned_by_two_holders_frees_once(self):
        inst, cost = _row_inst(9)
        first = _ereq(1, 64, 7, target_len=64)
        second = _ereq(2, 64, 7, target_len=64)
        waiting = _ereq(3, 16, 3, target_len=1)
        first.dispatch_time = 0.0
        second.dispatch_time = 1.0
        inst.kv.allocate(first, n_tokens=33, hit=EMPTY_HIT)
        first.prefilled = 33
        hit = inst.kv.preview_hit(second)
        assert hit.tokens == 32 and hit.state_block is not None
        inst.kv.allocate(second, n_tokens=0, hit=hit)
        second.prefilled = hit.tokens
        inst.kv.allocate(second, n_tokens=1, hit=EMPTY_HIT)
        second.prefilled = 33
        inst.running = [first, second]
        inst.waiting = [waiting]
        assert inst.free_blocks() == 1
        shared = inst.kv.linear.held_blocks(first)[1]
        assert shared.ref_cnt == 2
        assert inst.kv.linear.held_blocks(second)[0] is shared

        twin, real = _twin_and_step_rows(inst, cost)
        assert twin == real
        assert any(row[0] == 3 for row in twin), "The waiting request was not admitted."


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


def _twin_and_step_rows(inst, cost):
    cost.rows.clear()
    inst._step_time_estimate()
    twin = cost.rows[0] if cost.rows else ()
    cost.rows.clear()
    inst._open_log()
    inst._engine_step(0)
    real = cost.rows[0] if cost.rows else ()
    inst.undo_last_event()
    return twin, real
