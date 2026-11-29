"""
Pin the KV state an engine passes through, block by block, against a recorded digest.

The prefix hash map and the lookups over it are meant to be invisible: a change to
their container, hasher or probing order must not move a single hit, eviction or
block assignment. Each step of a tight-pool run, including a bulk `abort_all` that
is then undone, feeds the full block-level state into one hash. The digest below
was taken from the engine built with `std::unordered_map`, so a mismatch means the
simulation changed, not that the digest is stale.
"""

from __future__ import annotations

import hashlib
import random

import pytest

try:
    from srl._engine_cpp import CppRequest, CppRolloutInstance, UnifiedRooflineCostModel

    HAS_CPP = True
except ImportError:
    HAS_CPP = False

pytestmark = pytest.mark.skipif(not HAS_CPP, reason="C++ engine not compiled")

KV_BLOCKS = (40, 160)
SEEDS = range(3)
ABORT_EVERY = 41
UNDO_EVERY = 13
EXPECTED_DIGEST = "64ae428b4f5b86d23070c40c69e363d724924a6e1492cfffbafdf9a4e608192e"


def _instance(kv_blocks: int, rng: random.Random) -> CppRolloutInstance:
    cost = UnifiedRooflineCostModel(F=0.005, W=0.001, G=0.0001, A_p=1e-6, A_d=1e-7)
    inst = CppRolloutInstance(
        cost=cost,
        token_budget=rng.choice([256, 1024, 4096]),
        kv_blocks=kv_blocks,
        block_size=16,
        max_concurrency=rng.choice([4, 16, 1024]),
        enable_prefix_caching=True,
    )
    budget = kv_blocks * 16 // 2
    for rid in range(24):
        prompt = min(rng.choice([48, 140, 320, 700]), budget // 2)
        target = max(32, min(rng.choice([90, 300, 900, 1600]), budget - prompt))
        # Four requests per source group, so prompts share prefix blocks.
        request = CppRequest(
            rid=rid, prompt_len=prompt, target_len=target, v_traj=0, group_id=rid // 4, source_group_id=rid // 4
        )
        inst.add_request(request, t=rid * 0.01)
    return inst


def _fingerprint(inst: CppRolloutInstance) -> bytes:
    kv = inst.debug_kv_state()
    # The map is a dict, so its order carries no meaning; sort it to make the text canonical.
    kv = dict(kv, hash_map=sorted(kv["hash_map"].items()))
    resident = sorted(
        (
            r.rid,
            r.prefilled,
            r.generated,
            r.status.name,
            r.num_preemptions,
            r.num_aborts,
            r.reprefill_tokens,
            r.prefix_hit_tokens,
            inst.peek_hit_tokens(r),
        )
        for r in (*inst.waiting, *inst.running)
    )
    state = (
        inst.t_local,
        [r.rid for r in inst.waiting],
        [r.rid for r in inst.running],
        [r.rid for r in inst.completed],
        inst.n_preemptions,
        inst.kv_queries,
        inst.kv_hits,
        resident,
        kv,
    )
    return repr(state).encode()


def _trajectory_digest() -> tuple[str, int, int]:
    digest = hashlib.sha256()
    steps = evicting_steps = 0
    for kv_blocks in KV_BLOCKS:
        for seed in SEEDS:
            rng = random.Random(seed * 7919 + kv_blocks)
            inst = _instance(kv_blocks, rng)
            for step in range(6000):
                if inst.advance_one_event(version=step % 3) is None:
                    break
                if step % ABORT_EVERY == 7:
                    # The bulk reset clears every hash, then the undo has to bring them all back.
                    inst.abort_all()
                    digest.update(_fingerprint(inst))
                    inst.undo_last_event()
                    digest.update(_fingerprint(inst))
                    if inst.advance_one_event(version=step % 3) is None:
                        break
                elif step % UNDO_EVERY == 5:
                    inst.undo_last_event()
                    if inst.advance_one_event(version=step % 3) is None:
                        break
                inst.commit_last_event()
                digest.update(_fingerprint(inst))
                steps += 1
                evicting_steps += bool(inst.debug_kv_state()["eviction_count"])
    return digest.hexdigest(), steps, evicting_steps


def test_the_kv_state_follows_the_recorded_trajectory():
    digest, steps, evicting_steps = _trajectory_digest()
    assert steps > 1000, "The runs ended too early to exercise the pool."
    assert evicting_steps > 0, "No step followed an eviction, so the reclaim path is untested."
    assert digest == EXPECTED_DIGEST
