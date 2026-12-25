"""Closed-form decode-segment bound and its replay steps.

Answers how many decode steps the running batch can take before the KV pool
overflows, and which of those steps actually change a request's held blocks
under a collapsed decode segment. This is SimRL-only: nothing in vLLM
collapses several decode steps into one closed-form jump. Reads only the
manager's public read surface and never allocates.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..request import Request
    from .linear_state import LinearStateManager
    from .manager import KvCacheManager


def _blocks_for(n_tokens: int, block_size: int) -> int:
    return (n_tokens + block_size - 1) // block_size


def _align_prefix_decode(
    manager: "KvCacheManager",
    running: list["Request"],
    block_size: int,
    cap: int,
) -> tuple[int | None, int, int]:
    """Simulate the first decode steps exactly, until state sharing is gone.

    State blocks can be shared with waiting requests until a running
    request's first boundary crossing prunes them. Simulating up to that
    point keeps occupancy exact, including blocks whose release does not
    free the pool.

    Args:
        manager: The KV cache manager.
        running: The running batch.
        block_size: Tokens per block.
        cap: Longest remaining request, the furthest step worth checking.

    Returns:
        `(failed_step, occupancy_at_limit, limit)`. `failed_step` is None
        when the prefix succeeds. Steps after `limit` are steady.
    """
    B = block_size
    linear = manager.linear
    kv_blocks = manager.num_used_blocks + manager.num_free_blocks
    # NOTE(claude): A block's ref count is the pool's own holder tally, so it
    # already equals what counting holders across waiting and running would
    # give, with no need to see the waiting list at all.
    holders: dict[int, int] = {}
    held_maps: list[dict[int, int]] = []
    shared_tcs: list[int] = []
    for req in running:
        indices = linear.held_indices(req)
        blocks = linear.held_blocks(req)
        held = dict(zip(indices, blocks))
        for block in blocks:
            holders.setdefault(block.block_id, block.ref_cnt)
        held_maps.append({j: block.block_id for j, block in held.items()})
        p = req.prefilled
        if p > 0:
            retained = held.get(_blocks_for(p, B) - 1)
            if retained is not None and holders[retained.block_id] > 1:
                tc = (1 - p) % B
                shared_tcs.append(tc if tc > 0 else B)
    limit = min(cap, max(shared_tcs) + 1 if shared_tcs else 1)
    occupancy = manager.num_used_blocks
    for step in range(1, limit + 1):
        for i, req in enumerate(running):
            p = req.prefilled + step - 1
            held = held_maps[i]
            threshold = linear.prune_threshold(p)
            prunable = [j for j in held if j < threshold]
            crossing = (p % B) == 0
            attn_new = 1 if crossing else 0
            state_new = 1 if crossing else 0
            needed = attn_new + state_new
            if needed > (kv_blocks - occupancy) + len(prunable):
                return step, occupancy, limit
            for j in prunable:
                bid = held.pop(j)
                holders[bid] -= 1
                if holders[bid] == 0:
                    occupancy -= 1
            if needed > kv_blocks - occupancy:
                return step, occupancy, limit
            if state_new:
                fresh = -(step * len(running) + i + 1)
                held[_blocks_for(p, B)] = fresh
                holders[fresh] = 1
                occupancy += 1
            occupancy += attn_new
    return None, occupancy, limit


def decode_segment_bound(
    manager: "KvCacheManager", running: list["Request"], block_size: int
) -> int | None:
    """
    Steps of decode until this batch would exceed its KV budget.

    Returns the smallest `k >= 0` such that every running request gaining `k`
    tokens overflows the pool, or None when even the longest remaining
    request finishes before that happens.
    """
    B = block_size
    n_run = len(running)
    kv_blocks = manager.num_used_blocks + manager.num_free_blocks
    # `blocks_for(p) == p // B + blocks_for(p % B)`, so the running batch's
    # growth over k steps is `sum(count * blocks_for(residue + k)) - base`,
    # bucketed by residue modulo B, independent of how many requests there
    # are. Waiting requests contribute nothing: they hold blocks but do not
    # grow during a decode segment.
    #
    # Only the *increments* may be computed from `prefilled`. The intercept
    # must come from the pool, because prefix sharing makes a sum over
    # `blocks_for(prefilled)` an over-estimate. Using it drives `k` to 0,
    # preempts, lets the request back in, and livelocks with the pool
    # mostly empty.
    #
    # The increments stay valid because sharing is fixed at the prompt:
    # siblings diverge from their first generated token, so every block a
    # request grows during decode is private, and the difference of the two
    # `blocks_for` calls is exactly that request's growth.
    residues = [0] * B
    for r in running:
        residues[r.prefilled % B] += 1
    if manager.num_used_blocks > kv_blocks:
        return 0
    cap = max((r.remaining for r in running), default=0)
    if cap == 0:
        return None
    target = kv_blocks + 1
    align = manager.mamba_cache_mode == "align"

    attn_cum = [0] * B
    for s in range(1, B):
        attn_cum[s] = attn_cum[s - 1] + residues[(1 - s) % B]
    crossing_at = [residues[(1 - s) % B] for s in range(B)]
    state_extra = crossing_at if align else [0] * B

    if align:
        failed, occupancy, limit = _align_prefix_decode(manager, running, B, cap)
        if failed is not None:
            return failed
        if limit >= cap:
            return None
        min_t = limit + 1
        qT, sT = divmod(limit, B)
        base = occupancy - (qT * n_run + attn_cum[sT] + state_extra[sT])
        # Peak occupancy inside a steady step, relative to occupancy(t - 1).
        # A crossing request takes two blocks and the request one phase
        # later prunes one, so a crossing processed before a prune needs
        # the headroom that prune has not released yet.
        phase_cum = [0] * B
        phase_peak = [0] * B
        for r in running:
            residue = r.prefilled % B
            cross_phase = (1 - residue) % B
            prune_phase = (2 - residue) % B
            if prune_phase == cross_phase:
                moves = ((cross_phase, 1),)
            else:
                moves = ((prune_phase, -1), (cross_phase, 2))
            for phase, delta in moves:
                phase_cum[phase] += delta
                if phase_cum[phase] > phase_peak[phase]:
                    phase_peak[phase] = phase_cum[phase]
    else:
        base = manager.num_used_blocks
        min_t = 1
        phase_peak = crossing_at

    # blocks(t) is periodic-linear rather than merely monotone:
    #     blocks(t + B) == blocks(t) + len(running)   (each request rolls one block)
    # For each phase the overflow point is the first term of an arithmetic
    # progression above the budget, which is one division. Taking the min
    # over the B phases is the exact answer: no search, and cost depends on
    # block_size alone, not on cap or the batch size.
    best = cap + 1
    for s in range(B):
        q_min = max(0, (min_t - s + B - 1) // B)
        if s == 0:
            fixed = base + attn_cum[B - 1] + state_extra[B - 1]
            need = target - (fixed + phase_peak[0])
            q = 0 if need <= 0 else -(-need // n_run)
            q = max(q_min, q + 1)
        else:
            fixed = base + attn_cum[s - 1] + state_extra[s - 1]
            need = target - (fixed + phase_peak[s])
            q = q_min if need <= 0 else max(q_min, -(-need // n_run))
        t = q * B + s
        if t < best:
            best = t
    return best if best <= cap else None


def decode_replay_steps(
    req: "Request",
    p0: int,
    k: int,
    block_size: int,
    linear: "LinearStateManager | None",
) -> list[tuple[int, int]]:
    """Steps where `req`'s blocks change under sequential decode.

    Returns `(step, start)` pairs, where `start` is `req.prefilled` before
    that step. Only a block crossing or a state snapshot prune touches the
    pool, so replaying just those steps matches the per-token loop without
    walking all `k`.

    One emitted step per boundary changes no block count: the step whose
    *end* lands on the boundary. That end is the only position align mode
    hashes, so dropping it would leave a request that decoded through a
    collapsed segment with nothing for a sibling to reuse.
    """
    B = block_size
    if linear is not None:
        indices = linear.held_indices(req)
        threshold = linear.prune_threshold(p0)
    else:
        indices = ()
        threshold = max(0, _blocks_for(p0, B) - 1)
    first_held = indices[0] if indices else _blocks_for(p0, B)
    steps: set[int] = set()
    if first_held < threshold:
        steps.add(1)
    s = 1 + ((-p0) % B)
    while s <= k:
        # Step `s - 1` ends on the boundary that step `s` then crosses, so
        # it publishes a snapshot while changing no block count.
        if s - 1 >= 1:
            steps.add(s - 1)
        steps.add(s)
        if s + 1 <= k:
            steps.add(s + 1)
        s += B
    return [(s, p0 + s - 1) for s in sorted(steps)]
