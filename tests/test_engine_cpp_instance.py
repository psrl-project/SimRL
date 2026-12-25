"""Verify CppRolloutInstance matches PythonRolloutInstance on identical inputs."""

from __future__ import annotations

import random

import pytest

try:
    from srl._engine_cpp import (
        CppRequest,
        CppRolloutInstance,
        UnifiedRooflineCostModel,
    )
    HAS_CPP = True
except ImportError:
    HAS_CPP = False

from srl.component.rollout.engine.instance import PythonRolloutInstance
from srl.component.rollout.engine.request import Request
from srl.cost.rollout import UnifiedRoofline

pytestmark = [pytest.mark.skipif(not HAS_CPP, reason="C++ engine not compiled"), pytest.mark.core]


def _py_cost():
    return UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7)


def _cpp_cost():
    return UnifiedRooflineCostModel(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7)


def _full_state_py(inst):
    """Extract comparable state from the Python PythonRolloutInstance."""
    return {
        "t_local": inst.t_local,
        "waiting": [r.rid for r in inst.waiting],
        "running": [r.rid for r in inst.running],
        "n_completed": len(inst.completed),
        "n_preemptions": inst.n_preemptions,
        "blocks_used": inst.blocks_used(),
        "free_blocks": inst.free_blocks(),
        "queries": inst.kv.queries,
        "hits": inst.kv.hits,
        "reqs": sorted(
            (r.rid, r.prefilled, r.generated, r.num_preemptions)
            for r in (*inst.waiting, *inst.running)
        ),
    }


def _full_state_cpp(inst):
    """Extract comparable state from the C++ CppRolloutInstance."""
    return {
        "t_local": inst.t_local,
        "waiting": [r.rid for r in inst.waiting],
        "running": [r.rid for r in inst.running],
        "n_completed": len(inst.completed),
        "n_preemptions": inst.n_preemptions,
        "blocks_used": inst.blocks_used(),
        "free_blocks": inst.free_blocks(),
        "queries": inst.kv_queries,
        "hits": inst.kv_hits,
        "reqs": sorted(
            (r.rid, r.prefilled, r.generated, r.num_preemptions)
            for r in (*inst.waiting, *inst.running)
        ),
    }


def _event_kind_name(ev):
    """Normalize event kind to a comparable string."""
    # Both Python and C++ enums have `.name` = "ITERATION_DONE", etc.
    return ev.kind.name


@pytest.mark.parametrize("kv_blocks", [200, 600, 2000])
@pytest.mark.parametrize("caching", [True, False])
@pytest.mark.parametrize("mamba_cache_mode", ["off", "none", "align"])
def test_cpp_matches_python_event_by_event(kv_blocks, caching, mamba_cache_mode):
    rng = random.Random(kv_blocks)
    max_concurrency = rng.choice([8, 64, 1024])
    token_budget = rng.choice([2048, 4096, 12800])

    py_inst = PythonRolloutInstance(
        cost=_py_cost(),
        token_budget=token_budget,
        kv_blocks=kv_blocks,
        block_size=16,
        max_concurrency=max_concurrency,
        enable_prefix_caching=caching,
        mamba_cache_mode=mamba_cache_mode,
    )
    cpp_inst = CppRolloutInstance(
        cost=_cpp_cost(),
        token_budget=token_budget,
        kv_blocks=kv_blocks,
        block_size=16,
        max_concurrency=max_concurrency,
        enable_prefix_caching=caching,
        mamba_cache_mode=mamba_cache_mode,
    )

    budget = kv_blocks * 16 // 2
    for rid in range(24):
        prompt = min(rng.choice([140, 320, 1024]), budget // 2)
        target = max(64, min(rng.choice([200, 600, 1500]), budget - prompt))
        py_req = Request(
            rid=rid,
            prompt_len=prompt,
            target_len=target,
            v_traj=0,
            group_id=rid // 4,
            source_group_id=rid // 4,
        )
        cpp_req = CppRequest(
            rid=rid,
            prompt_len=prompt,
            target_len=target,
            v_traj=0,
            group_id=rid // 4,
            source_group_id=rid // 4,
        )
        py_inst.add_request(py_req, t=float(rid))
        cpp_inst.add_request(cpp_req, t=float(rid))

    for step in range(300):
        py_ev = py_inst.advance_one_event(version=step % 3)
        cpp_ev = cpp_inst.advance_one_event(version=step % 3)

        if py_ev is None:
            assert cpp_ev is None, (
                f"step {step}: Python returned None but C++ did not"
            )
            break
        assert cpp_ev is not None, (
            f"step {step}: C++ returned None but Python did not"
        )
        py_kind = _event_kind_name(py_ev)
        cpp_kind = _event_kind_name(cpp_ev)
        assert py_kind == cpp_kind, (
            f"step {step}: event kinds differ: Python={py_kind}, C++={cpp_kind}"
        )

        py_inst.commit_last_event()
        cpp_inst.commit_last_event()

        py_state = _full_state_py(py_inst)
        cpp_state = _full_state_cpp(cpp_inst)
        assert py_state == cpp_state, (
            f"state diverged at step {step}:\n"
            f"  Python: {py_state}\n"
            f"  C++:    {cpp_state}"
        )

        if not py_inst.running and not py_inst.waiting:
            break


def _priority_drives():
    """One instance per (engine, eviction) pair, all under PRIORITY.

    The eviction strategy is installed on two of the four on purpose: PRIORITY
    names the victim itself, so a strategy that would name a different one
    (`longest_ctx` does, under FCFS) must get no say on either engine.
    """
    from srl.component.rollout.engine.eviction import build_eviction

    shared = dict(token_budget=4096, kv_blocks=200, block_size=16, max_concurrency=64,
                  enable_prefix_caching=True, scheduling_policy="priority")
    drives = []
    for eviction in (None, "longest_ctx"):
        tag = eviction or "no_eviction"
        py_inst = PythonRolloutInstance(
            cost=_py_cost(),
            eviction=build_eviction(eviction) if eviction else None,
            **shared,
        )
        cpp_inst = CppRolloutInstance(cost=_cpp_cost(), **shared)
        if eviction:
            cpp_inst.set_eviction(build_eviction(eviction))
        drives.append((f"python/{tag}", py_inst, Request, _full_state_py))
        drives.append((f"cpp/{tag}", cpp_inst, CppRequest, _full_state_cpp))
    return drives


def _add_priority_request(drive, draw, rid: int, priority: int, arrival: float):
    """Admit one request, ranked `(priority, arrival, rid)`, on one drive.

    `arrival` is passed as the dispatch time because `add_request` stamps
    `arrival_time` from it, so assigning the field here would be overwritten.
    """
    _, inst, request_class, _ = drive
    prompt, target = draw
    req = request_class(
        rid=rid,
        prompt_len=prompt,
        target_len=target,
        v_traj=0,
        group_id=rid // 4,
        source_group_id=rid // 4,
    )
    req.priority = priority
    inst.add_request(req, t=arrival)


def test_every_engine_serves_a_priority_queue_the_same_way():
    """PRIORITY orders the queue and names the victim identically everywhere.

    Nothing in `srl/` sets `Request.priority`, so a simulation ranks on `rid`
    alone and only a direct drive can rank requests against each other. Eight
    urgent requests arrive once the pool is already full, which is what puts
    `running` out of key order: the victim then sits ahead of the request whose
    refusal chose it, so the step has to withdraw work it had already scheduled.
    The assertion at the end pins that this still happens.
    """
    urgent_step = 20
    rng = random.Random(11)
    drives = _priority_drives()
    draws = [(rng.choice([140, 320, 1024]), rng.choice([200, 600, 1500])) for _ in range(24)]
    for rid in range(16):
        for drive in drives:
            _add_priority_request(drive, draws[rid], rid, rid % 3, float((rid * 7) % 5))

    # Instrumentation, not a behaviour change: it returns the engine's own choice
    # and records where the victim sat relative to the request that chose it.
    ranks: list[tuple[int, int]] = []
    reference = drives[0][1]
    choose_victim = reference._choose_victim

    def recording_choose_victim(req):
        victim = choose_victim(req)
        ranks.append((reference.running.index(victim), reference.running.index(req)))
        return victim

    reference._choose_victim = recording_choose_victim

    for step in range(400):
        if step == urgent_step:
            for rid in range(16, 24):
                for drive in drives:
                    _add_priority_request(drive, draws[rid], rid, -1, 0.0)
        events = [(name, inst.advance_one_event(version=0)) for name, inst, _, _ in drives]
        if events[0][1] is None:
            for name, event in events:
                assert event is None, f"step {step}: {name} advanced after the reference stopped."
            break
        for name, event in events:
            assert event is not None, f"step {step}: {name} stopped before the reference."
            assert _event_kind_name(event) == _event_kind_name(events[0][1]), (
                f"step {step}: {name} produced {_event_kind_name(event)}, "
                f"the reference {_event_kind_name(events[0][1])}."
            )
        for _, inst, _, _ in drives:
            inst.commit_last_event()
        states = [(name, state_of(inst)) for name, inst, _, state_of in drives]
        for name, state in states[1:]:
            assert state == states[0][1], (
                f"state diverged at step {step} between {states[0][0]} and {name}:\n"
                f"  {states[0][0]}: {states[0][1]}\n"
                f"  {name}: {state}"
            )
        if not reference.running and not reference.waiting:
            break

    assert reference.n_preemptions > 0, "No preemption, so the victim choice was never made."
    assert any(victim < refused for victim, refused in ranks), (
        "No victim sat ahead of the request that chose it, so no step withdrew "
        "work it had already scheduled."
    )


def _admission_drive(engine: str):
    """A 6-block pool with a 16-token chunk cap, one instance of `engine`."""
    shared = dict(token_budget=16, kv_blocks=6, block_size=16, enable_prefix_caching=False)
    if engine == "python":
        return PythonRolloutInstance(cost=_py_cost(), **shared), Request
    return CppRolloutInstance(cost=_cpp_cost(), **shared), CppRequest


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_admission_reserves_the_whole_prompt_not_just_the_first_chunk(engine):
    """vLLM's `scheduler_reserve_full_isl`, which both waiting loops now pass.

    Block size 16, chunk cap 16, prefix caching off, so every chunk is one
    block and a fresh request starts at position 0 with no hit.

    The hog (prompt 48, target 16) needs `blocks_for(64, 16) == 4` blocks at
    its peak and clears `add_request`'s never-fit check against the 6-block
    pool. It prefills in three 16-token chunks, taking the pool from 6 free
    to 3; each of those steps spends the whole 16-token budget, so the
    waiting loop never runs while the pool still had room. Its first decode
    token then takes a 4th block (context 49), and it holds those 4 blocks
    over contexts 49..64, so the pool sits at 2 free for the rest of its
    decode and the waiting loop does have budget to spare.

    The victim (prompt 64, target 16) needs `blocks_for(80, 16) == 5` blocks
    at its peak, so it too can never be refused outright. Its first chunk
    costs `blocks_for(16, 16) == 1` block, which the hog's leftovers would
    fund, but its whole prompt costs `blocks_for(64, 16) == 4`, which they
    would not. With `full_sequence_must_fit=True` the waiting loop refuses it
    for all 16 of the hog's decode steps and admits it only once the hog
    retires and releases all 4 blocks; with `False` it is admitted on the
    hog's first decode step, chunk-prefilled into `running`, and then left to
    compete for blocks a chunk at a time.

    The three assertions pin exactly that: the gate bit at least once, the
    victim was eventually admitted (so the test is not vacuous), and at the
    event that admitted it the pool could fund all 4 blocks of its prompt.
    """
    inst, request_class = _admission_drive(engine)
    hog = request_class(rid=1, prompt_len=48, target_len=16, v_traj=0,
                        group_id=1, source_group_id=1)
    victim = request_class(rid=2, prompt_len=64, target_len=16, v_traj=0,
                           group_id=2, source_group_id=2)
    assert inst.add_request(hog, t=0.0)
    assert inst.add_request(victim, t=1.0)

    whole_prompt_blocks = 4
    gate_bit = False
    free_when_admitted = None
    for _ in range(200):
        waiting_before = [r.rid for r in inst.waiting]
        free_before = inst.free_blocks()
        if 2 in waiting_before and free_before < whole_prompt_blocks:
            gate_bit = True
        event = inst.advance_one_event(version=0)
        if event is None:
            break
        inst.commit_last_event()
        if free_when_admitted is None and 2 in [r.rid for r in inst.running]:
            free_when_admitted = free_before

    assert gate_bit, "the pool never got tight enough to exercise the gate"
    assert free_when_admitted is not None, "the victim was never admitted at all"
    assert free_when_admitted >= whole_prompt_blocks, (
        f"the victim was admitted with {free_when_admitted} free blocks, fewer "
        f"than the {whole_prompt_blocks} its whole prompt needs, so admission "
        f"only priced its first chunk"
    )


@pytest.mark.parametrize("policy", ["bogus", "", "FCFS", "priority "])
def test_the_cpp_constructor_rejects_an_unknown_scheduling_policy(policy):
    """`scheduling_policy_from_string` throws, as `create_request_queue` does.

    The policy names are matched exactly, so a wrong case or a stray space is
    as unknown as a word that was never a policy.
    """
    with pytest.raises(ValueError, match="Unknown scheduling policy"):
        CppRolloutInstance(
            cost=_cpp_cost(),
            token_budget=4096,
            kv_blocks=200,
            block_size=16,
            scheduling_policy=policy,
        )


@pytest.mark.parametrize("kv_blocks", [200, 600])
@pytest.mark.parametrize("caching", [False])
@pytest.mark.parametrize("mamba_cache_mode", ["off", "none", "align"])
def test_cpp_undo_matches_python_undo(kv_blocks, caching, mamba_cache_mode):
    rng = random.Random(kv_blocks)

    py_inst = PythonRolloutInstance(
        cost=_py_cost(),
        token_budget=4096,
        kv_blocks=kv_blocks,
        block_size=16,
        max_concurrency=64,
        enable_prefix_caching=caching,
        mamba_cache_mode=mamba_cache_mode,
    )
    cpp_inst = CppRolloutInstance(
        cost=_cpp_cost(),
        token_budget=4096,
        kv_blocks=kv_blocks,
        block_size=16,
        max_concurrency=64,
        enable_prefix_caching=caching,
        mamba_cache_mode=mamba_cache_mode,
    )

    budget = kv_blocks * 16 // 2
    for rid in range(16):
        prompt = min(rng.choice([140, 320]), budget // 2)
        target = max(64, min(rng.choice([200, 600]), budget - prompt))
        py_req = Request(
            rid=rid,
            prompt_len=prompt,
            target_len=target,
            v_traj=0,
            group_id=rid // 4,
            source_group_id=rid // 4,
        )
        cpp_req = CppRequest(
            rid=rid,
            prompt_len=prompt,
            target_len=target,
            v_traj=0,
            group_id=rid // 4,
            source_group_id=rid // 4,
        )
        py_inst.add_request(py_req, t=float(rid))
        cpp_inst.add_request(cpp_req, t=float(rid))

    undone = 0
    for step in range(200):
        py_before = _full_state_py(py_inst)
        cpp_before = _full_state_cpp(cpp_inst)

        py_ev = py_inst.advance_one_event(version=0)
        cpp_ev = cpp_inst.advance_one_event(version=0)
        if py_ev is None:
            assert cpp_ev is None, f"C++ advanced while Python stopped at step {step}."
            break

        py_inst.undo_last_event()
        cpp_inst.undo_last_event()
        undone += 1

        assert _full_state_py(py_inst) == py_before, (
            f"Python undo diverged at step {step}"
        )
        assert _full_state_cpp(cpp_inst) == cpp_before, (
            f"C++ undo diverged at step {step}"
        )

        py_inst.advance_one_event(version=0)
        cpp_inst.advance_one_event(version=0)
        py_inst.commit_last_event()
        cpp_inst.commit_last_event()

        if not py_inst.running and not py_inst.waiting:
            break
    assert undone > 2, f"Expected at least 2 undone events, got {undone}."


def test_cpp_cost_model_matches_python():
    """Verify that the C++ and Python cost models produce the same results."""
    py_cost = _py_cost()
    cpp_cost = _cpp_cost()

    test_cases = [
        (10, 0, 100, 10, 0.0),
        (100, 50000, 500, 20, 100.0),
        (1, 0, 10, 1, 0.0),
        (5000, 2000000, 10000, 50, 5000.0),
    ]
    for n_tokens, t2, ctxsum, n_reqs, prefill_ctx in test_cases:
        py_result = py_cost.step_time(n_tokens, t2, ctxsum, n_reqs, prefill_ctx)
        cpp_result = cpp_cost.step_time(n_tokens, t2, ctxsum, n_reqs, prefill_ctx)
        assert py_result == pytest.approx(cpp_result, rel=1e-12), (
            f"Cost model mismatch for n_tokens={n_tokens}, t2={t2}, "
            f"ctxsum={ctxsum}: Python={py_result}, C++={cpp_result}"
        )


def test_cpp_advance_module_matches_python():
    """Verify that the C++ advance functions match the Python ones."""
    from srl._engine_cpp import crossing_step, elapsed, next_completion, steps_within
    from srl.cost.rollout import advance

    test_cases = [
        (0.005, 0.001, 0.0001),
        (0.01, 0.005, 0.001),
        (0.001, 0.002, 0.0),
        (0.0, 0.001, 0.001),
    ]
    for F, alpha, beta in test_cases:
        assert crossing_step(F, alpha, beta) == advance.crossing_step(F, alpha, beta)
        for k in [0, 1, 5, 10, 100]:
            assert elapsed(F, alpha, beta, k) == pytest.approx(
                advance.elapsed(F, alpha, beta, k), rel=1e-12
            )
        for budget in [0.0, 0.01, 0.1, 1.0, 10.0]:
            assert steps_within(F, alpha, beta, budget) == advance.steps_within(
                F, alpha, beta, budget
            )

    remaining = [10, 5, 8, 5, 12]
    assert next_completion(remaining) == advance.next_completion(remaining)
    assert next_completion([]) == advance.next_completion([])


def test_align_mode_hits_do_not_alias_with_state_allocation():
    """A free hit block at the free-list head must be reserved before the state
    group allocates, or both groups hold the same block and the hash is evicted."""
    inst = CppRolloutInstance(
        cost=_cpp_cost(),
        token_budget=4096,
        kv_blocks=16,
        block_size=16,
        max_concurrency=64,
        enable_prefix_caching=True,
        mamba_cache_mode="align",
    )

    def req(rid, prompt, group):
        return CppRequest(
            rid=rid,
            prompt_len=prompt,
            target_len=1,
            v_traj=0,
            group_id=group,
            source_group_id=group,
        )

    for rid, prompt, group in [(1, 80, 7), (2, 48, 9)]:
        inst.add_request(req(rid, prompt, group), t=float(rid))
        while inst.waiting or inst.running:
            inst.advance_one_event(version=0)
            inst.commit_last_event()
    inst.add_request(req(3, 96, 7), t=3.0)
    inst.advance_one_event(version=0)
    inst.commit_last_event()
    assert inst.kv_hits == 5

    state = inst.debug_kv_state()
    attn = set(state["held"].get(3, ()))
    linear = {block_id for _, block_id in state["linear_held"].get(3, ())}
    assert attn and linear
    assert attn.isdisjoint(linear), "A block belongs to both attention and state."
    for index in range(5):
        assert (True, 7, index, False) in state["hash_map"], "An attention hit hash was evicted."
