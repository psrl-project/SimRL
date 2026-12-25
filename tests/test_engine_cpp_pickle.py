"""The C++ engine's value types survive pickle, and a field added later cannot be forgotten."""

from __future__ import annotations

import copy
import gc
import math
import os
import pickle
import re
import subprocess
import sys
import textwrap
import weakref
from pathlib import Path

import pytest
from test_simulator_breakpoint_digest import _advanced_sim, _assert_kv_fixture_has_structure
from test_telemetry_logging_neutral import _sim

from srl.cost.rollout import UnifiedRoofline
from srl.simulator.breakpoint import Pause, state_digest

pytestmark = pytest.mark.core

cpp = pytest.importorskip("srl._engine_cpp")

# A value for every writable property, different from its default, so a field the pickle
# forgets would come back as its default and be caught. A writable property missing from
# this table fails the coverage test below, which is the point: add it here and to the
# pickle together.
REQUEST_SAMPLES = {
    "rid": 41, "prompt_len": 33, "target_len": 99, "v_traj": 3, "group_id": 7, "group_index": 2,
    "source_group_id": 5, "instance_id": 4, "admit_time": 1.25, "dispatch_time": 2.5,
    "priority": 4, "arrival_time": 0.75, "generated": 12, "prefilled": 30, "complete_time": 9.75, "consume_version": 6,
    "num_aborts": 11, "num_preemptions": 13, "num_reroutes": 17, "router_enqueue_time": 3.5,
    "reprefill_tokens": 19, "prefix_hit_tokens": 23,
    "shared_prefix_boundary": 29,
}
# Writable but not a scalar: each has its own test below.
REQUEST_STRUCTURED = {"status", "segments"}
STATUS_NAME = "RUNNING"


def _writable_properties(cls) -> set[str]:
    """Properties a caller can assign, which is every stored field and no derived value."""
    found = set()
    for name in dir(cls):
        member = getattr(cls, name, None)
        if isinstance(member, property) and member.fset is not None:
            found.add(name)
    return found


def _request(**fields) -> object:
    req = cpp.CppRequest(rid=41, prompt_len=33, target_len=99, v_traj=3)
    for name, value in fields.items():
        setattr(req, name, value)
    return req


def test_the_property_enumeration_sees_the_fields_it_guards():
    """A coverage test over an empty enumeration would pass for any class."""
    writable = _writable_properties(cpp.CppRequest)
    assert set(REQUEST_SAMPLES) | REQUEST_STRUCTURED <= writable
    assert "remaining" not in writable and "ctx" not in writable
    assert {"n_tokens", "dt", "phase"} <= _writable_properties(cpp.CppStepStat)


def test_every_request_property_is_covered_by_the_sample_table():
    uncovered = _writable_properties(cpp.CppRequest) - set(REQUEST_SAMPLES) - REQUEST_STRUCTURED
    assert not uncovered, (
        f"CppRequest gained properties {sorted(uncovered)}. Add them to the pickle in bindings.cc "
        "and to REQUEST_SAMPLES in this test."
    )


def test_a_request_round_trips_every_field():
    fresh = cpp.CppRequest(rid=0, prompt_len=0, target_len=0, v_traj=0)
    for name, value in REQUEST_SAMPLES.items():
        assert getattr(fresh, name) != value, f"{name}: the sample equals the default, so it proves nothing."
    req = _request(**REQUEST_SAMPLES)
    req.status = getattr(cpp.ReqStatus, STATUS_NAME)
    assert req.status != fresh.status

    clone = pickle.loads(pickle.dumps(req))

    assert clone is not req
    for name, value in REQUEST_SAMPLES.items():
        assert getattr(clone, name) == value, f"{name} was not carried."
    assert clone.status == getattr(cpp.ReqStatus, STATUS_NAME)


def test_a_request_with_every_optional_unset_round_trips():
    req = cpp.CppRequest(rid=1, prompt_len=8, target_len=40, v_traj=0)
    for name in ("instance_id", "complete_time", "consume_version"):
        assert getattr(req, name) is None
    clone = pickle.loads(pickle.dumps(req))
    for name in ("instance_id", "complete_time", "consume_version"):
        assert getattr(clone, name) is None, f"{name} came back set."
    assert clone.status == req.status
    assert list(clone.segments) == []


@pytest.mark.parametrize("status", sorted(cpp.ReqStatus.__members__))
def test_every_request_status_round_trips(status):
    req = _request(status=getattr(cpp.ReqStatus, status))
    clone = pickle.loads(pickle.dumps(req))
    assert clone.status == getattr(cpp.ReqStatus, status)


def test_a_requests_segments_round_trip():
    req = cpp.CppRequest(rid=1, prompt_len=8, target_len=40, v_traj=0)
    req.add_tokens(0, 5)
    req.add_tokens(1, 7)
    assert [(s.version, s.tokens) for s in req.segments] == [(0, 5), (1, 7)]
    clone = pickle.loads(pickle.dumps(req))
    assert [(s.version, s.tokens) for s in clone.segments] == [(0, 5), (1, 7)]
    assert clone.generated == 12
    assert (clone.v_min, clone.v_max) == (0, 1)


def test_a_segment_round_trips():
    seg = cpp.CppSegment(version=4, tokens=9)
    clone = pickle.loads(pickle.dumps(seg))
    assert clone is not seg
    assert (clone.version, clone.tokens) == (4, 9)


def test_a_shared_request_stays_one_object_in_one_pickle():
    """Task 5 pickles several containers that hold the same request, so the C++ side must hand
    Python one wrapper per request or the pickle would split it into copies."""
    inst = cpp.CppRolloutInstance(
        cost=cpp.UnifiedRooflineCostModel(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7),
        token_budget=2048, kv_blocks=256, block_size=16,
    )
    req = cpp.CppRequest(rid=3, prompt_len=8, target_len=40, v_traj=0)
    inst.add_request(req, 0.0)
    held = [r for r in list(inst.waiting) + list(inst.running) if r.rid == 3]
    assert len(held) == 1
    # Precondition, read from the engine itself: a second path to the request is the same wrapper.
    assert held[0] is req

    a, b = pickle.loads(pickle.dumps([held[0], req]))

    assert a is b
    assert a is not req


def test_every_step_stat_field_round_trips():
    stat = cpp.CppStepStat()
    fields = _writable_properties(cpp.CppStepStat)
    probes = {}
    for index, name in enumerate(sorted(fields)):
        current = getattr(stat, name)
        if isinstance(current, bool):
            probes[name] = not current
        elif isinstance(current, int):
            probes[name] = 100 + index
        elif isinstance(current, float):
            probes[name] = 0.5 + index
        elif isinstance(current, str):
            probes[name] = f"phase{index}"
        else:
            pytest.fail(f"CppStepStat.{name} has type {type(current).__name__}, which this test cannot probe.")
        assert probes[name] != current, f"{name}: the probe equals the default, so it proves nothing."
        setattr(stat, name, probes[name])
    clone = pickle.loads(pickle.dumps(stat))
    assert clone is not stat
    for name, value in probes.items():
        assert getattr(clone, name) == value, f"{name} was not carried."


def test_a_cost_model_wrapper_round_trips():
    from srl.cost.rollout import UnifiedRoofline

    py_cost = UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7)
    other = UnifiedRoofline(F=0.009, W=0.003, G=0.0003, A_p=0, A_d=3e-7)
    args = (512, 512.0 * 512.0, 40000.0, 16)
    expected = py_cost.step_time(*args)
    assert expected > 0
    assert other.step_time(*args) != expected, "A wrong cost object would price the same, so it proves nothing."

    wrapper = cpp.PyWrappedCostModel(py_cost)
    assert wrapper.step_time(*args) == expected
    clone = pickle.loads(pickle.dumps(wrapper))

    assert isinstance(clone, cpp.PyWrappedCostModel)
    assert clone is not wrapper
    assert clone.step_time(*args) == expected
    assert clone.term_fast_path == wrapper.term_fast_path


# --- a whole instance -------------------------------------------------------


def _cpp_sim_paused(*, kv_blocks=120, n_instances=2, target=25.0, **config):
    sim = _sim(None, level="off", backend="cpp", n_instances=n_instances, kv_blocks=kv_blocks, **config)
    assert isinstance(sim.run_until(target), Pause), "The run finished before the pause."
    return sim


def _request_fields(req):
    names = sorted(n for n in dir(type(req)) if isinstance(getattr(type(req), n, None), property))
    return {n: (getattr(req, n).name if n == "status" else getattr(req, n)) for n in names if n != "segments"}, [
        (s.version, s.tokens) for s in req.segments
    ]


def _instance_view(inst):
    """What an instance shows through its public accessors, and nothing read from `__getstate__`.

    Reading the pickle's own state on both sides would compare the pickle with itself, so a field it
    leaves out would never show. The constructor limits that have no accessor are left out here and
    covered by the tests that edit a state and read the result.
    """
    load = inst.get_load()
    return {
        "scalars": {
            "t_local": inst.t_local,
            "n_preemptions": inst.n_preemptions,
            "kv_blocks": inst.kv_blocks,
            "block_size": inst.block_size,
            "tp": inst.tp,
            "instance_id": inst.instance_id,
            "load": (load.n_waiting, load.n_running, load.kv_utilization, load.total_ctx),
            "blocks": (inst.blocks_used(), inst.free_blocks(), inst.committed_blocks()),
        },
        "waiting": [_request_fields(r) for r in inst.waiting],
        "running": [_request_fields(r) for r in inst.running],
        "completed": [_request_fields(r) for r in inst.completed],
        "kv": inst.debug_kv_state(),
        "queries": inst.kv_queries,
        "hits": inst.kv_hits,
        "n_preemptions": inst.n_preemptions,
        "step_rows": [(s.t, s.phase, s.n_tokens, s.dt, s.steps, s.n_prefill_hit) for s in inst.step_stats_since(0)],
    }


def _loaded(state):
    """An instance built the way pickle builds one: an empty shell, then `__setstate__`."""
    inst = cpp.CppRolloutInstance.__new__(cpp.CppRolloutInstance)
    inst.__setstate__(state)
    return inst


def test_a_pickled_instance_has_the_same_kv_state_and_requests():
    sim = _cpp_sim_paused()
    inst = sim.instances[0]
    assert inst.debug_kv_state()["held"], "The instance held no blocks, so the KV restore is untested."
    assert inst.waiting or inst.running, "The instance had no resident requests."
    clone = pickle.loads(pickle.dumps(inst))
    assert clone is not inst
    assert _instance_view(clone) == _instance_view(inst)


def test_a_pickled_instance_with_a_rich_kv_pool_matches_block_for_block():
    sim = _advanced_sim(3, backend="cpp")
    _assert_kv_fixture_has_structure(sim)
    for inst in sim.instances:
        clone = pickle.loads(pickle.dumps(inst))
        assert _instance_view(clone) == _instance_view(inst)


def test_a_pickled_instance_keeps_the_free_list_order_in_both_directions():
    sim = _cpp_sim_paused()
    inst = sim.instances[0]
    free = inst.debug_kv_state()["free_list"]
    assert len(free) > 4 and free != sorted(free), "The free list is in id order, so an order bug would hide."
    assert inst.debug_kv_state()["free_list_reverse"] == free[::-1], "The live list reads differently backward."
    clone = pickle.loads(pickle.dumps(inst))
    assert clone.debug_kv_state()["free_list"] == free
    assert clone.debug_kv_state()["free_list_reverse"] == free[::-1]


def test_a_restored_free_list_still_works_when_blocks_leave_and_return():
    """Wrong links read right until the first removal from the middle or append at the tail."""
    sim = _advanced_sim(3, backend="cpp")
    _assert_kv_fixture_has_structure(sim)
    inst = next(i for i in sim.instances if i.n_active)
    assert inst.debug_kv_state()["held"], "The instance held nothing, so aborting it frees nothing."
    clone = pickle.loads(pickle.dumps(inst))
    inst.abort_all()
    clone.abort_all()
    after = inst.debug_kv_state()
    assert clone.debug_kv_state() == after
    assert after["free_list_reverse"] == after["free_list"][::-1]
    assert len(after["free_list"]) == len(after["blocks"]), "Aborting everything should have freed every block."


def test_a_pickled_instance_keeps_the_prefix_cache():
    sim = _cpp_sim_paused()
    inst = max(sim.instances, key=lambda i: len(i.debug_kv_state()["hash_map"]))
    assert inst.debug_kv_state()["hash_map"], "No instance had a cached block, so hashes are untested."
    clone = pickle.loads(pickle.dumps(inst))
    assert clone.debug_kv_state()["hash_map"] == inst.debug_kv_state()["hash_map"]
    assert clone.debug_kv_state()["blocks"] == inst.debug_kv_state()["blocks"]


@pytest.mark.parametrize("map_names_the_donor", [False, True])
def test_the_hash_map_is_restored_as_saved_not_derived_from_the_blocks(map_names_the_donor):
    """Two blocks can hold one hash while the map names only one of them. Deriving the map from the
    blocks picks by block order, so it would get one of the two arrangements wrong."""
    inst = _advanced_sim(3, backend="cpp").instances[0]
    state = inst.__getstate__()
    kv = state["kv"]
    ((hash_key, mapped),) = kv["hash_map"][:1]
    donor = next(i for i, (ref, h) in enumerate(kv["blocks"]) if ref == 0 and h is None and i != mapped)
    assert donor in kv["free_list"], "The donor block is not free, so giving it a hash changes more than the hash."
    kv["blocks"][donor] = (0, hash_key)
    named = donor if map_names_the_donor else mapped
    kv["hash_map"][0] = (hash_key, named)
    assert kv["blocks"][mapped][1] == hash_key and kv["blocks"][donor][1] == hash_key

    raw = _loaded(state).debug_kv_state()

    assert raw["hash_map"][hash_key] == named, "The map was rederived and now names the other holder."
    assert raw["blocks"][donor] == (0, hash_key) and raw["blocks"][mapped][1] == hash_key


def _resident_is_tracked_by_identity(sim) -> tuple[list, bool]:
    tracked = {t.request.rid: t.request for t in sim.inv.trajectories.values()}
    resident = [r for inst in sim.instances for r in (*inst.waiting, *inst.running) if r.rid in tracked]
    return resident, all(r is tracked[r.rid] for r in resident)


def test_the_requests_a_pickled_simulator_shares_stay_shared():
    sim = _cpp_sim_paused()
    resident, same = _resident_is_tracked_by_identity(sim)
    assert resident, "No resident request is also tracked by the inventory."
    assert same, "Before pickling, an instance's request is not the object the inventory holds."
    clone = pickle.loads(pickle.dumps(sim))
    resident, same = _resident_is_tracked_by_identity(clone)
    assert resident, "The clone has no resident request tracked by the inventory."
    assert same, "A request is two objects after loading."


def test_a_request_pickled_beside_its_instance_is_the_instances_request():
    sim = _cpp_sim_paused()
    inst = next(i for i in sim.instances if i.running)
    req = inst.running[0]
    assert inst.running[0] is req, "The engine hands out a new wrapper per read, so identity cannot be tested."
    loaded_inst, loaded_req = pickle.loads(pickle.dumps([inst, req]))
    assert loaded_inst.running[0] is loaded_req
    assert loaded_req is not req


def test_instances_that_shared_a_cost_model_share_it_after_loading():
    sim = _cpp_sim_paused(n_instances=2)
    a, b = sim.instances
    assert a.__getstate__()["cost"] is b.__getstate__()["cost"], "The instances did not share a cost model."
    loaded_a, loaded_b = pickle.loads(pickle.dumps([a, b]))
    assert loaded_a.__getstate__()["cost"] is loaded_b.__getstate__()["cost"]
    assert loaded_a.__getstate__()["cost"] is not a.__getstate__()["cost"]


def test_a_pickled_instance_keeps_its_eviction_strategy():
    sim = _cpp_sim_paused(eviction_strategy="longest_ctx")
    inst = sim.instances[0]
    assert inst.eviction is not None, "The configured strategy was not installed on the instance."
    clone = pickle.loads(pickle.dumps(inst))
    assert clone.eviction is not None, "The strategy was dropped."
    assert type(clone.eviction) is type(inst.eviction)
    assert clone.eviction is not inst.eviction


def test_an_instance_with_no_attributes_round_trips():
    cost = cpp.PyWrappedCostModel(UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7))
    inst = cpp.CppRolloutInstance(cost=cost, token_budget=512, kv_blocks=8)
    assert not hasattr(inst, "eviction") and inst.__dict__ == {}
    clone = pickle.loads(pickle.dumps(inst))
    assert not hasattr(clone, "eviction")
    assert _instance_view(clone) == _instance_view(inst)


def test_a_pickled_instance_carries_every_constructor_argument():
    cost = cpp.PyWrappedCostModel(UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7))
    given = dict(
        token_budget=777,
        scheduling_policy="priority",
        kv_blocks=37,
        block_size=8,
        max_running=5,
        max_concurrency=9,
        chunk_cap=64,
        instance_id=3,
        tp=2,
        reject_if_kv_full=True,
        reject_if_waiting=True,
        reject_if_running_full=True,
        enable_prefix_caching=False,
        mamba_cache_mode="align",
    )
    base = cpp.CppRolloutInstance(cost=cost, token_budget=1024, kv_blocks=120).__getstate__()["config"]
    assert set(base) == set(given)
    for name, value in given.items():
        assert base[name] != value, f"{name}: the probe equals the default, so it proves nothing."
    inst = cpp.CppRolloutInstance(cost=cost, **given)
    assert inst.__getstate__()["config"] == given
    clone = pickle.loads(pickle.dumps(inst))
    assert clone.__getstate__()["config"] == given
    assert (clone.kv_blocks, clone.block_size, clone.tp, clone.instance_id) == (37, 8, 2, 3)
    assert len(clone.debug_kv_state()["blocks"]) == 37


def test_pickling_an_instance_that_holds_a_speculation_is_refused():
    sim = _sim(None, level="off", backend="cpp", n_instances=1, kv_blocks=120)
    sim._stage()
    sim._dispatch_router()
    inst = sim.instances[0]
    inst.advance_one_event(0)
    assert inst.has_speculation, "The instance had no speculation, so the refusal is untested."
    with pytest.raises(RuntimeError):
        pickle.dumps(inst)
    inst.undo_last_event()
    assert not inst.has_speculation
    assert pickle.loads(pickle.dumps(inst)) is not None, "The refusal had a cause other than the speculation."


def test_a_pickled_simulator_digest_is_unchanged():
    sim = _cpp_sim_paused()
    assert state_digest(pickle.loads(pickle.dumps(sim))) == state_digest(sim)


def _gated(res):
    return (res.sim_time, tuple((r.rid, r.complete_time, r.generated) for r in res.consumed))


def test_a_cpp_simulator_continues_to_the_uninterrupted_result_after_a_pickle():
    want = _gated(_sim(None, level="off", backend="cpp", n_instances=2, kv_blocks=120).run())
    clone = pickle.loads(pickle.dumps(_cpp_sim_paused()))
    assert _gated(clone.run_until(math.inf)) == want


def test_every_counter_and_list_in_a_state_is_restored_from_it():
    """Each value is moved off what the engine holds, so a field the restore skips keeps its default."""
    state = _rich_instance_state()
    kv = state["kv"]
    probes = {
        "t_local": state["t_local"] + 12.5,
        "n_preemptions": state["n_preemptions"] + 7,
    }
    state.update(probes)
    fresh = [cpp.CppRequest(rid=900 + i, prompt_len=8, target_len=16, v_traj=0) for i in range(4)]
    state["waiting"], state["running"], state["completed"] = fresh[:2], fresh[2:3], fresh[3:]
    state["step_stats"] = state["step_stats"][:3]
    kv["queries"] += 11
    kv["hits"] += 5
    kv["eviction_count"] += 9
    kv["n_cached"] = [(rid, n + 3) for rid, n in kv["n_cached"]]
    assert kv["n_cached"], "The fixture has no cached counts."

    clone = _loaded(state)

    assert clone.t_local == probes["t_local"]
    assert clone.n_preemptions == probes["n_preemptions"]
    assert (
        list(clone.waiting) == fresh[:2] and list(clone.running) == fresh[2:3] and list(clone.completed) == fresh[3:]
    )
    assert all(a is b for a, b in zip([*clone.waiting, *clone.running, *clone.completed], fresh, strict=True))
    assert clone.n_step_stats == 3
    assert (clone.kv_queries, clone.kv_hits) == (kv["queries"], kv["hits"])
    raw = clone.debug_kv_state()
    assert raw["eviction_count"] == kv["eviction_count"]
    assert sorted(raw["n_cached"].items()) == sorted(kv["n_cached"])


# --- a state that is not one the engine could be in is refused -------------


def _held_once(kv):
    """A block held by exactly one request, referenced once, with its owner's list index."""
    for index, (_, ids) in enumerate(kv["held"]):
        for block in ids:
            if kv["blocks"][block][0] == 1 and sum(block in other for _, other in kv["held"]) == 1:
                return index, block
    raise AssertionError("No block is held by exactly one request.")


def _set_ref(kv, block, ref):
    kv["blocks"][block] = (ref, kv["blocks"][block][1])


def _refuse_free_id_out_of_range(st):
    st["kv"]["free_list"].append(len(st["kv"]["blocks"]))


def _refuse_free_id_negative(st):
    st["kv"]["free_list"][0] = -1


def _refuse_held_id_out_of_range(st):
    st["kv"]["held"][0][1].append(len(st["kv"]["blocks"]))


def _refuse_hash_map_id_out_of_range(st):
    key, _ = st["kv"]["hash_map"][0]
    st["kv"]["hash_map"][0] = (key, len(st["kv"]["blocks"]))


def _refuse_a_block_both_free_and_held(st):
    kv = st["kv"]
    index, _ = _held_once(kv)
    kv["held"][index][1].append(kv["free_list"][0])


def _refuse_a_held_block_with_no_references(st):
    """The pool alone is consistent: the block is unreferenced and on the free list."""
    kv = st["kv"]
    _, block = _held_once(kv)
    _set_ref(kv, block, 0)
    kv["free_list"].append(block)


def _refuse_a_free_list_that_names_a_referenced_block(st):
    """Same length and no repeat, so only the check on each listed block can see it."""
    kv = st["kv"]
    _, block = _held_once(kv)
    kv["free_list"][0] = block


def _refuse_a_free_list_that_misses_an_unreferenced_block(st):
    st["kv"]["free_list"].pop()


def _refuse_a_free_list_that_names_a_block_twice(st):
    free = st["kv"]["free_list"]
    free[1] = free[0]


def _refuse_a_hash_map_entry_whose_block_holds_another_hash(st):
    kv = st["kv"]
    key, block = kv["hash_map"][0]
    other = next(i for i, (_, h) in enumerate(kv["blocks"]) if h != key)
    kv["hash_map"][0] = (key, other)


def _refuse_a_hash_map_that_repeats_a_hash(st):
    st["kv"]["hash_map"].append(st["kv"]["hash_map"][0])


def _refuse_a_reference_count_that_disagrees_with_the_holders(st):
    kv = st["kv"]
    _, block = _held_once(kv)
    _set_ref(kv, block, 2)


def _refuse_a_pool_of_the_wrong_size(st):
    st["kv"]["blocks"].pop()
    st["kv"]["free_list"] = [b for b in st["kv"]["free_list"] if b < len(st["kv"]["blocks"])]


def _refuse_a_negative_reference_count(st):
    _set_ref(st["kv"], st["kv"]["free_list"][0], -1)


def _refuse_a_negative_eviction_count(st):
    st["kv"]["eviction_count"] = -1


def _refuse_a_request_held_twice(st):
    """With no blocks in the repeat, the reference counts still add up, so only the repeat is wrong."""
    st["kv"]["held"].append((st["kv"]["held"][0][0], []))


def _refuse_a_request_with_two_cached_counts(st):
    st["kv"]["n_cached"].append(st["kv"]["n_cached"][0])


def _refuse_a_null_request(st):
    st["waiting"] = [None, *st["waiting"]]


# Each refusal with the text of the one check meant to catch it, which the C++ puts in that
# check's own message. Matching the type alone would pass for any other check that also throws.
_REFUSALS = {
    "free_id_out_of_range": (_refuse_free_id_out_of_range, r"Free list names block \d+, outside the pool"),
    "free_id_negative": (_refuse_free_id_negative, r"Free list names block -1, outside the pool"),
    "held_id_out_of_range": (_refuse_held_id_out_of_range, r"Request \d+ holds block \d+, outside the pool"),
    "hash_map_id_out_of_range": (_refuse_hash_map_id_out_of_range, r"Hash map names block \d+, outside the pool"),
    "block_both_free_and_held": (_refuse_a_block_both_free_and_held, r"Block \d+ has 0 references but 1 holders"),
    "held_block_with_no_references": (
        _refuse_a_held_block_with_no_references,
        r"Block \d+ has 0 references but 1 holders",
    ),
    "free_list_names_a_referenced_block": (
        _refuse_a_free_list_that_names_a_referenced_block,
        r"Block \d+ is free but still referenced",
    ),
    "free_list_misses_an_unreferenced_block": (
        _refuse_a_free_list_that_misses_an_unreferenced_block,
        r"Free list holds \d+ blocks but \d+ are unreferenced",
    ),
    "free_list_names_a_block_twice": (
        _refuse_a_free_list_that_names_a_block_twice,
        r"Free list names block \d+ twice",
    ),
    "hash_map_entry_whose_block_holds_another_hash": (
        _refuse_a_hash_map_entry_whose_block_holds_another_hash,
        r"Hash map names block \d+, which does not hold that hash",
    ),
    "hash_map_repeats_a_hash": (_refuse_a_hash_map_that_repeats_a_hash, r"Hash map holds one hash twice"),
    "reference_count_disagrees_with_the_holders": (
        _refuse_a_reference_count_that_disagrees_with_the_holders,
        r"Block \d+ has 2 references but 1 holders",
    ),
    "pool_of_the_wrong_size": (_refuse_a_pool_of_the_wrong_size, r"Pool state has \d+ blocks, expected \d+"),
    "negative_reference_count": (_refuse_a_negative_reference_count, r"Block \d+ is free but still referenced"),
    "negative_eviction_count": (_refuse_a_negative_eviction_count, r"Pool state has a negative eviction count"),
    "request_held_twice": (_refuse_a_request_held_twice, r"Request \d+ is held twice"),
    "request_with_two_cached_counts": (
        _refuse_a_request_with_two_cached_counts,
        r"Request \d+ has two cached counts",
    ),
    "null_request": (_refuse_a_null_request, r"Instance state holds a null request"),
}


def _rich_instance_state():
    sim = _advanced_sim(3, backend="cpp")
    _assert_kv_fixture_has_structure(sim)
    return sim.instances[0].__getstate__()


def test_the_state_the_refusals_edit_loads_when_it_is_left_alone():
    """Every refusal below starts from this state, so a refusal means the edit and not the fixture."""
    state = _rich_instance_state()
    clone = _loaded(state)
    assert clone.debug_kv_state()["free_list"] == state["kv"]["free_list"]


@pytest.mark.parametrize("case", sorted(_REFUSALS))
def test_an_inconsistent_state_is_refused(case):
    state = _rich_instance_state()
    plain = ("config", "t_local", "n_preemptions", "step_stats", "kv")
    untouched = copy.deepcopy({k: state[k] for k in plain})
    edit, message = _REFUSALS[case]
    edit(state)
    changed = {k: state[k] for k in plain}
    assert changed != untouched or case == "null_request", f"The {case} edit changed nothing."
    with pytest.raises(ValueError, match=message):
        _loaded(state)


# --- a restored instance goes on as the original would ----------------------


def _preempting_instance(strategy: str, *, kv_blocks=96, seed=0):
    from test_engine_cpp_undo_invisible import _requests

    from srl.component.rollout.engine.eviction import build_eviction

    cost = cpp.PyWrappedCostModel(UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7))
    inst = cpp.CppRolloutInstance(cost=cost, token_budget=1024, kv_blocks=kv_blocks, block_size=16, max_concurrency=16)
    inst.set_eviction(build_eviction(strategy))
    for rid, prompt, target, group in _requests(seed, kv_blocks, 30):
        req = cpp.CppRequest(
            rid=rid, prompt_len=prompt, target_len=target, v_traj=0, group_id=group, source_group_id=group
        )
        inst.add_request(req, float(rid) * 0.01)
    return inst


def _drive(inst, n_events=None) -> int:
    """Run committed events until the instance is idle, or for `n_events` of them.

    The cap is far above what the fixture needs, so a restored instance that never
    goes idle fails here and does not hang the run.
    """
    done = 0
    while n_events is None or done < n_events:
        assert done < 20_000, "The instance never went idle."
        if inst.advance_one_event(0) is None:
            break
        inst.commit_last_event()
        done += 1
    return done


def _ending(inst):
    return {
        "preemptions": inst.n_preemptions,
        "t_local": inst.t_local,
        "completed": [(r.rid, r.num_preemptions, r.complete_time) for r in inst.completed],
        "kv": inst.debug_kv_state(),
        "queries": inst.kv_queries,
        "hits": inst.kv_hits,
        "step_rows": [(s.t, s.phase, s.n_tokens, s.dt, s.steps) for s in inst.step_stats_since(0)],
    }


@pytest.mark.parametrize("pause_after", [1, 200, 1500, 3000])
def test_a_restored_instance_runs_to_the_original_ending(pause_after):
    original = _preempting_instance("longest_ctx")
    assert _drive(original, pause_after) == pause_after, "The instance went idle before the pause."
    clone = pickle.loads(pickle.dumps(original))
    assert _instance_view(clone) == _instance_view(original)
    _drive(original)
    _drive(clone)
    assert original.n_active == 0 and clone.n_active == 0
    assert _ending(clone) == _ending(original)


def test_a_restored_instance_keeps_choosing_the_same_victims():
    """The ending depends on the strategy only if the pause comes while it still matters."""
    pause_after = 1500
    longest = _preempting_instance("longest_ctx")
    default = _preempting_instance("vllm_lru")
    for inst in (longest, default):
        _drive(inst, pause_after)
        assert inst.n_preemptions > 0, "Nothing was preempted before the pause."
    clone = pickle.loads(pickle.dumps(longest))
    assert type(clone.eviction) is type(longest.eviction)
    for inst in (longest, default, clone):
        _drive(inst)
    assert _ending(longest) != _ending(default), "The strategy changed nothing, so a dropped one would pass."
    assert _ending(clone) == _ending(longest)


def test_blocks_shared_by_several_requests_round_trip():
    cost = cpp.PyWrappedCostModel(UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7))
    inst = cpp.CppRolloutInstance(cost=cost, token_budget=4096, kv_blocks=64, block_size=16)
    for rid in range(3):
        req = cpp.CppRequest(rid=rid, prompt_len=100, target_len=600, v_traj=0, group_id=7, source_group_id=7)
        inst.add_request(req, 0.0)
    inst.advance_to(0.3, 0)
    raw = inst.debug_kv_state()
    assert max(ref for ref, _ in raw["blocks"]) == 3, "No block is shared by the three requests."
    assert len(raw["held"]) == 3
    clone = pickle.loads(pickle.dumps(inst))
    assert clone.debug_kv_state() == raw
    inst.abort_all()
    clone.abort_all()
    assert clone.debug_kv_state() == inst.debug_kv_state()


# --- a corrupt free list raises and does not hang ----------------------------

_CYCLE_SCRIPT = textwrap.dedent(
    """
    import resource
    import sys
    from srl import _engine_cpp as cpp
    from srl.cost.rollout import UnifiedRoofline

    # A walk that never ends fills memory as it goes, so cap the child at 2 GiB above what it
    # already maps. It then dies with an allocation error well before the test's timeout.
    mapped = int(open("/proc/self/statm").read().split()[0]) * resource.getpagesize()
    resource.setrlimit(resource.RLIMIT_AS, (mapped + 2**31, mapped + 2**31))
    forward = sys.argv[1] == "forward"
    cost = cpp.PyWrappedCostModel(UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7))
    inst = cpp.CppRolloutInstance(cost=cost, token_budget=512, kv_blocks=8)
    raw = inst.debug_kv_state()
    assert raw["free_list"] == list(range(8)) and raw["free_list_reverse"] == list(range(8))[::-1], raw
    # Block 7 is the tail and block 0 the head, so these links close a loop that skips the sentinel.
    if forward:
        inst._debug_set_free_link(7, 3, True)
    else:
        inst._debug_set_free_link(0, 4, False)
    try:
        inst.debug_kv_state()
    except RuntimeError as err:
        print("RAISED", err)
    else:
        print("RETURNED")
    """
)


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_a_cycle_in_the_free_list_makes_the_walk_raise_instead_of_hang(direction):
    """The walk runs in a child process, so a walk that never ends fails this test at the timeout
    and does not stall the suite."""
    root = Path(cpp.__file__).resolve().parent.parent
    try:
        done = subprocess.run(
            [sys.executable, "-c", _CYCLE_SCRIPT, direction],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "PYTHONPATH": str(root)},
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"The {direction} walk over a cyclic free list did not end.")
    assert done.returncode == 0, f"The {direction} walk did not end and ran out of memory: {done.stderr[-300:]}"
    link = "next_free" if direction == "forward" else "prev_free"
    assert done.stdout.startswith("RAISED Free list walk along " + link), done.stdout


# --- a member added to the C++ and not to the pickle -------------------------

_ENGINE_INCLUDE = Path(__file__).resolve().parent.parent / "srl/component/rollout/engine_cpp/include/engine"

# Every data member of the classes a pickled instance is made of, and what the pickle does with it.
# Python cannot list the private members of a C++ class, so this table is read against the header
# text. A member added to a header fails the test until it is named here, and naming it means
# deciding what the pickle does with it:
#   "pickled"            the saved state carries its value
#   "rebuilt"            the load recomputes it from other saved state
#   "not saved: <why>"   the value is not needed at a pause, and the reason says why
_MEMBER_DISPOSITIONS = {
    ("instance.h", "RolloutInstance"): {
        "cost_": "pickled",
        "aggregate_": "rebuilt",
        "scheduled_": "rebuilt",
        "step_history_": "pickled",
        "eviction_": "rebuilt",
        "M_": "pickled",
        "kv_blocks_": "pickled",
        "block_size_": "pickled",
        "max_running_": "pickled",
        "max_concurrency_": "pickled",
        "chunk_cap_": "pickled",
        "instance_id_": "pickled",
        "tp_": "pickled",
        "reject_if_kv_full_": "pickled",
        "reject_if_waiting_": "pickled",
        "reject_if_running_full_": "pickled",
        "enable_prefix_caching_": "pickled",
        "mamba_cache_mode_": "pickled",
        "scheduling_policy_": "pickled",
        "kv_": "pickled",
        "t_local_": "pickled",
        "waiting_": "pickled",
        "running_": "pickled",
        "step_stats_": "pickled",
        "n_preemptions_": "pickled",
        "completed_": "pickled",
        "log_": "not saved: null at a settled boundary, and saving refuses an instance with an event in flight",
        "spare_log_": "not saved: always an empty log kept for reuse of its storage",
    },
    ("queue.h", "RequestQueue"): {},
    ("queue.h", "FcfsRequestQueue"): {
        "items_": "pickled",
    },
    ("queue.h", "PriorityRequestQueue"): {
        # The saved `waiting` list is the queue's service order, which the load
        # pushes back one by one to rebuild the heap.
        "heap_": "rebuilt",
    },
    ("kv_manager.h", "KvCacheManager"): {
        "queries": "pickled",
        "hits": "pickled",
        "block_size_": "rebuilt",
        "enable_caching_": "rebuilt",
        "mamba_cache_mode_": "pickled",
        "pool_": "pickled",
        "linear_": "pickled",
        "held_": "pickled",
        "n_cached_": "pickled",
    },
    ("linear_state.h", "LinearStateManager"): {
        "pool_": "rebuilt",
        "block_size_": "rebuilt",
        "mode_": "rebuilt",
        "enable_caching_": "rebuilt",
        "held_": "pickled",
        "cached_": "pickled",
        "cached_this_step_": "not saved: snapshots published since the last new_step_starts, cleared by the next",
    },
    ("pool.h", "BlockPool"): {
        "eviction_count": "pickled",
        "num_blocks_": "rebuilt",
        "enable_caching_": "rebuilt",
        "blocks_": "pickled",
        "free_": "pickled",
        "hash_to_block_": "pickled",
    },
    ("free_list.h", "FreeBlockList"): {
        "head_": "rebuilt",
        "tail_": "rebuilt",
        "num_free_": "rebuilt",
        "capacity_": "rebuilt",
    },
    ("block.h", "KvBlock"): {
        "block_id": "rebuilt",
        "ref_cnt": "pickled",
        "block_hash": "pickled",
        "prev_free": "rebuilt",
        "next_free": "rebuilt",
    },
}

_DISPOSITION_FORM = re.compile(r"pickled|rebuilt|not saved: \S.*")
_ACCESS_SPECIFIER = re.compile(r"\s*(?:public|private|protected)\s*:")
_NON_MEMBER_START = re.compile(r"^(?:friend|using|typedef|static|template|enum|struct|class|union)\b")
_MEMBER = re.compile(
    r"^(?:mutable\s+)?(?P<type>.+?[\s*&>])\s*(?P<name>[A-Za-z_]\w*)\s*(?:=[^\x3b]*|\{[^\x3b]*\})?\x3b$"
)


class UnparsedDeclaration(AssertionError):
    pass


def _without_angle_brackets(text: str) -> str:
    previous = None
    while previous != text:
        previous, text = text, re.sub(r"<[^<>]*>", "", text)
    return text


def _is_function(statement: str) -> bool:
    """A statement whose text up to the first `=`, `{` or semicolon has a name followed by a parenthesis outside
    any template. A parenthesis after `*` is a function pointer, which is data and must not match."""
    head = re.split(r"[={\x3b]", re.sub(r"\boperator\s*[^\s(]+", "operator", _without_angle_brackets(statement)), 1)[0]
    return re.search(r"[\w>]\s*\((?!\s*[*&])", head) is not None


_TYPE_MODIFIER = {"const", "unsigned", "signed", "long", "short", "volatile", "struct"}


def _is_one_type(text: str) -> bool:
    """One type name, with qualifiers, pointers and template arguments. Two names or a comma means a
    declaration this reader does not model, such as two names declared together."""
    bare = _without_angle_brackets(text)
    names = [t for t in re.findall(r"[\w:]+", bare) if t not in _TYPE_MODIFIER]
    return len(names) <= 1 and "," not in bare


def _statements(body: str, first_line: int) -> list[tuple[int, str]]:
    """The class body split into declarations: at each semicolon outside braces, and after a function body."""
    found, buf, depth, line, start = [], [], 0, first_line, None
    for ch in body:
        if ch == "\n":
            line += 1
        if start is None and not ch.isspace():
            start = line
        buf.append(ch)
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            text = "".join(buf)
            if depth == 0 and _is_function(text.split("{", 1)[0] + "{"):
                found.append((start, text))
                buf, start = [], None
        elif ch == "\x3b" and depth == 0:
            found.append((start, "".join(buf)))
            buf, start = [], None
        elif ch == ":" and depth == 0 and _ACCESS_SPECIFIER.fullmatch("".join(buf)):
            buf, start = [], None
    leftover = "".join(buf).strip()
    if leftover:
        raise UnparsedDeclaration(f"line {start}: text after the last declaration: {leftover!r}")
    return found


def _data_members(header: str, class_name: str) -> dict[str, tuple[str, int]]:
    """Name to (type, line) for every non-static data member declared in `class_name`.

    Every declaration that is neither a function, a type, an alias nor a friend must be a
    `type name` form, with an optional initialiser. Anything else raises and names the line, so
    a declaration this reader does not understand can never be skipped without notice.
    """
    lines = [re.sub(r"//.*$", "", raw) for raw in header.split("\n")]
    text = "\n".join(lines)
    opening = re.search(rf"^\s*(?:class|struct)\s+{class_name}\b[^\x3b{{]*\{{", text, re.M)
    if opening is None:
        raise UnparsedDeclaration(f"No definition of {class_name} in the header.")
    depth, end = 1, opening.end()
    while depth:
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        end += 1
    first_line = text.count("\n", 0, opening.end()) + 1
    members = {}
    for line, raw in _statements(text[opening.end() : end - 1], first_line):
        statement = " ".join(raw.split())
        if _NON_MEMBER_START.match(statement) or _is_function(statement):
            continue
        parsed = _MEMBER.match(statement)
        if parsed is None or not _is_one_type(parsed["type"]):
            raise UnparsedDeclaration(f"line {line}: cannot read {statement!r} as a data member.")
        members[parsed["name"]] = (parsed["type"].strip(), line)
    return members


def _members_of(header_name: str, class_name: str) -> dict[str, tuple[str, int]]:
    return _data_members((_ENGINE_INCLUDE / header_name).read_text(), class_name)


@pytest.mark.parametrize(
    "declaration, name, type_",
    [
        ("std::vector<RequestPtr> waiting_\x3b", "waiting_", "std::vector<RequestPtr>"),
        ("mutable KvCacheManager kv_\x3b", "kv_", "KvCacheManager"),
        ("std::unique_ptr<UndoLog> log_\x3b", "log_", "std::unique_ptr<UndoLog>"),
        ("double t_local_ = 0.0\x3b  // the clock", "t_local_", "double"),
        ("KvBlock head_{kSentinelId}\x3b", "head_", "KvBlock"),
        ("KvBlock* prev_free = nullptr\x3b", "prev_free", "KvBlock*"),
        ("std::optional<BlockHash> block_hash\x3b", "block_hash", "std::optional<BlockHash>"),
        ("std::function<RequestPtr(const std::vector<RequestPtr>&, double)> hook_\x3b", "hook_", "std::function"),
        ("int total_ = compute(3)\x3b", "total_", "int"),
    ],
)
def test_the_member_reader_understands_every_declaration_form_the_headers_use(declaration, name, type_):
    found = _data_members(
        f"class Thing {{\n public:\n  int size() const {{ return 1\x3b }}\n\n private:\n  {declaration}\n}}\x3b",
        "Thing",
    )
    assert list(found) == [name], found
    assert found[name][0].startswith(type_)
    assert found[name][1] == 6


def test_the_member_reader_skips_what_is_not_per_instance_data():
    header = textwrap.dedent(
        """
        class Thing {
         public:
          using Fn = std::function<int(int)>\x3b
          struct Batch {
            int n = 0\x3b
          }\x3b
          Thing(const Thing&) = delete\x3b
          Thing& operator=(const Thing&) = delete\x3b
          int size() const { return a_.size()\x3b }
          void relink(int a, int b)\x3b
          static constexpr int kLimit = 4\x3b
         private:
          friend struct Peer\x3b
          template <typename R>
          void work(R& rec)\x3b
          void recycle() {
            if (log_) {
              log_->clear()\x3b
            }
          }
          int a_\x3b
        }\x3b
        """
    )
    assert list(_data_members(header, "Thing")) == ["a_"]


@pytest.mark.parametrize("declaration", ["int a_, b_\x3b", "int (*callback_)(int)\x3b", "Thing<int> x_ y_\x3b"])
def test_a_declaration_the_member_reader_cannot_parse_fails_and_names_its_line(declaration):
    with pytest.raises(UnparsedDeclaration, match=r"line 4"):
        _data_members(f"class Thing {{\n public:\n  int ok_\x3b\n  {declaration}\n}}\x3b", "Thing")


def test_the_member_reader_finds_what_the_instance_header_declares():
    """A reader that finds nothing would make the table check below pass for any table that is empty."""
    found = _members_of("instance.h", "RolloutInstance")
    assert len(found) >= 20
    assert found["kv_"][0] == "KvCacheManager"
    assert found["waiting_"][0] == "std::unique_ptr<RequestQueue>"
    assert found["log_"][0] == "std::unique_ptr<UndoLog>"
    assert found["eviction_"][0] == "EvictionFn"
    assert "IterationBatch" not in found and "recycle_log" not in found


@pytest.mark.parametrize("key", sorted(_MEMBER_DISPOSITIONS), ids=lambda k: k[1])
def test_every_data_member_of_a_pickled_class_has_a_stated_disposition(key):
    header_name, class_name = key
    actual = _members_of(header_name, class_name)
    table = _MEMBER_DISPOSITIONS[key]
    added = {name: line for name, (_, line) in actual.items() if name not in table}
    removed = sorted(set(table) - set(actual))
    assert not added, (
        f"{class_name} in {header_name} gained {added} (name: line). Decide what the pickle does with "
        "each: carry it in the state in bindings.cc, rebuild it on load, or say why it is not needed, "
        "and record that in _MEMBER_DISPOSITIONS."
    )
    assert not removed, f"{class_name} no longer declares {removed}. Remove them from _MEMBER_DISPOSITIONS."
    for name, disposition in table.items():
        assert _DISPOSITION_FORM.fullmatch(disposition), f"{class_name}.{name}: {disposition!r} is not a disposition."


# --- the eviction strategy's lifetime -----------------------------------------

_SHIPPED_STRATEGIES = ["vllm_lru", "longest_ctx", "shortest_ctx", "latest_deadline"]


def _instance_with_strategy(strategy):
    cost = cpp.PyWrappedCostModel(UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7))
    inst = cpp.CppRolloutInstance(cost=cost, token_budget=512, kv_blocks=8)
    inst.set_eviction(strategy)
    return inst


@pytest.mark.parametrize("name", _SHIPPED_STRATEGIES)
def test_an_instance_with_a_shipped_eviction_strategy_is_collected(name):
    from srl.component.rollout.engine.eviction import build_eviction

    strategy = build_eviction(name)
    inst = _instance_with_strategy(strategy)
    assert inst.eviction is strategy, "The strategy was not installed, so its lifetime is untested."
    ref = weakref.ref(inst)
    assert ref() is inst
    del inst
    gc.collect()
    assert ref() is None, f"An instance holding the {name} strategy was not collected."


def test_a_strategy_that_refers_back_to_its_instance_keeps_the_instance_alive():
    """The constraint the binding's comment states. It also shows the collection test above can fail."""

    class Holder:
        instance = None

        def select(self, victims, now):
            return None

    strategy = Holder()
    inst = _instance_with_strategy(strategy)
    strategy.instance = inst
    ref = weakref.ref(inst)
    del inst, strategy
    gc.collect()
    assert ref() is not None, "A cycle through the C++ hook was collected, so the constraint no longer holds."
