"""The C++ engine's value types survive pickle, and a field added later cannot be forgotten."""

from __future__ import annotations

import pickle

import pytest

cpp = pytest.importorskip("srl._engine_cpp")

# A value for every writable property, different from its default, so a field the pickle
# forgets would come back as its default and be caught. A writable property missing from
# this table fails the coverage test below, which is the point: add it here and to the
# pickle together.
REQUEST_SAMPLES = {
    "rid": 41, "prompt_len": 33, "target_len": 99, "v_traj": 3, "group_id": 7, "group_index": 2,
    "source_group_id": 5, "instance_id": 4, "admit_time": 1.25, "dispatch_time": 2.5,
    "generated": 12, "prefilled": 30, "complete_time": 9.75, "consume_version": 6,
    "num_aborts": 11, "num_preemptions": 13, "num_reroutes": 17, "router_enqueue_time": 3.5,
    "reprefill_tokens": 19, "prefix_hit_tokens": 23,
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
