"""vLLM-shaped waiting queue: FCFS deque and PRIORITY heap."""

import pytest

from srl.component.rollout.engine.queue import (
    FCFSRequestQueue,
    PriorityRequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from srl.component.rollout.engine.request import Request

pytestmark = pytest.mark.core


def _req(rid, priority=0, arrival=0.0):
    r = Request(rid=rid, prompt_len=10, target_len=10, v_traj=0)
    r.priority = priority
    r.arrival_time = arrival
    return r


def test_create_request_queue_selects_by_policy():
    assert isinstance(create_request_queue(SchedulingPolicy.FCFS), FCFSRequestQueue)
    assert isinstance(create_request_queue(SchedulingPolicy.PRIORITY), PriorityRequestQueue)


def test_create_request_queue_rejects_bad_string_via_enum_constructor():
    """A bad string raises from the `SchedulingPolicy(policy)` enum constructor."""
    with pytest.raises(ValueError):
        create_request_queue("bogus")


@pytest.mark.parametrize("policy", [None, 3, object()])
def test_create_request_queue_rejects_non_policy_type_via_final_raise(policy):
    """A non-`str`, non-`SchedulingPolicy` argument skips the enum constructor
    entirely and reaches the final `raise ValueError` in the function body."""
    with pytest.raises(ValueError, match="Unknown scheduling policy"):
        create_request_queue(policy)


def test_fcfs_preserves_arrival_and_prepends():
    q = create_request_queue(SchedulingPolicy.FCFS)
    a, b, c, v = _req(1), _req(2), _req(3), _req(9)
    for r in (a, b, c):
        q.add_request(r)
    q.prepend_request(v)
    assert [r.rid for r in q] == [9, 1, 2, 3]
    assert q.peek_request() is v
    assert q.pop_request() is v
    assert len(q) == 3 and bool(q)
    q.remove_request(b)
    assert [r.rid for r in q] == [1, 3]
    q.remove_requests([a, c])
    assert not q


def test_priority_is_min_priority_then_arrival():
    q = create_request_queue(SchedulingPolicy.PRIORITY)
    low = _req(1, priority=1, arrival=0.0)
    high = _req(2, priority=0, arrival=1.0)
    tie = _req(3, priority=0, arrival=0.5)
    for r in (low, high, tie):
        q.add_request(r)
    assert q.pop_request() is tie
    assert q.pop_request() is high
    assert q.pop_request() is low


def test_priority_prepend_is_an_insert():
    q = create_request_queue(SchedulingPolicy.PRIORITY)
    a, b = _req(1, priority=5), _req(2, priority=1)
    q.add_request(a)
    q.prepend_request(b)
    assert q.peek_request() is b
    assert [r.rid for r in q.list()] == [2, 1]


def test_fcfs_prepend_requests_reverses_the_batch():
    """`deque.extendleft` inserts each element at the head in turn, so the
    batch ends up reversed, as the docstring promises."""
    q = create_request_queue(SchedulingPolicy.FCFS)
    q.add_request(_req(1))
    q.prepend_requests([_req(2), _req(3)])
    assert [r.rid for r in q] == [3, 2, 1]


def test_priority_prepend_requests_is_an_ordered_insert_not_a_prepend():
    """Unlike FCFS, a priority queue has no front, so `prepend_requests` adds
    each request and lets the heap order decide its position."""
    q = create_request_queue(SchedulingPolicy.PRIORITY)
    q.add_request(_req(1, priority=5))
    q.prepend_requests([_req(2, priority=1), _req(3, priority=9)])
    assert [r.rid for r in q.list()] == [2, 1, 3]


def test_priority_remove_request_directly():
    q = create_request_queue(SchedulingPolicy.PRIORITY)
    a, b, c = _req(1, priority=2), _req(2, priority=0), _req(3, priority=1)
    for r in (a, b, c):
        q.add_request(r)
    q.remove_request(b)
    assert [r.rid for r in q.list()] == [3, 1]


@pytest.mark.parametrize("policy", [SchedulingPolicy.FCFS, SchedulingPolicy.PRIORITY])
def test_remove_request_raises_when_absent(policy):
    q = create_request_queue(policy)
    present = _req(1)
    absent = _req(2)
    q.add_request(present)
    with pytest.raises(ValueError):
        q.remove_request(absent)


def test_priority_breaks_ties_on_rid_when_priority_and_arrival_match():
    q = create_request_queue(SchedulingPolicy.PRIORITY)
    a = _req(5, priority=0, arrival=0.0)
    b = _req(2, priority=0, arrival=0.0)
    c = _req(9, priority=0, arrival=0.0)
    for r in (a, c, b):
        q.add_request(r)
    assert [r.rid for r in q.list()] == [2, 5, 9]
    assert q.pop_request() is b
    assert q.pop_request() is a
    assert q.pop_request() is c


def test_remove_requests_keeps_order():
    q = create_request_queue(SchedulingPolicy.FCFS)
    reqs = [_req(i) for i in range(5)]
    for r in reqs:
        q.add_request(r)
    q.remove_requests([reqs[1], reqs[3]])
    assert [r.rid for r in q] == [0, 2, 4]


def test_priority_remove_requests_keeps_heap_valid():
    q = create_request_queue(SchedulingPolicy.PRIORITY)
    reqs = [_req(i, priority=(4 - i) % 3, arrival=float(i)) for i in range(6)]
    for r in reqs:
        q.add_request(r)
    doomed = [reqs[0], reqs[2], reqs[4]]
    q.remove_requests(doomed)
    remaining = [r for r in reqs if r not in doomed]
    expected = sorted(remaining, key=lambda r: (r.priority, r.arrival_time, r.rid))
    assert [r.rid for r in q.list()] == [r.rid for r in expected]
    assert q.peek_request() is expected[0]
    popped = []
    while q:
        popped.append(q.pop_request())
    assert [r.rid for r in popped] == [r.rid for r in expected]


@pytest.mark.parametrize("policy", [SchedulingPolicy.FCFS, SchedulingPolicy.PRIORITY])
def test_empty_queue_peek_and_pop_raise_index_error(policy):
    q = create_request_queue(policy)
    assert not q and len(q) == 0
    with pytest.raises(IndexError):
        q.peek_request()
    with pytest.raises(IndexError):
        q.pop_request()


@pytest.mark.parametrize("policy", [SchedulingPolicy.FCFS, SchedulingPolicy.PRIORITY])
def test_peek_and_pop_agree_on_next(policy):
    q = create_request_queue(policy)
    reqs = [_req(i, priority=(i * 7) % 3, arrival=float(i % 4)) for i in range(6)]
    for r in reqs:
        q.add_request(r)
    while q:
        assert q.peek_request() is q.list()[0]
        assert q.peek_request() is q.pop_request()
    assert not q


def test_rebuild_from_list_round_trips():
    q = create_request_queue(SchedulingPolicy.FCFS)
    for i in range(3):
        q.add_request(_req(i))
    saved = q.list()
    q2 = type(q)(saved)
    assert q2.list() == saved


def test_rebuild_priority_queue_from_list_round_trips():
    q = create_request_queue(SchedulingPolicy.PRIORITY)
    for i, (priority, arrival) in enumerate([(2, 0.0), (0, 1.0), (0, 0.5), (1, 0.0)]):
        q.add_request(_req(i, priority=priority, arrival=arrival))
    saved = q.list()
    q2 = type(q)(saved)
    assert q2.list() == saved
    popped_original = [q.pop_request().rid for _ in range(len(saved))]
    popped_rebuilt = [q2.pop_request().rid for _ in range(len(saved))]
    assert popped_rebuilt == popped_original
