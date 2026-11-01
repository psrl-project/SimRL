# tests/test_instance_advance_contract.py
"""The engine has one advancement entry, and `batch_until` has three states.

`advance_one_event` is implemented by delegating to `advance_iterations` with no
batching bound, so there is one code path rather than two that have to be kept in
agreement. These tests pin that, and pin the three `batch_until` states apart,
on both backends: a single bound value carrying three meanings is exactly the
kind of thing a later reader collapses to two.
"""

import math

import pytest

from srl.component.rollout.engine import ComponentKind, EventKind, PythonRolloutInstance, Request
from srl.cost.rollout import UnifiedRoofline

try:
    from srl._engine_cpp import CppRequest, CppRolloutInstance, PyWrappedCostModel
    HAS_CPP = True
except ImportError:
    HAS_CPP = False

BACKENDS = ["native"] + (["cpp"] if HAS_CPP else [])

NO_BOUND = (math.inf, int(ComponentKind.ROLLOUT_INSTANCE), 0)
"""`batch_until` for "nobody else is pending". Mirrors `_NO_BATCH_BOUND`."""


def _cost():
    return UnifiedRoofline(F=1e-4, W=0.0, G=0.0, A_p=0.0, A_d=0.0, b=16)


def _loaded(backend, n_requests=3):
    """One instance holding `n_requests` queued requests, so the first event is
    an iteration rather than a decode segment."""
    cost = _cost()
    if backend == "cpp":
        inst = CppRolloutInstance(
            cost=PyWrappedCostModel(cost), token_budget=512, kv_blocks=256,
            block_size=16, instance_id=0,
        )
        make = CppRequest
    else:
        inst = PythonRolloutInstance(
            cost, token_budget=512, kv_blocks=256, block_size=16, instance_id=0,
        )
        make = Request
    for rid in range(n_requests):
        inst.add_request(make(rid=rid, prompt_len=64, target_len=200, v_traj=0), 0.0)
    return inst


@pytest.mark.parametrize("backend", BACKENDS)
class TestOneEntry:
    def test_advance_one_event_is_advance_iterations_without_a_bound(self, backend):
        """The degenerate case, asserted rather than assumed: both must produce
        the same event from the same starting state."""
        one = _loaded(backend)
        batched = _loaded(backend)

        direct = one.advance_one_event(0)
        pending, n_committed, _, _ = batched.advance_iterations(0, batch_until=None)

        assert direct is not None and pending is not None
        assert direct.t == pending.t
        assert direct.kind.name == pending.kind.name
        assert n_committed == 0

    def test_batch_until_defaults_to_not_batching(self, backend):
        inst = _loaded(backend)
        pending, n_committed, _, _ = inst.advance_iterations(0)
        assert pending is not None
        assert n_committed == 0

    def test_an_undecided_event_leaves_a_log_open(self, backend):
        """"Undecided" means executed but not yet accepted or discarded, so the
        clock has already moved and a log is open to take it back."""
        inst = _loaded(backend)
        assert not inst.has_speculation
        event = inst.advance_one_event(0)
        assert event is not None
        assert inst.has_speculation
        assert inst.t_local == event.t
        inst.undo_last_event()
        assert not inst.has_speculation
        assert inst.t_local == 0.0


@pytest.mark.parametrize("backend", BACKENDS)
class TestBatchUntilHasThreeStates:
    def test_none_commits_nothing(self, backend):
        inst = _loaded(backend)
        _, n_committed, _, _ = inst.advance_iterations(0, batch_until=None)
        assert n_committed == 0

    def test_an_unreachable_bound_commits_nothing(self, backend):
        """A bound the first event does not sort below ends the batch at once.
        Same count as `None`, but for a different reason, which is why both
        states have to exist."""
        inst = _loaded(backend)
        past = (-1.0, int(ComponentKind.ROLLOUT_INSTANCE), 0)
        pending, n_committed, _, _ = inst.advance_iterations(0, batch_until=past)
        assert pending is not None
        assert n_committed == 0

    def test_no_bound_commits_the_run_of_iterations(self, backend):
        """`(inf, ...)` is the queue being empty, and must not be read as
        `None`: it is the one case where batching is free."""
        inst = _loaded(backend)
        pending, n_committed, last_t, _ = inst.advance_iterations(0, batch_until=NO_BOUND)
        assert n_committed > 0, "an unbounded batch must commit the iterations it ran"
        assert last_t > 0.0
        # The batch stops at the first event that is not an iteration.
        assert pending is None or pending.kind is not EventKind.ITERATION_DONE

    def test_committed_rows_exclude_the_undecided_events_own_row(self, backend):
        """The trailing `step_stats` row belongs to the event left undecided, so
        telemetry must not publish it yet."""
        inst = _loaded(backend)
        pending, _, _, n_stats = inst.advance_iterations(0, batch_until=NO_BOUND)
        if pending is not None:
            assert n_stats <= inst.n_step_stats
