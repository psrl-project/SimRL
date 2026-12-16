"""The two engines must price the same schedule without leaking speculative state."""

import pickle
from types import SimpleNamespace

import pytest

from srl.component.rollout.backend import build_rollout_fleet
from srl.component.rollout.engine import ComponentKind
from srl.cost.rollout import ScheduledCostModel, UnifiedRoofline
from srl.simulator import SimConfig

pytestmark = pytest.mark.core


class ScheduleCost(ScheduledCostModel[tuple]):
    """Make request identity, history and ordering observable at the pricing boundary."""

    parallelism = SimpleNamespace(tp=3)
    reject = None

    def predict(self, workload):
        raise AssertionError("A scheduled model received a scalar query.")

    def new_step_history(self, tp):
        if tp != self.parallelism.tp:
            raise ValueError("Mismatched TP.")
        return ()

    def scheduled_time(self, requests, history):
        rows = tuple(requests)
        if not rows:
            return 0.0, history
        if rows == self.reject:
            raise RuntimeError("Price unavailable.")
        ticks = 100 + len(history) * 13 + sum(i * (rid + c + p + q) for i, (rid, c, p, q) in enumerate(rows, 1))
        return ticks / 1024, history + (rows,)


def fleet(backend, model, budget=6):
    if backend != "native":
        pytest.importorskip("srl._engine_cpp")
    cfg = SimConfig(n_instances=2, token_budget=budget, kv_blocks=128, enable_prefix_caching=False)
    engines, request, selected = build_rollout_fleet(cfg, model, backend)
    assert selected == ("cpp" if backend == "auto" else backend)
    return engines, request


def test_aggregate_model_cannot_accidentally_opt_into_scheduled_pricing():
    model = UnifiedRoofline(F=0.001)
    model.new_step_history = lambda tp: pytest.fail("An aggregate model was probed for history.")
    engines, _ = fleet("native", model)
    assert engines[0]._step_history is None


@pytest.mark.parametrize("backend", ["native", "cpp", "auto"])
def test_scheduled_rows_mixed_quote_lookahead_and_undo(backend):
    model = ScheduleCost()
    (engine, sibling), request = fleet(backend, model)
    a = request(rid=1, prompt_len=4, target_len=4, v_traj=0)
    b = request(rid=2, prompt_len=8, target_len=3, v_traj=0)
    assert engine.add_request(a, t=0.0) and engine.add_request(b, t=0.0)
    first = ((1, 0, 4, 4), (2, 0, 8, 2))
    expected, history = model.scheduled_time(first, ())
    assert engine._step_time_estimate() == expected and engine._step_history == ()
    assert engine.advance_one_event(0).t == expected
    engine.commit_last_event()
    assert engine._step_history == history and sibling._step_history == ()
    mixed = ((1, 4, 4, 1), (2, 2, 8, 5))
    elapsed, after = model.scheduled_time(mixed, history)
    decode, _ = model.scheduled_time(mixed[:1], history)
    delta, _ = model.scheduled_time([mixed[0], (2, 8, 8, 1)], history)
    assert engine.step_time_delta(b) == delta - decode
    assert engine._step_time_estimate() == elapsed and engine._step_history == history
    event = engine.advance_one_event(0)
    assert event.t == expected + elapsed and engine._step_history == after
    assert engine.step_stats[-1].dt_prefill == elapsed - decode
    engine.undo_last_event()
    assert engine.t_local == expected and engine._step_history == history and b.prefilled == 2
    assert engine.advance_one_event(0).t == event.t
    engine.commit_last_event()
    clone = pickle.loads(pickle.dumps(engine))
    assert clone._step_history == after
    for instance in (clone, engine):
        for _ in range(2):
            instance.advance_to(10.0, 0)
        assert len(instance.completed) == 2 and not instance.has_speculation
        assert all(row.steps == 1 for row in instance.step_stats)
        assert instance.step_stats[-1].phase == "decode"
    assert clone._step_history == engine._step_history and clone.t_local == engine.t_local


@pytest.mark.parametrize("backend", ["native", "cpp"])
@pytest.mark.parametrize("advance_to", [False, True])
def test_failed_counterfactual_is_atomic(backend, advance_to):
    model = ScheduleCost()
    (engine, _), request = fleet(backend, model)
    a = request(rid=1, prompt_len=4, target_len=5, v_traj=0)
    b = request(rid=2, prompt_len=3, target_len=2, v_traj=0)
    assert engine.add_request(a, t=0.0)
    t = engine.advance_one_event(0).t
    engine.commit_last_event()
    assert engine.add_request(b, t=t)
    before = engine.free_blocks(), engine._step_history, len(engine.step_stats)
    model.reject = ((1, 4, 4, 1),)
    with pytest.raises(RuntimeError, match="Price unavailable"):
        if advance_to:
            engine.advance_to(t + 0.001, 0)
        else:
            engine.advance_one_event(0)
    assert not engine.has_speculation and (a.generated, b.prefilled, engine.t_local) == (0, 0, t)
    assert (engine.free_blocks(), engine._step_history, len(engine.step_stats)) == before
    model.reject = None
    assert engine.advance_one_event(0).t > t


@pytest.mark.parametrize("backend", ["native", "cpp"])
def test_batched_advance_commits_only_the_earlier_history(backend):
    (engine, _), request = fleet(backend, ScheduleCost())
    a = request(rid=9, prompt_len=4, target_len=4, v_traj=0)
    assert engine.add_request(a, t=0.0)
    event, count, committed, stats = engine.advance_iterations(0, (float("inf"), ComponentKind.ROLLOUT_INSTANCE, 1))
    assert count == stats == 4 and len(engine._step_history) == 5
    assert engine._step_history[-1] == ((9, 7, 4, 1),)
    engine.undo_last_event()
    assert len(engine._step_history) == 4 and engine.t_local == committed and a.generated == 3
    assert engine.advance_one_event(0).t == event.t


def _attention_schedule(parents, exits):
    from srl.cost.graph.operators import OperatorGraph, OperatorKind
    from srl.cost.rollout.program.replay_schedule import ReplaySchedule

    order = OperatorGraph.build(parents, exits, [OperatorKind.COMPUTE] * len(parents), [()] * len(parents))
    return ReplaySchedule(order)


def test_repeated_decode_uses_the_same_stencil_and_rank_clocks():
    pytest.importorskip("srl._engine_cpp")
    from srl.cost.rollout.program.operator_prices import ReplayPrices

    # The second attention slot waits for both a delayed predecessor and a host submission.
    plan = _attention_schedule([(), (0,), (), (1, 2), (0,), (3,), (3,)], [(4, 5), (6,)])
    points = tuple((3, length, None, 2) for length in (17, 41, 67, 100, 126, 257))
    prices = ReplayPrices(
        topology=plan.order.identity,
        fixed=((0, 0), (2.3, 2.3), (8, 8), (0, 0), (3.4, 3.4), (0.1, 0.1), (5, 5)),
        dynamic=(
            (0, (("a", 0, (1.1, 3.7, 5.4, 2.3, 0.2, 100.1), 1.1, 1.0, 5.6),)),
            (3, (("b", 0, (10.3, 2.9, 0.1, 0.2, 0.3, 4.9), 0.9, 0.0, 10.0),)),
        ),
        surfaces=(((2,), points),),
    )
    for length in range(1, 300):
        x = ("FULL", "decode", 4, 3, 3, length, 2 * length)
        assert plan.evaluate(prices, None, x, cpp_replay=True) == plan.evaluate(prices, None, x), (
            f"Different critical paths for context {length!r}."
        )


@pytest.mark.parametrize("lengths", [(32, 32, 64), (33, 34, 35, 16, 64)])
def test_ambiguous_replay_uses_the_exact_operator_lookup(lengths):
    pytest.importorskip("srl._engine_cpp")
    from srl.cost.rollout.program.operator_prices import ReplayPrices

    points = tuple((1, length, 0) for length in lengths)
    schedule = _attention_schedule([()], [(0,)])
    prices = ReplayPrices(
        topology=schedule.order.identity,
        fixed=((0.0, 0.0),),
        dynamic=((0, (("attention", 0, (2.0,) * len(points), 1.0, 0.0, 0.0),)),),
        surfaces=(((), points),),
    )
    x = ("FULL", "decode", 1, 1, 1, 32, 0)

    def quote(pid, coords):
        assert (pid, coords) == ("attention", (1, 1, "decode", 1, 32, 0)), "Replay lost its price coordinates."
        return 27.0

    assert schedule.evaluate(prices, quote, x, cpp_replay=True) == schedule.evaluate(prices, quote, x) == [0.027]


@pytest.mark.parametrize("backend", ["native", "cpp"])
@pytest.mark.parametrize("result", [(float("inf"), ()), (0.5, None)])
def test_invalid_quote_cannot_drop_history_or_advance_the_clock(backend, result):
    model = ScheduleCost()
    model.scheduled_time = lambda rows, history: result
    (engine, _), request = fleet(backend, model)
    req = request(rid=4, prompt_len=4, target_len=1, v_traj=0)
    assert engine.add_request(req, t=0.0), "The request must be accepted before pricing."
    with pytest.raises(ValueError, match="history"):
        engine.advance_one_event(0)
    assert engine._step_history == () and not engine.has_speculation, "The failed event leaked state."
    assert req.prefilled == 0 and engine.t_local == 0.0, "A failed quote advanced the instance."
