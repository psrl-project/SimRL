"""A step estimate states which window it measured and whether it is complete.

The timing-boundary experiment found the same batch has two durations: the host's wait for a
result and the device's compute. Scoring against the wrong one turned a 0.94 percent error into
8.96 percent. A completion event therefore carries its window, and an estimate with a missing
price says so rather than reporting a fast step.
"""

from __future__ import annotations

import pytest

from srl.cost.graph import (
    CompletionEvent,
    ExecutionGraph,
    GraphEvaluator,
    KernelNode,
    Phase,
    Stream,
    StreamScheduler,
    TimingWindow,
    Unpriced,
    step_estimate,
)


def _two_rank_graph() -> ExecutionGraph:
    return ExecutionGraph(
        (
            KernelNode(name="r0.a", stream=Stream("compute", 0), phase=Phase.FORWARD, duration_s=1e-6),
            KernelNode(name="r1.a", stream=Stream("compute", 1), phase=Phase.FORWARD, duration_s=3e-6),
            KernelNode(
                name="ar",
                stream=Stream.COMM,
                phase=Phase.SYNC,
                duration_s=0.5e-6,
                depends_on=("r0.a", "r1.a"),
            ),
        )
    )


def test_the_estimate_reports_the_slowest_rank_window():
    graph = _two_rank_graph()
    result = StreamScheduler().schedule(graph, {"r0.a": 1e-6, "r1.a": 3e-6, "ar": 0.5e-6})
    estimate = step_estimate(graph, result, instance_id="i0", step_id=4, request_ids=("r7",))
    assert estimate.device_s == result.total_s
    assert set(estimate.per_rank) == {0, 1}
    # Each rank computes without a gap on its own stream, so its span equals its busy time.
    # The early rank's wait is not idle time there: it is recorded on the joining collective,
    # which is the only place the cross-rank skew is observable.
    for stream_window in estimate.per_rank.values():
        assert stream_window.busy_s == stream_window.span_s
    join = estimate.schedule.timings
    collective = next(timing for timing in join if timing.name == "ar")
    assert collective.waits_s["r0.a"] == pytest.approx(2e-6)
    assert collective.waits_s["r1.a"] == 0.0


def test_the_event_carries_its_window():
    graph = _two_rank_graph()
    result = StreamScheduler().schedule(graph, {"r0.a": 1e-6, "r1.a": 3e-6, "ar": 0.5e-6})
    estimate = step_estimate(
        graph,
        result,
        instance_id="i0",
        step_id=0,
        window=TimingWindow.HOST_SYNC,
    )
    event = estimate.event("forward_done")
    assert event.window is TimingWindow.HOST_SYNC
    assert event.at_s == result.total_s


def test_an_unpriced_node_makes_the_estimate_incomplete():
    node = KernelNode(
        name="conv",
        stream=Stream.COMPUTE,
        phase=Phase.FORWARD,
        query=Unpriced(reason="uncalibrated conv shape"),
    )
    result = GraphEvaluator(lambda query: 0.0).evaluate(ExecutionGraph((node,)))
    estimate = step_estimate(ExecutionGraph((node,)), result, instance_id="i0", step_id=0)
    assert not estimate.complete
    assert estimate.unpriced == ("conv",)


def test_an_unrecorded_family_makes_the_estimate_incomplete():
    graph = _two_rank_graph()
    result = StreamScheduler().schedule(graph, {"r0.a": 1e-6, "r1.a": 3e-6, "ar": 0.5e-6})
    estimate = step_estimate(
        graph,
        result,
        instance_id="i0",
        step_id=0,
        unrecorded={"state_prep": 1, "out_gate": 1},
    )
    assert not estimate.complete
    assert estimate.unrecorded == {"state_prep": 1, "out_gate": 1}


def test_requiring_an_absent_event_raises():
    graph = _two_rank_graph()
    result = StreamScheduler().schedule(graph, {"r0.a": 1e-6, "r1.a": 3e-6, "ar": 0.5e-6})
    estimate = step_estimate(graph, result, instance_id="i0", step_id=0)
    try:
        estimate.event("training_start")
    except KeyError:
        pass
    else:
        raise AssertionError("an absent event must raise rather than return a fabricated moment")


def test_a_completion_event_rejects_a_negative_time():
    try:
        CompletionEvent(kind="forward_done", at_s=-1.0, window=TimingWindow.KERNEL_UNION)
    except ValueError:
        pass
    else:
        raise AssertionError("a negative completion time must be rejected")
