"""Stream scheduling: serialization, dependencies and off-path work."""

from __future__ import annotations

import pytest

from srl.cost.training.graph.nodes import KernelNode, Phase, Stream
from srl.cost.training.graph.scheduler import StreamScheduler


def _node(
    name: str,
    *,
    stream: Stream = Stream.COMPUTE,
    depends_on: tuple[str, ...] = (),
    duration_s: float = 1.0,
    multiplier: int = 1,
) -> KernelNode:
    return KernelNode(
        name=name,
        stream=stream,
        phase=Phase.FORWARD,
        depends_on=depends_on,
        duration_s=duration_s,
        multiplier=multiplier,
    )


def test_a_single_stream_is_sequential():
    nodes = (_node("a"), _node("b"), _node("c"))
    result = StreamScheduler().schedule(nodes, {"a": 1.0, "b": 1.0, "c": 1.0})
    assert result.total_s == 3.0
    assert [timing.start_s for timing in result.timings] == [0.0, 1.0, 2.0]
    assert result.raw_sum_s == 3.0
    assert result.off_path_s == 0.0


def test_independent_streams_overlap():
    nodes = (
        _node("compute", stream=Stream.COMPUTE),
        _node("comm", stream=Stream.COMM),
    )
    result = StreamScheduler().schedule(nodes, {"compute": 2.0, "comm": 3.0})
    assert result.total_s == 3.0
    starts = {timing.name: timing.start_s for timing in result.timings}
    assert starts == {"compute": 0.0, "comm": 0.0}
    assert result.raw_sum_s == 5.0
    assert result.off_path_s == 2.0


def test_a_dependency_delays_a_node():
    nodes = (
        _node("compute"),
        _node("comm", stream=Stream.COMM, depends_on=("compute",)),
    )
    result = StreamScheduler().schedule(nodes, {"compute": 1.0, "comm": 2.0})
    assert result.total_s == 3.0
    starts = {timing.name: timing.start_s for timing in result.timings}
    assert starts == {"compute": 0.0, "comm": 1.0}


def test_the_same_stream_serializes_without_an_explicit_dependency():
    nodes = (
        _node("long", duration_s=3.0),
        _node("short", duration_s=1.0),
    )
    result = StreamScheduler().schedule(nodes, {"long": 3.0, "short": 1.0})
    assert result.total_s == 4.0
    starts = {timing.name: timing.start_s for timing in result.timings}
    assert starts == {"long": 0.0, "short": 3.0}


def test_a_multiplier_repeats_on_the_same_stream():
    nodes = (_node("gemm", duration_s=1.0, multiplier=3),)
    result = StreamScheduler().schedule(nodes, {"gemm": 1.0})
    assert result.total_s == 3.0
    assert result.timings[0].duration_s == 3.0
    assert result.raw_sum_s == 3.0


def test_a_multiplier_is_applied_once_to_a_dependent_start():
    nodes = (
        _node("gemm", multiplier=3),
        _node("comm", stream=Stream.COMM, depends_on=("gemm",)),
    )
    result = StreamScheduler().schedule(nodes, {"gemm": 1.0, "comm": 1.0})
    by_name = {timing.name: timing for timing in result.timings}
    assert (by_name["gemm"].start_s, by_name["gemm"].finish_s) == (0.0, 3.0)
    assert by_name["comm"].start_s == 3.0
    assert result.total_s == 4.0
    assert result.raw_sum_s == 4.0


def test_a_blocked_node_holds_back_later_nodes_on_its_stream():
    nodes = (
        _node("x", stream=Stream.COMM),
        _node("a", depends_on=("x",)),
        _node("b"),
    )
    result = StreamScheduler().schedule(nodes, {"x": 2.0, "a": 1.0, "b": 1.0})
    by_name = {timing.name: timing for timing in result.timings}
    assert by_name["a"].start_s == by_name["x"].finish_s == 2.0
    assert by_name["b"].start_s == by_name["a"].finish_s == 3.0
    assert result.total_s == 4.0


def test_an_issue_order_that_contradicts_a_dependency_is_a_cycle():
    nodes = (_node("a", depends_on=("b",)), _node("b"))
    with pytest.raises(ValueError, match="cycle"):
        StreamScheduler().schedule(nodes, {"a": 1.0, "b": 1.0})


def test_a_missing_duration_raises():
    nodes = (_node("a"),)
    with pytest.raises(ValueError, match="Missing durations"):
        StreamScheduler().schedule(nodes, {})


def test_an_extra_duration_raises():
    nodes = (_node("a"),)
    with pytest.raises(ValueError, match="unknown nodes"):
        StreamScheduler().schedule(nodes, {"a": 1.0, "typo": 1.0})


def test_a_negative_duration_raises():
    nodes = (_node("a"),)
    with pytest.raises(ValueError, match="finite and non-negative"):
        StreamScheduler().schedule(nodes, {"a": -1.0})
