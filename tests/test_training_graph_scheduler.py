"""Stream scheduling: serialization, dependencies and off-path work."""

from __future__ import annotations

import pytest

from srl.cost.training.graph.nodes import KernelNode, Phase, Stream, TrainingGraph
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


def _schedule(nodes: tuple[KernelNode, ...], durations: dict[str, float]):
    return StreamScheduler().schedule(TrainingGraph(nodes), durations)


def test_a_single_stream_is_sequential():
    nodes = (_node("a"), _node("b"), _node("c"))
    result = _schedule(nodes, {"a": 1.0, "b": 1.0, "c": 1.0})
    assert result.total_s == 3.0
    assert [timing.start_s for timing in result.timings] == [0.0, 1.0, 2.0]
    assert result.raw_sum_s == 3.0
    assert result.off_path_s == 0.0


def test_independent_streams_overlap():
    nodes = (
        _node("compute", stream=Stream.COMPUTE),
        _node("comm", stream=Stream.COMM),
    )
    result = _schedule(nodes, {"compute": 2.0, "comm": 3.0})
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
    result = _schedule(nodes, {"compute": 1.0, "comm": 2.0})
    assert result.total_s == 3.0
    starts = {timing.name: timing.start_s for timing in result.timings}
    assert starts == {"compute": 0.0, "comm": 1.0}


def test_the_same_stream_serializes_without_an_explicit_dependency():
    nodes = (
        _node("long", duration_s=3.0),
        _node("short", duration_s=1.0),
    )
    result = _schedule(nodes, {"long": 3.0, "short": 1.0})
    assert result.total_s == 4.0
    starts = {timing.name: timing.start_s for timing in result.timings}
    assert starts == {"long": 0.0, "short": 3.0}


def test_a_multiplier_repeats_on_the_same_stream():
    nodes = (_node("gemm", duration_s=1.0, multiplier=3),)
    result = _schedule(nodes, {"gemm": 1.0})
    assert result.total_s == 3.0
    assert result.timings[0].duration_s == 3.0
    assert result.raw_sum_s == 3.0


def test_a_multiplier_is_applied_once_to_a_dependent_start():
    nodes = (
        _node("gemm", multiplier=3),
        _node("comm", stream=Stream.COMM, depends_on=("gemm",)),
    )
    result = _schedule(nodes, {"gemm": 1.0, "comm": 1.0})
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
    result = _schedule(nodes, {"x": 2.0, "a": 1.0, "b": 1.0})
    by_name = {timing.name: timing for timing in result.timings}
    assert by_name["a"].start_s == by_name["x"].finish_s == 2.0
    assert by_name["b"].start_s == by_name["a"].finish_s == 3.0
    assert result.total_s == 4.0


def test_an_issue_order_that_contradicts_a_dependency_is_a_cycle():
    with pytest.raises(ValueError, match="cycle"):
        TrainingGraph((_node("a", depends_on=("b",)), _node("b")))


def test_a_missing_duration_raises():
    nodes = (_node("a"),)
    with pytest.raises(ValueError, match="Missing durations"):
        _schedule(nodes, {})


def test_an_extra_duration_raises():
    nodes = (_node("a"),)
    with pytest.raises(ValueError, match="unknown nodes"):
        _schedule(nodes, {"a": 1.0, "typo": 1.0})


@pytest.mark.parametrize("duration", [-1.0, float("nan"), float("inf")])
def test_an_invalid_duration_raises(duration):
    nodes = (_node("a"),)
    with pytest.raises(ValueError, match="finite and non-negative"):
        _schedule(nodes, {"a": duration})


def test_the_longer_independent_branch_is_critical():
    nodes = (
        _node("compute", stream=Stream.COMPUTE),
        _node("comm", stream=Stream.COMM),
    )
    result = _schedule(nodes, {"compute": 2.0, "comm": 3.0})
    assert result.critical_path == ("comm",)
    assert result.attribution == {"comm": 3.0}
    slack = {timing.name: timing.slack_s for timing in result.timings}
    assert slack == {"compute": 1.0, "comm": 0.0}


def test_a_dependency_chain_is_fully_critical():
    nodes = (
        _node("compute"),
        _node("comm", stream=Stream.COMM, depends_on=("compute",)),
        _node("after", depends_on=("comm",)),
    )
    result = _schedule(nodes, {"compute": 1.0, "comm": 2.0, "after": 1.0})
    assert result.total_s == 4.0
    assert result.critical_path == ("compute", "comm", "after")
    assert result.attribution == {"compute": 1.0, "comm": 2.0, "after": 1.0}
    assert result.off_path_s == 0.0


def test_attribution_groups_by_family():
    nodes = (
        KernelNode(
            name="block0.gemm",
            family="gemm_fwd",
            stream=Stream.COMPUTE,
            phase=Phase.FORWARD,
            duration_s=1.0,
        ),
        KernelNode(
            name="block1.gemm",
            family="gemm_fwd",
            stream=Stream.COMPUTE,
            phase=Phase.FORWARD,
            duration_s=2.0,
        ),
    )
    result = _schedule(nodes, {"block0.gemm": 1.0, "block1.gemm": 2.0})
    assert result.attribution == {"gemm_fwd": 3.0}


def test_a_non_critical_node_has_positive_slack():
    nodes = (
        _node("short", stream=Stream.COMM, duration_s=1.0),
        _node("long", duration_s=4.0),
    )
    result = _schedule(nodes, {"short": 1.0, "long": 4.0})
    slack = {timing.name: timing.slack_s for timing in result.timings}
    assert slack["short"] == 3.0
    assert slack["long"] == 0.0


def test_attribution_sums_to_the_total_on_a_branching_graph():
    nodes = (
        _node("a", duration_s=2.0),
        _node("b", stream=Stream.COMM, duration_s=1.0),
        _node("c", depends_on=("a", "b"), duration_s=1.0),
        _node("d", stream=Stream.HOST, duration_s=4.0),
    )
    result = _schedule(nodes, {"a": 2.0, "b": 1.0, "c": 1.0, "d": 4.0})
    assert result.total_s == 4.0
    assert sum(result.attribution.values()) == result.total_s
    assert result.attribution == {"d": 4.0}


def test_the_critical_path_follows_the_same_stream_issue_order():
    nodes = (
        _node("x", stream=Stream.COMM, duration_s=1.0),
        _node("a", depends_on=("x",), duration_s=2.0),
        _node("b", duration_s=3.0),
    )
    result = _schedule(nodes, {"x": 1.0, "a": 2.0, "b": 3.0})
    assert result.total_s == 6.0
    assert result.critical_path == ("x", "a", "b")
    assert result.attribution == {"x": 1.0, "a": 2.0, "b": 3.0}


def test_slack_follows_the_implicit_same_stream_edges():
    nodes = (
        _node("a", duration_s=5.0),
        _node("b", duration_s=5.0),
        _node("c", stream=Stream.COMM, duration_s=1.0),
    )
    result = _schedule(nodes, {"a": 5.0, "b": 5.0, "c": 1.0})
    slack = {timing.name: timing.slack_s for timing in result.timings}
    assert result.total_s == 10.0
    assert slack == {"a": 0.0, "b": 0.0, "c": 9.0}


def test_streams_of_the_same_kind_with_different_indices_run_in_parallel():
    nodes = (
        _node("stage0", stream=Stream("compute", 0)),
        _node("stage1", stream=Stream("compute", 1)),
    )
    result = _schedule(nodes, {"stage0": 2.0, "stage1": 3.0})
    starts = {timing.name: timing.start_s for timing in result.timings}
    assert starts == {"stage0": 0.0, "stage1": 0.0}
    assert result.total_s == 3.0
    assert result.raw_sum_s == 5.0
    assert result.critical_path == ("stage1",)


def test_equal_streams_built_separately_serialize():
    nodes = (
        _node("first", stream=Stream("compute", 1)),
        _node("second", stream=Stream("compute", 1)),
    )
    result = _schedule(nodes, {"first": 2.0, "second": 3.0})
    assert result.total_s == 5.0


def test_an_empty_graph_schedules_to_zero():
    result = _schedule((), {})
    assert result.total_s == 0.0
    assert result.timings == ()
    assert result.raw_sum_s == 0.0
    assert result.off_path_s == 0.0
    assert result.attribution == {}
    assert result.critical_path == ()
