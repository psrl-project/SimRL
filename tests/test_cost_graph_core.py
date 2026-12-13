"""Verify quote axes, explicit prices and per node waiting at a collective."""

from __future__ import annotations

import pytest

from srl.cost.graph import (
    CostQuote,
    ExecutionGraph,
    KernelNode,
    OperandSet,
    Phase,
    QuoteSource,
    ReplayMode,
    Stream,
    StreamScheduler,
    TimingWindow,
)


def _quote() -> CostQuote:
    return CostQuote(
        replay=ReplayMode.FULL,
        window=TimingWindow.KERNEL_UNION,
        operands=OperandSet("layer.weight", 24),
        latency_s=1.0,
        hardware="h20",
        table_version="v1",
        source=QuoteSource.MEASURED,
        covered_ops=("matmul",),
    )


def test_replay_mode_is_an_enum_of_three():
    assert {mode.value for mode in ReplayMode} == {"none", "full", "piecewise"}


def test_timing_window_is_an_enum_of_three():
    assert {window.value for window in TimingWindow} == {"kernel_union", "span", "host_sync"}


def test_operand_set_rejects_an_empty_identity():
    with pytest.raises(ValueError, match="non-empty string"):
        OperandSet("", 24)


def test_operand_set_rejects_a_non_positive_distinct_count():
    with pytest.raises(ValueError, match="must be positive"):
        OperandSet("layer.weight", 0)


def test_quote_requires_a_non_negative_latency():
    with pytest.raises(ValueError, match="must be non-negative"):
        CostQuote(
            replay=ReplayMode.FULL,
            window=TimingWindow.SPAN,
            operands=OperandSet("layer.weight", 1),
            latency_s=-1.0,
            hardware="h20",
            table_version="v1",
            source=QuoteSource.MEASURED,
            covered_ops=("matmul",),
        )


def test_quote_carries_all_three_axes_separately():
    quote = _quote()
    assert quote.replay is ReplayMode.FULL
    assert quote.window is TimingWindow.KERNEL_UNION
    assert quote.operands == OperandSet("layer.weight", 24)


def _join() -> ExecutionGraph:
    """One collective that joins two ranks whose producers finish at different times."""
    return ExecutionGraph(
        (
            KernelNode(name="r0.o", stream=Stream("compute", 0), phase=Phase.FORWARD, duration_s=1.0),
            KernelNode(name="r1.o", stream=Stream("compute", 1), phase=Phase.FORWARD, duration_s=3.0),
            KernelNode(
                name="ar",
                stream=Stream.COMM,
                phase=Phase.SYNC,
                duration_s=0.5,
                depends_on=("r0.o", "r1.o"),
            ),
        )
    )


def test_a_join_records_the_early_ranks_wait():
    result = StreamScheduler().schedule(_join(), {"r0.o": 1.0, "r1.o": 3.0, "ar": 0.5})
    by_name = {timing.name: timing for timing in result.timings}
    assert by_name["ar"].start_s == 3.0
    assert by_name["ar"].waits_s == {"r0.o": 2.0, "r1.o": 0.0}


def test_a_serial_node_has_no_wait():
    nodes = (
        KernelNode(name="a", stream=Stream.COMPUTE, phase=Phase.FORWARD, duration_s=1.0),
        KernelNode(name="b", stream=Stream.COMPUTE, phase=Phase.FORWARD, duration_s=1.0),
    )
    result = StreamScheduler().schedule(ExecutionGraph(nodes), {"a": 1.0, "b": 1.0})
    by_name = {timing.name: timing for timing in result.timings}
    assert by_name["b"].waits_s == {"a": 0.0}
