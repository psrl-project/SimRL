"""Reject implausibly small nonzero table prices without rejecting free operations."""

from __future__ import annotations

import pytest

from srl.cost.graph import ExecutionGraph, GraphEvaluator
from srl.cost.graph.evaluator import _MIN_TABLE_PRICE_S
from srl.cost.graph.node import KernelNode, Phase, Stream


def _node(query: object) -> KernelNode:
    return KernelNode(name="n0", stream=Stream.COMPUTE, phase=Phase.FORWARD, query=query)


def test_the_evaluator_rejects_a_sub_nanosecond_query_price():
    """A picosecond price erases a node without ever appearing as unpriced."""
    evaluator = GraphEvaluator(lambda query: 5.697e-12)
    with pytest.raises(ValueError, match="plausibility floor"):
        evaluator.evaluate(ExecutionGraph((_node(object()),)))


def test_the_evaluator_still_accepts_an_exactly_zero_price():
    """A stub or a deliberately free node reports zero, which is not a unit error."""
    result = GraphEvaluator(lambda query: 0.0).evaluate(ExecutionGraph((_node(object()),)))
    assert result.total_s == 0.0
    assert result.unpriced == ()


def test_evaluator_accepts_price_at_floor():
    result = GraphEvaluator(lambda query: _MIN_TABLE_PRICE_S).evaluate(ExecutionGraph((_node(object()),)))
    assert result.total_s == _MIN_TABLE_PRICE_S
    assert result.unpriced == ()
