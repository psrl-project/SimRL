"""Query resolution: each kernel family reaches its own database method."""

from __future__ import annotations

import pytest

from srl.cost.kernel.database import CommQuery, GemmQuery
from srl.cost.training.graph.evaluator import GraphEvaluator
from srl.cost.training.graph.nodes import KernelNode, Phase, Stream, TrainingGraph


class _StubDatabase:
    """Return a fixed cost per family and record each query."""

    def __init__(self, *, gemm: float = 2.0, comm: float = 1.0) -> None:
        self._gemm = gemm
        self._comm = comm
        self.calls: list[object] = []

    def query_gemm(self, query: GemmQuery) -> float:
        self.calls.append(query)
        return self._gemm

    def query_comm(self, query: CommQuery) -> float:
        self.calls.append(query)
        return self._comm


def _node(name: str, query: object, *, multiplier: int = 1) -> KernelNode:
    return KernelNode(
        name=name,
        stream=Stream.COMPUTE,
        phase=Phase.FORWARD,
        query=query,
        multiplier=multiplier,
    )


def test_evaluator_multiplies_the_query_cost_by_the_node_multiplier():
    database = _StubDatabase()
    node = _node("gemm", GemmQuery(m=8, n=16, k=32), multiplier=3)
    result = GraphEvaluator.from_database(database).evaluate(TrainingGraph((node,)))
    assert result.total_s == 6.0
    assert database.calls == [GemmQuery(m=8, n=16, k=32)]


def test_evaluator_uses_an_explicit_duration():
    node = KernelNode(
        name="optimizer",
        stream=Stream.HOST,
        phase=Phase.OPTIMIZER,
        duration_s=2.5,
        multiplier=2,
    )
    result = GraphEvaluator(lambda query: 0.0).evaluate(TrainingGraph((node,)))
    assert result.total_s == 5.0


def test_evaluator_dispatches_a_collective():
    database = _StubDatabase(comm=4.0)
    query = CommQuery(op="all_gather", world_size=8, nodes=1, message_bytes=1024)
    result = GraphEvaluator.from_database(database).evaluate(
        TrainingGraph((_node("all_gather", query),))
    )
    assert result.total_s == 4.0
    assert database.calls == [query]


def test_evaluator_rejects_an_unsupported_query_type():
    with pytest.raises(TypeError, match="Unsupported kernel query type"):
        GraphEvaluator.from_database(_StubDatabase()).evaluate(
            TrainingGraph((_node("unknown", object()),))
        )


def test_evaluator_rejects_a_negative_resolved_cost():
    database = _StubDatabase(gemm=-1.0)
    with pytest.raises(ValueError, match="must be finite and non-negative"):
        GraphEvaluator.from_database(database).evaluate(
            TrainingGraph((_node("gemm", GemmQuery(m=8, n=16, k=32)),))
        )
