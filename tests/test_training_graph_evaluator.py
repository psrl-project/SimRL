"""Query resolution: each kernel family reaches its own database method."""

from __future__ import annotations

import pytest

from srl.cost.kernel.database import (
    AttentionQuery,
    CommQuery,
    ElementwiseQuery,
    GdnQuery,
    GemmQuery,
    MoeQuery,
    OptimizerQuery,
    TrainingAttentionQuery,
)
from srl.cost.training.graph.evaluator import GraphEvaluator
from srl.cost.training.graph.nodes import KernelNode, Phase, Stream, TrainingGraph


class _RecordingDatabase:
    """Implement every `query_*` method and record which one was called."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def _record(self, method: str, query: object) -> float:
        self.calls.append((method, query))
        return 1.0

    def query_gemm(self, query: GemmQuery) -> float:
        return self._record("query_gemm", query)

    def query_attention(self, query: AttentionQuery) -> float:
        return self._record("query_attention", query)

    def query_training_attention(self, query: TrainingAttentionQuery) -> float:
        return self._record("query_training_attention", query)

    def query_elementwise(self, query: ElementwiseQuery) -> float:
        return self._record("query_elementwise", query)

    def query_gdn(self, query: GdnQuery) -> float:
        return self._record("query_gdn", query)

    def query_moe(self, query: MoeQuery) -> float:
        return self._record("query_moe", query)

    def query_optimizer(self, query: OptimizerQuery) -> float:
        return self._record("query_optimizer", query)

    def query_comm(self, query: CommQuery) -> float:
        return self._record("query_comm", query)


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


@pytest.mark.parametrize(
    ("query", "method_name"),
    [
        (GemmQuery(m=8, n=16, k=32), "query_gemm"),
        (
            AttentionQuery(
                phase="context",
                batch_size=1,
                num_heads=4,
                num_kv_heads=2,
                head_dim=8,
                seq_len=16,
            ),
            "query_attention",
        ),
        (
            TrainingAttentionQuery(
                direction="forward",
                num_heads=4,
                total_tokens=16,
                num_kv_heads=2,
                head_dim=8,
            ),
            "query_training_attention",
        ),
        (ElementwiseQuery(op_kind="rms_norm", n_elements=16), "query_elementwise"),
        (
            GdnQuery(
                phase="context",
                num_key_heads=4,
                num_value_heads=4,
                head_dim=8,
                total_tokens=16,
            ),
            "query_gdn",
        ),
        (
            MoeQuery(
                num_tokens=16,
                hidden_size=8,
                intermediate_size=16,
                num_experts=4,
                top_k=2,
            ),
            "query_moe",
        ),
        (OptimizerQuery(param_count=16), "query_optimizer"),
        (
            CommQuery(op="all_gather", world_size=8, nodes=1, message_bytes=1024),
            "query_comm",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else type(value).__name__,
)
def test_evaluator_dispatches_each_query_family_to_its_own_method(query, method_name):
    database = _RecordingDatabase()
    result = GraphEvaluator.from_database(database).evaluate(
        TrainingGraph((_node("kernel", query),))
    )
    assert result.total_s == 1.0
    assert database.calls == [(method_name, query)]


def test_evaluator_rejects_an_unsupported_query_type():
    with pytest.raises(TypeError, match="Unsupported kernel query type"):
        GraphEvaluator.from_database(_StubDatabase()).evaluate(
            TrainingGraph((_node("unknown", object()),))
        )


@pytest.mark.parametrize("cost", [-1.0, float("nan"), float("inf")])
def test_evaluator_rejects_an_invalid_resolved_cost(cost):
    database = _StubDatabase(gemm=cost)
    with pytest.raises(ValueError, match="must be finite and non-negative"):
        GraphEvaluator.from_database(database).evaluate(
            TrainingGraph((_node("gemm", GemmQuery(m=8, n=16, k=32)),))
        )


def test_evaluator_returns_zero_for_an_empty_graph():
    result = GraphEvaluator(lambda query: 1.0).evaluate(TrainingGraph(()))
    assert result.total_s == 0.0
    assert result.attribution == {}
    assert result.critical_path == ()
