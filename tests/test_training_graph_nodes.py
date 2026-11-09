"""Graph primitives: node validation and dependency ordering."""

from __future__ import annotations

import pytest

from srl.cost.training.graph.nodes import KernelNode, Phase, Stream, TrainingGraph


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


def test_node_needs_a_query_or_a_duration():
    with pytest.raises(ValueError, match="needs a query or an explicit duration"):
        KernelNode(name="x", stream=Stream.COMPUTE, phase=Phase.FORWARD)


def test_node_rejects_a_query_and_a_duration():
    with pytest.raises(ValueError, match="must not carry both"):
        KernelNode(
            name="x",
            stream=Stream.COMPUTE,
            phase=Phase.FORWARD,
            query=object(),
            duration_s=1.0,
        )


def test_node_rejects_a_non_positive_multiplier():
    with pytest.raises(ValueError, match="multiplier must be positive"):
        _node("x", multiplier=0)


def test_node_rejects_a_negative_duration():
    with pytest.raises(ValueError, match="duration must be non-negative"):
        _node("x", duration_s=-1.0)


def test_node_rejects_a_self_dependency():
    with pytest.raises(ValueError, match="depends on itself"):
        _node("x", depends_on=("x",))


def test_node_rejects_a_repeated_dependency():
    with pytest.raises(ValueError, match="repeats a dependency"):
        _node("x", depends_on=("a", "a"))


def test_attribution_defaults_to_the_node_name():
    assert _node("gemm_fwd").attribution == "gemm_fwd"


def test_attribution_uses_the_family_when_set():
    node = KernelNode(
        name="fwd.block0.gemm",
        family="gemm_fwd",
        stream=Stream.COMPUTE,
        phase=Phase.FORWARD,
        duration_s=1.0,
    )
    assert node.attribution == "gemm_fwd"


def test_graph_rejects_duplicate_names():
    with pytest.raises(ValueError, match="must be unique"):
        TrainingGraph((_node("a"), _node("a")))


def test_graph_rejects_an_unknown_dependency():
    with pytest.raises(ValueError, match="depends on unknown node"):
        TrainingGraph((_node("a", depends_on=("missing",)),))


def test_graph_rejects_a_cycle():
    with pytest.raises(ValueError, match="contains a cycle"):
        TrainingGraph((_node("a", depends_on=("b",)), _node("b", depends_on=("a",))))


def test_topological_order_puts_dependencies_first():
    graph = TrainingGraph(
        (
            _node("c", depends_on=("a", "b")),
            _node("a"),
            _node("b"),
        )
    )
    assert [node.name for node in graph.topological_order()] == ["a", "b", "c"]
