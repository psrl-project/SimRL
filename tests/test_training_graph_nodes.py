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


@pytest.mark.parametrize(
    "multiplier",
    [0, -1, 2.5, True, float("nan"), float("inf")],
    ids=["zero", "negative", "fractional", "bool", "nan", "inf"],
)
def test_node_rejects_an_invalid_multiplier(multiplier):
    with pytest.raises(ValueError, match="multiplier must be a positive integer"):
        _node("x", multiplier=multiplier)


def test_node_accepts_a_positive_integer_multiplier():
    assert _node("x", multiplier=3).multiplier == 3


def test_stream_constants_are_open_identities():
    assert Stream.COMPUTE == Stream("compute")
    assert Stream.COMM == Stream("comm", 0)
    assert Stream.HOST == Stream("host")
    assert Stream("compute", 0) != Stream("compute", 1)
    assert Stream("compute", 0) != Stream("comm", 0)
    assert len({Stream.COMPUTE, Stream("compute"), Stream("compute", 1)}) == 2


@pytest.mark.parametrize("kind", ["", None, 3])
def test_stream_rejects_an_invalid_kind(kind):
    with pytest.raises(ValueError, match="Stream kind must be a non-empty string"):
        Stream(kind)


@pytest.mark.parametrize("index", [-1, 1.5, True])
def test_stream_rejects_an_invalid_index(index):
    with pytest.raises(ValueError, match="Stream index must be a non-negative integer"):
        Stream("compute", index)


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
    nodes = (
        _node("a", stream=Stream.COMPUTE, depends_on=("b",)),
        _node("b", stream=Stream.COMM, depends_on=("a",)),
    )
    with pytest.raises(ValueError, match="contains a cycle"):
        TrainingGraph(nodes)


def test_graph_rejects_an_issue_order_that_contradicts_a_dependency():
    with pytest.raises(ValueError, match="contains a cycle"):
        TrainingGraph((_node("a", depends_on=("b",)), _node("b")))


def test_graph_accepts_an_empty_node_tuple():
    graph = TrainingGraph(())
    assert graph.nodes == ()
    assert graph.topological_order() == ()


def test_graph_chains_each_node_to_the_previous_node_on_its_stream():
    graph = TrainingGraph(
        (
            _node("a"),
            _node("x", stream=Stream.COMM),
            _node("b"),
            _node("c", depends_on=("x",)),
            _node("y", stream=Stream("compute", 1)),
        )
    )
    deps = {node.name: node.depends_on for node in graph.nodes}
    assert deps == {"a": (), "x": (), "b": ("a",), "c": ("x", "b"), "y": ()}
    assert [node.name for node in graph.nodes] == ["a", "x", "b", "c", "y"]


def test_graph_does_not_repeat_an_explicit_same_stream_dependency():
    graph = TrainingGraph((_node("a"), _node("b", depends_on=("a",))))
    assert graph.nodes[1].depends_on == ("a",)


def test_rebuilding_a_graph_from_its_nodes_is_idempotent():
    graph = TrainingGraph((_node("a"), _node("b"), _node("c", stream=Stream.COMM)))
    assert TrainingGraph(graph.nodes) == graph


def test_topological_order_puts_dependencies_first():
    graph = TrainingGraph(
        (
            _node("c", stream=Stream.COMM, depends_on=("a", "b")),
            _node("a"),
            _node("b"),
        )
    )
    assert [node.name for node in graph.topological_order()] == ["a", "b", "c"]
