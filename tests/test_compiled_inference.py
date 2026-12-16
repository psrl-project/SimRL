from pathlib import Path

import pytest

from srl.cost.graph.semantic.compiler_fx import compiler_graph, import_compiler_graph
from srl.cost.rollout.program.compiler_window import match_native
from srl.cost.rollout.program.custom_ops import import_rollout_graph
from srl.cost.rollout.program.lower.semantics import RankSemantics
from srl.cost.rollout.program.partitions import rank_plan, verify_routing


def test_real_compiler_frontend_keeps_dependencies():
    torch = pytest.importorskip("torch")
    captured = []

    def observe(module, inputs):
        captured.append(compiler_graph(module))
        return module.forward

    def program(x, y):
        return torch.sigmoid(x + y) * x

    x, y = torch.tensor([2.0]), torch.tensor([0.5])
    actual = torch.compile(program, backend=observe, fullgraph=True)(x, y)
    torch.testing.assert_close(actual, program(x, y))
    graph = import_compiler_graph(captured[0])
    edges = graph.data_dependencies()
    assert [len(edges[row["name"]]) for row in captured[0] if row["op"] == "call_function"] == [2, 1, 2]


def test_state_import_and_invalid_producer():
    def row(name, target, inputs=(), op="call_function"):
        return dict(name=name, target=target, inputs=inputs, op=op, module=["model.layers.7"], writes=[], value={})

    rows = [
        row("x", "x", op="placeholder"),
        row("g", "vllm::qwen_gdn_attention_core", ["x"]),
        row("kv", "vllm::unified_kv_cache_update", ["x"]),
        row("attn", "vllm::unified_attention_with_output", ["x"]),
        row("out", "output", ["g", "attn"], "output"),
    ]
    assert not import_compiler_graph(rows).ops[1].state_writes
    graph = import_rollout_graph(rows)
    assert {(v.layer, v.kind) for v in graph.ops[1].state_writes} == {(7, "conv"), (7, "recurrent")}
    assert "kv" in graph.state_dependencies()["attn"]
    with pytest.raises(ValueError, match="producer"):
        import_rollout_graph([dict(rows[0], inputs=["missing"]), *rows[1:]])


@pytest.mark.parametrize(
    ("target", "state"),
    [("causal_conv1d_update", "conv"), ("fused_recurrent_gated_delta_rule_packed_decode", "recurrent")],
)
def test_opaque_rollout_state_requires_a_layer_owner(target, state):
    op = dict(name="op", target=target, op="call_function", module=["blocks.3"], inputs=[], writes=[], value={})
    output = dict(op, name="output", target="output", op="output", inputs=["op"])
    assert not import_compiler_graph([op, output]).ops[0].state_reads
    node = import_rollout_graph([op, output]).ops[0]
    assert node.state_reads == node.state_writes
    assert [(ref.layer, ref.kind) for ref in node.state_reads] == [(3, state)]
    with pytest.raises(ValueError, match="state owner"):
        import_rollout_graph([dict(op, module=[]), output])


def test_native_replay_geometry_and_provenance():
    args = dict(grid=[4, 1, 1], block=[32, 1, 1])
    kernel = dict(cat="kernel", name="attention", args=args)
    copy = dict(cat="gpu_memcpy", name="Memcpy DtoD", args={})
    manifest = {"1": [["fx/0/part", [["kernel", "attention", args["grid"], args["block"]]]]]}
    owners, _ = match_native([kernel, copy], manifest)
    assert owners == ("fx/0/part", "runner/graph_output_copy")
    with pytest.raises(ValueError, match="0 matching"):
        match_native([dict(kernel, args=dict(args, grid=[3, 1, 1]))], manifest)
    with pytest.raises(ValueError, match="0 matching"):
        match_native([kernel, kernel], manifest)


def activity(name, start, lane, parents=(), comm=None, duration=3):
    return dict(
        owner="fx/0/a",
        signature=("kernel", name, (1,), (32,)),
        start=start,
        duration=duration,
        lane=lane,
        parents=parents,
        comm=comm,
    )


def test_multi_stream_wait_and_pdl_union():
    rows = [
        activity("producer", 0, 0),
        activity("independent", 1, 1),
        activity("twoshotAllReduce", 4, 1, [0], "allreduce", 6),
        activity("rmsNormLamport", 8, 1, duration=5),
    ]
    semantics = RankSemantics({"fx/0/a": {"operators": [("reduce", "vllm::all_reduce")]}})
    packets = rank_plan(rows, {"tp": [0, 1]}, semantics)
    assert packets[2]["parents"] == [0, 1]
    assert packets[2]["channel"] == [[0, 1], 0, "allreduce"]
    assert packets[2]["busy"] == 9
    for duration in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="device activity"):
            rank_plan([*rows[:-1], dict(rows[-1], duration=duration)], {"tp": [0, 1]}, semantics)
    zero = rank_plan([*rows[:-1], dict(rows[-1], duration=0)], {"tp": [0, 1]}, semantics)
    assert zero[2]["busy"] == 6
    with pytest.raises(ValueError, match="Noncausal"):
        rank_plan([dict(rows[0], parents=[2])], {"tp": [0]}, semantics)
    with pytest.raises(ValueError, match="Unmatched"):
        rank_plan(rows[:-1], {"tp": [0, 1]}, semantics)


def test_ep_dispatch_accounts_for_distinct_replica_inputs():
    paths = {0: Path("replica0"), 1: Path("replica1")}
    routes = {
        "0": {"experts": dict(local=[0], counts=[1, 1], tokens=2, top_k=1)},
        "1": {"experts": dict(local=[1], counts=[2, 1], tokens=3, top_k=1)},
    }
    traffic = verify_routing(routes, paths)["experts"]
    assert traffic["assignments"] == 5 and traffic["local"] == {"0": 3, "1": 2}
    assert traffic["assignments_by_replica"] == {"replica0": [1, 1], "replica1": [2, 1]}
    with pytest.raises(ValueError, match="Duplicate"):
        verify_routing(dict(routes, **{"1": {"experts": dict(routes["1"]["experts"], local=[0])}}), paths)
    with pytest.raises(ValueError, match="histogram"):
        verify_routing(dict(routes, **{"0": {"experts": dict(routes["0"]["experts"], counts=[0, 0])}}), paths)


def test_tp_shards_do_not_double_count_token_routes():
    paths = {0: Path("replica0"), 1: Path("replica0")}
    layer = dict(local=[0, 1], counts=[1, 2], tokens=3, top_k=1)
    routes = {str(r): {"layer": layer.copy()} for r in paths}
    traffic = verify_routing(routes, paths, partitioned=False)["layer"]
    assert traffic == {"local": {"0": 3, "1": 3}, "assignments": 3}
    routes["1"]["layer"]["counts"] = [2, 1]
    with pytest.raises(ValueError, match="Replicated"):
        verify_routing(routes, paths, partitioned=False)
