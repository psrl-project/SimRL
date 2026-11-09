"""FSDP graph structure and prefetch overlap, using a stub kernel resolver."""

from __future__ import annotations

import pytest

from srl.cost.kernel.database import (
    CommQuery,
    ElementwiseQuery,
    GdnQuery,
    GemmQuery,
    OptimizerQuery,
    TrainingAttentionQuery,
)
from srl.cost.training.base import TrainingParallelism, TrainingWorkload
from srl.cost.training.fsdp_ops import FsdpTrainingOps
from srl.cost.training.graph.builders.fsdp import FsdpGraphBuilder
from srl.cost.training.graph.evaluator import GraphEvaluator
from srl.cost.training.graph.nodes import Phase, Stream
from srl.profiler.schema import ModelDescriptor, SequenceStats

_MODEL = ModelDescriptor(
    name="fsdp-test",
    architecture="Qwen3ForCausalLM",
    num_layers=2,
    hidden_size=64,
    num_attention_heads=4,
    num_query_groups=2,
    parameter_count=4096,
    extra={"head_dim": 16, "intermediate_size": 128, "vocab_size": 256, "qk_layernorm": True},
)
_HYBRID = ModelDescriptor(
    name="fsdp-hybrid-test",
    architecture="Qwen3_5ForCausalLM",
    num_layers=4,
    hidden_size=64,
    num_attention_heads=4,
    num_query_groups=2,
    parameter_count=65536,
    extra={
        "head_dim": 16,
        "intermediate_size": 128,
        "vocab_size": 256,
        "qk_layernorm": True,
        "full_attention_interval": 2,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
    },
)
_OPS = FsdpTrainingOps(_MODEL, recompute="full")
_PLAN = (SequenceStats.from_lengths([128]),)
_PARALLELISM = TrainingParallelism(dp=8)


class _StubDatabase:
    def __init__(self) -> None:
        self.calls: list[object] = []

    def _record(self, query):
        self.calls.append(query)
        return 1.0

    def query_gemm(self, query: GemmQuery) -> float:
        return self._record(query)

    def query_attention(self, query) -> float:
        return self._record(query)

    def query_training_attention(self, query) -> float:
        return self._record(query)

    def query_elementwise(self, query: ElementwiseQuery) -> float:
        return self._record(query)

    def query_gdn(self, query) -> float:
        return self._record(query)

    def query_moe(self, query) -> float:
        return self._record(query)

    def query_optimizer(self, query: OptimizerQuery) -> float:
        return self._record(query)

    def query_comm(self, query: CommQuery) -> float:
        return self._record(query)


def _builder(ops=_OPS, **kwargs):
    return FsdpGraphBuilder(ops, world_size=8, **kwargs)


def _graph(plan=_PLAN, ops=_OPS, **kwargs):
    return _builder(ops, **kwargs).build_microbatches(plan, _PARALLELISM)


def _named(graph, fragment):
    return [node for node in graph.nodes if fragment in node.name]


def test_graph_has_two_blocks_and_recompute_nodes():
    graph = _graph()
    names = [node.name for node in graph.nodes]
    assert any("block0.ag_fwd" in name for name in names)
    assert any("block1.ag_fwd" in name for name in names)
    assert any("block0.recompute" in name for name in names)
    assert any("block1.recompute" in name for name in names)
    assert any("block0.rs" in name for name in names)
    assert any("block1.rs" in name for name in names)


def test_each_forward_compute_depends_on_its_parameter_all_gather():
    graph = _graph()
    by_name = {node.name: node for node in graph.nodes}
    ag = next(node for node in graph.nodes if "block0.ag_fwd" in node.name)
    first_fwd = next(
        node for node in graph.nodes
        if "block0.fwd" in node.name and node.phase.value == "forward"
    )
    assert ag.name in by_name[first_fwd.name].depends_on


def test_reshard_off_removes_the_backward_all_gather():
    with_reshard = _graph(reshard_after_forward=True)
    without = _graph(reshard_after_forward=False)
    assert any("ag_bwd" in node.name for node in with_reshard.nodes)
    assert not any("ag_bwd" in node.name for node in without.nodes)


def test_prefetch_lets_the_next_all_gather_start_before_the_previous_block_finishes():
    serial = GraphEvaluator.from_database(_StubDatabase()).evaluate(_graph(prefetch_distance=0))
    prefetch = GraphEvaluator.from_database(_StubDatabase()).evaluate(_graph(prefetch_distance=1))
    assert prefetch.total_s < serial.total_s


def test_every_node_resolves_against_the_query_families():
    database = _StubDatabase()
    result = GraphEvaluator.from_database(database).evaluate(_graph())
    assert result.total_s > 0.0
    assert sum(result.attribution.values()) == pytest.approx(result.total_s)
    assert database.calls


def test_recompute_none_removes_recompute_nodes():
    ops = FsdpTrainingOps(_MODEL, recompute="none")
    graph = FsdpGraphBuilder(ops, world_size=8).build_microbatches(_PLAN, _PARALLELISM)
    assert not any("recompute" in node.name for node in graph.nodes)


def test_the_optimizer_is_one_host_node():
    graph = _graph()
    optimizers = [node for node in graph.nodes if node.phase.value == "optimizer"]
    assert len(optimizers) == 1
    assert optimizers[0].stream == Stream.HOST


def test_the_optimizer_waits_for_the_last_communication_node():
    graph = _graph()
    optimizer = next(node for node in graph.nodes if node.phase is Phase.OPTIMIZER)
    last_comm = [node for node in graph.nodes if node.stream == Stream.COMM][-1]
    assert last_comm.name in optimizer.depends_on
    assert last_comm.name == "block0.rs.mb0"


def test_charge_optimizer_off_drops_the_optimizer_node():
    graph = _graph(charge_optimizer=False)
    assert not any(node.phase is Phase.OPTIMIZER for node in graph.nodes)


def test_collective_sizes_follow_the_parameter_split_and_dtypes():
    block, root = _OPS.block_and_root_parameter_counts()
    graph = _graph()
    by_name = {node.name: node for node in graph.nodes}
    ag = by_name["block0.ag_fwd.mb0"].query
    rs = by_name["block0.rs.mb0"].query
    root_ag = by_name["root.ag.mb0"].query
    assert (ag.op, ag.world_size, ag.nodes, ag.message_bytes) == ("all_gather", 8, 1, block * 2)
    assert (rs.op, rs.world_size, rs.nodes, rs.message_bytes) == ("reduce_scatter", 8, 1, block * 4)
    assert (root_ag.op, root_ag.message_bytes) == ("all_gather", root * 2)
    assert by_name["block0.ag_fwd.mb0"].family == "ag_param"
    assert by_name["block0.rs.mb0"].family == "rs_grad"


def test_stream_assignment_and_phases():
    graph = _graph()
    for node in graph.nodes:
        if node.family in ("ag_param", "rs_grad"):
            assert node.stream == Stream.COMM
            assert node.phase is Phase.SYNC
        elif node.family == "optimizer":
            assert node.stream == Stream.HOST
        else:
            assert node.stream == Stream.COMPUTE
    assert all(node.phase is Phase.RECOMPUTE for node in _named(graph, ".recompute."))
    assert all(node.phase is Phase.BACKWARD for node in _named(graph, ".bwd."))
    assert {node.family for node in graph.nodes} == {
        "ag_param", "gemm_fwd", "attn_fwd", "elementwise", "gemm_bwd", "attn_bwd", "rs_grad", "logits", "optimizer",
    }


def test_backward_runs_blocks_in_reverse_after_the_loss_head():
    graph = _graph()
    order = [node.name for node in graph.nodes if node.stream == Stream.COMPUTE]
    assert order.index("block1.fwd.gemm0.mb0") < order.index("loss.gemm0.mb0")
    last_loss = max(order.index(node.name) for node in _named(graph, "loss."))
    first_block1_bwd = min(order.index(node.name) for node in graph.nodes if node.name.startswith("block1.re"))
    assert last_loss < first_block1_bwd
    assert order.index("block1.bwd.gemm0.mb0") < order.index("block0.bwd.gemm0.mb0")


def test_recompute_replays_forward_without_double_counting_the_multiplier():
    graph = _graph()
    by_name = {node.name: node for node in graph.nodes}
    for k, (query, multiplier) in enumerate(_OPS.forward_gemm_queries(0, 128)):
        forward = by_name[f"block0.fwd.gemm{k}.mb0"]
        replay = by_name[f"block0.recompute.gemm{k}.mb0"]
        assert forward.query == replay.query == query
        assert forward.multiplier + replay.multiplier == multiplier
    for k, (query, multiplier) in enumerate(_OPS.elementwise_queries(0, 128)):
        forward = by_name[f"block0.fwd.ew{k}.mb0"]
        replay = by_name[f"block0.recompute.ew{k}.mb0"]
        backward = by_name[f"block0.bwd.ew{k}.mb0"]
        assert forward.query == replay.query == backward.query == query
        assert forward.multiplier + replay.multiplier + backward.multiplier == multiplier


def test_recompute_none_charges_each_pass_exactly_once():
    ops = FsdpTrainingOps(_MODEL, recompute="none")
    graph = _graph(ops=ops)
    by_name = {node.name: node for node in graph.nodes}
    assert by_name["block0.fwd.gemm0.mb0"].multiplier == 1
    assert by_name["block0.fwd.ew0.mb0"].multiplier == 1
    assert by_name["block0.bwd.ew0.mb0"].multiplier == 1


def test_attention_is_priced_per_phase_with_repeat_multipliers():
    plan = (SequenceStats.from_lengths([64, 64, 128]),)
    graph = _graph(plan=plan)
    by_name = {node.name: node for node in graph.nodes}
    forward = by_name["block0.fwd.attn0.mb0"]
    replay = by_name["block0.recompute.attn0.mb0"]
    backward = by_name["block0.bwd.attn0.mb0"]
    assert isinstance(forward.query, TrainingAttentionQuery)
    assert (forward.query.direction, forward.query.total_tokens, forward.multiplier) == ("forward", 64, 2)
    assert (replay.query.direction, replay.query.total_tokens, replay.multiplier) == ("forward", 64, 2)
    assert (backward.query.direction, backward.query.total_tokens, backward.multiplier) == ("backward", 64, 2)
    assert by_name["block0.fwd.attn1.mb0"].query.total_tokens == 128
    assert forward.family == replay.family == "attn_fwd"
    assert backward.family == "attn_bwd"


def test_thd_prices_true_tokens_and_bshd_prices_the_padded_batch():
    plan = (SequenceStats.from_lengths([64, 128]),)
    thd = {node.name: node for node in _graph(plan=plan, packing="thd").nodes}
    bshd = {node.name: node for node in _graph(plan=plan, packing="bshd").nodes}
    assert thd["block0.fwd.gemm0.mb0"].query.m == 192
    assert bshd["block0.fwd.gemm0.mb0"].query.m == 256
    assert thd["block0.fwd.attn0.mb0"].query.total_tokens == 64
    assert thd["block0.fwd.attn1.mb0"].query.total_tokens == 128
    assert bshd["block0.fwd.attn0.mb0"].query.total_tokens == 128
    assert bshd["block0.fwd.attn0.mb0"].multiplier == 2
    assert "block0.fwd.attn1.mb0" not in bshd
    assert thd["loss.gemm0.mb0"].query.m == 192
    assert bshd["loss.gemm0.mb0"].query.m == 256
    assert thd["block0.fwd.ew0.mb0"].query.n_elements == 192 * 64
    assert bshd["block0.fwd.ew0.mb0"].query.n_elements == 256 * 64


def test_a_hybrid_gdn_block_emits_one_aggregate_node_and_no_attention():
    ops = FsdpTrainingOps(_HYBRID, recompute="full")
    graph = FsdpGraphBuilder(ops, world_size=8).build_microbatches(_PLAN, _PARALLELISM)
    gdn_nodes = [node for node in graph.nodes if node.family == "gdn"]
    assert [node.name for node in gdn_nodes] == ["block0.gdn.mb0", "block2.gdn.mb0"]
    for node in gdn_nodes:
        assert isinstance(node.query, GdnQuery)
        assert node.multiplier == 3
        assert node.phase is Phase.FORWARD
    assert not any(node.name.startswith(("block0.fwd.attn", "block0.bwd.attn")) for node in graph.nodes)
    assert not any("gdn" in node.name and node.phase is not Phase.FORWARD for node in graph.nodes)
    assert any(node.name == "block1.fwd.attn0.mb0" for node in graph.nodes)


def test_gdn_multiplier_is_two_without_recompute():
    ops = FsdpTrainingOps(_HYBRID, recompute="none")
    graph = FsdpGraphBuilder(ops, world_size=8).build_microbatches(_PLAN, _PARALLELISM)
    assert {node.multiplier for node in graph.nodes if node.family == "gdn"} == {2}


def test_the_root_all_gather_is_issued_once_across_microbatches():
    plan = (SequenceStats.from_lengths([128]), SequenceStats.from_lengths([64]))
    graph = _graph(plan=plan)
    assert [node.name for node in graph.nodes if node.name.startswith("root.")] == ["root.ag.mb0"]
    assert len(_named(graph, ".ag_fwd.")) == 4
    assert len(_named(graph, ".rs.")) == 4
    assert len([node for node in graph.nodes if node.phase is Phase.OPTIMIZER]) == 1
    assert next(node for node in graph.nodes if node.name == "block0.rs.mb1").stream == Stream.COMM


def test_serial_forward_all_gather_waits_for_the_previous_block():
    graph = _graph(prefetch_distance=0)
    ag1 = next(node for node in graph.nodes if node.name == "block1.ag_fwd.mb0")
    last_forward_of_block0 = [node for node in graph.nodes if node.name.startswith("block0.fwd.")][-1]
    assert last_forward_of_block0.name in ag1.depends_on


def test_prefetch_all_gather_only_waits_two_blocks_back():
    ops = FsdpTrainingOps(
        ModelDescriptor(
            name="fsdp-four-block",
            architecture="Qwen3ForCausalLM",
            num_layers=4,
            hidden_size=64,
            num_attention_heads=4,
            num_query_groups=2,
            parameter_count=4096,
            extra=_MODEL.extra,
        ),
        recompute="full",
    )
    graph = _graph(ops=ops, prefetch_distance=1)
    by_name = {node.name: node for node in graph.nodes}
    forward_names = {
        index: [node.name for node in graph.nodes if node.name.startswith(f"block{index}.fwd.")]
        for index in range(4)
    }
    comm_only = {"block0.ag_fwd.mb0", "root.ag.mb0"}
    assert set(by_name["block1.ag_fwd.mb0"].depends_on) <= comm_only | {"block0.ag_fwd.mb0"}
    assert not set(by_name["block1.ag_fwd.mb0"].depends_on) & set(forward_names[0])
    assert forward_names[0][-1] in by_name["block2.ag_fwd.mb0"].depends_on
    assert forward_names[1][-1] in by_name["block3.ag_fwd.mb0"].depends_on
    assert forward_names[2][-1] not in by_name["block3.ag_fwd.mb0"].depends_on


def test_backward_all_gather_is_gated_by_the_prefetch_distance():
    serial = {node.name: node for node in _graph(prefetch_distance=0).nodes}
    prefetch = {node.name: node for node in _graph(prefetch_distance=1).nodes}
    last_block1_bwd = [name for name in serial if name.startswith("block1.bwd.")][-1]
    assert last_block1_bwd in serial["block0.ag_bwd.mb0"].depends_on
    assert last_block1_bwd not in prefetch["block0.ag_bwd.mb0"].depends_on


def test_reshard_off_reuses_the_gathered_block_so_backward_starts_without_a_gather():
    graph = _graph(reshard_after_forward=False)
    by_name = {node.name: node for node in graph.nodes}
    assert by_name["block1.recompute.gemm0.mb0"].depends_on
    assert not any("ag_bwd" in name for name in by_name)


def test_build_plans_microbatches_from_the_workload():
    workload = TrainingWorkload(
        sequence_lengths=tuple([128] * 16),
        micro_batch_size=1,
        schedule="fsdp",
        recompute="full",
    )
    graph = _builder().build(workload, _PARALLELISM)
    assert len(_named(graph, ".ag_fwd.")) == 4
    assert {node.name for node in graph.nodes if node.name.startswith("loss.gemm0")} == {
        "loss.gemm0.mb0",
        "loss.gemm0.mb1",
    }


def test_build_uses_the_micro_batch_size_for_the_microbatch_count():
    workload = TrainingWorkload(sequence_lengths=tuple([128] * 16), micro_batch_size=2, schedule="fsdp")
    graph = _builder().build(workload, _PARALLELISM)
    assert len(_named(graph, ".ag_fwd.")) == 2
    assert next(node for node in graph.nodes if node.name == "block0.fwd.gemm0.mb0").query.m == 256


@pytest.mark.parametrize("field", ["tp", "pp", "cp"])
def test_model_parallel_dimensions_other_than_one_are_rejected(field):
    parallelism = TrainingParallelism(dp=8, **{field: 2})
    with pytest.raises(ValueError, match=field):
        _builder().build_microbatches(_PLAN, parallelism)


def test_world_size_must_agree_with_data_parallel_degree():
    with pytest.raises(ValueError, match="world_size"):
        _builder().build_microbatches(_PLAN, TrainingParallelism(dp=4))


def test_constructor_rejects_unsupported_settings():
    with pytest.raises(ValueError, match="world_size"):
        FsdpGraphBuilder(_OPS, world_size=0)
    with pytest.raises(ValueError, match="packing"):
        _builder(packing="padded")
    with pytest.raises(ValueError, match="prefetch_distance"):
        _builder(prefetch_distance=2)
    with pytest.raises(ValueError, match="prefetch_distance"):
        _builder(prefetch_distance=-1)


def test_an_empty_microbatch_plan_is_rejected():
    with pytest.raises(ValueError, match="microbatch"):
        _builder().build_microbatches((), _PARALLELISM)


def test_thd_needs_per_sequence_lengths():
    stats = SequenceStats(count=2, sum_tokens=192, sum_squared_tokens=20480, max_tokens=128)
    with pytest.raises(ValueError, match="lengths"):
        _builder(packing="thd").build_microbatches((stats,), _PARALLELISM)
    graph = _builder(packing="bshd").build_microbatches((stats,), _PARALLELISM)
    assert next(node for node in graph.nodes if node.name == "block0.fwd.gemm0.mb0").query.m == 256
