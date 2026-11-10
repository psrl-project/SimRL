"""FSDP graph structure and prefetch overlap, using a stub kernel resolver."""

from __future__ import annotations

from pathlib import Path

import pytest

from srl.cost.kernel.database import (
    CommQuery,
    ElementwiseQuery,
    GdnTrainingQuery,
    GemmQuery,
    HfAttentionQuery,
    HfElementwiseQuery,
    KernelDatabase,
    OptimizerQuery,
)
from srl.cost.training.base import TrainingParallelism, TrainingWorkload
from srl.cost.training.fsdp_ops import FsdpTrainingOps
from srl.cost.training.graph.builders.fsdp import FsdpGraphBuilder
from srl.cost.training.graph.evaluator import GraphEvaluator
from srl.cost.training.graph.model import TrainingGraphLatencyModel
from srl.cost.training.graph.nodes import Phase, Stream, TrainingGraph
from srl.cost.training.graph.scheduler import ScheduleResult
from srl.cost.training.microbatch import BatchingMode, MicrobatchPlanner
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
_BSHD_OPS = FsdpTrainingOps(_MODEL, recompute="full", layout="bshd")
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

    def query_hf_attention(self, query: HfAttentionQuery) -> float:
        return self._record(query)

    def query_hf_elementwise(self, query: HfElementwiseQuery) -> float:
        return self._record(query)

    def query_elementwise(self, query: ElementwiseQuery) -> float:
        return self._record(query)

    def query_gdn(self, query) -> float:
        return self._record(query)

    def query_gdn_training(self, query) -> float:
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
    first_fwd = next(node for node in graph.nodes if "block0.fwd" in node.name and node.phase.value == "forward")
    assert ag.name in by_name[first_fwd.name].depends_on


def test_reshard_off_removes_the_backward_all_gather():
    with_reshard = _graph(reshard_after_forward=True)
    without = _graph(reshard_after_forward=False)
    assert any("ag_bwd" in node.name for node in with_reshard.nodes)
    assert not any("ag_bwd" in node.name for node in without.nodes)


def test_prefetch_lets_the_next_all_gather_start_before_the_previous_block_finishes():
    # Without resharding there is no backward gather, so only the forward overlap can shorten the step.
    serial = GraphEvaluator.from_database(_StubDatabase()).evaluate(
        _graph(prefetch_distance=0, reshard_after_forward=False)
    )
    prefetch = GraphEvaluator.from_database(_StubDatabase()).evaluate(
        _graph(prefetch_distance=1, reshard_after_forward=False)
    )
    assert prefetch.total_s < serial.total_s


def test_every_node_resolves_against_the_query_families():
    database = _StubDatabase()
    evaluator = GraphEvaluator.from_database(database)
    result = evaluator.evaluate(_graph())
    assert result.total_s > 0.0
    assert sum(result.attribution.values()) == pytest.approx(result.total_s)
    assert {type(query) for query in database.calls} == {
        GemmQuery,
        HfAttentionQuery,
        HfElementwiseQuery,
        ElementwiseQuery,
        CommQuery,
        OptimizerQuery,
    }
    hybrid = evaluator.evaluate(_graph(ops=FsdpTrainingOps(_HYBRID, recompute="full")))
    assert hybrid.total_s > 0.0
    assert GdnTrainingQuery in {type(query) for query in database.calls}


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
    assert last_comm.name == "root.rs.mb0"


def test_charge_optimizer_off_drops_the_optimizer_node():
    graph = _graph(charge_optimizer=False)
    assert not any(node.phase is Phase.OPTIMIZER for node in graph.nodes)


def test_collective_queries_carry_the_per_rank_shard_dtype_and_nccl_backend():
    # 8003 block parameters over 8 ranks rounds up to a 1001 element shard.
    ops = FsdpTrainingOps(
        ModelDescriptor(
            name="fsdp-shard-test",
            architecture="Qwen3ForCausalLM",
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            num_query_groups=2,
            parameter_count=2 * 8003 + 2 * 256 * 64,
            extra=_MODEL.extra,
        ),
        recompute="full",
    )
    assert ops.block_and_root_parameter_counts() == (8003, 32768)
    by_name = {node.name: node for node in _graph(ops=ops).nodes}
    ag = by_name["block0.ag_fwd.mb0"].query
    rs = by_name["block0.rs.mb0"].query
    root_ag = by_name["root.ag.mb0"].query
    root_rs = by_name["root.rs.mb0"].query
    assert (ag.op, ag.world_size, ag.nodes, ag.message_bytes) == ("all_gather", 8, 1, 1001 * 2)
    assert (ag.dtype, ag.backend) == ("bfloat16", "nccl")
    assert (rs.op, rs.world_size, rs.nodes, rs.message_bytes) == ("reduce_scatter", 8, 1, 1001 * 4)
    assert (rs.dtype, rs.backend) == ("float32", "nccl")
    assert (root_ag.op, root_ag.message_bytes, root_ag.dtype, root_ag.backend) == (
        "all_gather",
        4096 * 2,
        "bfloat16",
        "nccl",
    )
    assert (root_rs.op, root_rs.message_bytes, root_rs.dtype, root_rs.backend) == (
        "reduce_scatter",
        4096 * 4,
        "float32",
        "nccl",
    )
    assert by_name["block0.ag_fwd.mb0"].family == "ag_param"
    assert by_name["block0.rs.mb0"].family == "rs_grad"


def test_every_collective_query_runs_on_nccl_with_the_dtype_of_its_payload():
    graph = _graph()
    dtypes = {
        "ag_param": _OPS.dtype,
        "rs_grad": _OPS.gradient_dtype,
    }
    comm_nodes = [node for node in graph.nodes if isinstance(node.query, CommQuery)]
    assert {node.family for node in comm_nodes} == set(dtypes)
    for node in comm_nodes:
        assert node.query.backend == "nccl"
        assert node.query.dtype == dtypes[node.family]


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
        "ag_param",
        "gemm_fwd",
        "attn_fwd",
        "elementwise",
        "gemm_bwd",
        "attn_bwd",
        "rs_grad",
        "logits",
        "optimizer",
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
    assert isinstance(forward.query, HfAttentionQuery)
    assert (forward.query.direction, forward.query.seq_len, forward.multiplier) == (
        "forward",
        64,
        2,
    )
    assert (replay.query.direction, replay.query.seq_len, replay.multiplier) == ("forward", 64, 2)
    assert (backward.query.direction, backward.query.seq_len, backward.multiplier) == (
        "backward",
        64,
        2,
    )
    assert all(node.query.layout == "thd" and node.query.batch_size == 1 for node in (forward, replay, backward))
    assert by_name["block0.fwd.attn1.mb0"].query.seq_len == 128
    assert forward.family == replay.family == "attn_fwd"
    assert backward.family == "attn_bwd"


def test_thd_prices_true_tokens_and_bshd_prices_the_padded_batch():
    plan = (SequenceStats.from_lengths([64, 128]),)
    thd = {node.name: node for node in _graph(plan=plan, packing="thd").nodes}
    bshd = {node.name: node for node in _graph(plan=plan, ops=_BSHD_OPS, packing="bshd").nodes}
    assert thd["block0.fwd.gemm0.mb0"].query.m == 192
    assert bshd["block0.fwd.gemm0.mb0"].query.m == 256
    assert thd["block0.fwd.attn0.mb0"].query.seq_len == 64
    assert thd["block0.fwd.attn1.mb0"].query.seq_len == 128
    assert {thd[f"block0.fwd.attn{k}.mb0"].query.batch_size for k in range(2)} == {1}
    assert {thd[f"block0.fwd.attn{k}.mb0"].query.layout for k in range(2)} == {"thd"}
    padded = bshd["block0.fwd.attn0.mb0"]
    assert (padded.query.layout, padded.query.batch_size, padded.query.seq_len) == ("bshd", 2, 128)
    assert padded.multiplier == 1
    assert "block0.fwd.attn1.mb0" not in bshd
    assert thd["loss.gemm0.mb0"].query.m == 192
    assert bshd["loss.gemm0.mb0"].query.m == 256
    assert thd["block0.fwd.ew0.mb0"].query.n_elements == 192 * 64
    assert bshd["block0.fwd.ew0.mb0"].query.n_elements == 256 * 64


def test_a_hybrid_gdn_block_emits_one_node_per_phase_and_no_attention():
    ops = FsdpTrainingOps(_HYBRID, recompute="full")
    graph = FsdpGraphBuilder(ops, world_size=8).build_microbatches(_PLAN, _PARALLELISM)
    gdn_nodes = {node.name: node for node in graph.nodes if node.family == "gdn"}
    assert {name: node.phase for name, node in gdn_nodes.items()} == {
        f"block{block}.{stage}.gdn0.mb0": phase
        for block in (0, 2)
        for stage, phase in (
            ("fwd", Phase.FORWARD),
            ("recompute", Phase.RECOMPUTE),
            ("bwd", Phase.BACKWARD),
        )
    }
    for node in gdn_nodes.values():
        assert isinstance(node.query, GdnTrainingQuery)
        assert node.query.direction == ("backward" if node.phase is Phase.BACKWARD else "forward")
        assert node.stream == Stream.COMPUTE
        assert node.multiplier == 1
    assert sum(node.multiplier for name, node in gdn_nodes.items() if name.startswith("block0.")) == 3
    attention_prefixes = ("block0.fwd.attn", "block0.recompute.attn", "block0.bwd.attn")
    assert not any(node.name.startswith(attention_prefixes) for node in graph.nodes)
    assert not any(node.family == "gdn" and node.name.startswith("block1.") for node in graph.nodes)
    assert any(node.name == "block1.fwd.attn0.mb0" for node in graph.nodes)


def test_gdn_replay_and_backward_run_after_the_loss_head():
    ops = FsdpTrainingOps(_HYBRID, recompute="full")
    graph = FsdpGraphBuilder(ops, world_size=8).build_microbatches(_PLAN, _PARALLELISM)
    order = [node.name for node in graph.nodes if node.stream == Stream.COMPUTE]
    loss = order.index("loss.gemm0.mb0")
    assert order.index("block0.fwd.gdn0.mb0") < order.index("block2.fwd.gdn0.mb0") < loss
    assert loss < order.index("block2.recompute.gdn0.mb0") < order.index("block2.bwd.gdn0.mb0")
    assert order.index("block2.bwd.gdn0.mb0") < order.index("block0.recompute.gdn0.mb0")


def test_gdn_runs_forward_and_backward_only_without_recompute():
    ops = FsdpTrainingOps(_HYBRID, recompute="none")
    graph = FsdpGraphBuilder(ops, world_size=8).build_microbatches(_PLAN, _PARALLELISM)
    gdn_nodes = [node for node in graph.nodes if node.family == "gdn"]
    assert sorted(node.name for node in gdn_nodes) == [
        "block0.bwd.gdn0.mb0",
        "block0.fwd.gdn0.mb0",
        "block2.bwd.gdn0.mb0",
        "block2.fwd.gdn0.mb0",
    ]
    assert {node.multiplier for node in gdn_nodes} == {1}


def test_the_root_all_gather_is_issued_once_across_microbatches():
    plan = (SequenceStats.from_lengths([128]), SequenceStats.from_lengths([64]))
    graph = _graph(plan=plan)
    assert [node.name for node in graph.nodes if node.name.startswith("root.ag")] == ["root.ag.mb0"]
    assert len(_named(graph, ".ag_fwd.")) == 4
    assert len(_named(graph, ".rs.")) == 6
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
        index: [node.name for node in graph.nodes if node.name.startswith(f"block{index}.fwd.")] for index in range(4)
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
    def first_backward(graph):
        node = next(node for node in graph.nodes if node.name == "block1.recompute.gemm0.mb0")
        comm = {other.name for other in graph.nodes if other.stream == Stream.COMM}
        return node, set(node.depends_on) & comm

    resharded, resharded_comm = first_backward(_graph(reshard_after_forward=True))
    assert resharded_comm == {"block1.ag_bwd.mb0"}
    kept, kept_comm = first_backward(_graph(reshard_after_forward=False))
    assert kept.depends_on
    assert not kept_comm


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
    workload = TrainingWorkload(
        sequence_lengths=tuple([128] * 16), micro_batch_size=2, schedule="fsdp", recompute="full"
    )
    graph = _builder().build(workload, _PARALLELISM)
    assert len(_named(graph, ".ag_fwd.")) == 2
    assert next(node for node in graph.nodes if node.name == "block0.fwd.gemm0.mb0").query.m == 256


def test_build_prices_true_tokens_for_thd_and_the_padded_batch_for_bshd():
    workload = TrainingWorkload(
        sequence_lengths=(256, 128, 64, 32), micro_batch_size=2, schedule="fsdp", recompute="full"
    )
    parallelism = TrainingParallelism(dp=1)
    thd = FsdpGraphBuilder(_OPS, world_size=1, packing="thd").build(workload, parallelism)
    bshd = FsdpGraphBuilder(_BSHD_OPS, world_size=1, packing="bshd").build(workload, parallelism)
    thd_by_name = {node.name: node for node in thd.nodes}
    bshd_by_name = {node.name: node for node in bshd.nodes}
    assert thd_by_name["block0.fwd.gemm0.mb0"].query.m == 256 + 128
    assert thd_by_name["block0.fwd.gemm0.mb1"].query.m == 64 + 32
    assert bshd_by_name["block0.fwd.gemm0.mb0"].query.m == 2 * 256
    assert bshd_by_name["block0.fwd.gemm0.mb1"].query.m == 2 * 64
    assert thd_by_name["loss.gemm0.mb1"].query.m == 64 + 32
    assert bshd_by_name["loss.gemm0.mb1"].query.m == 2 * 64
    assert [thd_by_name[f"block0.fwd.attn{k}.mb0"].query.seq_len for k in range(2)] == [128, 256]
    padded = bshd_by_name["block0.fwd.attn0.mb0"]
    assert (padded.query.batch_size, padded.query.seq_len, padded.multiplier) == (2, 256, 1)


def test_build_rejects_a_workload_for_another_schedule():
    workload = TrainingWorkload(
        sequence_lengths=tuple([128] * 16), micro_batch_size=1, schedule="1f1b", recompute="full"
    )
    with pytest.raises(ValueError, match="schedule"):
        _builder().build(workload, _PARALLELISM)


def test_build_rejects_a_recompute_mode_that_disagrees_with_the_ops():
    workload = TrainingWorkload(
        sequence_lengths=tuple([128] * 16), micro_batch_size=1, schedule="fsdp", recompute="none"
    )
    with pytest.raises(ValueError, match="recompute"):
        _builder().build(workload, _PARALLELISM)
    matching = _builder(ops=FsdpTrainingOps(_MODEL, recompute="none")).build(workload, _PARALLELISM)
    assert len(_named(matching, ".ag_fwd.")) == 4


def test_the_root_reduce_scatter_follows_the_last_block_and_feeds_the_optimizer():
    _, root = _OPS.block_and_root_parameter_counts()
    graph = _graph()
    names = [node.name for node in graph.nodes]
    by_name = {node.name: node for node in graph.nodes}
    root_rs = by_name["root.rs.mb0"]
    assert (root_rs.query.op, root_rs.query.message_bytes) == ("reduce_scatter", -(-root // 8) * 4)
    assert (root_rs.stream, root_rs.phase, root_rs.family) == (Stream.COMM, Phase.SYNC, "rs_grad")
    last_backward = [name for name in names if name.startswith("block0.bwd.")][-1]
    assert last_backward in root_rs.depends_on
    assert names.index("block0.rs.mb0") < names.index("root.rs.mb0")
    assert "root.rs.mb0" in by_name["optimizer"].depends_on


def test_the_root_reduce_scatter_is_issued_for_every_microbatch():
    plan = (SequenceStats.from_lengths([128]), SequenceStats.from_lengths([64]))
    graph = _graph(plan=plan)
    assert [node.name for node in graph.nodes if node.name.startswith("root.rs")] == [
        "root.rs.mb0",
        "root.rs.mb1",
    ]
    optimizer = next(node for node in graph.nodes if node.phase is Phase.OPTIMIZER)
    assert "root.rs.mb1" in optimizer.depends_on


def test_without_root_parameters_the_optimizer_waits_for_the_last_block_scatter(monkeypatch):
    ops = FsdpTrainingOps(_MODEL, recompute="full")
    block, _ = ops.block_and_root_parameter_counts()
    monkeypatch.setattr(ops, "block_and_root_parameter_counts", lambda: (block, 0))
    graph = _graph(ops=ops)
    assert not any(node.name.startswith("root.") for node in graph.nodes)
    optimizer = next(node for node in graph.nodes if node.phase is Phase.OPTIMIZER)
    assert "block0.rs.mb0" in optimizer.depends_on


@pytest.mark.parametrize(
    ("world_size", "gpus_per_node", "nodes"),
    [(8, 8, 1), (4, 8, 1), (16, 8, 2), (12, 8, 2), (8, 4, 2), (24, 8, 3)],
)
def test_collectives_span_the_nodes_the_world_occupies(world_size, gpus_per_node, nodes):
    builder = FsdpGraphBuilder(_OPS, world_size=world_size, gpus_per_node=gpus_per_node)
    graph = builder.build_microbatches(_PLAN, TrainingParallelism(dp=world_size))
    queries = [node.query for node in graph.nodes if isinstance(node.query, CommQuery)]
    assert {query.op for query in queries} == {"all_gather", "reduce_scatter"}
    assert {query.world_size for query in queries} == {world_size}
    assert {query.nodes for query in queries} == {nodes}


@pytest.mark.parametrize("field", ["tp", "pp", "cp", "ep"])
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
    with pytest.raises(ValueError, match="gpus_per_node"):
        _builder(gpus_per_node=0)
    with pytest.raises(ValueError, match="packing"):
        _builder(packing="padded")
    with pytest.raises(ValueError, match="prefetch_distance"):
        _builder(prefetch_distance=2)
    with pytest.raises(ValueError, match="prefetch_distance"):
        _builder(prefetch_distance=-1)


@pytest.mark.parametrize(("layout", "packing"), [("thd", "bshd"), ("bshd", "thd")])
def test_the_ops_layout_must_match_the_packing_mode(layout, packing):
    ops = FsdpTrainingOps(_MODEL, recompute="full", layout=layout)
    with pytest.raises(ValueError, match="layout"):
        FsdpGraphBuilder(ops, world_size=8, packing=packing)
    assert FsdpGraphBuilder(ops, world_size=8, packing=layout) is not None


def test_an_empty_microbatch_plan_is_rejected():
    with pytest.raises(ValueError, match="microbatch"):
        _builder().build_microbatches((), _PARALLELISM)


def test_thd_needs_per_sequence_lengths():
    stats = SequenceStats(count=2, sum_tokens=192, sum_squared_tokens=20480, max_tokens=128)
    with pytest.raises(ValueError, match="lengths"):
        _builder(packing="thd").build_microbatches((stats,), _PARALLELISM)
    graph = _builder(_BSHD_OPS, packing="bshd").build_microbatches((stats,), _PARALLELISM)
    assert next(node for node in graph.nodes if node.name == "block0.fwd.gemm0.mb0").query.m == 256


_SMOKE_WORKLOAD = TrainingWorkload(sequence_lengths=(128,), micro_batch_size=1, schedule="fsdp", recompute="full")
_SMOKE_PARALLELISM_DP1 = TrainingParallelism(dp=1)
_SMOKE_PARALLELISM_DP2 = TrainingParallelism(dp=2)
_TWO_RANK_WORKLOAD = TrainingWorkload(
    sequence_lengths=(128, 128), micro_batch_size=1, schedule="fsdp", recompute="full"
)
# Every family on the critical path of the world_size=1 smoke graph.
FULL_FAMILIES = frozenset(
    {
        "ag_param",
        "attn_bwd",
        "attn_fwd",
        "elementwise",
        "gemm_bwd",
        "gemm_fwd",
        "logits",
        "optimizer",
        "rs_grad",
    }
)


class _FixedEvaluator:
    """Return one prebuilt schedule for every graph, so repeated calls share the same object."""

    def __init__(self, result: ScheduleResult) -> None:
        self._result = result

    def evaluate(self, graph: TrainingGraph) -> ScheduleResult:
        return self._result


def _latency_model(world_size: int = 1, **builder_kwargs) -> TrainingGraphLatencyModel:
    return TrainingGraphLatencyModel(
        FsdpGraphBuilder(_OPS, world_size=world_size, **builder_kwargs),
        GraphEvaluator.from_database(_StubDatabase()),
    )


def test_the_graph_latency_model_predicts_a_positive_step_time_at_world_size_one():
    model = _latency_model()
    result = model.predict_with_result(_SMOKE_WORKLOAD, _SMOKE_PARALLELISM_DP1)
    assert model.predict(_SMOKE_WORKLOAD, _SMOKE_PARALLELISM_DP1) > 0.0
    assert result.total_s == model.predict(_SMOKE_WORKLOAD, _SMOKE_PARALLELISM_DP1)
    assert result.raw_sum_s >= result.total_s


def test_the_graph_latency_model_overlaps_communication_with_compute_across_two_ranks():
    serial = _latency_model(world_size=2, prefetch_distance=0)
    prefetch = _latency_model(world_size=2, prefetch_distance=1)
    serial_result = serial.predict_with_result(_TWO_RANK_WORKLOAD, _SMOKE_PARALLELISM_DP2)
    prefetch_result = prefetch.predict_with_result(_TWO_RANK_WORKLOAD, _SMOKE_PARALLELISM_DP2)
    assert prefetch.predict(_TWO_RANK_WORKLOAD, _SMOKE_PARALLELISM_DP2) == prefetch_result.total_s
    assert prefetch_result.total_s < serial_result.total_s
    assert prefetch_result.total_s < prefetch_result.raw_sum_s


def test_the_graph_latency_model_decomposes_into_exactly_the_full_family_set():
    model = _latency_model()
    decomposition = model.decompose(_SMOKE_WORKLOAD, _SMOKE_PARALLELISM_DP1)
    result = model.predict_with_result(_SMOKE_WORKLOAD, _SMOKE_PARALLELISM_DP1)
    assert decomposition == result.attribution
    assert set(result.attribution) == FULL_FAMILIES
    assert all(seconds > 0.0 for seconds in decomposition.values())
    assert sum(decomposition.values()) == pytest.approx(result.total_s)


def test_decompose_returns_a_copy_of_the_schedule_attribution():
    graph = FsdpGraphBuilder(_OPS, world_size=1).build(_SMOKE_WORKLOAD, _SMOKE_PARALLELISM_DP1)
    fixed = GraphEvaluator.from_database(_StubDatabase()).evaluate(graph)
    original = dict(fixed.attribution)
    model = TrainingGraphLatencyModel(FsdpGraphBuilder(_OPS, world_size=1), _FixedEvaluator(fixed))
    first = model.decompose(_SMOKE_WORKLOAD, _SMOKE_PARALLELISM_DP1)
    first["gemm_fwd"] = -1.0
    second = model.decompose(_SMOKE_WORKLOAD, _SMOKE_PARALLELISM_DP1)
    assert second == original
    assert fixed.attribution == original


@pytest.mark.parametrize("field", ["tp", "pp", "cp", "ep"])
def test_the_graph_latency_model_rejects_model_parallel_meshes(field):
    parallelism = TrainingParallelism(dp=1, **{field: 2})
    with pytest.raises(ValueError, match=f"supports only {field}=1"):
        _latency_model().predict(_SMOKE_WORKLOAD, parallelism)


def _budget_workload(lengths=(128, 128), budget=512, micro_batch_size=1):
    return TrainingWorkload(
        sequence_lengths=lengths,
        micro_batch_size=micro_batch_size,
        schedule="fsdp",
        recompute="full",
        max_tokens_per_microbatch=budget,
    )


def test_build_groups_by_the_workload_token_budget_when_one_is_set():
    parallelism = TrainingParallelism(dp=1)
    budgeted = FsdpGraphBuilder(_OPS, world_size=1).build(_budget_workload(), parallelism)
    counted = FsdpGraphBuilder(_OPS, world_size=1).build(_budget_workload(budget=None), parallelism)
    by_name = {node.name: node for node in budgeted.nodes}
    assert len(_named(budgeted, ".ag_fwd.")) == _OPS.num_layers
    assert by_name["block0.fwd.gemm0.mb0"].query.m == 256
    assert "block0.fwd.gemm0.mb1" not in by_name
    assert len(_named(counted, ".ag_fwd.")) == 2 * _OPS.num_layers


def test_a_token_budget_splits_a_batch_that_does_not_fit_one_microbatch():
    workload = _budget_workload(lengths=(128, 128, 128, 128), budget=256)
    graph = FsdpGraphBuilder(_OPS, world_size=1).build(workload, TrainingParallelism(dp=1))
    assert {node.name for node in graph.nodes if node.name.startswith("loss.gemm0")} == {
        "loss.gemm0.mb0",
        "loss.gemm0.mb1",
    }


def test_a_token_budget_pads_each_group_under_bshd_and_packs_it_under_thd():
    workload = _budget_workload(lengths=(128, 64), budget=512)
    parallelism = TrainingParallelism(dp=1)
    thd = FsdpGraphBuilder(_OPS, world_size=1, packing="thd").build(workload, parallelism)
    bshd = FsdpGraphBuilder(_BSHD_OPS, world_size=1, packing="bshd").build(workload, parallelism)
    assert next(node for node in thd.nodes if node.name == "block0.fwd.gemm0.mb0").query.m == 192
    assert next(node for node in bshd.nodes if node.name == "block0.fwd.gemm0.mb0").query.m == 256


def test_a_provided_planner_decides_the_grouping():
    workload = TrainingWorkload(sequence_lengths=(128, 64), micro_batch_size=2, schedule="fsdp", recompute="full")
    parallelism = TrainingParallelism(dp=1)
    planner = MicrobatchPlanner(BatchingMode.PAD_TO_MAX)
    planned = FsdpGraphBuilder(_OPS, world_size=1, packing="thd", planner=planner).build(workload, parallelism)
    default = FsdpGraphBuilder(_OPS, world_size=1, packing="thd").build(workload, parallelism)
    assert next(node for node in planned.nodes if node.name == "block0.fwd.gemm0.mb0").query.m == 256
    assert next(node for node in default.nodes if node.name == "block0.fwd.gemm0.mb0").query.m == 192


def test_a_provided_planner_takes_precedence_over_the_workload_token_budget():
    planner = MicrobatchPlanner(BatchingMode.PACKED_NO_PAD)
    graph = FsdpGraphBuilder(_OPS, world_size=1, planner=planner).build(_budget_workload(), TrainingParallelism(dp=1))
    assert len(_named(graph, ".ag_fwd.")) == 2 * _OPS.num_layers


def _four_block_ops() -> FsdpTrainingOps:
    return FsdpTrainingOps(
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


def _communication_bound_resolver(query):
    # Every collective costs more than any single compute node, so exposed communication dominates the step.
    return 3.0 if isinstance(query, CommQuery) else 1.0


def test_backward_prefetch_issues_the_lookahead_all_gather_before_the_current_reduce_scatter():
    ops = _four_block_ops()
    graph = _graph(ops=ops, prefetch_distance=1, reshard_after_forward=True)
    comm_order = [node.name for node in graph.nodes if node.stream == Stream.COMM]
    for block in range(1, ops.num_layers):
        assert comm_order.index(f"block{block - 1}.ag_bwd.mb0") < comm_order.index(f"block{block}.rs.mb0")
    serial = _graph(ops=ops, prefetch_distance=0, reshard_after_forward=True)
    serial_order = [node.name for node in serial.nodes if node.stream == Stream.COMM]
    for block in range(1, ops.num_layers):
        assert serial_order.index(f"block{block}.rs.mb0") < serial_order.index(f"block{block - 1}.ag_bwd.mb0")


def test_backward_prefetch_hides_the_all_gather_behind_the_previous_block_backward():
    ops = _four_block_ops()
    evaluator = GraphEvaluator(_communication_bound_resolver)
    serial = evaluator.evaluate(_graph(ops=ops, prefetch_distance=0, reshard_after_forward=True))
    prefetch = evaluator.evaluate(_graph(ops=ops, prefetch_distance=1, reshard_after_forward=True))
    assert prefetch.total_s < serial.total_s
    prefetch_timings = {timing.name: timing for timing in prefetch.timings}
    for block in range(ops.num_layers - 1):
        gather = prefetch_timings[f"block{block}.ag_bwd.mb0"]
        previous_compute = prefetch_timings[f"block{block + 1}.bwd.gemm0.mb0"]
        assert gather.start_s < previous_compute.finish_s


_PROFILE_ROOT = Path(__file__).resolve().parents[1] / "outputs/profile/qwen3_8b"
_QWEN3_8B = ModelDescriptor(
    name="qwen3-8b-shape",
    architecture="Qwen3ForCausalLM",
    parameter_count=8_190_735_360,
    num_layers=36,
    hidden_size=4096,
    num_attention_heads=32,
    num_query_groups=8,
    extra={"head_dim": 128, "intermediate_size": 12288, "vocab_size": 151936, "qk_layernorm": True},
)


@pytest.mark.parametrize(
    ("tree", "world_size", "nodes"),
    [("kernel_tp8", 8, 1), ("kernel_multinode", 16, 2)],
)
def test_the_collective_queries_resolve_against_the_measured_nccl_tables(tree, world_size, nodes):
    kernel_root = _PROFILE_ROOT / tree / "kernel"
    if not kernel_root.is_dir():
        pytest.skip(f"Needs the Qwen3-8B {tree} kernel tables under outputs/profile.")
    database = KernelDatabase.from_root(kernel_root, gpu="h20")
    ops = FsdpTrainingOps(_QWEN3_8B, recompute="full")
    graph = FsdpGraphBuilder(ops, world_size=world_size).build_microbatches(
        (SequenceStats.from_lengths([128]),), TrainingParallelism(dp=world_size)
    )
    queries = {node.query for node in graph.nodes if isinstance(node.query, CommQuery)}
    assert {(query.op, query.dtype) for query in queries} == {
        ("all_gather", "bfloat16"),
        ("reduce_scatter", "float32"),
    }
    assert {(query.backend, query.world_size, query.nodes) for query in queries} == {("nccl", world_size, nodes)}
    assert all(database.query_comm(query) > 0.0 for query in queries)


def test_tensor_plumbing_is_one_node_per_kind():
    graph = _graph()
    nodes = [node for node in graph.nodes if node.name.startswith("plumbing.")]
    assert len(nodes) == 6
    assert [node.query.op_kind for node in nodes] == ["mul", "add", "copy", "reduce", "pow", "neg"]
    assert [node.multiplier for node in nodes] == [
        71 * _OPS.num_layers,
        25 * _OPS.num_layers,
        40 * _OPS.num_layers,
        21 * _OPS.num_layers,
        8 * _OPS.num_layers,
        6 * _OPS.num_layers,
    ]
    assert all(isinstance(node.query, HfElementwiseQuery) for node in nodes)
    assert all(node.family == "elementwise" for node in nodes)


def test_fixed_comm_exposure_is_a_per_step_node():
    builder = _builder(fixed_comm_exposure_s=0.065)
    graph = builder.build_microbatches(_PLAN, _PARALLELISM)
    exposure = [node for node in graph.nodes if node.name == "comm_exposure"]
    assert len(exposure) == 1
    assert exposure[0].duration_s == pytest.approx(0.065)
    assert exposure[0].family == "comm_exposure"


def test_fixed_plumbing_is_a_per_step_node():
    builder = _builder(fixed_plumbing_s=0.057)
    graph = builder.build_microbatches(_PLAN, _PARALLELISM)
    fixed = [node for node in graph.nodes if node.name == "plumbing_fixed"]
    assert len(fixed) == 1
    assert fixed[0].duration_s == pytest.approx(0.057)
    assert fixed[0].family == "elementwise"


def test_sequence_parallel_wraps_each_attention_block_in_an_all_to_all_pair():
    """Each attention pass scatters before the kernel and gathers after it.

    The pair brackets the attention kernel in the forward, in the recompute replay and in the
    backward, so a two-layer model with full recompute carries twelve exchanges. Missing one
    side would silently price a graph distributed over a sequence the kernel never sees.
    """
    ops = FsdpTrainingOps(_MODEL, sequence_parallel=2)
    graph = FsdpGraphBuilder(ops, world_size=8, sequence_parallel=2).build_microbatches(_PLAN, _PARALLELISM)
    attention = _named(graph, "block0.fwd.attn")
    assert [(node.query.num_heads, node.query.num_kv_heads, node.query.seq_len) for node in attention] == [(2, 1, 256)]
    exchanges = [node for node in graph.nodes if node.family == "all_to_all"]
    assert len(exchanges) == 12
    assert {node.stream for node in exchanges} == {Stream.COMM}
    assert all(node.query.op_name == "all_to_all" and node.query.world_size == 2 for node in exchanges)


def test_sequence_parallel_leaves_the_gated_delta_net_blocks_undistributed():
    """The profiler never redistributes GDN state, so its blocks must not gain an exchange.

    Only the softmax blocks are bracketed: a hybrid model's GDN blocks run on the local
    tokens, and charging them an all-to-all would add traffic the real step never issues.
    """
    ops = FsdpTrainingOps(_HYBRID, sequence_parallel=2)
    graph = FsdpGraphBuilder(ops, world_size=8, sequence_parallel=2).build_microbatches(_PLAN, _PARALLELISM)
    exchanges = [node for node in graph.nodes if node.family == "all_to_all"]
    attention_blocks = [index for index in range(_HYBRID.num_layers) if ops.layer_kind(index) == "attention"]
    assert attention_blocks == [1, 3]
    # Two attention blocks x two passes x two directions.
    assert len(exchanges) == 2 * 3 * 2
    assert not _named(graph, "block0.fwd.sp0") and not _named(graph, "block2.fwd.sp0")


def test_an_offloaded_optimizer_becomes_a_host_duration_not_a_table_query():
    """The CPU step has no kernel to price, so the node carries a measured duration.

    `_StubDatabase` resolves every query to one second; without the duration path an
    offloaded cell would silently be priced at the device optimizer's table entry, which
    is the one kernel it never runs.
    """
    ops = FsdpTrainingOps(_MODEL, optimizer_offload=True)
    graph = FsdpGraphBuilder(ops, world_size=8).build_microbatches(_PLAN, _PARALLELISM)
    optimizer = next(node for node in graph.nodes if node.phase is Phase.OPTIMIZER)
    assert optimizer.stream == Stream.HOST
    assert optimizer.query is None
    block_parameters, root_parameters = ops.block_and_root_parameter_counts()
    total = block_parameters * ops.num_layers + root_parameters
    assert optimizer.duration_s == pytest.approx(ops.offload_optimizer_s(total, 8))


def test_hybrid_sharding_collects_over_the_shard_group_and_reduces_over_the_replicas():
    """HSDP shards within a group and all-reduces the sharded gradient across the groups.

    Sizing the gather at the world size instead of the shard group would price a message
    half as large as the one the kernel moves, and omitting the replica all-reduce would
    drop the hybrid mesh's extra synchronization entirely.
    """
    graph = FsdpGraphBuilder(_OPS, world_size=8, replicate_size=2).build_microbatches(
        _PLAN, _PARALLELISM
    )
    gathers = [node for node in graph.nodes if node.family == "ag_param"]
    scatters = [node for node in graph.nodes if node.family == "rs_grad"]
    reduces = [node for node in graph.nodes if node.family == "ar_grad"]
    assert gathers and scatters and reduces
    assert {node.query.world_size for node in gathers + scatters} == {4}
    assert {node.query.world_size for node in reduces} == {2}
    block_parameters, root_parameters = _OPS.block_and_root_parameter_counts()
    for node in scatters:
        parameters = root_parameters if node.name.startswith("root.") else block_parameters
        assert node.query.message_bytes == -(-parameters // 4) * 4
    for node in reduces:
        parameters = root_parameters if node.name.startswith("root.") else block_parameters
        assert node.query.message_bytes == parameters * 4
    optimizer = next(node for node in graph.nodes if node.phase is Phase.OPTIMIZER)
    assert optimizer.depends_on == (reduces[-1].name,)


def test_pure_fsdp_emits_no_replica_all_reduce():
    graph = _graph()
    assert not [node for node in graph.nodes if node.family == "ar_grad"]


def test_a_ulysses_group_may_not_span_replicas():
    """Sequence parallelism redistributes one batch; replicas hold different batches.

    With shard 2 and replicate 4 an all-to-all over four ranks would exchange tokens
    between replicas, which describes no training step. The degree must fit inside the
    shard group.
    """
    model = ModelDescriptor(
        name="fsdp-replica-span-test",
        architecture="Qwen3ForCausalLM",
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        num_query_groups=4,
        parameter_count=4096,
        extra=_MODEL.extra,
    )
    ops = FsdpTrainingOps(model, sequence_parallel=4)
    with pytest.raises(ValueError, match="cannot span replicas"):
        FsdpGraphBuilder(ops, world_size=8, replicate_size=4, sequence_parallel=4)


def test_a_hybrid_model_adds_one_host_stall_node_per_microbatch():
    """The stall is charged in series with compute once per microbatch, not once per step."""
    ops = FsdpTrainingOps(_HYBRID, gdn_impl="eager")
    plan = (SequenceStats.from_lengths([128]), SequenceStats.from_lengths([128]))
    graph = FsdpGraphBuilder(ops, world_size=8).build_microbatches(plan, _PARALLELISM)
    stalls = [node for node in graph.nodes if node.family == "host_stall"]
    expected = ops.host_stall_s((128,))
    assert [node.name for node in stalls] == ["host_stall.mb0", "host_stall.mb1"]
    assert all(node.query is None and node.duration_s == pytest.approx(expected) for node in stalls)
    assert all(node.stream == Stream.COMPUTE for node in stalls)


def test_a_dense_model_has_no_host_stall_node():
    assert not [node for node in _graph().nodes if node.family == "host_stall"]
