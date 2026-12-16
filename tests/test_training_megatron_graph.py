"""Structure of the Megatron 1F1B graph: issue order, stage shares and handoffs.

A unit-cost stub resolves every query to one second, so an assertion reads as a count of
nodes or stage passes rather than as a product of prices. The scheduling itself is then the
only thing under test, which is what the migration changed.
"""

from __future__ import annotations

import pytest

from srl.cost.kernel.database import TrainingAttentionQuery
from srl.cost.training.base import TrainingParallelism
from srl.cost.training.graph.evaluator import GraphEvaluator
from srl.cost.training.graph.nodes import Phase, Stream
from srl.cost.training.megatron.builder import MegatronGraphBuilder
from srl.cost.training.megatron.ops import MegatronTrainingOps
from srl.profiler.schema import ModelDescriptor, SequenceStats

_MODEL = ModelDescriptor(
    name="qwen3-8b-test",
    architecture="Qwen3ForCausalLM",
    num_layers=36,
    hidden_size=4096,
    num_attention_heads=32,
    num_query_groups=8,
    parameter_count=8_190_735_360,
    extra={"intermediate_size": 12288, "head_dim": 128, "qk_layernorm": True, "vocab_size": 151936},
)


class _UnitDatabase:
    """Resolve every query to one second and remember nothing else."""

    def query_gemm(self, query):
        return 1.0

    def query_training_attention(self, query: TrainingAttentionQuery):
        return 1.0

    def query_elementwise(self, query):
        return 1.0

    def query_comm(self, query):
        return 1.0

    def query_gdn(self, query):
        return 1.0

    def query_optimizer(self, query):
        return 1.0


def _builder(recompute: str = "full", *, charge_optimizer: bool = True) -> MegatronGraphBuilder:
    ops = MegatronTrainingOps(
        _MODEL, tensor_parallel=2, recompute=recompute, distributed_optimizer=True
    )
    return MegatronGraphBuilder(ops, charge_optimizer=charge_optimizer)


def _plan(*lengths: int) -> tuple[SequenceStats, ...]:
    return tuple(SequenceStats.from_lengths((length,)) for length in lengths)


def _schedule(builder: MegatronGraphBuilder, microbatches, pp: int = 3, tp: int = 2):
    parallelism = TrainingParallelism(tp=tp, pp=pp, dp=1)
    graph = builder.build_microbatches(microbatches, parallelism)
    return graph, GraphEvaluator.from_database(_UnitDatabase()).evaluate(graph)


def _compute_stage(graph, stage: int) -> list[str]:
    return [node.name for node in graph.nodes if node.stream == Stream("compute", stage)]


def test_one_microbatch_fills_the_pipeline_so_nothing_overlaps():
    """With nmb=1 every stage's pass is serialized behind the previous stage's."""
    graph, result = _schedule(_builder(), _plan(4096), pp=3)
    assert result.total_s == pytest.approx(result.raw_sum_s)
    # Each stage runs one forward group and one backward group; the handoffs ride the
    # communication streams and are not part of either. The forward group carries the
    # plumbing node, which is why it is not symmetric with the backward one.
    compute = [n for n in graph.nodes if n.stream.kind == "compute"]
    plumbing = [
        n for n in compute
        if n.phase is Phase.FORWARD and n.attribution == "elementwise" and n.multiplier > 1000
    ]
    assert len(plumbing) == 3, "one staging node per stage"


def test_four_microbatches_on_three_stages_overlap_by_the_pipeline_fill():
    """Makespan is `(nmb + pp - 1) / (pp * nmb)` of the raw work, up to handoffs."""
    graph, result = _schedule(_builder(), _plan(4096, 4096, 4096, 4096), pp=3)
    assert result.total_s < result.raw_sum_s
    expected = (4 + 3 - 1) / (3 * 4)
    assert result.total_s / result.raw_sum_s == pytest.approx(expected, rel=0.05)


def test_stage_zero_issues_1f1b_order():
    """Warmup forwards, then one backward per new forward, then the drain."""
    graph, _ = _schedule(_builder(recompute="none"), _plan(4096, 4096, 4096, 4096), pp=3)
    kinds = [name.split("_")[0] for name in _compute_stage(graph, 0)]
    # Collapse the per-family nodes of each group into one symbol per microbatch group.
    sequence: list[tuple[str, str]] = []
    for name in _compute_stage(graph, 0):
        parts = name.split("_")
        entry = (parts[0], parts[2])
        if not sequence or sequence[-1] != entry:
            sequence.append(entry)
    assert sequence == [
        ("fwd", "0"),
        ("fwd", "1"),
        ("fwd", "2"),
        ("bwd", "0"),
        ("fwd", "3"),
        ("bwd", "1"),
        ("bwd", "2"),
        ("bwd", "3"),
    ], kinds


def test_recompute_replays_the_forward_but_not_the_logits_or_the_plumbing():
    """The replay group carries the forward kernels only: the loss and staging are measured
    once per microbatch in the pinned model."""
    graph, _ = _schedule(_builder(recompute="full"), _plan(4096), pp=3)
    recompute_families = {
        node.attribution for node in graph.nodes if node.phase is Phase.RECOMPUTE
    }
    # Qwen3 has no gated-delta-net layers, so no `gdn` group appears.
    assert recompute_families == {
        "gemm_fwd",
        "attn_fwd",
        "elementwise",
        "tp_collective",
    }
    plumbing = [node for node in graph.nodes if node.attribution == "elementwise"
                and node.phase is Phase.FORWARD and node.multiplier > 1000]
    assert len(plumbing) == 3, "one plumbing node per stage, once per microbatch"

    plain, _ = _schedule(_builder(recompute="none"), _plan(4096), pp=3)
    assert not [node for node in plain.nodes if node.phase is Phase.RECOMPUTE]


def test_handoffs_are_one_per_boundary_per_direction_per_microbatch():
    graph, _ = _schedule(_builder(), _plan(4096, 4096), pp=3)
    handoffs = [node for node in graph.nodes if node.attribution == "pp_comm"]
    assert len(handoffs) == 2 * (3 - 1) * 2
    assert all(node.stream.kind == "comm" for node in handoffs)

    single, _ = _schedule(_builder(), _plan(4096), pp=1)
    assert not [node for node in single.nodes if node.attribution == "pp_comm"]


def test_each_stage_prices_its_own_share_of_the_layers():
    """The ops carry whole-model layer counts; a stage scales them by `1 / pp`."""
    graph, _ = _schedule(_builder(), _plan(4096), pp=2)
    scales = {
        round(node.scale, 6)
        for node in graph.nodes
        if node.attribution in {"gemm_fwd", "gemm_bwd", "elementwise"}
    }
    assert scales == {0.5}


def test_the_optimizer_waits_for_every_stage():
    graph, _ = _schedule(_builder(), _plan(4096, 4096), pp=3)
    optimizer = next(node for node in graph.nodes if node.name == "optimizer")
    assert len(optimizer.depends_on) == 3
    no_optimizer, _ = _schedule(_builder(charge_optimizer=False), _plan(4096), pp=3)
    assert not [node for node in no_optimizer.nodes if node.name == "optimizer"]


def test_tensor_and_context_parallelism_must_match_the_ops():
    builder = _builder()
    with pytest.raises(ValueError, match="parallelism.tp"):
        builder.build_microbatches(_plan(4096), TrainingParallelism(tp=4, pp=1, dp=1))
    with pytest.raises(ValueError, match="parallelism.cp"):
        builder.build_microbatches(_plan(4096), TrainingParallelism(tp=2, pp=1, dp=1, cp=2))


def test_bshd_pads_every_sequence_to_the_longest():
    """A padded microbatch runs its kernels at `count x max_len`, and attention sees a
    batch of equal-length rows rather than the real segments."""
    ragged = SequenceStats.from_lengths((6144, 4096))
    parallelism = TrainingParallelism(tp=2, pp=1, dp=1)
    padded = MegatronGraphBuilder(
        MegatronTrainingOps(_MODEL, tensor_parallel=2, recompute="none"), packing="bshd"
    ).build_microbatches((ragged,), parallelism)
    packed = MegatronGraphBuilder(
        MegatronTrainingOps(_MODEL, tensor_parallel=2, recompute="none"), packing="thd"
    ).build_microbatches((ragged,), parallelism)

    padded_attention = [
        node for node in padded.nodes
        if node.attribution == "attn_fwd" and node.phase is Phase.FORWARD
    ]
    packed_attention = [
        node for node in packed.nodes
        if node.attribution == "attn_fwd" and node.phase is Phase.FORWARD
    ]
    # BSHD: one query over the padded batch, with the batch inside the query.
    assert len(padded_attention) == 1
    query = padded_attention[0].query
    assert (query.batch_size, query.seq_len, query.total_tokens) == (2, 6144, 12288)
    assert query.layout == "bshd"
    assert padded_attention[0].multiplier == 36
    # THD: one query per real segment.
    assert {node.query.total_tokens for node in packed_attention} == {6144, 4096}
    assert all(node.query.layout == "thd" for node in packed_attention)


def test_a_single_stage_pipeline_is_one_stream_of_work():
    graph, result = _schedule(_builder(), _plan(4096, 4096), pp=1)
    assert {node.stream for node in graph.nodes if node.stream.kind == "compute"} == {
        Stream("compute", 0)
    }
    assert result.total_s == pytest.approx(result.raw_sum_s)


def test_degrees_the_graph_does_not_price_are_refused():
    """DP gradient reduction and EP dispatch are absent, so accepting them would under-predict."""
    builder = _builder()
    with pytest.raises(ValueError, match="parallelism.dp"):
        builder.build_microbatches(_plan(4096), TrainingParallelism(tp=2, pp=2, dp=2))
    with pytest.raises(ValueError, match="parallelism.ep"):
        builder.build_microbatches(
            _plan(4096), TrainingParallelism(tp=2, pp=1, dp=1, ep=2)
        )
