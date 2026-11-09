"""Per-block FSDP inventory: queries and multipliers for one transformer block."""

from __future__ import annotations

import pytest

from srl.cost.training.fsdp_ops import FsdpTrainingOps
from srl.profiler.schema import ModelDescriptor

_DENSE = ModelDescriptor(
    name="qwen3-8b-test",
    architecture="Qwen3ForCausalLM",
    num_layers=4,
    hidden_size=64,
    num_attention_heads=4,
    num_query_groups=2,
    parameter_count=40000,
    extra={
        "head_dim": 16,
        "intermediate_size": 128,
        "vocab_size": 256,
        "qk_layernorm": True,
    },
)

_HYBRID = ModelDescriptor(
    name="qwen35-4b-test",
    architecture="Qwen3_5ForCausalLM",
    num_layers=8,
    hidden_size=64,
    num_attention_heads=4,
    num_query_groups=2,
    parameter_count=8192,
    extra={
        "head_dim": 16,
        "intermediate_size": 128,
        "vocab_size": 256,
        "qk_layernorm": True,
        "full_attention_interval": 4,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
    },
)


def test_dense_model_has_only_attention_layers():
    ops = FsdpTrainingOps(_DENSE)
    assert ops.num_layers == 4
    assert ops.attention_layers == 4
    assert ops.gdn_layers == 0
    assert [ops.layer_kind(i) for i in range(4)] == ["attention"] * 4


def test_hybrid_model_alternates_by_the_full_attention_interval():
    ops = FsdpTrainingOps(_HYBRID)
    assert ops.attention_layers == 2
    assert ops.gdn_layers == 6
    kinds = [ops.layer_kind(i) for i in range(8)]
    assert kinds == ["gdn", "gdn", "gdn", "attention", "gdn", "gdn", "gdn", "attention"]


def test_forward_gemm_multiplier_doubles_under_full_recompute():
    full = FsdpTrainingOps(_DENSE, recompute="full")
    none = FsdpTrainingOps(_DENSE, recompute="none")
    full_queries = full.forward_gemm_queries(0, 128)
    none_queries = none.forward_gemm_queries(0, 128)
    assert len(full_queries) == len(none_queries)
    assert all(mult == 2 for _, mult in full_queries)
    assert all(mult == 1 for _, mult in none_queries)


def test_backward_gemm_queries_have_one_dgrad_and_one_wgrad_per_projection():
    ops = FsdpTrainingOps(_DENSE)
    queries = ops.backward_gemm_queries(0, 128)
    assert len(queries) == 2 * len(ops.forward_gemm_queries(0, 128))
    assert all(mult == 1 for _, mult in queries)


def test_attention_queries_are_per_sequence_with_repeats():
    ops = FsdpTrainingOps(_DENSE)
    queries = ops.attention_queries(0, (256, 256, 128), "forward")
    assert [(query.total_tokens, mult) for query, mult in queries] == [
        (128, 1),
        (256, 2),
    ]


def test_gdn_queries_are_empty_on_an_attention_layer():
    ops = FsdpTrainingOps(_HYBRID)
    assert ops.layer_kind(0) == "gdn"
    assert ops.layer_kind(3) == "attention"
    assert len(ops.gdn_queries(0, (128,))) == 1
    assert ops.gdn_queries(3, (128,)) == ()
    assert ops.attention_queries(0, (128,), "forward") == ()
    assert len(ops.attention_queries(3, (128,), "forward")) == 1


def test_elementwise_multiplier_is_the_pass_count():
    full = FsdpTrainingOps(_DENSE, recompute="full")
    none = FsdpTrainingOps(_DENSE, recompute="none")
    assert all(mult == 3 for _, mult in full.elementwise_queries(0, 128))
    assert all(mult == 2 for _, mult in none.elementwise_queries(0, 128))


def test_logits_queries_charge_forward_and_wgrad_once():
    ops = FsdpTrainingOps(_DENSE)
    queries = ops.logits_queries(128)
    assert len(queries) == 2
    assert all(mult == 1 for _, mult in queries)


def test_block_and_root_parameter_counts_sum_to_the_model():
    ops = FsdpTrainingOps(_DENSE)
    block, root = ops.block_and_root_parameter_counts()
    assert block * ops.num_layers + root == _DENSE.parameter_count


def test_optimizer_query_divides_the_shard_by_the_world_size():
    ops = FsdpTrainingOps(_DENSE)
    query = ops.optimizer_query(parameter_count=4096, world_size=8)
    assert query.param_count == 512


def test_recompute_must_be_full_or_none():
    with pytest.raises(ValueError, match="recompute must be"):
        FsdpTrainingOps(_DENSE, recompute="selective")


def test_a_gdn_block_runs_no_rope_or_qk_norm():
    ops = FsdpTrainingOps(_HYBRID)
    gdn_kinds = {query.op_kind for query, _ in ops.elementwise_queries(0, 128)}
    attention_kinds = {query.op_kind for query, _ in ops.elementwise_queries(3, 128)}
    assert gdn_kinds == {"rms_norm", "silu_and_mul"}
    assert attention_kinds == {"rms_norm", "silu_and_mul", "rotary_embedding", "qk_norm"}


def test_gdn_multiplier_counts_the_forward_replay_and_backward():
    full = FsdpTrainingOps(_HYBRID, recompute="full")
    none = FsdpTrainingOps(_HYBRID, recompute="none")
    assert [mult for _, mult in full.gdn_queries(0, (64, 64))] == [3]
    assert [mult for _, mult in none.gdn_queries(0, (64, 64))] == [2]
    ((query, _),) = full.gdn_queries(0, (64, 64))
    assert query.total_tokens == 128


def test_a_gdn_block_prices_different_projections_than_an_attention_block():
    ops = FsdpTrainingOps(_HYBRID)
    gdn = [(q.n, q.k) for q, _ in ops.forward_gemm_queries(0, 128)]
    attention = [(q.n, q.k) for q, _ in ops.forward_gemm_queries(3, 128)]
    assert gdn != attention


def test_layer_kind_rejects_an_out_of_range_index():
    ops = FsdpTrainingOps(_DENSE)
    with pytest.raises(IndexError, match="outside"):
        ops.layer_kind(4)
    with pytest.raises(IndexError, match="outside"):
        ops.layer_kind(-1)


def test_a_microbatch_with_no_sequence_is_rejected():
    ops = FsdpTrainingOps(_HYBRID)
    with pytest.raises(ValueError, match="at least one sequence"):
        ops.attention_queries(3, (), "forward")
    with pytest.raises(ValueError, match="at least one sequence"):
        ops.gdn_queries(0, ())


def test_the_parameter_split_needs_a_parameter_count():
    model = ModelDescriptor(
        name="no-count",
        architecture="Qwen3ForCausalLM",
        num_layers=4,
        hidden_size=64,
        num_attention_heads=4,
        num_query_groups=2,
        extra=dict(_DENSE.extra),
    )
    with pytest.raises(ValueError, match="parameter_count"):
        FsdpTrainingOps(model).block_and_root_parameter_counts()
