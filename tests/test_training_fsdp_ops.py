"""Per-block FSDP inventory: queries and multipliers for one transformer block."""

from __future__ import annotations

import pytest

from srl.cost.kernel.database import HfAttentionQuery
from srl.cost.training.fsdp.ops import FsdpTrainingOps
from srl.profiler.schema import ModelDescriptor, ProfileValidationError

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
    forward = ops.forward_gemm_queries(0, 128)
    backward = ops.backward_gemm_queries(0, 128)
    assert len(backward) == 2 * len(forward)
    assert all(mult == 1 for _, mult in backward)

    # Dgrads come first, then wgrads, so the first projection's pair sits at 0 and len(forward).
    (fwd, _), (dgrad, _), (wgrad, _) = forward[0], backward[0], backward[len(forward)]
    n, k = fwd.n, fwd.k
    assert (fwd.m, fwd.n, fwd.k) == (128, n, k)
    assert (dgrad.m, dgrad.n, dgrad.k) == (128, k, n)
    assert (wgrad.m, wgrad.n, wgrad.k) == (n, k, 128)
    # The fixture's projections are not square, so a swapped n and k cannot pass by coincidence.
    assert n != k


def test_the_layout_defaults_to_thd_and_is_exposed():
    assert FsdpTrainingOps(_DENSE).layout == "thd"
    assert FsdpTrainingOps(_DENSE, layout="bshd").layout == "bshd"


def test_the_layout_must_be_bshd_or_thd():
    with pytest.raises(ValueError, match="layout must be"):
        FsdpTrainingOps(_DENSE, layout="padded")


def test_thd_attention_queries_are_per_sequence_with_repeats():
    ops = FsdpTrainingOps(_DENSE, layout="thd")
    queries = ops.attention_queries(0, (256, 256, 128), "forward")
    assert all(isinstance(query, HfAttentionQuery) for query, _ in queries)
    assert [(query.batch_size, query.seq_len, mult) for query, mult in queries] == [
        (1, 128, 1),
        (1, 256, 2),
    ]
    for query, _ in queries:
        assert query.layout == "thd"
        assert query.direction == "forward"
        assert query.backend == "hf"
        assert query.attn_dtype == "bfloat16"
        # The fixture has 4 query heads over 2 key/value groups of width 16.
        assert (query.num_heads, query.num_kv_heads, query.head_dim) == (4, 2, 16)


def test_bshd_attention_queries_are_one_padded_batch():
    ops = FsdpTrainingOps(_DENSE, layout="bshd")
    ((query, multiplier),) = ops.attention_queries(0, (256, 256, 128), "backward")
    assert isinstance(query, HfAttentionQuery)
    assert (query.batch_size, query.seq_len, multiplier) == (3, 256, 1)
    assert (query.layout, query.direction, query.backend) == ("bshd", "backward", "hf")
    assert (query.num_heads, query.num_kv_heads, query.head_dim) == (4, 2, 16)


def test_the_attention_query_carries_the_ops_activation_dtype():
    queries = FsdpTrainingOps(_DENSE, dtype="float16").attention_queries(0, (128,), "forward")
    assert [query.attn_dtype for query, _ in queries] == ["float16"]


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


def test_logits_queries_charge_the_forward_once():
    """The wgrad slice is absent from the measured GEMM table, so only the forward is priced."""
    ops = FsdpTrainingOps(_DENSE)
    queries = ops.logits_queries(128)
    assert len(queries) == 1
    query, mult = queries[0]
    assert mult == 1
    assert query.m == 128
    assert query.n > 0 and query.k > 0


def test_block_and_root_parameter_counts_sum_to_the_model():
    ops = FsdpTrainingOps(_DENSE)
    block, root = ops.block_and_root_parameter_counts()
    assert block * ops.num_layers + root == _DENSE.parameter_count


def test_optimizer_query_divides_the_shard_by_the_world_size():
    ops = FsdpTrainingOps(_DENSE)
    query = ops.optimizer_query(parameter_count=4096, world_size=8)
    assert query.param_count == 512


def test_recompute_mode_is_exposed():
    assert FsdpTrainingOps(_DENSE, recompute="full").recompute == "full"
    assert FsdpTrainingOps(_DENSE, recompute="none").recompute == "none"


def test_recompute_must_be_full_or_none():
    with pytest.raises(ValueError, match="recompute must be"):
        FsdpTrainingOps(_DENSE, recompute="selective")


def test_a_gdn_block_runs_no_rope_or_qk_norm():
    ops = FsdpTrainingOps(_HYBRID)
    gdn_kinds = {query.op_kind for query, _ in ops.elementwise_queries(0, 128)}
    attention_kinds = {query.op_kind for query, _ in ops.elementwise_queries(3, 128)}
    assert gdn_kinds == {"rms_norm", "silu_and_mul"}
    assert attention_kinds == {"rms_norm", "silu_and_mul", "rotary_embedding", "qk_norm"}


def test_gdn_queries_are_per_phase_and_carry_the_impl():
    ops = FsdpTrainingOps(_HYBRID, gdn_impl="eager")
    ((forward, _),) = ops.gdn_queries(0, (64, 64), direction="forward")
    ((backward, _),) = ops.gdn_queries(0, (64, 64), direction="backward")
    assert (forward.direction, forward.gdn_impl, forward.total_tokens) == ("forward", "eager", 128)
    assert backward.direction == "backward"


def test_a_gdn_block_prices_only_its_mlp_projections():
    ops = FsdpTrainingOps(_HYBRID)
    gdn = [(q.n, q.k) for q, _ in ops.forward_gemm_queries(0, 128)]
    attention = [(q.n, q.k) for q, _ in ops.forward_gemm_queries(3, 128)]
    mlp = [(256, 64), (64, 128)]
    # The GDN layer's in/out projections are inside the gdn_training table, so only the MLP
    # remains on the GEMM table. Charging them again would double count.
    assert gdn == mlp
    assert attention == [(128, 64), (64, 64), *mlp]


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


@pytest.mark.parametrize("interval", [None, 0, 1])
def test_a_hybrid_model_needs_a_full_attention_interval_above_one(interval):
    extra = {key: value for key, value in _HYBRID.extra.items() if key != "full_attention_interval"}
    if interval is not None:
        extra["full_attention_interval"] = interval
    model = ModelDescriptor(
        name="no-interval",
        architecture=_HYBRID.architecture,
        num_layers=_HYBRID.num_layers,
        hidden_size=_HYBRID.hidden_size,
        num_attention_heads=_HYBRID.num_attention_heads,
        num_query_groups=_HYBRID.num_query_groups,
        parameter_count=_HYBRID.parameter_count,
        extra=extra,
    )
    with pytest.raises(ProfileValidationError, match="full_attention_interval"):
        FsdpTrainingOps(model)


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


@pytest.mark.parametrize("key", ["num_experts", "num_local_experts", "n_routed_experts"])
def test_a_mixture_of_experts_model_is_rejected_instead_of_priced_as_dense(key):
    model = ModelDescriptor(
        name="moe",
        architecture="Qwen3MoeForCausalLM",
        num_layers=_DENSE.num_layers,
        hidden_size=_DENSE.hidden_size,
        num_attention_heads=_DENSE.num_attention_heads,
        num_query_groups=_DENSE.num_query_groups,
        parameter_count=_DENSE.parameter_count,
        extra={**_DENSE.extra, key: 8, "moe_intermediate_size": 32},
    )
    with pytest.raises(ProfileValidationError, match="mixture of experts"):
        FsdpTrainingOps(model)


def test_ulysses_divides_the_heads_and_globalizes_the_attention_sequence():
    """The attention kernel sees `heads / sp` heads over the global sequence, not the local one.

    A rank holds `1/sp` of every sequence, so after the scatter it owns every head of a
    `sp`-times-longer sequence. Pricing the local length would understate attention by `sp`
    and give it back through the all-to-all, which is the wrong side of the split.
    """
    ops = FsdpTrainingOps(_DENSE, sequence_parallel=2)
    ((query, _),) = ops.attention_queries(0, (128,), "forward")
    assert (query.num_heads, query.num_kv_heads, query.seq_len) == (2, 1, 256)


def test_the_ulysses_all_to_all_carries_every_head_of_the_local_tokens():
    """One rank contributes `tokens * all_heads * head_dim` to the exchange.

    The message size is the full head count, not the post-split one: each rank sends every
    head's local slice and receives every head's slice for the other ranks' sequences.
    """
    ops = FsdpTrainingOps(_DENSE, sequence_parallel=2)
    query = ops.all_to_all_query(128)
    assert query is not None
    assert (query.op_name, query.world_size, query.backend) == ("all_to_all", 2, "nccl")
    assert query.message_bytes == 128 * 4 * 16 * 2
    assert FsdpTrainingOps(_DENSE).all_to_all_query(128) is None


def test_a_ulysses_degree_that_does_not_divide_the_heads_is_refused():
    with pytest.raises(ProfileValidationError, match="must divide"):
        FsdpTrainingOps(_DENSE, sequence_parallel=3)


def test_offload_optimizer_prices_the_host_step_per_sharded_parameter():
    """A CPU optimizer step issues no GPU kernel, so its cost cannot come from the table."""
    from srl.cost.training.fsdp.ops import OFFLOAD_OPTIMIZER_S_PER_PARAMETER

    ops = FsdpTrainingOps(_DENSE, optimizer_offload=True)
    expected = (4096 // 8) * OFFLOAD_OPTIMIZER_S_PER_PARAMETER
    assert ops.offload_optimizer_s(4096, 8) == pytest.approx(expected)
    assert ops.optimizer_offload is True


def test_a_device_optimizer_refuses_to_be_priced_as_an_offloaded_one():
    """Charging the host coefficient on top of the kernel query would count the step twice."""
    ops = FsdpTrainingOps(_DENSE)
    assert ops.optimizer_offload is False
    with pytest.raises(ValueError, match="optimizer_offload=True"):
        ops.offload_optimizer_s(4096, 8)


def test_a_padded_gdn_batch_is_charged_once_per_row_not_once_per_token():
    """A `[batch, seq, hidden]` GDN call runs the recurrence on each row separately.

    The layer's cost is superlinear in sequence length, so pricing four padded rows of
    8192 tokens as one packed call of 32768 tokens overstates it severalfold.
    """
    ops = FsdpTrainingOps(_HYBRID, layout="bshd")
    ((query, repeats),) = ops.gdn_queries(0, (8192, 8192, 8192, 8192), direction="forward")
    assert query.total_tokens == 8192
    assert repeats == 4


def test_a_packed_gdn_batch_is_one_call_over_every_token():
    ops = FsdpTrainingOps(_HYBRID, layout="thd")
    ((query, repeats),) = ops.gdn_queries(0, (4096, 4096, 2048), direction="forward")
    assert query.total_tokens == 10240
    assert repeats == 1


def test_the_eager_gdn_path_pays_a_stall_per_recurrence_chunk():
    """Eager GDN dispatches a Python recurrence step per 64-token chunk, per layer pass."""
    ops = FsdpTrainingOps(_HYBRID, gdn_impl="eager", recompute="full")
    assert ops.gdn_layers == 6
    chunks = -(-(128 + 128) // 64)
    assert ops.host_stall_s((128, 128)) == pytest.approx(6 * 3 * chunks * 2.45e-4)
    replayless = FsdpTrainingOps(_HYBRID, gdn_impl="eager", recompute="none")
    assert replayless.host_stall_s((128, 128)) == pytest.approx(6 * 2 * chunks * 2.45e-4)


def test_a_padded_batch_chunks_only_its_longest_row():
    """The batch dimension is vectorized, so four 8192-token rows pay one row of chunks."""
    ops = FsdpTrainingOps(_HYBRID, gdn_impl="eager", layout="bshd")
    assert ops.host_stall_s((8192, 8192, 8192, 8192)) == pytest.approx(
        ops.host_stall_s((8192,))
    )


def test_a_dense_model_pays_no_gdn_stall():
    assert FsdpTrainingOps(_DENSE, gdn_impl="eager").host_stall_s((128,)) == 0.0


def test_the_stall_model_is_overridable_for_another_family():
    from srl.cost.training.fsdp.ops import HostStall

    ops = FsdpTrainingOps(_HYBRID, gdn_impl="eager", host_stall=HostStall(per_pass_s=0.01))
    assert ops.host_stall_s((128, 128)) == pytest.approx(6 * 3 * 0.01)


def test_a_fla_layer_charges_a_fixed_cost_per_pass_not_per_chunk():
    """The fused kernel loops over chunks internally, so only the layer call is host time."""
    ops = FsdpTrainingOps(_HYBRID, gdn_impl="fla", layout="bshd")
    short = ops.host_stall_s((8192, 8192, 8192, 8192))
    long = ops.host_stall_s((32768, 32768, 32768, 32768))
    assert short == long == pytest.approx(6 * 3 * 3.5e-3)
