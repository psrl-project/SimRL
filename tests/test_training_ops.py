"""`MegatronTrainingOps` is a declarative op list, so its multipliers are what the tests check.

A composed model's failure mode is a plausible-looking MRE produced by a wrong count: 36
layers charged twice reads as a 2x miss, which looks like a hardware or overlap effect
rather than an arithmetic error. These tests assert the counts directly against the
per-layer inventory in `docs/superpowers/specs/2026-10-05-composed-training-design.md` §2,
which was derived from megatron-core and Transformer Engine source with file:line.

No GPU and no measured table: `MegatronTrainingOps` emits queries, it does not price them.
"""

from __future__ import annotations

import pytest

from srl.cost.kernel.database import ElementwiseQuery
from srl.cost.training.megatron.ops import MegatronTrainingOps
from srl.profiler.schema import ModelDescriptor, ProfileValidationError

# Qwen3-8B. `qk_layernorm` is in `extra` because that is where `load_hf_model_descriptor`
# puts it, and a test model that spelled it differently would not exercise the read.
_QWEN3_8B = ModelDescriptor(
    name="qwen3-8b-test",
    architecture="Qwen3ForCausalLM",
    num_layers=36,
    hidden_size=4096,
    num_attention_heads=32,
    num_query_groups=8,
    extra={"intermediate_size": 12288, "head_dim": 128, "qk_layernorm": True, "vocab_size": 151936},
)
# Same architecture without the Qwen3 per-head norms, to prove they are conditional.
_NO_QK_NORM = ModelDescriptor(
    name="llama-like-test",
    architecture="LlamaForCausalLM",
    num_layers=36,
    hidden_size=4096,
    num_attention_heads=32,
    num_query_groups=8,
    extra={"intermediate_size": 12288, "head_dim": 128, "qk_layernorm": False, "vocab_size": 151936},
)

_PROJECTIONS_PER_LAYER = 4


def _ops(model: ModelDescriptor = _QWEN3_8B, **kwargs: object) -> MegatronTrainingOps:
    kwargs.setdefault("tensor_parallel", 2)
    return MegatronTrainingOps(model, **kwargs)  # type: ignore[arg-type]


def test_forward_gemm_queries_charge_one_per_projection_per_layer():
    ops = _ops(recompute="none")
    queries = ops.forward_gemm_queries(4096)
    assert len(queries) == _PROJECTIONS_PER_LAYER
    assert all(multiplier == 36 for _, multiplier in queries)


def test_the_ops_emit_one_pass_and_the_builder_owns_the_recompute_replay():
    """The graph duplicates the forward group; folding a second pass into the ops would
    double it, so the per-pass multipliers must not depend on `recompute`."""
    plain = dict(_ops(recompute="none").forward_gemm_queries(4096))
    recomputed = dict(_ops(recompute="full").forward_gemm_queries(4096))
    assert plain == recomputed
    assert all(multiplier == 36 for _, multiplier in plain.items())

    plain_bwd = dict(_ops(recompute="none").backward_gemm_queries(4096))
    recomputed_bwd = dict(_ops(recompute="full").backward_gemm_queries(4096))
    assert plain_bwd == recomputed_bwd


def test_backward_emits_a_dgrad_and_a_wgrad_for_every_projection():
    ops = _ops()
    queries = ops.backward_gemm_queries(4096)
    assert len(queries) == 2 * _PROJECTIONS_PER_LAYER
    assert all(multiplier == 36 for _, multiplier in queries)


def test_the_dgrad_and_wgrad_triples_are_the_two_distinct_permutations():
    """`F.linear(A[m,k], W[n,k]) -> C[m,n]`, so each gradient has its own slice key.

    This is the convention §1.2(b) of the design doc found wrong in `gemm_wgrad_shapes`:
    the FLOP count is symmetric under the permutation, so only the shape catches it.
    """
    token_count = 7510
    ops = _ops()
    forward = {(q.n, q.k) for q, _ in ops.forward_gemm_queries(token_count)}
    backward = [q for q, _ in ops.backward_gemm_queries(token_count)]

    for n_fwd, k_fwd in forward:
        # dgrad computes dX[tokens, k_fwd] from dY[tokens, n_fwd] @ W[n_fwd, k_fwd].
        assert any(
            q.m == token_count and q.n == k_fwd and q.k == n_fwd for q in backward
        ), f"no dgrad for forward (n={n_fwd}, k={k_fwd})"
        # wgrad computes dW, which has the weight's own shape [n_fwd, k_fwd].
        assert any(
            q.m == n_fwd and q.n == k_fwd and q.k == token_count for q in backward
        ), f"no wgrad for forward (n={n_fwd}, k={k_fwd})"


def test_sequence_parallel_collectives_are_counted_per_layer_not_per_model_twice():
    """The count is per-layer x num_layers exactly once, in each direction.

    `ModelOps.comm_queries` carries the same check. Multiplying a per-layer count by the
    layer count twice yields 36x, which in a composed sum looks like a hardware effect.
    """
    ops = _ops()
    forward = {query.op: multiplier for query, multiplier in ops.forward_tp_comm_queries(4096)}
    backward = {query.op: multiplier for query, multiplier in ops.backward_tp_comm_queries(4096)}
    assert forward == {"all_gather": 2 * 36, "reduce_scatter": 2 * 36}
    assert backward == {"all_gather": 4 * 36, "reduce_scatter": 2 * 36}


def test_the_collectives_do_not_depend_on_recompute():
    """One pass each way; the builder adds the replay's 2 AG + 2 RS under full recompute."""
    for recompute in ("none", "full"):
        ops = _ops(recompute=recompute)
        by_op = {query.op: multiplier for query, multiplier in ops.forward_tp_comm_queries(4096)}
        assert by_op == {"all_gather": 2 * 36, "reduce_scatter": 2 * 36}


def test_pipeline_sends_cross_every_boundary_in_both_directions():
    """Under 1F1B each microbatch crosses `pp - 1` boundaries forward and the same back."""
    ops = _ops()
    queries = ops.pp_comm_queries(4096, pipeline_parallel=3)
    assert len(queries) == 1
    query, multiplier = queries[0]
    assert query.op == "p2p"
    assert multiplier == 2 * (3 - 1)


def test_the_pipeline_send_carries_the_sequence_parallel_shard():
    """The handoff tensor is sequence-sharded under SP, so each rank sends tokens/tp rows."""
    token_count = 8192
    tp = 2
    ops = _ops(tensor_parallel=tp)
    (query, _), = ops.pp_comm_queries(token_count, pipeline_parallel=2)
    assert query.message_bytes == (token_count // tp) * 4096 * 2


def test_a_single_stage_pipeline_sends_nothing():
    """There is no boundary to cross, so the term must be absent rather than zero-valued."""
    assert _ops().pp_comm_queries(4096, pipeline_parallel=1) == ()


def test_tp1_issues_no_tensor_parallel_collectives():
    ops = _ops(tensor_parallel=1)
    assert ops.forward_tp_comm_queries(4096) == ()
    assert ops.backward_tp_comm_queries(4096) == ()


def test_the_collective_message_carries_the_full_hidden_size():
    """`tp` shards the sequence dimension under SP, not the hidden one."""
    token_count = 4096
    ops = _ops(tensor_parallel=2)
    for query, _ in (*ops.forward_tp_comm_queries(token_count),
                     *ops.backward_tp_comm_queries(token_count)):
        assert query.message_bytes == token_count * 4096 * 2


def test_the_hidden_size_norms_are_charged_on_the_sequence_parallel_shard():
    """Two RMSNorms per layer, each over `token_count / tp` rows of `hidden_size`.

    They sit outside the all_gather, so charging them the full sequence overstates them by
    `tp`. This is the one place where the elementwise inventory's sharding differs from the
    attention-side kernels', which run post-gather.
    """
    token_count = 8192
    tp = 2
    ops = _ops(tensor_parallel=tp)
    norms = [
        (query, multiplier)
        for query, multiplier in ops.forward_elementwise_queries(token_count)
        if query.op_kind == "rms_norm"
    ]
    assert len(norms) == 2, "input_layernorm and pre_mlp_layernorm"
    for query, _ in norms:
        assert query.n_elements == (token_count // tp) * 4096


def test_the_attention_side_elementwise_kernels_see_the_full_sequence():
    """RoPE and the q/k norms run inside the TP region, after the all_gather.

    Their sharding is on heads, which `rank_head_counts` already applied, so passing the
    full token count is correct and dividing again would halve them twice.
    """
    token_count = 8192
    ops = _ops(tensor_parallel=2)
    queries = {
        (query.op_kind, query.n_elements)
        for query, _ in ops.forward_elementwise_queries(token_count)
    }
    # 32 heads / tp=2 = 16 query heads. 8 kv heads / tp=2 = 4. head_dim 128.
    assert ("rotary_embedding", token_count * 16 * 128) in queries
    assert ("rotary_embedding", token_count * 4 * 128) in queries
    assert ("qk_norm", token_count * 16 * 128) in queries
    assert ("qk_norm", token_count * 4 * 128) in queries


def test_swiglu_is_charged_over_the_tensor_parallel_sharded_intermediate():
    token_count = 8192
    ops = _ops(tensor_parallel=2)
    swiglu = [
        query
        for query, _ in ops.forward_elementwise_queries(token_count)
        if query.op_kind == "silu_and_mul"
    ]
    assert len(swiglu) == 1, "chunk + silu + mul are one fused kernel"
    assert swiglu[0].n_elements == token_count * (12288 // 2)


def test_a_model_without_qk_layernorm_is_charged_no_per_head_norms():
    """Qwen3 applies `q_norm`/`k_norm`. Earlier architectures do not.

    Charging them unconditionally would add two kernels per layer to every model, and
    `qk_norm` is the most expensive kind per element (122.9 us against `rms_norm`'s 40.8 us
    at the same count on H20), so the error would not be small.
    """
    kinds = [query.op_kind for query, _ in _ops(_NO_QK_NORM).forward_elementwise_queries(4096)]
    assert "qk_norm" not in kinds
    assert kinds.count("rms_norm") == 2
    assert kinds.count("rotary_embedding") == 2
    assert kinds.count("silu_and_mul") == 1


def test_each_direction_charges_the_model_kernels_once_per_layer():
    """Forward and backward are separate groups; the builder replays the forward under
    full recompute. Folding passes into these multipliers would multiply the replay."""
    for recompute in ("full", "none"):
        ops = _ops(recompute=recompute)
        for queries in (
            ops.forward_elementwise_queries(4096),
            ops.backward_elementwise_queries(4096),
        ):
            assert {m for _, m in queries} == {36}, recompute


def test_the_plumbing_multiplier_is_a_traced_count_not_a_derived_one():
    """It is `num_layers * PLUMBING_LAUNCHES_PER_LAYER` and does not scale with passes.

    The count comes from tracing rank 0 of a real step: 2238 staging launches at nmb=1 and
    7950 at nmb=4 over 12 layers solve to 158.7 per layer-microbatch. That already includes
    the forward, the recompute replay and the backward, so applying the pass multiplier
    again would triple it.

    It is also the weakest input in the model, because it describes how megatron-core and TE
    stage their buffers rather than anything about the architecture, and so does not transfer
    to another framework or version. Asserted explicitly for that reason.
    """
    from srl.cost.training.megatron.ops import PLUMBING_LAUNCHES_PER_LAYER

    for recompute in ("full", "none"):
        ops = _ops(recompute=recompute)
        plumbing = list(ops.plumbing_queries(4096))
        assert len(plumbing) == 1
        assert plumbing[0][1] == round(36 * PLUMBING_LAUNCHES_PER_LAYER), recompute


def test_the_plumbing_query_is_sized_on_the_sequence_parallel_shard():
    """The staged tensors are the SP-region activations, so `token_count / tp` rows."""
    token_count = 8192
    tp = 2
    ops = _ops(tensor_parallel=tp)
    plumbing = next(q for q, _ in ops.plumbing_queries(token_count) if q.op_kind == "tensor_plumbing")
    assert plumbing.n_elements == (token_count // tp) * 4096


def test_every_elementwise_query_names_a_measured_kind():
    """A typo'd kind must raise at construction, not resolve to a neighbouring curve."""
    from srl.cost.kernel.ops.elementwise import ELEMENTWISE_KINDS

    for query, _ in _ops().forward_elementwise_queries(4096):
        assert query.op_kind in ELEMENTWISE_KINDS


def test_an_unknown_elementwise_kind_is_refused():
    from srl.cost.kernel.interp import KernelCoverageError

    with pytest.raises(KernelCoverageError, match="Unknown elementwise op_kind"):
        ElementwiseQuery(op_kind="layer_norm", n_elements=4096)


def test_attention_queries_are_one_pass_per_direction():
    """The builder adds the recompute replay; the query sets must not depend on it."""
    for recompute in ("full", "none"):
        ops = _ops(recompute=recompute)
        forward = ops.attention_queries((4096,), direction="forward")
        backward = ops.attention_queries((4096,), direction="backward")
        assert forward and backward
        assert forward[0][0].direction == "forward"
        assert backward[0][0].direction == "backward"


def test_the_logits_gemm_runs_over_every_token_of_the_microbatch():
    """Inference computes one logit row per request. Training computes all of them."""
    token_count = 12288
    queries = _ops().logits_queries(token_count)
    assert all(multiplier == 1 for _, multiplier in queries)
    forward = queries[0][0]
    assert forward.m == token_count, "training logits are not per-request"


def test_an_invalid_recompute_mode_is_refused_at_construction():
    with pytest.raises(ProfileValidationError, match="recompute must be"):
        _ops(recompute="selective")


def test_dp_collectives_are_absent_at_dp_one_rather_than_raising():
    """The term is inactive rather than unimplemented at the degree that is validated."""
    assert _ops(dp=1).dp_comm_queries() == ()


def test_dp_collectives_above_one_refuse_rather_than_returning_a_guess():
    """Spec B8: no `dp>1` THD record exists, so the term must not look validated."""
    with pytest.raises(NotImplementedError, match="dp>1"):
        _ops(dp=4).dp_comm_queries()
