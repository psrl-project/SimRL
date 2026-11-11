"""The analytic FSDP peak-memory model: structural terms and the refused inputs.

The terms are tensor widths and counts, not fitted coefficients, so the tests pin the
arithmetic. What they cannot pin is whether the model describes a real step; that lives
in `docs/reference/validation.md` and its records.
"""

from __future__ import annotations

import pytest

from srl.cost.training.fsdp_memory import (
    LOSS_BYTES_PER_ELEMENT,
    LOSS_CHUNK_TOKENS,
    analytic_fsdp_memory,
)
from srl.cost.training.fsdp_ops import FsdpTrainingOps
from srl.profiler.schema import ModelDescriptor

_HYBRID = ModelDescriptor(
    name="memory-test",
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


def _prediction(**kwargs):
    options = {
        "tokens_per_microbatch": 128,
        "shard_size": 8,
        "optimizer_offload": True,
    }
    options.update(kwargs)
    return analytic_fsdp_memory(_HYBRID, **options)


def test_the_terms_are_tensor_widths_and_counts():
    prediction = _prediction()
    # The offloaded base is the fp32 gradient shard that stays on the device.
    assert prediction.base_bytes == 65536 // 8 * 4
    # One hidden input and one intermediate per block, at the activation dtype.
    assert prediction.checkpoint_bytes == 4 * 64 * 2 * 128 + 4 * 128 * 2 * 128
    # The fused loss materializes the head weight and then casts it: two copies.
    assert prediction.head_bytes == 2 * 256 * 64 * 2
    # Each wrap's unsharded gradient is materialized for the reduction; the root's is in
    # the compute dtype and a block's in the gradient dtype.
    block, root = FsdpTrainingOps(_HYBRID).block_and_root_parameter_counts()
    assert prediction.gradient_buffer_bytes == root * 2 + block * 4
    # The loss works one constant-size chunk, independent of the token count.
    assert prediction.loss_bytes == LOSS_CHUNK_TOKENS * 256 * LOSS_BYTES_PER_ELEMENT
    assert prediction.allocated_bytes == pytest.approx(
        prediction.base_bytes
        + prediction.checkpoint_bytes
        + prediction.head_bytes
        + prediction.gradient_buffer_bytes
        + prediction.loss_bytes
    )


def test_the_checkpoint_term_is_linear_in_tokens():
    short = _prediction(tokens_per_microbatch=128)
    long = _prediction(tokens_per_microbatch=256)
    extra = long.checkpoint_bytes - short.checkpoint_bytes
    assert extra == (4 * 64 * 2 + 4 * 128 * 2) * 128


def test_the_loss_term_does_not_scale_with_tokens():
    short = _prediction(tokens_per_microbatch=128)
    long = _prediction(tokens_per_microbatch=4096)
    assert short.loss_bytes == long.loss_bytes


def test_the_base_divides_by_the_shard_group_not_the_world():
    """Replicas hold copies; only the sharding group divides the shard."""
    two = _prediction(shard_size=2)
    eight = _prediction(shard_size=8)
    assert two.base_bytes == 4 * eight.base_bytes


def test_without_offload_the_base_is_the_master_inventory():
    prediction = _prediction(optimizer_offload=False)
    assert prediction.base_bytes == 65536 // 8 * (4 + 4 + 2 * 4)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"recompute": "none"}, "recompute='full' only"),
        ({"loss": "unfiltered"}, "fused loss only"),
        ({"layout": "bshd"}, "packed thd layout only"),
        ({"tokens_per_microbatch": 0}, "tokens_per_microbatch"),
        ({"shard_size": 0}, "shard_size"),
    ],
)
def test_inputs_outside_the_measured_contract_are_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _prediction(**kwargs)


def test_a_model_without_the_geometry_is_refused():
    model = ModelDescriptor(
        name="no-geometry",
        architecture="Qwen3ForCausalLM",
        num_layers=4,
        hidden_size=64,
        num_attention_heads=4,
        num_query_groups=2,
        parameter_count=4096,
        extra={},
    )
    with pytest.raises(ValueError, match="intermediate_size"):
        analytic_fsdp_memory(
            model, tokens_per_microbatch=128, shard_size=8, optimizer_offload=True
        )


def test_the_fused_gdn_kernel_holds_fewer_intermediates_at_the_peak():
    """fla's recompute frees them sooner, so the peak holds a fixed count, not every layer."""
    from srl.cost.training.fsdp_memory import FLA_PEAK_MLP_LAYERS

    deep = ModelDescriptor(
        name="deep",
        architecture="Qwen3_5ForCausalLM",
        num_layers=32,
        hidden_size=64,
        num_attention_heads=4,
        num_query_groups=2,
        parameter_count=1_000_000,
        extra=dict(_HYBRID.extra),
    )
    tokens = 128
    for impl, mlp_layers in (("eager", 32), ("fla", FLA_PEAK_MLP_LAYERS)):
        prediction = analytic_fsdp_memory(
            deep,
            tokens_per_microbatch=tokens,
            shard_size=8,
            optimizer_offload=True,
            gdn_impl=impl,
        )
        assert prediction.checkpoint_bytes == (
            32 * 64 * 2 * tokens + mlp_layers * 128 * 2 * tokens
        )
    # A model shallower than the live count keeps every layer's intermediate.
    short = _prediction(gdn_impl="fla")
    assert short.checkpoint_bytes == _prediction(gdn_impl="eager").checkpoint_bytes


def test_a_dense_model_ignores_the_gdn_implementation():
    dense = ModelDescriptor(
        name="dense",
        architecture="Qwen3ForCausalLM",
        num_layers=4,
        hidden_size=64,
        num_attention_heads=4,
        num_query_groups=2,
        parameter_count=65536,
        extra={"head_dim": 16, "intermediate_size": 128, "vocab_size": 256, "qk_layernorm": True},
    )
    prediction = analytic_fsdp_memory(
        dense,
        tokens_per_microbatch=128,
        shard_size=8,
        optimizer_offload=True,
        gdn_impl="fla",
    )
    assert prediction.allocated_bytes > 0
