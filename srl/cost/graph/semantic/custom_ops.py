"""Persistent state carried across opaque compiler operations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CustomOpRule:
    """The input, output and state semantics of one custom operator.

    Args:
        operator (str): The custom op name, such as ``"vllm::qwen_gdn_attention_core"``.
        family (str): The normalized operator family.
        reads (tuple[str, ...]): The tensor role names the op reads, in positional order.
        writes (tuple[str, ...]): The tensor role names the op writes.
        states (tuple[str, ...]): The state kinds the op reads and writes.
    """

    operator: str
    family: str
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    states: tuple[str, ...] = ()


GDN_CUSTOM_OPS: dict[str, CustomOpRule] = {
    "vllm::qwen_gdn_attention_core": CustomOpRule(
        operator="vllm::qwen_gdn_attention_core",
        family="gdn_core",
        reads=("mixed_qkv", "b", "a"),
        writes=("core_attn_out",),
        states=("conv", "recurrent"),
    ),
    "fused_recurrent_gated_delta_rule_packed_decode": CustomOpRule(
        operator="fused_recurrent_gated_delta_rule_packed_decode",
        family="recurrent",
        reads=("mixed_qkv", "a", "b", "initial_state"),
        writes=("out", "final_state"),
        states=("recurrent",),
    ),
    "causal_conv1d_update": CustomOpRule(
        operator="causal_conv1d_update",
        family="causal_conv",
        reads=("x", "conv_state", "weight"),
        writes=("out", "conv_state"),
        states=("conv",),
    ),
}
