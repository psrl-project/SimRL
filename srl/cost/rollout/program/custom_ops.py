"""Resolve vLLM state changes that are implicit in the FX graph."""

import re
from dataclasses import dataclass

from srl.cost.graph.semantic import StateRef
from srl.cost.graph.semantic.compiler_fx import import_compiler_graph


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


def _resolve_op(row):
    name = row["name"]
    short = row["target"].split("::")[-1].rsplit(".", 1)[-1]
    module = "/".join(row.get("module", ()))
    layer_match = re.search(r"(?:layers|blocks)\.(\d+)", module)
    logical_layer = int(layer_match[1]) if layer_match else 0
    implicit_reads, implicit_writes = [], []
    rule = GDN_CUSTOM_OPS.get("vllm::" + short) or GDN_CUSTOM_OPS.get(short)
    if rule:
        implicit_reads = implicit_writes = [StateRef(logical_layer, k) for k in rule.states]
    elif short == "unified_kv_cache_update":
        implicit_writes = [StateRef(logical_layer, "kv")]
    elif short == "unified_attention_with_output":
        implicit_reads = [StateRef(logical_layer, "kv")]
    if (implicit_reads or implicit_writes) and not layer_match:
        raise ValueError(f"Cannot resolve the state owner of {name!r} in {module!r}.")
    return rule.family if rule else row["target"], implicit_reads, implicit_writes


def import_rollout_graph(rows):
    return import_compiler_graph(rows, resolve_op=_resolve_op)
