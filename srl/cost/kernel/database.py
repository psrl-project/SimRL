"""Answer kernel shape queries from measured perf tables.

One query is `latency = SOL(shape, target_spec) / interpolated_utility`. Splitting the
prediction this way is what lets a table measured on one GPU price a shape on another:
utility is a property of the kernel and the silicon it ran on, while SOL carries the
target hardware's peak throughput. Cross-hardware transfer is possible by construction
here but is unvalidated with a single GPU type available, and must not be claimed.

`query.backend` of `None` means the backend vLLM's own selector picks, which is the
default a prediction should use. An explicit backend prices the same shape on an
alternative so backend choices can be compared without moving the default.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .floor import load_floors as _load_floors
from .hardware import GpuSpec, canonical_dtype, gpu_slug, load_gpu_spec
from .interp import KernelCoverageError
from .ops.base import op_for
from .sol import FALLBACK_FLOORS_S
from .surface import UtilitySurface
from .table import KernelTable

_DEFAULT_BACKEND = "vllm"
# The collective backend names the inference server, not the communication library, because the
# server is what chooses the library. `CudaCommunicator.all_reduce` reaches
# `torch.distributed.all_reduce` only as a last resort: on H20 (sm_90) at two ranks vLLM's own
# custom P2P kernel covers every message under 8 MiB, and a Qwen3-8B decode step's message is
# 8 KiB to 512 KiB. So a `tp=2` server issues zero NCCL all-reduces, and a table measured with
# `torch.distributed.all_reduce` prices a kernel it never invokes. Pass `backend="nccl"`
# explicitly to read the control table the collective sweep also writes.
_COLLECTIVE_BACKEND = "vllm"
# The optimizer backend names the training framework, not the inference server: the measured
# kernel is TE's `FusedAdam`, which `megatron/core/optimizer/__init__.py` imports in
# preference to apex's and to torch's. vLLM runs no optimizer, so the module-level `vllm`
# default would resolve to a directory that cannot exist.
_OPTIMIZER_BACKEND = "megatron"
# Training attention is measured through Transformer Engine, which is what Megatron calls,
# so it shares the `megatron` backend directory with the optimizer rather than `vllm`.
_TRAINING_BACKEND = "megatron"
# HF attention is measured through the `flash_attn` entry points that `transformers` calls
# under `attn_implementation="flash_attention_2"`, so the backend names the framework.
_HF_BACKEND = "hf"
# `gdn_scan` times fla's own kernels, so its directory is the library rather than the framework.
_FLA_BACKEND = "fla"
_PHASES = ("context", "generation")


@dataclass(frozen=True)
class GemmQuery:
    """One per-rank GEMM shape to price."""

    m: int
    n: int
    k: int
    dtype: str = "bfloat16"
    backend: str | None = None

    def __post_init__(self) -> None:
        for name in ("m", "n", "k"):
            if getattr(self, name) <= 0:
                raise KernelCoverageError(f"GEMM {name} must be positive, got {getattr(self, name)!r}.")

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return "gemm"

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in `GEMM_OP.slice_columns` order."""
        return (canonical_dtype(self.dtype), self.n, self.k)

    @property
    def coords(self) -> tuple[float, ...]:
        """Return interpolation coordinates in `GEMM_OP.axis_columns` order."""
        return (float(self.m),)


@dataclass(frozen=True)
class AttentionQuery:
    """One per-rank attention call to price."""

    phase: str
    batch_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    seq_len: int = 1
    step: int = 0
    attn_dtype: str = "bfloat16"
    kv_cache_dtype: str = "bfloat16"
    block_size: int = 16
    window_size: int = 0
    backend: str | None = None

    def __post_init__(self) -> None:
        if self.phase not in _PHASES:
            raise KernelCoverageError(
                f"Attention phase must be one of {', '.join(_PHASES)}, got {self.phase!r}."
            )
        for name in ("batch_size", "num_heads", "num_kv_heads", "head_dim"):
            if getattr(self, name) <= 0:
                raise KernelCoverageError(f"Attention {name} must be positive, got {getattr(self, name)!r}.")
        if self.phase == "context":
            if self.seq_len <= 0:
                raise KernelCoverageError(f"Context attention needs a positive seq_len, got {self.seq_len!r}.")
            if self.step != 0:
                raise KernelCoverageError(f"Context attention requires step == 0, got {self.step!r}.")
        else:
            if self.seq_len != 1:
                raise KernelCoverageError(
                    f"Generation attention requires seq_len == 1, got {self.seq_len!r}."
                )
            if self.step < 0:
                raise KernelCoverageError(f"Generation step must not be negative, got {self.step!r}.")

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return f"{self.phase}_attention"

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in the attention schema's slice order."""
        return (
            self.num_kv_heads,
            self.head_dim,
            canonical_dtype(self.attn_dtype),
            canonical_dtype(self.kv_cache_dtype),
            self.block_size,
            self.window_size,
        )

    @property
    def coords(self) -> tuple[float, ...]:
        """Return interpolation coordinates in the attention schema's axis order."""
        axis = float(self.seq_len) if self.phase == "context" else float(max(self.step, 1))
        return (float(self.num_heads), float(self.batch_size), axis)


@dataclass(frozen=True)
class ElementwiseQuery:
    """One pointwise kernel call to price, identified by kind and element count.

    `op_kind` is a slice column, so each kind gets its own utility surface: `qk_norm`
    normalizes over `head_dim` where `rms_norm` normalizes over `hidden_size`, which puts
    them on different points of the bandwidth curve at the same token count.

    Consumed by `ComposedTraining` only. `ComposedRollout` deliberately omits this family:
    its GEMM and attention utilities were fitted against a CUDA-graph-replayed server whose
    elementwise cost is already inside them, and adding this term double-counts it (measured:
    decode 4.84% -> 11.18% MRE). Megatron runs no CUDA graphs on the training path, so the
    cost is genuinely exposed there. See `ops/elementwise.py` for the full derivation.
    """

    op_kind: str
    n_elements: int
    dtype: str = "bfloat16"
    backend: str | None = None

    def __post_init__(self) -> None:
        from .ops.elementwise import ELEMENTWISE_KINDS

        if self.op_kind not in ELEMENTWISE_KINDS:
            known = ", ".join(ELEMENTWISE_KINDS)
            raise KernelCoverageError(
                f"Unknown elementwise op_kind {self.op_kind!r}. Known kinds: {known}."
            )
        if self.n_elements <= 0:
            raise KernelCoverageError(
                f"Elementwise n_elements must be positive, got {self.n_elements!r}."
            )

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return "elementwise"

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in `ELEMENTWISE_OP.slice_columns` order."""
        return (canonical_dtype(self.dtype), self.op_kind)

    @property
    def coords(self) -> tuple[float, ...]:
        """Return interpolation coordinates in `ELEMENTWISE_OP.axis_columns` order."""
        return (float(self.n_elements),)


@dataclass(frozen=True)
class TrainingAttentionQuery:
    """One training attention call to price, in one direction and one layout.

    Separate from `AttentionQuery` because it describes a different kernel on a different
    layout. A packed training microbatch is one row behind `cu_seqlens` and a padded one is
    a `(batch, seq)` tensor, so `layout` is a slice column and the batch is an axis.

    `total_tokens` and `batch_size` are both accepted: a THD query passes its segment length
    with `batch_size=1`, while a BSHD query passes `batch * seq`. Attention is quadratic per
    row, so the two are not interchangeable at the same total.

    `direction` selects the op rather than being a slice column: forward and backward have
    different rooflines (the backward computes three gradients), and a slice would imply
    they interpolate onto one surface.
    """

    direction: str
    num_heads: int
    total_tokens: int
    num_kv_heads: int
    head_dim: int
    attn_dtype: str = "bfloat16"
    attn_mask_type: str = "padding_causal"
    layout: str = "thd"
    batch_size: int = 1
    backend: str | None = _TRAINING_BACKEND

    def __post_init__(self) -> None:
        from .ops.attention_training import (
            TRAINING_ATTENTION_LAYOUTS,
            TRAINING_MASK_TYPES,
        )

        if self.direction not in ("forward", "backward"):
            raise KernelCoverageError(
                f"Training attention direction must be 'forward' or 'backward', got "
                f"{self.direction!r}."
            )
        if self.layout not in TRAINING_ATTENTION_LAYOUTS:
            known = ", ".join(TRAINING_ATTENTION_LAYOUTS)
            raise KernelCoverageError(
                f"Unknown training attention layout {self.layout!r}. Known: {known}."
            )
        for name in ("num_heads", "total_tokens", "num_kv_heads", "head_dim", "batch_size"):
            if getattr(self, name) <= 0:
                raise KernelCoverageError(
                    f"Training attention {name} must be positive, got {getattr(self, name)!r}."
                )
        if self.total_tokens % self.batch_size:
            raise KernelCoverageError(
                f"Training attention total_tokens {self.total_tokens!r} is not divisible by "
                f"batch_size {self.batch_size!r}, so it has no integer sequence length."
            )
        if self.attn_mask_type not in TRAINING_MASK_TYPES:
            known = ", ".join(TRAINING_MASK_TYPES)
            raise KernelCoverageError(
                f"Unknown training attention mask type {self.attn_mask_type!r}. Known "
                f"types: {known}."
            )
        if self.layout == "thd" and self.batch_size != 1:
            raise KernelCoverageError(
                "A THD training attention call is one packed row; batch_size must be 1."
            )
        if self.layout == "thd" and "padding" not in self.attn_mask_type:
            raise KernelCoverageError(
                "A THD training attention call requires a padding mask; Transformer Engine "
                "rejects plain 'causal' for qkv_format='thd'."
            )

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return f"training_attention_{self.direction}"

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in the training attention slice order."""
        return (
            self.num_kv_heads,
            self.head_dim,
            canonical_dtype(self.attn_dtype),
            self.attn_mask_type,
            self.layout,
        )

    @property
    def seq_len(self) -> int:
        """Return this query's row length."""
        return self.total_tokens // self.batch_size

    @property
    def coords(self) -> tuple[float, ...]:
        """Return interpolation coordinates in the training attention axis order."""
        return (float(self.num_heads), float(self.batch_size), float(self.seq_len))


@dataclass(frozen=True)
class HfAttentionQuery:
    """One HuggingFace `flash_attention_2` call to price, in one direction and one layout.

    Separate from `TrainingAttentionQuery` because it is a different entry point on a
    different framework. BSHD runs `flash_attn_func` over `(batch_size, seq_len)` rows, and THD
    runs `flash_attn_varlen_func` over one sequence from a `cu_seqlens` pack, so `thd` requires
    `batch_size == 1` and `seq_len` is that sequence's length. A multi-sequence pack is priced
    as one query per sequence. `layout` is a slice column because the two entry points are
    different kernels that happen to share axes.
    """

    direction: str
    num_heads: int
    num_kv_heads: int
    head_dim: int
    batch_size: int
    seq_len: int
    layout: str = "bshd"
    attn_dtype: str = "bfloat16"
    backend: str | None = _HF_BACKEND

    def __post_init__(self) -> None:
        from .ops.attention_hf import HF_ATTENTION_LAYOUTS

        if self.direction not in ("forward", "backward"):
            raise KernelCoverageError(
                f"HF attention direction must be 'forward' or 'backward', got {self.direction!r}."
            )
        for name in ("num_heads", "num_kv_heads", "head_dim", "batch_size", "seq_len"):
            if getattr(self, name) <= 0:
                raise KernelCoverageError(
                    f"HF attention {name} must be positive, got {getattr(self, name)!r}."
                )
        if self.layout not in HF_ATTENTION_LAYOUTS:
            known = ", ".join(HF_ATTENTION_LAYOUTS)
            raise KernelCoverageError(
                f"Unknown HF attention layout {self.layout!r}. Known layouts: {known}."
            )
        if self.layout == "thd" and self.batch_size != 1:
            raise KernelCoverageError(
                f"HF attention layout 'thd' packs one row, so it requires batch_size == 1, "
                f"got {self.batch_size!r}."
            )

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return f"hf_attention_{self.direction}"

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in the HF attention slice order."""
        return (self.num_kv_heads, self.head_dim, canonical_dtype(self.attn_dtype), self.layout)

    @property
    def coords(self) -> tuple[float, ...]:
        """Return interpolation coordinates in the HF attention axis order."""
        return (float(self.num_heads), float(self.batch_size), float(self.seq_len))


@dataclass(frozen=True)
class HfElementwiseQuery:
    """One `aten` pointwise or copy kernel the HuggingFace FSDP path runs, by kind and size.

    Separate from `ElementwiseQuery` because it prices a different set of kernels from a
    different framework. The vLLM family names model kernels (`rms_norm`, `silu_and_mul`), and
    this one names the generic `aten` operators (`mul`, `add`, `copy`, `cat`) that eager
    PyTorch issues around them. `op_kind` is a slice column, so each kind has its own utility
    surface.

    `n_elements` is the element count of one operand. For `cat` it is the size of each input,
    and the result holds twice that.
    """

    op_kind: str
    n_elements: int
    dtype: str = "bfloat16"
    backend: str | None = _HF_BACKEND

    def __post_init__(self) -> None:
        from .ops.elementwise_hf import HF_ELEMENTWISE_KINDS

        if self.op_kind not in HF_ELEMENTWISE_KINDS:
            known = ", ".join(HF_ELEMENTWISE_KINDS)
            raise KernelCoverageError(
                f"Unknown HF elementwise op_kind {self.op_kind!r}. Known kinds: {known}."
            )
        if self.n_elements <= 0:
            raise KernelCoverageError(
                f"HF elementwise n_elements must be positive, got {self.n_elements!r}."
            )

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return "elementwise_hf"

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in `HF_ELEMENTWISE_OP.slice_columns` order."""
        return (canonical_dtype(self.dtype), self.op_kind)

    @property
    def coords(self) -> tuple[float, ...]:
        """Return interpolation coordinates in `HF_ELEMENTWISE_OP.axis_columns` order."""
        return (float(self.n_elements),)


@dataclass(frozen=True)
class GdnQuery:
    """One gated-delta-net (linear attention) call to price, in one phase.

    Separate from `AttentionQuery` because it is a different kernel with a different cost
    function, not a slice of the same surface: GDN carries a fixed-size recurrent state
    instead of a growing KV cache, so its prefill is LINEAR in tokens where softmax attention
    is quadratic. On a 32k prompt the two rooflines differ by about 128x.

    Each phase has one axis, and the missing ones are structural:

    - `context` takes `total_tokens` only. The kernel is varlen, so a packed batch is one row
      behind `cu_seqlens` and there is no batch dimension.
    - `decode` takes `batch_size` only. There is NO history depth: the state is a fixed
      `num_value_heads x head_dim x head_dim` per request, so a step costs the same at KV
      depth 128 as at 32768.

    `phase` selects the op rather than being a slice column, for the same reason it does in
    `AttentionQuery`: the two phases have different rooflines and different axes, so one
    interpolation surface cannot describe both.
    """

    phase: str
    num_key_heads: int
    num_value_heads: int
    head_dim: int
    total_tokens: int = 1
    batch_size: int = 1
    attn_dtype: str = "bfloat16"
    chunk_size: int = 64
    backend: str | None = None

    def __post_init__(self) -> None:
        if self.phase not in ("context", "decode"):
            raise KernelCoverageError(
                f"GDN phase must be 'context' or 'decode', got {self.phase!r}."
            )
        for name in ("num_key_heads", "num_value_heads", "head_dim", "chunk_size"):
            if getattr(self, name) <= 0:
                raise KernelCoverageError(
                    f"GDN {name} must be positive, got {getattr(self, name)!r}."
                )
        axis = "total_tokens" if self.phase == "context" else "batch_size"
        if getattr(self, axis) <= 0:
            raise KernelCoverageError(
                f"GDN {axis} must be positive for phase {self.phase!r}, got "
                f"{getattr(self, axis)!r}."
            )

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return f"gdn_{self.phase}"

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in the GDN slice order."""
        return (
            self.num_key_heads,
            self.num_value_heads,
            self.head_dim,
            canonical_dtype(self.attn_dtype),
            self.chunk_size,
        )

    @property
    def coords(self) -> tuple[float, ...]:
        """Return interpolation coordinates in this phase's axis order."""
        if self.phase == "context":
            return (float(self.total_tokens),)
        return (float(self.batch_size),)


@dataclass(frozen=True)
class GdnTrainingQuery:
    """One HuggingFace gated-delta-net layer call to price, in one direction and one implementation.

    Separate from `GdnQuery` because it prices a different kernel on a different host path.
    `GdnQuery` is vLLM's fused GDN replayed from a captured graph, and this is the
    `transformers` layer that runs `fla`'s chunked delta rule when it is installed and a pure
    torch fallback otherwise. `gdn_impl` is a slice column because the two implementations are
    different kernels, so each has its own utility surface.

    A packed sequence is one row, so `total_tokens` is the only axis.
    """

    direction: str
    num_key_heads: int
    num_value_heads: int
    head_dim: int
    total_tokens: int
    gdn_impl: str
    attn_dtype: str = "bfloat16"
    chunk_size: int = 64
    backend: str | None = _HF_BACKEND

    def __post_init__(self) -> None:
        from .ops.gdn_training import GDN_TRAINING_IMPLS

        if self.direction not in ("forward", "backward"):
            raise KernelCoverageError(
                f"GDN training direction must be 'forward' or 'backward', got {self.direction!r}."
            )
        if self.gdn_impl not in GDN_TRAINING_IMPLS:
            known = ", ".join(GDN_TRAINING_IMPLS)
            raise KernelCoverageError(
                f"Unknown GDN training implementation {self.gdn_impl!r}. Known implementations: {known}."
            )
        for name in ("num_key_heads", "num_value_heads", "head_dim", "total_tokens", "chunk_size"):
            if getattr(self, name) <= 0:
                raise KernelCoverageError(
                    f"GDN training {name} must be positive, got {getattr(self, name)!r}."
                )

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return f"gdn_training_{self.direction}"

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in the GDN training slice order."""
        return (
            self.num_key_heads,
            self.num_value_heads,
            self.head_dim,
            canonical_dtype(self.attn_dtype),
            self.chunk_size,
            self.gdn_impl,
        )

    @property
    def coords(self) -> tuple[float, ...]:
        """Return interpolation coordinates in the GDN training axis order."""
        return (float(self.total_tokens),)


@dataclass(frozen=True)
class MoeQuery:
    """One routed-MoE grouped-GEMM call to price, across every activated expert.

    Separate from `GemmQuery` because `router` stays on that table (the gating decision runs
    before this kernel and is not part of it), while this prices `fused_experts()` itself:
    gate_up + down, with the activated-expert weight-read traffic the dense table's
    `m=token_count` shape cannot express.
    """

    num_tokens: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    dtype: str = "bfloat16"
    backend: str | None = None

    def __post_init__(self) -> None:
        for name in ("num_tokens", "hidden_size", "intermediate_size", "num_experts", "top_k"):
            if getattr(self, name) <= 0:
                raise KernelCoverageError(f"MoE {name} must be positive, got {getattr(self, name)!r}.")

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return "moe"

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in `MOE_OP.slice_columns` order."""
        return (
            self.hidden_size,
            self.intermediate_size,
            self.num_experts,
            self.top_k,
            canonical_dtype(self.dtype),
        )

    @property
    def coords(self) -> tuple[float, ...]:
        """Return interpolation coordinates in `MOE_OP.axis_columns` order."""
        return (float(self.num_tokens),)


@dataclass(frozen=True)
class GdnScanQuery:
    """One Megatron gated-delta-net core call: the causal conv plus fla's chunked scan.

    Megatron's layer runs this core after its projections. It is not `GdnQuery`, which prices
    vLLM's fused GDN from a captured graph, and not `GdnTrainingQuery`, which prices the whole
    HuggingFace layer including its projections. The rank's heads are already divided by TP on
    the query side; `total_tokens` is the only axis.
    """

    direction: str
    num_key_heads: int
    num_value_heads: int
    head_dim: int
    total_tokens: int
    attn_dtype: str = "bfloat16"
    chunk_size: int = 64
    backend: str | None = _FLA_BACKEND

    def __post_init__(self) -> None:
        if self.direction not in ("forward", "backward"):
            raise KernelCoverageError(
                f"GDN scan direction must be 'forward' or 'backward', got {self.direction!r}."
            )
        for name in ("num_key_heads", "num_value_heads", "head_dim", "total_tokens", "chunk_size"):
            if getattr(self, name) <= 0:
                raise KernelCoverageError(
                    f"GDN scan {name} must be positive, got {getattr(self, name)!r}."
                )

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return f"gdn_scan_{self.direction}"

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in the GDN scan slice order."""
        return (
            self.num_key_heads,
            self.num_value_heads,
            self.head_dim,
            canonical_dtype(self.attn_dtype),
            self.chunk_size,
        )

    @property
    def coords(self) -> tuple[float, ...]:
        """Return the interpolation coordinate: the token total."""
        return (float(self.total_tokens),)


@dataclass(frozen=True)
class OptimizerQuery:
    """One fused optimizer step to price, over one rank's parameter shard.

    The only query in this module with no token or shape axis: an Adam step's cost is
    independent of how many tokens produced the gradients. `param_count` is the shard one
    rank updates, which is `total_parameters / (tp * pp * dp)` under a distributed
    optimizer.

    `backend` defaults to `megatron` rather than to the database's `vllm` default, because
    the measured kernel is TE's `FusedAdam` and vLLM has no optimizer at all. A `vllm`-keyed
    optimizer table would describe nothing.
    """

    param_count: int
    optimizer: str = "adam"
    state_kind: str = "master_fp32"
    backend: str | None = _OPTIMIZER_BACKEND

    def __post_init__(self) -> None:
        from .ops.optimizer import OPTIMIZER_STATE_KINDS

        if self.param_count <= 0:
            raise KernelCoverageError(
                f"Optimizer param_count must be positive, got {self.param_count!r}."
            )
        if self.state_kind not in OPTIMIZER_STATE_KINDS:
            known = ", ".join(OPTIMIZER_STATE_KINDS)
            raise KernelCoverageError(
                f"Unknown optimizer state_kind {self.state_kind!r}. Known kinds: {known}."
            )

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return "optimizer_step"

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in `OPTIMIZER_STEP_OP.slice_columns` order."""
        return (self.optimizer, self.state_kind)

    @property
    def coords(self) -> tuple[float, ...]:
        """Return interpolation coordinates in `OPTIMIZER_STEP_OP.axis_columns` order."""
        return (float(self.param_count),)


@dataclass(frozen=True)
class CommQuery:
    """One collective to price, identified by op and by topology.

    `nodes` has no default. A cross-node collective priced against an intra-node table is
    optimistic by roughly the NVLink-to-NIC ratio (9x on H20 here), and a default would
    make that the silent outcome of forgetting the field. The caller states the topology it
    means, and `model_ops.comm_queries` passes `nodes=1` explicitly for the same reason.
    """

    op: str
    world_size: int
    nodes: int
    message_bytes: int
    dtype: str = "bfloat16"
    backend: str | None = _COLLECTIVE_BACKEND

    def __post_init__(self) -> None:
        if self.world_size <= 0:
            raise KernelCoverageError(f"Comm world_size must be positive, got {self.world_size!r}.")
        if self.nodes <= 0:
            raise KernelCoverageError(f"Comm nodes must be positive, got {self.nodes!r}.")
        if self.nodes > self.world_size:
            raise KernelCoverageError(
                f"Comm nodes {self.nodes!r} exceeds world_size {self.world_size!r}, which "
                f"describes no rank placement."
            )
        if self.message_bytes <= 0:
            raise KernelCoverageError(
                f"Comm message_bytes must be positive, got {self.message_bytes!r}."
            )
        # Fail here rather than at lookup: a typo'd op name would otherwise surface as a
        # missing-table coverage error, which reads like an unswept topology.
        if op_for(self.op).family != "collective":
            raise KernelCoverageError(
                f"Comm op {self.op!r} is not a collective. It belongs to family "
                f"{op_for(self.op).family!r}."
            )

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return self.op

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in the collective ops' slice order."""
        return (canonical_dtype(self.dtype), self.world_size, self.nodes)

    @property
    def coords(self) -> tuple[float, ...]:
        """Return interpolation coordinates in the all-reduce op's axis order."""
        return (float(self.message_bytes),)


@dataclass(frozen=True)
class GdnConvQuery:
    """One gated-delta-net causal convolution update to price.

    The channel count is derived from the head geometry exactly as vLLM derives it
    (`MambaStateShapeCalculator.gated_delta_net_state_shape`), so the query cannot disagree
    with the sweep about which convolution was measured. `conv_width` and `conv_dtype` are
    slice columns because the window length and the cache dtype are properties of the layer
    and of the cache configuration rather than of the workload.
    """

    num_key_heads: int
    num_value_heads: int
    head_dim: int
    conv_width: int
    batch_size: int
    conv_dtype: str = "bfloat16"
    backend: str | None = None

    def __post_init__(self) -> None:
        for name in ("num_key_heads", "num_value_heads", "head_dim", "batch_size"):
            if getattr(self, name) <= 0:
                raise KernelCoverageError(
                    f"GDN conv {name} must be positive, got {getattr(self, name)!r}."
                )
        if self.conv_width < 2:
            raise KernelCoverageError(
                f"GDN conv conv_width must be at least 2, got {self.conv_width!r}."
            )

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return "gdn_conv_update"

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in `GDN_CONV_UPDATE_OP.slice_columns` order."""
        return (
            self.num_key_heads,
            self.num_value_heads,
            self.head_dim,
            self.conv_width,
            canonical_dtype(self.conv_dtype),
        )

    @property
    def coords(self) -> tuple[float, ...]:
        """Return interpolation coordinates in `GDN_CONV_UPDATE_OP.axis_columns` order."""
        return (float(self.batch_size),)


@dataclass(frozen=True)
class GdnNormQuery:
    """One gated RMS normalisation of a gated-delta-net layer to price."""

    num_value_heads: int
    head_dim: int
    num_tokens: int
    norm_dtype: str = "bfloat16"
    backend: str | None = None

    def __post_init__(self) -> None:
        for name in ("num_value_heads", "head_dim", "num_tokens"):
            if getattr(self, name) <= 0:
                raise KernelCoverageError(
                    f"GDN norm {name} must be positive, got {getattr(self, name)!r}."
                )

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return "gdn_norm_gated"

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in `GDN_NORM_GATED_OP.slice_columns` order."""
        return (self.num_value_heads, self.head_dim, canonical_dtype(self.norm_dtype))

    @property
    def coords(self) -> tuple[float, ...]:
        """Return interpolation coordinates in `GDN_NORM_GATED_OP.axis_columns` order."""
        return (float(self.num_tokens),)


@dataclass(frozen=True)
class GdnStateQuery:
    """One gated-delta-net prefill state preparation to price.

    `state_dtype` is a slice column rather than a constant: the cache dtype is a deployment
    setting (`mamba_ssm_cache_dtype`), and a table measured at one dtype must not be read as
    the other.
    """

    num_value_heads: int
    head_dim: int
    num_requests: int
    state_dtype: str = "bfloat16"
    backend: str | None = None

    def __post_init__(self) -> None:
        for name in ("num_value_heads", "head_dim", "num_requests"):
            if getattr(self, name) <= 0:
                raise KernelCoverageError(
                    f"GDN state {name} must be positive, got {getattr(self, name)!r}."
                )

    @property
    def op_name(self) -> str:
        """Return the parquet op name this query reads."""
        return "gdn_state_prep"

    @property
    def slice_key(self) -> tuple[Any, ...]:
        """Return the categorical key in `GDN_STATE_PREP_OP.slice_columns` order."""
        return (self.num_value_heads, self.head_dim, canonical_dtype(self.state_dtype))

    @property
    def coords(self) -> tuple[float, ...]:
        """Return interpolation coordinates in `GDN_STATE_PREP_OP.axis_columns` order."""
        return (float(self.num_requests),)


# Union of all concrete query types. Used in signatures that must not branch on the type.
_AnyQuery = (
    GemmQuery
    | AttentionQuery
    | TrainingAttentionQuery
    | HfAttentionQuery
    | GdnQuery
    | GdnTrainingQuery
    | GdnScanQuery
    | GdnConvQuery
    | GdnNormQuery
    | GdnStateQuery
    | ElementwiseQuery
    | HfElementwiseQuery
    | MoeQuery
    | OptimizerQuery
    | CommQuery
)


class KernelDatabase:
    """Lazily loaded perf tables answering shape queries in seconds."""

    def __init__(
        self,
        *,
        root: Path,
        gpu: str,
        gpu_spec: GpuSpec,
        measurement_spec: GpuSpec,
        default_backend: str = _DEFAULT_BACKEND,
        versions: dict[str, str] | None = None,
        utility_surface: str = "shepard",
        interpolate_gemm_k_axis: bool = False,
    ) -> None:
        self._root = root
        self._gpu = gpu
        self._gpu_spec = gpu_spec
        # Spec for the hardware the measurements were collected on. Used to compute
        # utility so grids remain independent of the target GPU.
        self._measurement_spec = measurement_spec
        self._default_backend = default_backend
        self._versions = dict(versions or {})
        self._utility_surface = utility_surface
        self._interpolate_gemm_k_axis = interpolate_gemm_k_axis
        self._tables: dict[tuple[str, str], KernelTable] = {}
        # Cache sol_fn closures so KernelTable.grid() memoization can match on identity.
        # Keyed on the table object itself (not id(table)) so the cache holds a strong
        # reference: same pattern as KernelTable.grid() keying on the callable object.
        self._sol_fns: dict[tuple[KernelTable, tuple[Any, ...]], Callable[[tuple[float, ...]], float]] = {}
        # Resolved floors keyed by `(family, backend)`. Keying on the backend rather than the
        # version directory matters: resolving the version scans that directory, so a
        # path-keyed cache still paid a listdir per query. The family is part of the key
        # because each family holds its own floors.json. The fallback warning is emitted once
        # per pair, not once per query.
        self._floors_by_backend: dict[tuple[str, str], dict[str, float]] = {}

    @classmethod
    def from_root(
        cls,
        root: str | Path,
        *,
        gpu: str,
        gpu_spec: GpuSpec | None = None,
        default_backend: str = _DEFAULT_BACKEND,
        versions: dict[str, str] | None = None,
        utility_surface: str = "shepard",
        interpolate_gemm_k_axis: bool = False,
    ) -> KernelDatabase:
        """
        Open the perf-table tree under `root` for one GPU.

        Args:
            root (str | Path): Directory holding `{gpu}/{family}/{backend}/{version}/`.
            gpu (str): GPU slug or device name. Also selects the bundled spec.
            gpu_spec (GpuSpec | None): Target hardware for SOL. Defaults to the bundled
                spec for `gpu`. Pass explicitly to price on hardware other than the one
                measured.
            default_backend (str): Backend used when a query does not override it.
            versions (dict[str, str] | None): Pin `{backend: version}` when a backend
                directory holds more than one version.
            utility_surface (str): Interpolation strategy name. See `SURFACE_REGISTRY`.
            interpolate_gemm_k_axis (bool): Price a GEMM whose `k` slice was never measured
                by interpolating, linearly in `k`, between the nearest measured slices that
                share its dtype and `n`. A weight-gradient GEMM's `k` is the microbatch's
                token count, so this lets a ragged batch be priced from a swept grid. It is
                off by default because it is a size-axis interpolation, not a measurement;
                it was measured at 6.0% MRE (p90 19%) on the Qwen3.5-4B table.

        Returns:
            KernelDatabase: Ready for queries. No parquet is read until one arrives.
        """
        slug = gpu_slug(gpu)
        measurement_spec = load_gpu_spec(slug)
        return cls(
            root=Path(root),
            gpu=slug,
            gpu_spec=gpu_spec or measurement_spec,
            measurement_spec=measurement_spec,
            default_backend=default_backend,
            versions=versions,
            utility_surface=utility_surface,
            interpolate_gemm_k_axis=interpolate_gemm_k_axis,
        )

    @property
    def gpu_spec(self) -> GpuSpec:
        """Return the hardware spec every SOL is evaluated against."""
        return self._gpu_spec

    def backends(self, op_name: str) -> tuple[str, ...]:
        """
        List backend directories holding measurements for one op.

        Args:
            op_name (str): One of `gemm`, `context_attention`, `generation_attention`.

        Returns:
            tuple[str, ...]: Sorted backend names, empty when the family is absent.
        """
        family = op_for(op_name).family
        family_dir = self._root / self._gpu / family
        if not family_dir.is_dir():
            return ()
        return tuple(sorted(item.name for item in family_dir.iterdir() if item.is_dir()))

    def query_gemm(self, query: GemmQuery) -> float:
        """
        Return the predicted latency in seconds of one GEMM.

        Args:
            query (GemmQuery): Per-rank shape. Backward dgrad and wgrad reuse this same
                table with permuted axes.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query, including when the
                size-axis fallback is off or has no bracket.
        """
        try:
            return self._price(query)
        except KernelCoverageError:
            if not self._interpolate_gemm_k_axis:
                raise
        return self._interpolate_gemm_k(query)

    def query_attention(self, query: AttentionQuery) -> float:
        """
        Return the predicted latency in seconds of one attention call.

        Args:
            query (AttentionQuery): Per-rank shape.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query.
        """
        return self._price(query)

    def query_gdn(self, query: GdnQuery) -> float:
        """
        Return the predicted latency in seconds of one gated-delta-net call.

        Args:
            query (GdnQuery): Per-rank shape and phase.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query.
        """
        return self._price(query)

    def query_gdn_conv(self, query: GdnConvQuery) -> float:
        """
        Return the predicted latency in seconds of one gated-delta-net convolution update.

        Args:
            query (GdnConvQuery): Per-rank channel geometry and decode batch.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query.
        """
        return self._price(query)

    def query_gdn_norm(self, query: GdnNormQuery) -> float:
        """
        Return the predicted latency in seconds of one gated RMS normalisation call.

        Args:
            query (GdnNormQuery): Per-rank width and token count.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query.
        """
        return self._price(query)

    def query_gdn_state(self, query: GdnStateQuery) -> float:
        """
        Return the predicted latency in seconds of one prefill state preparation.

        Args:
            query (GdnStateQuery): Per-rank state geometry and prefilling request count.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query.
        """
        return self._price(query)

    def query_gdn_training(self, query: GdnTrainingQuery) -> float:
        """
        Return the predicted latency in seconds of one HF gated-delta-net layer call.

        Args:
            query (GdnTrainingQuery): Packed token total, direction and implementation.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query.
        """
        return self._price(query)

    def query_gdn_scan(self, query: GdnScanQuery) -> float:
        """
        Return the predicted latency of one Megatron GDN core call.

        Args:
            query (GdnScanQuery): Token total and direction at the rank's head counts.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query.
        """
        return self._price(query)

    def query_moe(self, query: MoeQuery) -> float:
        """
        Return the predicted latency in seconds of one routed-MoE grouped-GEMM call.

        Args:
            query (MoeQuery): Per-rank shape, across every activated expert.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query.
        """
        return self._price(query)

    def query_elementwise(self, query: ElementwiseQuery) -> float:
        """
        Return the predicted latency in seconds of one pointwise kernel call.

        Args:
            query (ElementwiseQuery): Kind and element count. The element count is the
                number of elements *read*. The SOL assumes an equal write.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query.
        """
        return self._price(query)

    def query_hf_elementwise(self, query: HfElementwiseQuery) -> float:
        """
        Return the predicted latency in seconds of one HF `aten` pointwise or copy kernel.

        Args:
            query (HfElementwiseQuery): Kind and per-operand element count.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query.
        """
        return self._price(query)

    def query_training_attention(self, query: TrainingAttentionQuery) -> float:
        """
        Return the predicted latency in seconds of one THD attention call.

        Args:
            query (TrainingAttentionQuery): Packed shape and direction.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query.
        """
        return self._price(query)

    def query_hf_attention(self, query: HfAttentionQuery) -> float:
        """
        Return the predicted latency in seconds of one HF attention call.

        Args:
            query (HfAttentionQuery): Shape, direction and layout.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query.
        """
        return self._price(query)

    def query_optimizer(self, query: OptimizerQuery) -> float:
        """
        Return the predicted latency in seconds of one fused optimizer step.

        Args:
            query (OptimizerQuery): The parameter shard one rank updates.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query.
        """
        return self._price(query)

    def _interpolate_gemm_k(self, query: GemmQuery) -> float:
        """
        Price a GEMM between the measured slices bracketing its `k`, linearly in `k`.

        Only slices that share the query's dtype and `n` are candidates: they differ in a
        size, so the latency is smooth between them, unlike a topology change. Each
        neighbour is priced through its own utility surface, so the interpolation is
        between two modelled latencies rather than between two raw measurements.

        Args:
            query (GemmQuery): The uncovered query.

        Returns:
            float: The interpolated latency in seconds.

        Raises:
            KernelCoverageError: If no measured slice brackets `k`.
        """
        table = self._table("gemm", query.backend)
        dtype, n, k = query.slice_key
        candidates = sorted(
            key[2] for key in table.slice_keys() if key[0] == dtype and key[1] == n
        )
        lower = max((value for value in candidates if value < k), default=None)
        upper = min((value for value in candidates if value > k), default=None)
        if lower is None or upper is None:
            raise KernelCoverageError(
                f"No measured GEMM slices bracket k={k!r} for n={n!r}; the size-axis "
                f"fallback cannot interpolate it."
            )
        low = self._price(replace(query, k=int(lower)))
        high = self._price(replace(query, k=int(upper)))
        return low + (high - low) * (k - lower) / (upper - lower)

    def utility(self, query: _AnyQuery) -> float:
        """
        Return the interpolated utility at one query, for diagnostics.

        Args:
            query (GemmQuery | AttentionQuery | ElementwiseQuery | OptimizerQuery | CommQuery):
                Any query this database can price.

        Returns:
            float: Dimensionless efficiency, roughly in (0, 1]. A value above ~1.2 means
                the SOL formula is missing work rather than that the GPU beat its spec.
        """
        return self._grid(query).utility(query.coords)

    def query_comm(self, query: CommQuery) -> float:
        """
        Return the predicted latency in seconds of one collective.

        Args:
            query (CommQuery): Collective op, topology (`world_size`, `nodes`), and
                per-rank message size.

        Returns:
            float: `SOL(query) / interpolated utility`, in seconds.

        Raises:
            KernelCoverageError: If no table or slice covers the query. Both `world_size`
                and `nodes` are slice columns, so an unswept topology raises here rather
                than being interpolated from a different one.
        """
        return self._price(query)

    def _price(self, query: _AnyQuery) -> float:
        """Return `SOL(query) / interpolated utility` in seconds, for any op.

        One implementation rather than one per family, because the backend must bind
        identically on both sides of the division. `_grid` bakes `query.backend or
        self._default_backend` into the closure it derives utility from, so a numerator that
        resolved the backend differently would take its floor from one backend's floors.json
        while the denominator's utility came from another: a wrong latency that still looks
        self-consistent from either side.
        """
        resolved_backend = query.backend or self._default_backend
        grid = self._grid(query)
        return self._sol(self._gpu_spec, query, query.coords, resolved_backend) / grid.utility(query.coords)

    def _sol(
        self,
        spec: GpuSpec,
        query: _AnyQuery,
        coords: tuple[float, ...],
        backend: str | None = None,
    ) -> float:
        """Return the speed-of-light latency of one query, in seconds."""
        # The op owns the formula. Before this, database and holdout each held their own copy
        # of this binding, and drift between them would have changed utility on one side of the
        # holdout round trip: silently, since both sides would still look self-consistent.
        op = op_for(query.op_name)
        floor_s = 0.0
        if op.fits_floor:
            resolved_backend = backend or self._default_backend
            floor_s = self._floors_for_op(op, resolved_backend).get(op.name, 0.0)
        return op.sol(spec, slice_key=query.slice_key, coords=coords, floor_s=floor_s).latency_s

    def _floors_for_op(self, op: Any, backend: str) -> dict[str, float]:
        """Return the per-op floor map for one op's family and backend.

        Cached per `(family, backend)` pair, not per version directory. Resolving the version
        scans the backend directory, so keying the cache on the resolved path still paid a
        listdir on every query: that made one attention query 2337 us where the interpolation
        inside it is 17 us. The family is part of the key because floors.json lives inside the
        family's own version directory, so reading the attention directory for an all-reduce
        would silently apply a zero floor. Falls back to `FALLBACK_FLOORS_S` (with a warning)
        when floors.json is absent.
        """
        cache_key = (op.family, backend)
        cached = self._floors_by_backend.get(cache_key)
        if cached is not None:
            return cached
        resolved = self._resolve_floors(op, backend)
        self._floors_by_backend[cache_key] = resolved
        return resolved

    def _resolve_floors(self, op: Any, backend: str) -> dict[str, float]:
        """Read floors.json for one op's family and backend, falling back to the hardcoded map."""
        fallback = FALLBACK_FLOORS_S.get(backend, {})
        backend_dir = self._root / self._gpu / op.family / backend
        if not backend_dir.is_dir():
            return fallback
        try:
            version = self._resolve_version(backend_dir, backend, op.name)
        except KernelCoverageError:
            return fallback
        loaded = _load_floors(backend_dir / version, backend=backend, warn_missing=True)
        return loaded if loaded is not None else fallback

    def _grid(self, query: _AnyQuery) -> UtilitySurface:
        resolved_backend = query.backend or self._default_backend
        table = self._table(query.op_name, query.backend)
        cache_key = (table, query.slice_key)
        sol_fn = self._sol_fns.get(cache_key)
        if sol_fn is None:
            frozen_query = query
            frozen_spec = self._measurement_spec
            frozen_backend = resolved_backend

            def sol_fn(coords: tuple[float, ...]) -> float:
                return self._sol(frozen_spec, frozen_query, coords, frozen_backend)

            self._sol_fns[cache_key] = sol_fn
        return table.grid(query.slice_key, sol_fn, surface=self._utility_surface)

    def _table(self, op_name: str, backend: str | None) -> KernelTable:
        resolved = backend or self._default_backend
        cache_key = (op_name, resolved)
        cached = self._tables.get(cache_key)
        if cached is not None:
            return cached
        op = op_for(op_name)
        backend_dir = self._root / self._gpu / op.family / resolved
        if not backend_dir.is_dir():
            measured = ", ".join(self.backends(op_name)) or "none"
            raise KernelCoverageError(
                f"No {op_name} perf tables for backend {resolved!r} under {backend_dir}. "
                f"Measured backends: {measured}. "
                f"Run srl-profile kernels run --family {op.family} to create them."
            )
        version = self._resolve_version(backend_dir, resolved, op_name)
        table_path = backend_dir / version / f"{op_name}_perf.parquet"
        table = KernelTable.load(table_path, op)
        for device in table.devices():
            device_slug = gpu_slug(device)
            if device_slug != self._gpu:
                raise KernelCoverageError(
                    f"Perf table {table_path!r} contains rows for device {device!r} "
                    f"(slug {device_slug!r}) but was loaded under directory slug {self._gpu!r}."
                )
        self._tables[cache_key] = table
        return table

    def _resolve_version(self, backend_dir: Path, backend: str, op_name: str) -> str:
        pinned = self._versions.get(backend)
        if pinned is not None:
            return pinned
        candidates = sorted(item.name for item in backend_dir.iterdir() if item.is_dir())
        if not candidates:
            raise KernelCoverageError(
                f"Backend directory {backend_dir} holds no version subdirectory. "
                f"Run srl-profile kernels run to create one."
            )
        if len(candidates) > 1:
            raise KernelCoverageError(
                f"Backend {backend!r} has {len(candidates)} versions for {op_name}: "
                f"{', '.join(candidates)}. Pass versions={{{backend!r}: ...}} to pick one."
            )
        return candidates[0]
