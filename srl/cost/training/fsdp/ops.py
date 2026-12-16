"""
The per-block kernel inventory of one FSDP rank, as data.

`megatron/ops.MegatronTrainingOps` prices a whole Megatron microbatch with layer-count multipliers. An FSDP
step is built per transformer block instead, because each block is its own all-gather, compute and
reduce-scatter unit. This module therefore answers one question: which kernels does block `index`
run, and how many times per step.

Differences from the Megatron inventory:

- Every query is for a single block, so no multiplier carries a layer count.
- Each block has a kind. A hybrid model alternates gated delta net blocks with softmax attention
  blocks, and a block only pays for the kernels its kind runs.
- Parameters are not sharded by tensor parallelism. FSDP shards state across the world instead.

Recompute is a flag on the inventory. Under `recompute="full"` the forward GEMMs execute twice per
step and every pointwise kernel executes three times, so those multipliers carry the pass count.
Attention multipliers count repeated sequence lengths only, so the caller places the replay.
Attention is priced from the HF `flash_attention_2` table, because an FSDP model built on
`transformers` runs those kernels rather than Transformer Engine's.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ....profiler.hf import model_descriptor_from_yaml
from ....profiler.kernel.grid.attention import rank_head_counts
from ....profiler.kernel.grid.gdn import gdn_head_counts
from ....profiler.kernel.grid.gemm import (
    linear_attention_gemm_shapes,
    logits_gemm_shape,
    transformer_gemm_shapes,
)
from ....profiler.kernel.grid.shape import GemmShape
from ....profiler.kernel.utils.model_dims import model_head_dim, model_intermediate_size
from ....profiler.schema import ModelDescriptor, ProfileValidationError
from ...kernel.database import (
    CommQuery,
    ElementwiseQuery,
    GdnTrainingQuery,
    GemmQuery,
    HfAttentionQuery,
    HfElementwiseQuery,
    OptimizerQuery,
)
from ...kernel.hardware import dtype_bytes
from ...kernel.ops.attention_hf import HF_ATTENTION_LAYOUTS

ATTENTION = "attention"
GDN = "gdn"

HF_PLUMBING_LAUNCHES_PER_LAYER: dict[str, int] = {
    "mul": 71,
    "add": 25,
    "copy": 40,
    "reduce": 21,
    "pow": 8,
    "neg": 6,
}
"""HF `aten` launch counts per transformer layer, by kind.

Measured by tracing rank 0 of an FSDP step at 8192 tokens. The trace's unmatched kernels
classify to 71 multiplies, 25 adds and 40 copies per layer. The fixed weight and
optimizer-state concatenations are not here; they are the builder's
`fixed_plumbing_s`. The trace that produced the counts is
`outputs/profile/qwen3_8b/fsdp/raw/fsdp/0bb4f1650aabcff3/trace_step.json`.
"""

GDN_CHUNK_TOKENS = 64
"""Tokens per recurrence chunk. Both the `fla` kernel and the eager fallback chunk at 64."""

@dataclass(frozen=True)
class HostStall:
    """Host time a GDN layer adds beyond its kernels, split by what the dispatch loops over.

    Args:
        per_pass_s (float): Fixed cost of one layer pass, independent of its shape.
        per_chunk_pass_s (float): Additional cost per 64-token recurrence chunk.
    """

    per_pass_s: float = 0.0
    per_chunk_pass_s: float = 0.0

    def __post_init__(self) -> None:
        if self.per_pass_s < 0.0 or self.per_chunk_pass_s < 0.0:
            raise ValueError("Host stall coefficients must be non-negative.")

    def seconds(self, layers: int, passes: int, chunks: int) -> float:
        """Return the stall over `layers` GDN layers, `passes` each, `chunks` per pass."""
        return layers * passes * (self.per_pass_s + self.per_chunk_pass_s * chunks)


HOST_STALL_BY_GDN_IMPL: dict[str, HostStall] = {
    # The eager fallback issues a Python recurrence step per 64-token chunk, and that
    # dispatch does not overlap with the device.
    "eager": HostStall(per_chunk_pass_s=2.45e-4),
    # `fla` runs the chunk loop inside one fused kernel, so only the per-layer call costs
    # host time.
    "fla": HostStall(per_pass_s=3.5e-3),
}
"""Device idle one GDN layer costs beyond its kernels, by implementation.

Measured on Qwen3.5-4B by sampling NVML utilization against the sidecar's step starts,
never by the profiler, across three shapes that separate the loops:

- eager, packed row of 16384 tokens: 4.5 s per microbatch over 24 layers and three
  passes, i.e. 256 chunks each. 49152 tokens pays 13.7 s. Both give 0.24-0.25 ms per
  chunk-pass.
- eager, padded `[4, 8192, hidden]` batch: 2.2 s. The batch dimension is vectorized and
  only the sequence dimension is chunked, so its 128 chunks predict 2.26 s, which bounds
  the same coefficient from a different layout.
- fla, the same padded batch: 0.25 s, which is one fixed cost per layer pass.

The offloaded optimizer's own idle is excluded: it is charged separately. This is host
time and belongs in series with the device schedule, not inside another kernel.
Re-measure it for a different model family or transformers version: the number describes
this implementation's dispatch, not the GPU.
"""

OFFLOAD_OPTIMIZER_S_PER_PARAMETER = 3.4e-9
"""Host seconds per sharded parameter for one `CPUOffloadPolicy` optimizer step.

Measured by running one FSDP cell twice, with the policy on and off: the wall-clock
difference is host time and the device occupancy is unchanged, which is what makes a
single per-parameter coefficient the right shape. It covers moving the reduced gradients
to the pinned CPU copy, `torch.optim.AdamW` over the shard, and staging the updated
parameters back. The coefficient is per rank, so the caller divides the global parameter
count by the world size first.
"""

# Descriptor keys that carry a routed expert count. Any nonzero value marks a mixture-of-experts model.
_MOE_EXPERT_KEYS = ("num_experts", "num_local_experts", "n_routed_experts")


class FsdpTrainingOps:
    """Per-block kernel queries for one FSDP rank."""

    def __init__(
        self,
        model: ModelDescriptor,
        *,
        recompute: str = "full",
        dtype: str = "bfloat16",
        gradient_dtype: str = "float32",
        layout: str = "thd",
        gdn_impl: str = "fla",
        sequence_parallel: int = 1,
        optimizer_offload: bool = False,
        host_stall: HostStall | None = None,
        offload_s_per_parameter: float = OFFLOAD_OPTIMIZER_S_PER_PARAMETER,
    ) -> None:
        """
        Build the per-block inventory for `model` at tensor parallel degree 1.

        Args:
            model (ModelDescriptor): Architecture read from a checkpoint.
            recompute (str): ``"full"`` replays each block's forward during backward. ``"none"`` does not.
            dtype (str): Activation dtype, which keys every pointwise and attention query.
            gradient_dtype (str): Gradient dtype, which sizes the reduce-scatter message.
            layout (str): ``"thd"`` prices attention per packed sequence with `flash_attn_varlen_func`.
                ``"bshd"`` prices one padded batch with `flash_attn_func`.
            gdn_impl (str): ``"fla"`` or ``"eager"``, selecting the GDN training table.
            sequence_parallel (int): Ulysses degree. Attention runs with ``heads / sp`` on the
                global sequence, and one all-to-all pair is charged per pass. The GDN layers
                are not redistributed.
            optimizer_offload (bool): ``torch.distributed.fsdp.CPUOffloadPolicy``, which moves the
                optimizer step to the host. It costs the step host time and changes no GPU kernel.
            offload_s_per_parameter (float): Host seconds per sharded parameter for the
                offloaded optimizer step. The code default is the host it was measured on;
                a different host supplies its own through a `HostCalibration`.
            host_stall (HostStall | None): Device idle the GDN layer adds beyond its kernels.
                None takes the calibrated value for `gdn_impl`; pass an explicit one for a
                different model family or transformers version.

        Raises:
            ValueError: If `recompute`, `layout` or `gdn_impl` is outside its allowed set.
            ProfileValidationError: If the architecture is incomplete, the model is a mixture of experts,
                or a hybrid model carries no `full_attention_interval` greater than one.
        """
        if recompute not in ("full", "none"):
            raise ValueError(f"recompute must be 'full' or 'none', got {recompute!r}.")
        if layout not in HF_ATTENTION_LAYOUTS:
            raise ValueError(f"layout must be one of {HF_ATTENTION_LAYOUTS}, got {layout!r}.")
        if gdn_impl not in ("fla", "eager"):
            raise ValueError(f"gdn_impl must be 'fla' or 'eager', got {gdn_impl!r}.")
        if sequence_parallel <= 0:
            raise ValueError(f"sequence_parallel must be positive, got {sequence_parallel!r}.")
        if model.num_layers is None or model.hidden_size is None:
            raise ProfileValidationError("FSDP inventory needs num_layers and hidden_size.")
        moe_keys = [key for key in _MOE_EXPERT_KEYS if model.extra.get(key)]
        if moe_keys:
            raise ProfileValidationError(
                f"Model {model.name!r} is a mixture of experts ({moe_keys[0]}={model.extra[moe_keys[0]]!r}). "
                f"The FSDP inventory prices dense blocks only and has no expert parallel path yet."
            )
        self._model = model
        self._num_layers = int(model.num_layers)
        self._hidden_size = int(model.hidden_size)
        self._recompute = recompute
        self._dtype = dtype
        self._gradient_dtype = gradient_dtype
        self._layout = layout
        self._gdn_impl = gdn_impl
        self._sequence_parallel = int(sequence_parallel)
        self._optimizer_offload = bool(optimizer_offload)
        self._host_stall = HOST_STALL_BY_GDN_IMPL[gdn_impl] if host_stall is None else host_stall
        if offload_s_per_parameter < 0.0:
            raise ValueError(
                f"offload_s_per_parameter must be non-negative, got {offload_s_per_parameter!r}."
            )
        self._offload_s_per_parameter = float(offload_s_per_parameter)
        self._attention_shapes = transformer_gemm_shapes(model, tensor_parallel=1)
        self._gdn_shapes = linear_attention_gemm_shapes(model, tensor_parallel=1)
        # The GDN training layer includes its in/out projections, so only the MLP shapes are
        # charged from the GEMM table. Charging the whole linear shape set would double count.
        self._gdn_mlp_shapes = tuple(
            shape for shape in self._gdn_shapes if shape.name in ("gate_up_proj", "down_proj")
        )
        self._num_heads, self._num_kv_heads = rank_head_counts(model, tensor_parallel=1)
        if self._num_heads % self._sequence_parallel or self._num_kv_heads % self._sequence_parallel:
            raise ProfileValidationError(
                f"Ulysses degree {self._sequence_parallel} must divide the query and key/value "
                f"heads ({self._num_heads}/{self._num_kv_heads})."
            )
        self._head_dim = model_head_dim(model)
        self._intermediate_size = model_intermediate_size(model)
        self._qk_layernorm = bool(model.extra.get("qk_layernorm", False))
        self._parameter_count = model.parameter_count
        interval = model.extra.get("full_attention_interval")
        if self._gdn_shapes and (interval is None or int(interval) <= 1):
            raise ProfileValidationError(
                f"Model {model.name!r} has gated delta net projections but full_attention_interval is "
                f"{interval!r}. A hybrid model needs an interval greater than 1 to place its attention blocks."
            )
        if self._gdn_shapes:
            self._interval: int | None = int(interval)
            self._attention_layers = self._num_layers // self._interval
            self._gdn_layers = self._num_layers - self._attention_layers
            self._gdn_heads: tuple[int, int, int] | None = gdn_head_counts(model, tensor_parallel=1)
        else:
            self._interval = None
            self._attention_layers = self._num_layers
            self._gdn_layers = 0
            self._gdn_heads = None
        logits = logits_gemm_shape(model, tensor_parallel=1)
        self._logits_n = logits.n
        self._logits_k = logits.k

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        recompute: str = "full",
        dtype: str = "bfloat16",
        gradient_dtype: str = "float32",
        layout: str = "thd",
        gdn_impl: str = "fla",
        sequence_parallel: int = 1,
        optimizer_offload: bool = False,
        base_dir: Path | None = None,
    ) -> FsdpTrainingOps:
        """Read the architecture from a HuggingFace checkpoint and build the inventory."""
        model = model_descriptor_from_yaml(str(path), base_dir=base_dir or Path.cwd())
        return cls(
            model,
            recompute=recompute,
            dtype=dtype,
            gradient_dtype=gradient_dtype,
            layout=layout,
            gdn_impl=gdn_impl,
            sequence_parallel=sequence_parallel,
            optimizer_offload=optimizer_offload,
        )

    @property
    def num_layers(self) -> int:
        """Return the transformer block count."""
        return self._num_layers

    @property
    def attention_layers(self) -> int:
        """Return how many blocks run softmax attention."""
        return self._attention_layers

    @property
    def gdn_layers(self) -> int:
        """Return how many blocks run a gated delta net (0 for a pure softmax model)."""
        return self._gdn_layers

    @property
    def recompute(self) -> str:
        """Return the recompute mode (``"full"`` or ``"none"``)."""
        return self._recompute

    @property
    def dtype(self) -> str:
        """Return the activation dtype."""
        return self._dtype

    @property
    def gradient_dtype(self) -> str:
        """Return the gradient dtype."""
        return self._gradient_dtype

    @property
    def layout(self) -> str:
        """Return the attention layout (``"thd"`` or ``"bshd"``)."""
        return self._layout

    def layer_kind(self, index: int) -> str:
        """
        Return which token mixer block `index` runs.

        A hybrid model runs softmax attention on every `full_attention_interval`-th block, counting
        from one, and a gated delta net on the rest.

        Args:
            index (int): Zero-based block index.

        Returns:
            str: ``"attention"`` or ``"gdn"``.

        Raises:
            IndexError: If `index` is outside ``[0, num_layers)``.
        """
        if not 0 <= index < self._num_layers:
            raise IndexError(f"Layer index {index!r} is outside [0, {self._num_layers}).")
        if self._interval is None or (index + 1) % self._interval == 0:
            return ATTENTION
        return GDN

    def forward_gemm_queries(self, index: int, token_count: int) -> tuple[tuple[GemmQuery, int], ...]:
        """
        Return block `index`'s forward GEMM queries, each with its per-step multiplier.

        Under ``recompute="full"`` the multiplier is two, because the replay during backward
        executes every forward GEMM again.

        Args:
            index (int): Zero-based block index.
            token_count (int): Tokens this rank runs through the block.

        Returns:
            tuple[tuple[GemmQuery, int], ...]: ``(query, multiplier)`` pairs.
        """
        passes = 2 if self._recompute == "full" else 1
        return tuple(
            (GemmQuery(m=token_count, n=shape.n, k=shape.k, dtype=self._dtype), passes)
            for shape in self._projection_shapes(index)
        )

    def backward_gemm_queries(self, index: int, token_count: int) -> tuple[tuple[GemmQuery, int], ...]:
        """
        Return block `index`'s dgrad and wgrad GEMM queries, one of each per projection.

        The two families key different slices. A forward ``(n, k)`` projection has dgrad
        ``(m=tok, n=k, k=n)`` and wgrad ``(m=n, n=k, k=tok)``.

        Args:
            index (int): Zero-based block index.
            token_count (int): Tokens this rank runs through the block.

        Returns:
            tuple[tuple[GemmQuery, int], ...]: ``(query, multiplier)`` pairs, every multiplier one.
        """
        shapes = self._projection_shapes(index)
        dgrad = tuple((GemmQuery(m=token_count, n=shape.k, k=shape.n, dtype=self._dtype), 1) for shape in shapes)
        wgrad = tuple((GemmQuery(m=shape.n, n=shape.k, k=token_count, dtype=self._dtype), 1) for shape in shapes)
        return dgrad + wgrad

    def attention_queries(
        self,
        index: int,
        lengths: Sequence[int],
        direction: str,
    ) -> tuple[tuple[HfAttentionQuery, int], ...]:
        """
        Return block `index`'s attention queries for this inventory's layout.

        Under ``"thd"`` a varlen kernel never attends across a `cu_seqlens` boundary, so a packed
        batch is charged per sequence and the multiplier counts how often a length repeats. Under
        ``"bshd"`` the batch is one padded call over ``len(lengths)`` rows of the longest length.
        The recompute replay is not folded in, so the caller prices it with a second
        ``"forward"`` call.

        Args:
            index (int): Zero-based block index.
            lengths (Sequence[int]): Per-sequence lengths this rank runs together.
            direction (str): ``"forward"`` or ``"backward"``.

        Returns:
            tuple[tuple[HfAttentionQuery, int], ...]: ``(query, multiplier)`` pairs, sorted by
                length under ``"thd"`` and a single pair under ``"bshd"``. Empty when block
                `index` runs a gated delta net.

        Raises:
            ValueError: If `lengths` is empty.
        """
        self._require_lengths(lengths)
        if self.layer_kind(index) != ATTENTION:
            return ()
        if self._layout == "bshd":
            return (
                (
                    self._attention_query(
                        direction,
                        len(lengths),
                        max(int(length) for length in lengths) * self._sequence_parallel,
                    ),
                    1,
                ),
            )
        counts = Counter(int(length) for length in lengths)
        return tuple(
            (
                self._attention_query(direction, 1, length * self._sequence_parallel),
                repeats,
            )
            for length, repeats in sorted(counts.items())
        )

    def gdn_queries(
        self,
        index: int,
        lengths: Sequence[int],
        *,
        direction: str = "forward",
    ) -> tuple[tuple[GdnTrainingQuery, int], ...]:
        """
        Return block `index`'s gated delta net queries, empty when it runs softmax attention.

        The table prices the whole HF GDN layer, including its input and output projections,
        convolution, gated norm and delta rule. The block's remaining MLP projections stay on
        the GEMM table, so this query is charged once per phase rather than with a folded pass
        multiplier.

        The layout decides the call: a packed row is one layer call over every token it holds,
        while a padded `[batch, seq, hidden]` tensor runs the layer over each row separately.
        The recurrence and its backward are superlinear in sequence length, so pricing the
        padded batch as one packed call of `count * length` tokens overstates it.

        Args:
            index (int): Zero-based block index.
            lengths (Sequence[int]): Per-sequence lengths this rank runs together.
            direction (str): ``"forward"`` or ``"backward"``.

        Returns:
            tuple[tuple[GdnTrainingQuery, int], ...]: ``(query, repeats)`` pairs, one per
                distinct length under ``"bshd"`` and a single pair under ``"thd"``.

        Raises:
            ValueError: If `lengths` is empty or `direction` is unknown.
        """
        self._require_lengths(lengths)
        if direction not in ("forward", "backward"):
            raise ValueError(f"GDN direction must be 'forward' or 'backward', got {direction!r}.")
        if self.layer_kind(index) != GDN or self._gdn_heads is None:
            return ()
        key_heads, value_heads, head_dim = self._gdn_heads

        def query(tokens: int) -> GdnTrainingQuery:
            return GdnTrainingQuery(
                direction=direction,
                num_key_heads=key_heads,
                num_value_heads=value_heads,
                head_dim=head_dim,
                total_tokens=int(tokens),
                gdn_impl=self._gdn_impl,
                attn_dtype=self._dtype,
            )

        if self._layout == "bshd":
            counts = Counter(int(length) for length in lengths)
            return tuple(
                (query(length), repeats) for length, repeats in sorted(counts.items())
            )
        return ((query(sum(lengths)), 1),)

    def elementwise_queries(self, index: int, token_count: int) -> tuple[tuple[ElementwiseQuery, int], ...]:
        """
        Return block `index`'s pointwise kernel queries, each charged once per pass.

        Backward is charged at forward cost, so the multiplier is three under ``recompute="full"``
        (forward, replay, backward) and two otherwise. Every block runs two RMSNorms and one SwiGLU.
        Only softmax attention blocks add RoPE and the optional q/k norms. Residual adds and tensor
        plumbing are not charged.

        Args:
            index (int): Zero-based block index.
            token_count (int): Tokens this rank runs through the block.

        Returns:
            tuple[tuple[ElementwiseQuery, int], ...]: ``(query, multiplier)`` pairs.
        """
        norm_elements = token_count * self._hidden_size
        kernels: list[tuple[str, int]] = [
            ("rms_norm", norm_elements),
            ("rms_norm", norm_elements),
        ]
        if self.layer_kind(index) == ATTENTION:
            query_elements = token_count * self._num_heads * self._head_dim
            key_elements = token_count * self._num_kv_heads * self._head_dim
            kernels.append(("rotary_embedding", query_elements))
            kernels.append(("rotary_embedding", key_elements))
            if self._qk_layernorm:
                kernels.append(("qk_norm", query_elements))
                kernels.append(("qk_norm", key_elements))
        kernels.append(("silu_and_mul", token_count * self._intermediate_size))
        passes = self._pointwise_passes()
        return tuple(
            (ElementwiseQuery(op_kind=kind, n_elements=n_elements, dtype=self._dtype), passes)
            for kind, n_elements in kernels
        )

    def plumbing_queries(self, token_count: int) -> tuple[tuple[HfElementwiseQuery, int], ...]:
        """
        Return the per-layer HF pointwise launch aggregates for one microbatch.

        The trace's unmatched `mul`, `add` and `copy` kernels are charged from the HF table, one
        query per kind with the measured per-layer launch count. The builder multiplies each
        count by the layer count.

        Args:
            token_count (int): Tokens this rank runs through the model body.

        Returns:
            tuple[tuple[HfElementwiseQuery, int], ...]: `(query, per-layer count)` pairs.
        """
        return tuple(
            (
                HfElementwiseQuery(
                    op_kind=kind,
                    n_elements=token_count * self._hidden_size,
                    dtype=self._dtype,
                ),
                count,
            )
            for kind, count in HF_PLUMBING_LAUNCHES_PER_LAYER.items()
        )

    def logits_queries(self, token_count: int) -> tuple[tuple[GemmQuery, int], ...]:
        """
        Return the logits projection queries, charged once per step.

        Training computes logits for every position, so ``m`` is the token count. Only the
        forward is charged here. The logits wgrad's ``(hidden, token_count)`` slice is absent
        from the measured GEMM table, and the Megatron composition omits it for the same
        reason. The dgrad is also absent.

        Args:
            token_count (int): Tokens this rank runs through the head.

        Returns:
            tuple[tuple[GemmQuery, int], ...]: ``(query, multiplier)`` pairs, every multiplier one.
        """
        return ((GemmQuery(m=token_count, n=self._logits_n, k=self._logits_k, dtype=self._dtype), 1),)

    def optimizer_query(self, parameter_count: int, world_size: int) -> OptimizerQuery:
        """
        Return the fused optimizer step query over one rank's parameter shard.

        FSDP shards parameters, gradients and optimizer state across the whole world, so the shard
        a rank updates is ``parameter_count / world_size``.

        Args:
            parameter_count (int): Parameters the step updates across all ranks.
            world_size (int): Ranks the state is sharded over.

        Returns:
            OptimizerQuery: The query for one rank's shard.

        Raises:
            ValueError: If `world_size` is not positive.
        """
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size!r}.")
        return OptimizerQuery(param_count=max(int(parameter_count) // world_size, 1))

    def host_stall_s(self, lengths: Sequence[int]) -> float:
        """
        Return the host stall one microbatch pays beyond its device schedule.

        The recurrence loops over chunks of the sequence dimension. A packed `thd` row is
        one sequence, so its chunks are its token count; a padded `bshd` batch chunks each
        row and vectorizes the batch, so only the longest row counts. The value covers
        every GDN layer pass, including the recompute replay.

        Args:
            lengths (Sequence[int]): Per-sequence lengths this rank runs together.

        Returns:
            float: Host seconds for this microbatch. Zero for a dense model and for an
                implementation whose dispatch overlaps.

        Raises:
            ValueError: If `lengths` is empty.
        """
        if self._gdn_layers == 0:
            return 0.0
        self._require_lengths(lengths)
        per_row = (
            sum(int(length) for length in lengths)
            if self._layout == "thd"
            else max(int(length) for length in lengths)
        )
        chunks = -(-per_row // GDN_CHUNK_TOKENS)
        passes = 3 if self._recompute == "full" else 2
        return self._host_stall.seconds(self._gdn_layers, passes, chunks)

    def offload_optimizer_s(self, parameter_count: int, world_size: int) -> float:
        """
        Return the host-side cost of one optimizer step over one rank's shard on the CPU.

        Only meaningful with `optimizer_offload=True`: the device optimizer is priced from
        its kernel table instead, and charging both would count one step twice.

        Args:
            parameter_count (int): Parameters the step updates across all ranks.
            world_size (int): Ranks the state is sharded over.

        Returns:
            float: Host seconds for the copies, the CPU update and the staging back.

        Raises:
            ValueError: If the inventory does not offload the optimizer, or `world_size`
                is not positive.
        """
        if not self._optimizer_offload:
            raise ValueError(
                "offload_optimizer_s is only defined when optimizer_offload=True; the "
                "device optimizer is priced from the kernel table."
            )
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size!r}.")
        shard = max(int(parameter_count) // world_size, 1)
        return shard * self._offload_s_per_parameter

    @property
    def optimizer_offload(self) -> bool:
        """Return whether the optimizer step runs on the host."""
        return self._optimizer_offload

    def block_and_root_parameter_counts(self) -> tuple[int, int]:
        """
        Split the model's parameters into one block's share and the root's share.

        The root holds the embedding and the lm head, approximated as two vocabulary-sized matrices
        of width `hidden_size`. The remainder is divided evenly over the blocks.

        Returns:
            tuple[int, int]: ``(parameters per block, parameters in the root)``.

        Raises:
            ProfileValidationError: If the descriptor carries no parameter count.
        """
        if self._parameter_count is None:
            raise ProfileValidationError("FSDP inventory needs parameter_count to split blocks from the root.")
        vocab = int(self._model.extra.get("vocab_size", 0))
        root = 2 * vocab * self._hidden_size if vocab else 0
        block = max((self._parameter_count - root) // self._num_layers, 1)
        return block, root

    def _projection_shapes(self, index: int) -> tuple[GemmShape, ...]:
        """Return the per-rank GEMM shapes of block `index` that stay on the GEMM table."""
        return self._attention_shapes if self.layer_kind(index) == ATTENTION else self._gdn_mlp_shapes

    def _attention_query(self, direction: str, batch_size: int, seq_len: int) -> HfAttentionQuery:
        """Return one HF attention query of this inventory's heads, dtype and layout."""
        return HfAttentionQuery(
            direction=direction,
            num_heads=self._num_heads // self._sequence_parallel,
            num_kv_heads=self._num_kv_heads // self._sequence_parallel,
            head_dim=self._head_dim,
            batch_size=batch_size,
            seq_len=seq_len,
            layout=self._layout,
            attn_dtype=self._dtype,
        )

    def all_to_all_query(self, total_tokens: int) -> CommQuery | None:
        """
        Return the Ulysses all-to-all for one attention pass, or None without sequence parallelism.

        The collective exchanges heads for sequence across `sequence_parallel` ranks. Its
        per-rank send buffer is the local token count times every query head times the head
        dimension, because every rank sends one contiguous shard per peer.

        Args:
            total_tokens (int): Local tokens this rank runs through the attention block.

        Returns:
            CommQuery | None: The NCCL all-to-all query, or None at degree one.
        """
        if self._sequence_parallel <= 1:
            return None
        message_bytes = total_tokens * self._num_heads * self._head_dim * dtype_bytes(self._dtype)
        return CommQuery(
            op="all_to_all",
            world_size=self._sequence_parallel,
            nodes=1,
            message_bytes=max(int(message_bytes), 1),
            dtype=self._dtype,
            backend="nccl",
        )

    @property
    def sequence_parallel(self) -> int:
        """Return the Ulysses degree this inventory was built for."""
        return self._sequence_parallel

    def _pointwise_passes(self) -> int:
        """Return how many times a pointwise kernel runs per step."""
        return 3 if self._recompute == "full" else 2

    @staticmethod
    def _require_lengths(lengths: Sequence[int]) -> None:
        """Raise if a microbatch holds no sequence."""
        if not lengths:
            raise ValueError("A training microbatch must hold at least one sequence.")
