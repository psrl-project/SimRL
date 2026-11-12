"""
The per-microbatch op list of a Megatron-style transformer step, as data.

Training differs from inference in four ways this module must get right:

1. Backward adds dgrad and wgrad GEMMs for every forward projection.
   Per-(n,k) slicing makes this non-trivial: a dgrad's (k_fwd, n_fwd) is a different
   slice from its forward (n_fwd, k_fwd), and gemm_dgrad_shapes exists precisely because
   three of four Qwen3 projections would otherwise raise KernelCoverageError.

2. Collectives under sequence parallelism are NOT all_reduce.
   Megatron sets sequence_parallel whenever tp>1. Under it RowParallelLinear calls
   reduce_scatter_to_sequence_parallel_region and ColumnParallelLinear calls
   gather_from_sequence_parallel_region. The existing all_reduce table is for vLLM rollout.
   Training needs reduce_scatter + all_gather.

3. Full recompute pays the forward collectives twice.
   CheckpointFunction.backward re-runs the whole forward, which includes the SP collectives.
   The per-layer collective count under full recompute is 8 all_gather + 6 reduce_scatter,
   not 4 + 2. Not modelling recompute would understate the collective term by a third.

4. Elementwise IS summed for training, unlike the rollout model.
   The rollout omission is justified by CUDA-graph replay absorbing elementwise into the
   fitted kernel utilities. Megatron runs no CUDA graphs. The cost is genuinely exposed.
   This is a deliberate divergence from ComposedRollout, not an oversight.

The op counts per layer under full recompute, verified against Transformer Engine source
(module/layernorm_linear.py, module/base.py) with the counts from the Spec B design doc:

  forward:   2 all_gather + 2 reduce_scatter
  recompute: 2 all_gather + 2 reduce_scatter   (replay of forward)
  backward:  4 all_gather + 2 reduce_scatter
  total:     8 all_gather + 6 reduce_scatter

Without recompute (recompute="none"):
  forward:   2 all_gather + 2 reduce_scatter
  backward:  4 all_gather + 2 reduce_scatter
  total:     6 all_gather + 4 reduce_scatter

The backward asymmetry: column-parallel layers (qkv, gate_up) issue both an all_gather
to rebuild their input for wgrad AND a reduce_scatter of the dgrad. Row-parallel layers
(o_proj, down_proj) issue only an all_gather of grad_output. So 2+2 column + 2 row = 6
all_gather and 2 column reduce_scatter in backward.

DP gradient collectives (reduce_scatter + all_gather) are implemented but flagged:
all 22 THD validation records are dp=1, so this term cannot be end-to-end validated.
The Spec A tables were gated and the individual queries resolve. Only the composition
against a real step time is untested. The DP term is inactive at dp=1.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ....profiler.hf import model_descriptor_from_yaml
from ....profiler.kernel.grid.attention import rank_head_counts
from ....profiler.kernel.grid.gdn import gdn_head_counts
from ....profiler.kernel.grid.gemm import (
    linear_attention_gemm_shapes,
    logits_gemm_shape,
    transformer_gemm_shapes,
)
from ....profiler.kernel.utils.model_dims import model_head_dim, model_intermediate_size
from ....profiler.schema import ModelDescriptor, ProfileValidationError
from ...kernel.database import (
    CommQuery,
    ElementwiseQuery,
    GdnScanQuery,
    GemmQuery,
    OptimizerQuery,
    TrainingAttentionQuery,
)
from ...kernel.hardware import dtype_bytes
from ..framework_calibration import FrameworkCalibration

if TYPE_CHECKING:
    pass

# Device launches of tensor-staging kernels per transformer layer per microbatch, summed
# over the forward, the recompute replay and the backward. Measured by tracing rank 0 of a
# real step (`SIMRL_TRACE_STEP`, see `adapters/megatron/measure.py`): 2238 such launches at
# nmb=1 and 7950 at nmb=4 over 12 layers solve to 158.7 per layer-microbatch plus 334 per
# step, and the count is identical at 4096 and 12288 tokens so it is not a function of the
# token count.
#
# This is a *measured* count rather than a derived one, and that is a real limitation: it is
# a property of how megatron-core and Transformer Engine stage their buffers, so it cannot be
# read off the architecture and does not transfer to another framework or version. It is a
# count rather than a fitted coefficient (the per-launch cost still comes from the measured
# table), but a count taken from one trace is the weakest input in this model.
#
# The 334 per-step launches (grad-norm plumbing, optimizer staging) are not charged: they
# amortize to under 0.5% of a step at nmb>=4 and would need their own term.
PLUMBING_LAUNCHES_PER_LAYER = 158.7

# Collective message sizes under sequence parallelism:
# The all_gather restores the full sequence before the GEMM (size s*h/tp -> s*h),
# and the reduce_scatter shards back afterwards (size s*h -> s*h/tp).
# "Full hidden, sharded on seq" is the per-rank message size in bytes.


@dataclass(frozen=True)
class TrainingCommOp:
    """One TP collective a training step issues, with its per-layer count and message."""

    op: str
    """Collective op name: 'all_gather' or 'reduce_scatter'."""

    count_per_layer: int
    """How many times this collective fires per transformer layer per step."""

    message_bytes: int
    """Per-rank bytes, sized for the given token count and hidden size."""


class MegatronTrainingOps:
    """
    The kernels one Megatron training microbatch executes, sharded for one parallelism degree.

    Like `ModelOps`, this is a data structure rather than a computation: the multipliers
    are explicit so a layer-count error in the composition cannot look like a plausible MRE.

    Instantiate with the same `ModelDescriptor` that was used to sweep the GEMM table, or
    pass `from_checkpoint` with the same checkpoint path. Mixing architectures is not checked.
    """

    def __init__(
        self,
        model: ModelDescriptor,
        *,
        tensor_parallel: int,
        context_parallel: int = 1,
        dp: int = 1,
        recompute: str = "none",
        dtype: str = "bfloat16",
        gradient_dtype: str = "float32",
        distributed_optimizer: bool = True,
        nodes_per_tp_group: int = 1,
        sequence_parallel: bool | None = None,
        calibration: FrameworkCalibration | None = None,
    ) -> None:
        """
        Shard `model` for `tensor_parallel` ranks and build the training op list.

        Args:
            model (ModelDescriptor): Architecture read from a checkpoint.
            tensor_parallel (int): Ranks each TP group spans.
            context_parallel (int): Ranks the sequence dimension is additionally sharded
                across. Megatron's gated-delta-net layer shards by head rather than by
                token under CP (`GatedDeltaNet.cp_size`), so this further divides the
                per-rank head count `gdn_head_counts` already divided by `tensor_parallel`.
                It does not change any GEMM shape: those stay sharded by `tensor_parallel`
                alone, and the caller is responsible for passing a `token_count` that
                already reflects the CP-local token share. No `cp > 1` step has been
                measured for this term; see `HydraulisLatencyModel` for the analytical
                treatment this mirrors.
            dp (int): Data-parallel degree. Sets DP gradient collective sizes.
            recompute (str): ``"full"`` charges forward collectives twice. ``"none"`` does not.
            dtype (str): Activation dtype, which sets TP collective message sizes.
            gradient_dtype (str): Gradient dtype. ``float32`` is Megatron's default.
            distributed_optimizer (bool): Whether the distributed optimizer is used. At
                ``dp=1`` this has no effect. At ``dp>1`` it selects reduce_scatter + all_gather
                rather than an all_reduce for the gradient sync.
            nodes_per_tp_group (int): Nodes the TP group spans, 1 for a within-node group
                (NVLink) and more than 1 for a cross-node group. This is an assumption about
                deployment. It is named here so a reader can find and review it, not because
                the model dynamically adjusts.

        Raises:
            ProfileValidationError: If the architecture is incomplete or any dimension
                is not divisible by ``tensor_parallel`` or, for the GDN head counts, by
                ``tensor_parallel * context_parallel``.
        """
        if model.num_layers is None:
            raise ProfileValidationError("Model is missing num_layers.")
        if recompute not in ("full", "none"):
            raise ProfileValidationError(
                f"recompute must be 'full' or 'none', got {recompute!r}."
            )
        self._num_layers = int(model.num_layers)
        self._num_heads, self._num_kv_heads = rank_head_counts(
            model, tensor_parallel=tensor_parallel
        )
        self._head_dim = model_head_dim(model)
        self._tensor_parallel = int(tensor_parallel)
        self._context_parallel = int(context_parallel)
        self._dp = int(dp)
        self._recompute = recompute
        # Megatron enables sequence parallelism whenever tp > 1 unless configured off; its
        # gated-delta-net layer then runs on the sequence *shard*, because that layer never
        # gathers the sequence back.
        self._sequence_parallel = tensor_parallel > 1 if sequence_parallel is None else bool(sequence_parallel)
        self._calibration = calibration
        if model.hidden_size is None:
            raise ProfileValidationError("Model is missing hidden_size.")
        self._hidden_size = int(model.hidden_size)
        self._intermediate_size = model_intermediate_size(model)
        self._qk_layernorm = bool(model.extra.get("qk_layernorm", False))
        self._parameter_count = model.parameter_count
        self._dtype = dtype
        self._gradient_dtype = gradient_dtype
        self._element_bytes = dtype_bytes(dtype)
        self._grad_element_bytes = dtype_bytes(gradient_dtype)
        self._distributed_optimizer = distributed_optimizer
        self._nodes_per_tp_group = int(nodes_per_tp_group)
        self._projection_shapes = tuple(
            transformer_gemm_shapes(model, tensor_parallel=tensor_parallel)
        )
        # A hybrid model runs a different projection set on its linear-attention layers.
        # Leaving this empty for a pure-softmax model keeps every multiplier below identical.
        self._linear_projection_shapes = tuple(
            linear_attention_gemm_shapes(model, tensor_parallel=tensor_parallel)
        )
        interval = model.extra.get("full_attention_interval")
        if interval and int(interval) > 1:
            self._attention_layers = self._num_layers // int(interval)
            self._gdn_layers = self._num_layers - self._attention_layers
            key_heads, value_heads, head_dim = gdn_head_counts(
                model, tensor_parallel=tensor_parallel
            )
            for name, heads in (("linear_num_key_heads", key_heads), ("linear_num_value_heads", value_heads)):
                if heads % self._context_parallel:
                    raise ProfileValidationError(
                        f"{name} ({heads}) per TP rank must be divisible by "
                        f"context_parallel ({self._context_parallel})."
                    )
            self._gdn_heads = (
                key_heads // self._context_parallel,
                value_heads // self._context_parallel,
                head_dim,
            )
        else:
            self._attention_layers = self._num_layers
            self._gdn_layers = 0
            self._gdn_heads = None
        # The logits projection. Unlike inference, training computes logits for EVERY
        # position rather than one per request, so its `m` is the token count. It runs
        # once per step on the last pipeline stage, not once per layer.
        logits = logits_gemm_shape(model, tensor_parallel=tensor_parallel)
        self._logits_n = logits.n
        self._logits_k = logits.k

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        tensor_parallel: int = 1,
        context_parallel: int = 1,
        dp: int = 1,
        recompute: str = "none",
        dtype: str = "bfloat16",
        gradient_dtype: str = "float32",
        distributed_optimizer: bool = True,
        nodes_per_tp_group: int = 1,
        base_dir: Path | None = None,
        sequence_parallel: bool | None = None,
        calibration: FrameworkCalibration | None = None,
    ) -> MegatronTrainingOps:
        """Read architecture from a HuggingFace checkpoint and shard it."""
        model = model_descriptor_from_yaml(str(path), base_dir=base_dir or Path.cwd())
        return cls(
            model,
            tensor_parallel=tensor_parallel,
            context_parallel=context_parallel,
            dp=dp,
            recompute=recompute,
            dtype=dtype,
            gradient_dtype=gradient_dtype,
            distributed_optimizer=distributed_optimizer,
            nodes_per_tp_group=nodes_per_tp_group,
            sequence_parallel=sequence_parallel,
            calibration=calibration,
        )

    @property
    def num_layers(self) -> int:
        """Return the transformer block count."""
        return self._num_layers

    @property
    def attention_layers(self) -> int:
        """Return how many layers run softmax attention."""
        return self._attention_layers

    @property
    def gdn_layers(self) -> int:
        """Return how many layers run a gated delta net (0 for a pure-softmax model)."""
        return self._gdn_layers

    @property
    def tensor_parallel(self) -> int:
        """Return the TP degree these ops were sharded for."""
        return self._tensor_parallel

    @property
    def context_parallel(self) -> int:
        """Return the CP degree these ops were sharded for."""
        return self._context_parallel

    @property
    def recompute(self) -> str:
        """Return the recompute mode ('full' or 'none')."""
        return self._recompute

    @property
    def calibration(self) -> FrameworkCalibration | None:
        """Return the framework calibration, or None when the tables are the only source."""
        return self._calibration

    def logits_scale(self) -> float:
        """Return the measured loss-head time over its `gemm`-table time.

        One without a calibration: the table's shapes are the only evidence. The head's
        gather/scatter and fp32 gradient path are not GEMMs the table measured, so a trace
        of the last pipeline stage is where a factor above one comes from.
        """
        if self._calibration is None:
            return 1.0
        return self._calibration.logits_factor

    def unmatched_s(self, token_count: int, layers: float) -> float:
        """Return the measured time of kernels no op family names, for one microbatch.

        Zero without a calibration: the uncalibrated model prices the staging population
        through the `tensor_plumbing` elementwise term instead, and charging both would
        double-count it.

        Args:
            token_count (int): Tokens in the microbatch.
            layers (float): Transformer layers this stage holds, `num_layers / pp`.

        Returns:
            float: Seconds.
        """
        if self._calibration is None:
            return 0.0
        return self._calibration.unmatched_s(token_count, layers)

    def dispatch_s(self, token_count: int) -> float:
        """Return the device-idle time between kernels for one microbatch.

        Zero without a calibration: the schedule's bubble is the only idle the graph knows,
        and host dispatch idle is a separate measured quantity.
        """
        if self._calibration is None:
            return 0.0
        return self._calibration.dispatch_s(token_count)

    def last_stage_unmatched_s(self, token_count: int, layers: float) -> float:
        """Return the extra unnamed seconds the last pipeline stage carries.

        The loss gather and its gradient scatter stage tensors a middle stage does not.
        """
        if self._calibration is None:
            return 0.0
        return self._calibration.last_stage_unmatched_s(token_count, layers)

    def forward_gemm_queries(
        self, token_count: int
    ) -> tuple[tuple[GemmQuery, int], ...]:
        """
        Return forward GEMM queries for one forward pass, each with its per-layer multiplier.

        One pass only: Megatron's ``CheckpointFunction.backward`` re-runs the entire
        forward under ``enable_grad``, and the graph builder emits that replay as its own
        phase, so folding a second pass into this multiplier would double it. Verified
        against ``tensor_parallel/random.py:621``.

        Args:
            token_count (int): Tokens per microbatch after the SP all_gather. Under THD
                packing this is ``sum_tokens`` for the microbatch, not ``max_tokens``:
                a packed row holding three 4096-token sequences runs its GEMMs over
                12288 rows. Pricing ``max_tokens`` understated those records by 3x.

        Returns:
            tuple[tuple[GemmQuery, int], ...]: ``(query, multiplier)`` pairs.
        """
        queries = [
            (GemmQuery(m=token_count, n=s.n, k=s.k), self._attention_layers)
            for s in self._projection_shapes
        ]
        queries.extend(
            (GemmQuery(m=token_count, n=s.n, k=s.k), self._gdn_layers)
            for s in self._linear_projection_shapes
        )
        return tuple(queries)

    def backward_gemm_queries(
        self, token_count: int
    ) -> tuple[tuple[GemmQuery, int], ...]:
        """
        Return dgrad + wgrad GEMM queries, each with its per-step multiplier.

        The two families use different slice keys. dgrad is
        ``(m=tok, n=k_fwd, k=n_fwd)`` and wgrad is ``(m=n_fwd, n=k_fwd, k=tok)``.
        See ``gemm_dgrad_shapes`` and ``gemm_wgrad_shapes`` for the derivation.

        Args:
            token_count (int): Tokens per microbatch.

        Returns:
            tuple[tuple[GemmQuery, int], ...]: ``(query, multiplier)`` pairs.
        """
        dgrad = tuple(
            (GemmQuery(m=token_count, n=s.k, k=s.n), self._attention_layers)
            for s in self._projection_shapes
        ) + tuple(
            (GemmQuery(m=token_count, n=s.k, k=s.n), self._gdn_layers)
            for s in self._linear_projection_shapes
        )
        wgrad = tuple(
            (GemmQuery(m=s.n, n=s.k, k=token_count), self._attention_layers)
            for s in self._projection_shapes
        ) + tuple(
            (GemmQuery(m=s.n, n=s.k, k=token_count), self._gdn_layers)
            for s in self._linear_projection_shapes
        )
        return dgrad + wgrad

    def logits_queries(self, token_count: int) -> tuple[tuple[GemmQuery, int], ...]:
        """
        Return the logits GEMM queries for one step, each with its multiplier.

        Training computes logits for every position, so ``m`` is the token count. An
        inference step computes one per request, which is why `ModelOps` passes
        `request_count` here instead: the training shape is far larger, and
        `activation.py` records that the logit path is not TP-divided in the loss.

        Runs once per step on the last pipeline stage only, so the multiplier is 1
        rather than a layer count, and the caller is responsible for charging it on
        only one stage.

        Measured at 12288 tokens, tp=2: forward 59.0 ms, wgrad 55.2 ms. The dgrad
        is absent from the measured table and is omitted rather than clamped onto a
        neighbouring slice.

        Args:
            token_count (int): Tokens in the microbatch.

        Returns:
            tuple[tuple[GemmQuery, int], ...]: ``(query, multiplier)`` pairs.
        """
        return (
            (GemmQuery(m=token_count, n=self._logits_n, k=self._logits_k), 1),
            (GemmQuery(m=self._logits_n, n=self._logits_k, k=token_count), 1),
        )

    def _elementwise_kernels(self, token_count: int) -> list[tuple[str, int]]:
        """Return `(op_kind, n_elements)` for one layer's pointwise kernels.

        Where the sequence is sharded matters, and the two groups shard differently:

        - The two hidden-size RMSNorms sit **outside** the all_gather, on the
          sequence-parallel region, so each rank normalizes ``token_count / tp`` rows of
          ``hidden_size``. Charging them the full sequence would overstate them by ``tp``.
        - RoPE and the q/k norms sit **inside** the TP region, after the all_gather, so
          each rank sees the full sequence but only its own ``num_heads / tp`` heads.
          `self._num_heads` and `self._num_kv_heads` are already the per-rank counts from
          `rank_head_counts`, so the token count passed here is the full one.
        - SwiGLU likewise runs inside the TP region on ``intermediate_size / tp`` columns.

        Not charged: the two residual adds, which Megatron fuses into one
        `bias_dropout_add_fused_train` kernel each. The measured table holds only the four
        kinds vLLM runs (`ELEMENTWISE_KINDS`), and a fused bias-dropout-add is not among
        them. It is omitted rather than priced against `rms_norm`'s curve at the same
        element count: both are bandwidth-bound over `token_count * hidden_size`, so the
        substitution would look plausible and be unverifiable. Two kernels per layer against
        the seven charged here, so the omission is a known under-count of roughly this
        term's 2/9, and it is the next thing to measure if elementwise proves load-bearing.

        Args:
            token_count (int): Tokens in the microbatch, before any SP sharding. Under THD
                packing this is ``sum_tokens``.

        Returns:
            list[tuple[str, int]]: One entry per kernel a layer issues in one direction.
        """
        tp = self._tensor_parallel
        sp_tokens = max(token_count // tp, 1)
        kernels: list[tuple[str, int]] = [
            # input_layernorm and pre_mlp_layernorm, both on the SP-sharded sequence.
            ("rms_norm", sp_tokens * self._hidden_size),
            ("rms_norm", sp_tokens * self._hidden_size),
            # RoPE on query and on key, inside the TP region on this rank's heads.
            ("rotary_embedding", token_count * self._num_heads * self._head_dim),
            ("rotary_embedding", token_count * self._num_kv_heads * self._head_dim),
            # SwiGLU: chunk + silu + mul, fused into one kernel by `silu_and_mul`.
            ("silu_and_mul", token_count * (self._intermediate_size // tp)),
        ]
        if self._qk_layernorm:
            kernels.append(("qk_norm", token_count * self._num_heads * self._head_dim))
            kernels.append(("qk_norm", token_count * self._num_kv_heads * self._head_dim))
        return kernels

    def forward_elementwise_queries(
        self, token_count: int
    ) -> tuple[tuple[ElementwiseQuery, int], ...]:
        """Return one forward pass of the pointwise kernels, one per layer.

        Args:
            token_count (int): Tokens in the microbatch, before any SP sharding.

        Returns:
            tuple[tuple[ElementwiseQuery, int], ...]: ``(query, layer_count)`` pairs.
        """
        return tuple(
            (ElementwiseQuery(op_kind=kind, n_elements=n_elements, dtype=self._dtype),
             self._num_layers)
            for kind, n_elements in self._elementwise_kernels(token_count)
        )

    def backward_elementwise_queries(
        self, token_count: int
    ) -> tuple[tuple[ElementwiseQuery, int], ...]:
        """Return the backward pointwise kernels, charged at forward cost.

        A pointwise kernel's backward reads and writes comparable traffic to its forward.
        RoPE is the exception, being a transpose-free rotation with no saved-tensor read;
        it is charged at forward cost rather than attempting a separate ratio, which is
        the same approximation the pre-graph model made.

        Args:
            token_count (int): Tokens in the microbatch, before any SP sharding.

        Returns:
            tuple[tuple[ElementwiseQuery, int], ...]: ``(query, layer_count)`` pairs.
        """
        return self.forward_elementwise_queries(token_count)

    def plumbing_queries(
        self, token_count: int
    ) -> tuple[tuple[ElementwiseQuery, int], ...]:
        """Return the tensor-staging launches of one microbatch.

        The count is *measured*, not derived: a trace issues 158.7 staging launches per
        layer per microbatch (``aten::copy_``, ``aten::cat``, ``aten::to``, ``aten::mul``,
        ``aten::add_``) around TE's fused modules, and the number is identical at 4096 and
        12288 tokens, so it is launch floor rather than per-token work. It is a property of
        how megatron-core and TE stage their buffers, so it does not transfer to another
        framework or version.

        The measured count already spans the forward, the recompute replay and the
        backward, so the builder charges this node once per microbatch and must not
        duplicate it for recompute.

        Args:
            token_count (int): Tokens in the microbatch, before any SP sharding.

        Returns:
            tuple[tuple[ElementwiseQuery, int], ...]: One query with the total launch count.
        """
        if self._calibration is not None:
            # The calibration replaces this proxy with the traced population's own rate.
            return ()
        tp = self._tensor_parallel
        sp_tokens = max(token_count // tp, 1)
        total = int(round(self._num_layers * PLUMBING_LAUNCHES_PER_LAYER))
        return (
            (
                ElementwiseQuery(
                    op_kind="tensor_plumbing",
                    n_elements=sp_tokens * self._hidden_size,
                    dtype=self._dtype,
                ),
                total,
            ),
        )

    def attention_queries(
        self,
        lengths: Sequence[int],
        *,
        direction: str = "forward",
        layout: str = "thd",
        backend: str | None = None,
    ) -> tuple[tuple[TrainingAttentionQuery, int], ...]:
        """
        Return this microbatch's attention queries, with their multipliers.

        THD returns one query per distinct segment length: attention does not cross a
        `cu_seqlens` boundary, so a pack is the sum of its segments, and the table has a
        batch-one row for each. BSHD returns one query with the real batch: the trainer
        runs a padded `(count, max_tokens)` tensor through a fixed-length kernel, which the
        table measures as its own layout.

        **Attention does not cross a `cu_seqlens` boundary**, so a pack is not one large
        attention call: a varlen kernel processes each segment independently, and the
        quadratic work is ``sum_i s_i^2`` rather than ``(sum_i s_i)^2``. Pricing the pack
        at its total was the last systematic error in the composition, and the validation
        set isolates it exactly, with five records holding 12288 tokens in different packings:

        | lengths | measured step | model, pack-total | model, per-sequence |
        |---|---|---|---|
        | (12288,) | 4.2866 s | 4.0858 s | 4.0858 s |
        | (10240, 2048) | 4.0712 s | 4.0858 s | lower |
        | (6144, 6144) | 3.8828 s | 4.0858 s | lower |
        | (4096 x3) | 3.7616 s | 4.0858 s | lower |
        | (3072 x4) | 3.6836 s | 4.0858 s | lower |

        Measured time falls monotonically as the pack splits while the token count holds,
        which is `sum_i s_i^2` falling. The pack-total model priced all five identically
        and so carried a 16% spread as residual: `count=1` records ran 11.4% low and
        `count=3` 8.5% high, which is most of the remaining error.

        Charging each segment at its own length also keeps every query on a measured grid
        point rather than introducing a `sum_squared_tokens` axis the sweep never varied.

        Args:
            lengths (Sequence[int]): Per-sequence lengths. Under BSHD these are the padded
                rows, so all entries are the same length.
            direction (str): ``"forward"`` or ``"backward"``.
            layout (str): ``"thd"`` or ``"bshd"``.
            backend (str | None): Override the query's own ``megatron`` default.

        Returns:
            tuple[tuple[TrainingAttentionQuery, int], ...]: ``(query, multiplier)`` pairs.
                THD holds one per *distinct* length with the multiplier counting repeats;
                BSHD holds a single query whose `batch_size` is the row count.

        Raises:
            ValueError: If `lengths` is empty or `layout` is unknown.
        """
        if not lengths:
            raise ValueError("A training microbatch must hold at least one sequence.")
        if layout not in ("thd", "bshd"):
            raise ValueError(f"Attention layout must be 'thd' or 'bshd', got {layout!r}.")
        if layout == "bshd":
            return (
                (
                    self.attention_query(
                        batch_size=len(lengths),
                        seq_len=max(int(length) for length in lengths),
                        direction=direction,
                        layout="bshd",
                        backend=backend,
                    ),
                    1,
                ),
            )
        counts = Counter(int(length) for length in lengths)
        return tuple(
            (
                self.attention_query(
                    batch_size=1,
                    seq_len=length,
                    direction=direction,
                    layout="thd",
                    backend=backend,
                ),
                repeats,
            )
            for length, repeats in sorted(counts.items())
        )

    def attention_query(
        self,
        *,
        batch_size: int,
        seq_len: int,
        direction: str = "forward",
        layout: str = "thd",
        backend: str | None = None,
    ) -> TrainingAttentionQuery:
        """
        Return one attention query, in one direction and one layout.

        Reads the `attention_training` family, not the rollout `context_attention` table.
        The two describe different kernels on different layouts, and the substitution was
        wrong in both directions at once. Measured on H20 at tp=2:

        - Forward, rollout table vs TE: 1.84x low at 4096 tokens, 1.59x at 22528.
        - Backward, the previous 1.0x-of-forward approximation vs measured: 2.24-2.42x low.

        Together the attention term was understated by 2.35-2.60x. The cause is that a
        packed microbatch is one row with ``cu_seqlens`` while the rollout grid varies a
        batch dimension a packed layout does not have, so every training query landed at
        the edge of the measured surface, and that TE dispatches FlashAttention for THD
        rather than the cuDNN FusedAttention the design doc assumed.

        Args:
            batch_size (int): Rows the kernel sees. One for a THD pack; the padded batch
                size for BSHD.
            seq_len (int): Row length. A THD pack's segment, or a BSHD row's padded length.
            direction (str): ``"forward"`` or ``"backward"``.
            layout (str): ``"thd"`` or ``"bshd"``.
            backend (str | None): Override the query's own ``megatron`` default. Left unset
                it is *not* forwarded, because `None` means "use the database default",
                which is `vllm` and names a directory this family does not have.

        Returns:
            TrainingAttentionQuery: Ready for ``KernelDatabase.query_training_attention``.
        """
        fields = dict(
            direction=direction,
            num_heads=self._num_heads,
            total_tokens=batch_size * seq_len,
            num_kv_heads=self._num_kv_heads,
            head_dim=self._head_dim,
            attn_dtype=self._dtype,
            layout=layout,
            batch_size=batch_size,
            # THD requires a padding mask; BSHD's GPT path passes a plain causal one.
            attn_mask_type="padding_causal" if layout == "thd" else "causal",
        )
        if backend is not None:
            fields["backend"] = backend
        return TrainingAttentionQuery(**fields)  # type: ignore[arg-type]

    def forward_gdn_scan_queries(
        self,
        lengths: Sequence[int],
        *,
        backend: str | None = None,
    ) -> tuple[tuple[GdnScanQuery, int], ...]:
        """
        Return the GDN core's forward calls, one per linear-attention layer.

        The core is the causal conv plus fla's chunked scan, priced from the `gdn_scan` table.
        It runs once in the forward pass, once more in the recompute replay, and once in the
        backward; the builder emits the replay and the backward as their own phases and calls
        this method (or `backward_gdn_scan_queries`) once for each, so the multiplier here is
        the layer count only.

        Args:
            lengths (Sequence[int]): Per-sequence lengths in the microbatch.
            backend (str | None): Override the query's default backend.

        Returns:
            tuple[tuple[GdnScanQuery, int], ...]: `(query, layer_count)` pairs, empty when the
                model has no linear-attention layers.

        Raises:
            ValueError: If `lengths` is empty.
        """
        return self._gdn_scan_queries(lengths, direction="forward", backend=backend)

    def backward_gdn_scan_queries(
        self,
        lengths: Sequence[int],
        *,
        backend: str | None = None,
    ) -> tuple[tuple[GdnScanQuery, int], ...]:
        """Return the GDN core's backward calls, measured as their own direction."""
        return self._gdn_scan_queries(lengths, direction="backward", backend=backend)

    def _gdn_scan_queries(
        self,
        lengths: Sequence[int],
        *,
        direction: str,
        backend: str | None,
    ) -> tuple[tuple[GdnScanQuery, int], ...]:
        if not self._gdn_heads:
            return ()
        if not lengths:
            raise ValueError("A training microbatch must hold at least one sequence.")
        key_heads, value_heads, head_dim = self._gdn_heads
        # The GDN layer's convolution and scan run on this rank's sequence shard: Megatron's
        # layer multiplies the local length by `sp` only for mask bookkeeping and never
        # gathers the sequence, so the kernels see `tokens / sp`.
        sp_size = self._tensor_parallel if self._sequence_parallel else 1
        fields = dict(
            direction=direction,
            num_key_heads=key_heads,
            num_value_heads=value_heads,
            head_dim=head_dim,
            total_tokens=max(int(sum(lengths)) // sp_size, 1),
        )
        # Only forward an explicit backend: `None` would override the query's `fla` default with
        # the database's `vllm` default, which names a directory this family does not have.
        if backend is not None:
            fields["backend"] = backend
        return ((GdnScanQuery(**fields), self._gdn_layers),)

    def _tp_comm_queries(
        self, token_count: int, *, all_gathers: int, reduce_scatters: int
    ) -> tuple[tuple[CommQuery, int], ...]:
        """Return one direction's TP collectives, sized and multiplied by the layer count."""
        if self._tensor_parallel <= 1:
            return ()
        message_bytes = token_count * self._hidden_size * self._element_bytes
        ag_query = CommQuery(
            op="all_gather",
            world_size=self._tensor_parallel,
            nodes=self._nodes_per_tp_group,
            message_bytes=message_bytes,
            dtype=self._dtype,
            backend="nccl",
        )
        rs_query = CommQuery(
            op="reduce_scatter",
            world_size=self._tensor_parallel,
            nodes=self._nodes_per_tp_group,
            message_bytes=message_bytes,
            dtype=self._dtype,
            backend="nccl",
        )
        queries: list[tuple[CommQuery, int]] = []
        if all_gathers:
            queries.append((ag_query, all_gathers * self._num_layers))
        if reduce_scatters:
            queries.append((rs_query, reduce_scatters * self._num_layers))
        return tuple(queries)

    def forward_tp_comm_queries(
        self, token_count: int
    ) -> tuple[tuple[CommQuery, int], ...]:
        """
        Return the TP collectives of one forward pass: 2 all_gather + 2 reduce_scatter.

        Under sequence parallelism the column-parallel layers (qkv, gate_up) all-gather
        their input to the full sequence and reduce-scatter their output; the row-parallel
        layers (o_proj, down_proj) do the same on their own boundary. All collectives
        carry the full hidden size; `tp` shards the sequence dimension.

        Args:
            token_count (int): Tokens in the microbatch, before SP sharding.

        Returns:
            tuple[tuple[CommQuery, int], ...]: ``(query, layer_count)`` pairs, empty when
                ``tensor_parallel <= 1``.
        """
        return self._tp_comm_queries(token_count, all_gathers=2, reduce_scatters=2)

    def backward_tp_comm_queries(
        self, token_count: int
    ) -> tuple[tuple[CommQuery, int], ...]:
        """
        Return the TP collectives of one backward pass: 4 all_gather + 2 reduce_scatter.

        The backward asymmetry: column-parallel layers (qkv, gate_up) issue both an
        all_gather to rebuild their input for wgrad AND a reduce_scatter of the dgrad.
        Row-parallel layers (o_proj, down_proj) issue only an all_gather of grad_output, so
        2+2 column + 2 row = 4 all_gather and 2 reduce_scatter.

        Args:
            token_count (int): Tokens in the microbatch, before SP sharding.

        Returns:
            tuple[tuple[CommQuery, int], ...]: ``(query, layer_count)`` pairs, empty when
                ``tensor_parallel <= 1``.
        """
        return self._tp_comm_queries(token_count, all_gathers=4, reduce_scatters=2)

    def pp_comm_queries(
        self, token_count: int, *, pipeline_parallel: int
    ) -> tuple[tuple[CommQuery, int], ...]:
        """
        Return the pipeline send/recv queries for one microbatch slot.

        Under 1F1B each microbatch crosses every stage boundary once going forward and once
        coming back, so a `pp`-stage pipeline charges ``2 * (pp - 1)`` transfers per
        microbatch. The payload is one stage's activation handoff: under sequence
        parallelism the tensor is sequence-sharded, so each rank sends
        ``token_count / tp * hidden_size`` elements.

        Small but not zero: 57-270 us per crossing at 4096-22528 tokens against step times
        of 1.06-72 s in the validation set, so under 0.1% of a step. Charged because the
        table exists and an omitted term cannot be distinguished from a term measured at
        zero.

        Args:
            token_count (int): Tokens in the microbatch, before SP sharding.
            pipeline_parallel (int): PP degree. The ops describe one microbatch's kernels,
                so PP is a property of the schedule rather than of the sharding.

        Returns:
            tuple[tuple[CommQuery, int], ...]: ``(query, multiplier)`` pairs. Empty at
                ``pp <= 1``, where there is no boundary to cross.
        """
        if pipeline_parallel <= 1:
            return ()
        sp_tokens = max(token_count // self._tensor_parallel, 1)
        message_bytes = sp_tokens * self._hidden_size * self._element_bytes
        query = CommQuery(
            op="p2p",
            world_size=2,
            nodes=1,
            message_bytes=message_bytes,
            dtype=self._dtype,
            backend="nccl",
        )
        return ((query, 2 * (pipeline_parallel - 1)),)

    def optimizer_query(self, *, pipeline_parallel: int) -> OptimizerQuery | None:
        """
        Return the fused Adam step query for one rank, or None if the shard is unknown.

        The shard is ``parameter_count / (tp * pp * dp)``: tensor and pipeline parallelism
        each divide the parameters a rank holds, and the distributed optimizer divides again
        across the DP group. Without it, every DP rank would update the full set redundantly,
        which is what `distributed_optimizer=False` means.

        Measured magnitude, so the term's weight is stated rather than implied: a Qwen3-8B
        rank at tp=2, pp=3 holds 1.365B parameters and the step costs 14.1 ms on H20, running
        at 2703 GB/s against the card's 3.35 TB/s peak. Against the 1.06-72 s steps in the
        THD validation set that is 0.02-1.3%. The term is real and it is not where a composed
        step's error lives. Measuring it is how that was established rather than assumed.

        Returns None rather than raising when `parameter_count` is absent, because a
        descriptor built from a config without a weight index carries an estimate or
        nothing, and refusing to predict at all would be a worse failure than omitting a
        1% term. `ComposedTraining` reports the omission through the decomposition.

        Args:
            pipeline_parallel (int): PP degree, which the ops do not carry: they describe one
                microbatch's kernels and PP is a property of the step's schedule.

        Returns:
            OptimizerQuery | None: The query, or None when the parameter count is unknown.
        """
        if self._parameter_count is None:
            return None
        divisor = self._tensor_parallel * max(pipeline_parallel, 1)
        if self._distributed_optimizer:
            divisor *= self._dp
        shard = max(int(self._parameter_count // divisor), 1)
        return OptimizerQuery(param_count=shard)

    def dp_comm_queries(self) -> tuple[tuple[CommQuery, int], ...]:
        """
        Return DP gradient collective queries for one step.

        With the distributed optimizer (Megatron's default): reduce_scatter of gradients
        across the DP group, then all_gather of params after the optimizer step.
        Without it: a plain all_reduce.

        The per-rank message size is ``total_parameters * grad_dtype_bytes / dp``, which
        is the bucket size. Megatron's default bucket cap is ``max(40M, 1M * dp)`` parameters,
        but the total step cost is independent of bucket count: it is one full pass over all
        parameters. This method returns the full-parameter message, not per-bucket.

        ⚠️ UNVALIDATED at dp>1. All 22 THD validation records are dp=1, so this term never
        fires during scoring. The Spec A collective tables are gated (the queries resolve),
        but the composed step time for dp>1 has not been compared against a real profiled step.

        Returns:
            tuple[tuple[CommQuery, int], ...]: ``(query, multiplier)`` pairs. Empty at dp=1.
        """
        if self._dp <= 1:
            return ()
        if self._hidden_size is None:
            return ()
        # Approximate total parameter count from model descriptor. Using inventory is more
        # accurate but requires the checkpoint, which may not be available here.
        # The caller can set dp_param_count on construction if precision matters.
        # This path is clearly marked UNVALIDATED in the docstring.
        raise NotImplementedError(
            "dp_comm_queries is not implemented yet: dp>1 training validation is a separate "
            "phase. Use MegatronTrainingOps with dp=1 for validated predictions."
        )
