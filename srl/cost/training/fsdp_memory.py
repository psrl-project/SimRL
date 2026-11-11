"""
Analytic peak memory for one FSDP2 step, from the allocator's live-set terms.

The model is structural rather than fitted: every term is a tensor the step must hold,
and each coefficient is a dtype width or a count the architecture already fixes.

Terms, all measured on the 16384-token Qwen3.5-4B cell with an allocator snapshot:

- `base_bytes`: the per-rank shard FSDP keeps on the device. Under `CPUOffloadPolicy`
  the parameters and optimizer state move to the host but the fp32 gradient shard
  remains, so the base is `parameters / shard_size * gradient_bytes`. Without offload it
  is the full master-dtype inventory.
- `checkpoint_bytes`: with `gradient_checkpointing_enable(use_reentrant=False)` every
  block keeps its input hidden state, and the recompute of the block being differentiated
  keeps one intermediate per block. Both snapshots show one `hidden`-width tensor per
  block live at the peak; the eager path also holds one `intermediate`-width tensor per
  block there, while the fused `fla` kernel's recompute frees them sooner and only
  `FLA_PEAK_MLP_LAYERS` remain.
- `head_bytes`: the fused loss materializes the output-head weight with `full_tensor()`
  and then casts it, so the peak holds two full `vocab x hidden` copies at the activation
  dtype. Both appear in the Qwen3.5-9B snapshot as 1.94 GiB blocks.
- `gradient_buffer_bytes`: FSDP's post-backward reduction materializes each top-level
  wrap's unsharded gradient. The root's buffer is in the **compute** dtype (the snapshot's
  3.88 GiB clone for a 2.03B-parameter root) while a block's is in the gradient dtype
  (0.78 GiB for 238M parameters).
- `loss_bytes`: the fused log-prob head works one 512-token chunk at a time, and the
  chunk's logits pass through bf16, fp32 logits, fp32 log-softmax and an fp32 gradient:
  14 bytes per `(token x vocab)` element. That term is constant, not per token.

The model covers the packed THD path with the fused loss, which is the deployment's
contract and the only combination with measured records. A padded batch, the unfiltered
HuggingFace loss, or a recompute mode other than full is refused instead of extrapolated:
the padded records have a different slope and intercept, and the structural terms alone
do not explain them.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...profiler.schema import ModelDescriptor
from .fsdp_ops import FsdpTrainingOps
from .inventory import dtype_bytes

# The fused head works 512 tokens at a time; `ulysses._LOSS_CHUNK_TOKENS`.
LOSS_CHUNK_TOKENS = 512
# bf16 logits (2) + fp32 logits (4) + fp32 log-softmax (4) + fp32 gradient (4), measured
# with a standalone head probe.
LOSS_BYTES_PER_ELEMENT = 14
# Recomputing fla intermediates frees them sooner than the eager fallback's do, so the
# peak sits later in backward with fewer of them alive. The 16384-token snapshot holds
# 2.88 GiB of 403 MiB blocks; the two padded THD cells bracket 12 (-1.5% and +1.4%).
FLA_PEAK_MLP_LAYERS = 12


@dataclass(frozen=True)
class FsdpMemoryPrediction:
    """Per-rank peak allocation, split into the terms that own it."""

    base_bytes: float
    checkpoint_bytes: float
    head_bytes: float
    gradient_buffer_bytes: float
    loss_bytes: float

    @property
    def allocated_bytes(self) -> float:
        """Return the predicted peak allocated bytes on the most loaded rank."""
        return (
            self.base_bytes
            + self.checkpoint_bytes
            + self.head_bytes
            + self.gradient_buffer_bytes
            + self.loss_bytes
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "base_bytes": self.base_bytes,
            "checkpoint_bytes": self.checkpoint_bytes,
            "head_bytes": self.head_bytes,
            "gradient_buffer_bytes": self.gradient_buffer_bytes,
            "loss_bytes": self.loss_bytes,
            "allocated_bytes": self.allocated_bytes,
        }


def analytic_fsdp_memory(
    model: ModelDescriptor,
    *,
    tokens_per_microbatch: int,
    shard_size: int,
    compute_dtype: str = "bfloat16",
    gradient_dtype: str = "float32",
    state_dtype: str = "float32",
    optimizer_offload: bool = True,
    recompute: str = "full",
    loss: str = "fused",
    layout: str = "thd",
    gdn_impl: str = "eager",
) -> FsdpMemoryPrediction:
    """
    Return the predicted peak allocation of one FSDP2 step's most loaded rank.

    Args:
        model (ModelDescriptor): Architecture read from a checkpoint.
        tokens_per_microbatch (int): Tokens the rank holds in one microbatch, which is the
            largest one when microbatches are ragged.
        shard_size (int): Ranks inside one sharding group. Replicas hold copies and do not
            divide the shard.
        compute_dtype (str): Activation dtype.
        gradient_dtype (str): Gradient dtype, which sizes the reduction buffers.
        state_dtype (str): Master dtype of the resident parameters and optimizer state.
        optimizer_offload (bool): Whether `CPUOffloadPolicy` moved parameters and state
            to the host.
        recompute (str): Only ``"full"`` is modelled, because the checkpoint term is what
            the snapshot measures.
        loss (str): Only the fused ``"fused"`` head is modelled.
        layout (str): Only the packed ``"thd"`` layout is modelled.
        gdn_impl (str): The GDN implementation. It changes how many of the per-block
            intermediates are live at the peak, not the rest of the terms.

    Returns:
        FsdpMemoryPrediction: Peak allocation split by owning term.

    Raises:
        ValueError: If `tokens_per_microbatch` or `shard_size` is not positive, or the
            combination is outside the measured contract.
        ProfileValidationError: If the architecture lacks the fields the terms need.
    """
    if tokens_per_microbatch <= 0:
        raise ValueError(f"tokens_per_microbatch must be positive, got {tokens_per_microbatch!r}.")
    if shard_size <= 0:
        raise ValueError(f"shard_size must be positive, got {shard_size!r}.")
    if recompute != "full":
        raise ValueError(
            f"Analytic FSDP memory models recompute='full' only, got {recompute!r}. The "
            "checkpoint term is the measured one; another mode would need its own probe."
        )
    if loss != "fused":
        raise ValueError(
            f"Analytic FSDP memory models the fused loss only, got {loss!r}. The "
            "unfiltered HuggingFace loss scales with vocabulary x tokens and has no probe."
        )
    if layout != "thd":
        raise ValueError(
            f"Analytic FSDP memory models the packed thd layout only, got {layout!r}. The "
            "padded records have a different slope and intercept."
        )
    if gdn_impl not in ("eager", "fla"):
        raise ValueError(f"gdn_impl must be 'eager' or 'fla', got {gdn_impl!r}.")

    hidden = model.hidden_size
    intermediate = model.extra.get("intermediate_size")
    vocab = model.extra.get("vocab_size")
    if hidden is None or model.num_layers is None or intermediate is None or vocab is None:
        raise ValueError(
            "Analytic FSDP memory needs num_layers, hidden_size, intermediate_size and "
            f"vocab_size. Model {model.name!r} is missing at least one."
        )
    ops = FsdpTrainingOps(model, recompute=recompute, layout=layout, gdn_impl=gdn_impl)
    block_parameters, root_parameters = ops.block_and_root_parameter_counts()

    activation_bytes = dtype_bytes(compute_dtype)
    gradient_bytes = dtype_bytes(gradient_dtype)
    state_bytes = dtype_bytes(state_dtype)

    sharded = int(model.parameter_count or 0)
    if sharded <= 0:
        raise ValueError("Analytic FSDP memory needs the model's parameter_count.")
    if optimizer_offload:
        base = sharded // shard_size * gradient_bytes
    else:
        base = sharded // shard_size * (state_bytes + gradient_bytes + 2 * state_bytes)

    tokens = int(tokens_per_microbatch)
    mlp_layers = (
        min(FLA_PEAK_MLP_LAYERS, model.num_layers) if ops.gdn_layers and gdn_impl == "fla" else model.num_layers
    )
    checkpoint = (
        model.num_layers * hidden * activation_bytes * tokens
        + mlp_layers * int(intermediate) * activation_bytes * tokens
    )
    head = 2 * int(vocab) * hidden * activation_bytes
    buffers = root_parameters * activation_bytes + block_parameters * gradient_bytes
    loss_bytes = LOSS_CHUNK_TOKENS * int(vocab) * LOSS_BYTES_PER_ELEMENT
    return FsdpMemoryPrediction(
        base_bytes=float(base),
        checkpoint_bytes=float(checkpoint),
        head_bytes=float(head),
        gradient_buffer_bytes=float(buffers),
        loss_bytes=float(loss_bytes),
    )
