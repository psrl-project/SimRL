"""Ulysses sequence parallelism for the FSDP profiling launcher.

The real deployment this exists to price trains FSDP2 with
`ulysses_sequence_parallel_size=4` (verl's `FSDPUlyssesShardingManager`). Ulysses
trades sequence for heads inside attention: each rank holds one contiguous slice of
the sequence, an all-to-all redistributes it so every rank holds the full sequence
with `heads/sp` heads, attention runs locally, and a second all-to-all restores the
slice layout. The trainer keeps the hidden states on the local slice through `lm_head` and gathers
only the per-token log-probs afterwards, so the vocabulary projection is paid once per
local token.

This module reproduces those two costs for profiling, and only those. verl's
implementation is the reference and is not a dependency of this repository, so the
pieces are reimplemented against torch's collective API:

* `scatter_heads_gather_seq` / `gather_heads_scatter_seq` — the all-to-all pair,
  implemented as one autograd function whose backward is its own inverse (the
  permutation is an involution for equal splits).
* `enable_attention` — wraps the configured HuggingFace attention implementation so
  every attention call is redistributed. Because the wrapper intercepts the
  attention *function* rather than a model class, it applies to any architecture
  that dispatches through `ALL_ATTENTION_FUNCTIONS`, including the hybrid Qwen3.5
  family, without copying model code that would drift from the installed
  transformers version.
* `enable_local_loss` — replaces the model's forward with the trainer's own loss
  shape: the vocabulary projection and the cross-entropy run on this rank's token
  slice, and only the resulting scalars are reduced across the group. verl slices
  `input_ids` and the rolled labels to `1/sp` before the model and gathers the
  per-token log-probs afterwards, never the hidden states, so a gathered-head
  harness would run the head `sp` times over.

Per-rank token accounting is unchanged by design: `sequence_length` stays the
number of tokens one rank's model body processes, so the fitted `tokens` feature
keeps the same meaning at every `sequence_parallel` degree. What changes between
degrees is the fixed cost of the collectives and the size of the logit tensor, and
both live in that degree's own fitted cell.

Scope limits, accepted deliberately:

* A padding `attention_mask` is refused rather than sliced. The profiler's
  synthetic batches are unpadded and causal, which is the shape this measurement
  is for.
* Gated-delta-net (linear attention) layers are not redistributed. verl exchanges
  their convolution prefix across ranks; this module leaves them on the local
  slice, so their cross-rank term is absent from the measurement. It is a constant
  at a fixed degree and is absorbed by that degree's fitted cell.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

__all__ = [
    "build_sequence_parallel_group",
    "enable_attention",
    "enable_local_loss",
]


class _AllToAll(torch.autograd.Function):
    """Equal-split all-to-all whose backward is the same permutation.

    Sending chunk `i` to rank `i` and gathering every rank's chunk is an
    involution for equal splits, so the backward pass is the identical collective.
    """

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        ctx.group = group
        # `empty_like` would inherit the permuted (strided) layout of the input, and
        # NCCL's all-to-all refuses a non-contiguous output buffer.
        output = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
        dist.all_to_all_single(output, tensor.contiguous(), group=group)
        return output

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        output = torch.empty(grad.shape, dtype=grad.dtype, device=grad.device)
        dist.all_to_all_single(output, grad.contiguous(), group=ctx.group)
        return output, None


def build_sequence_parallel_group(sp: int) -> tuple[dist.ProcessGroup, int]:
    """
    Build this rank's Ulysses group and return `(group, rank_within_group)`.

    Ranks are grouped contiguously (`[0, sp)`, `[sp, 2*sp)`, ...), so a rank's
    position inside its group is also the index of the sequence slice it owns.
    Every rank creates every group because `new_group` is collective.

    Args:
        sp: Sequence-parallel degree. Must divide the world size.

    Returns:
        tuple[dist.ProcessGroup, int]: The caller's group and its rank inside it.
    """
    world = dist.get_world_size()
    if sp < 1 or world % sp != 0:
        raise ValueError(f"sequence_parallel={sp} does not divide the world size {world}.")
    groups = [
        dist.new_group(list(range(base, base + sp))) for base in range(0, world, sp)
    ]
    rank = dist.get_rank()
    return groups[rank // sp], rank % sp


def _split_heads(tensor: torch.Tensor, sp: int) -> torch.Tensor:
    """`(b, s, h, d)` -> `(sp, b, s, h/sp, d)`, the all-to-all input layout."""
    batch, seq, heads, dim = tensor.shape
    if heads % sp != 0:
        raise ValueError(
            f"Cannot split {heads} heads across sequence_parallel={sp}; the degree "
            "must divide both the query and key/value head counts."
        )
    return tensor.reshape(batch, seq, sp, heads // sp, dim).permute(2, 0, 1, 3, 4)


def scatter_heads_gather_seq(
    tensor: torch.Tensor, group: dist.ProcessGroup, sp: int
) -> torch.Tensor:
    """
    `(b, s_local, h, d)` -> `(b, s_global, h/sp, d)`.

    After the all-to-all, rank `r` holds head chunk `r` over the concatenation of
    every rank's sequence slice, which is what lets attention see the full
    sequence with a subset of heads.
    """
    batch, _, _, dim = tensor.shape
    split = _AllToAll.apply(_split_heads(tensor, sp), group)
    return split.permute(1, 0, 2, 3, 4).reshape(batch, -1, tensor.shape[2] // sp, dim)


def gather_heads_scatter_seq(
    tensor: torch.Tensor, group: dist.ProcessGroup, sp: int
) -> torch.Tensor:
    """
    `(b, s_global, h/sp, d)` -> `(b, s_local, h, d)`, the inverse redistribution.

    Rank `r` keeps sequence slice `r` and receives every head chunk for it, so the
    model body continues on the slice layout it started from.
    """
    batch, seq, heads, dim = tensor.shape
    local = seq // sp
    laid_out = tensor.reshape(batch, sp, local, heads, dim).permute(1, 0, 2, 3, 4)
    split = _AllToAll.apply(laid_out, group)
    return split.permute(1, 2, 0, 3, 4).reshape(batch, local, heads * sp, dim)


def enable_attention(
    group: dist.ProcessGroup,
    sp: int,
    implementation: str,
    packing: str = "bshd",
) -> None:
    """
    Wrap one registered HuggingFace attention implementation with Ulysses.

    The wrapper receives query/key/value already projected and rotated, shaped
    `(batch, heads, seq, head_dim)`, which is the only point where the
    redistribution is a pure permutation of the tensors the model already
    computed. Query and key/value head counts must both survive the split with
    the grouped-query ratio intact; that is checked on the real tensor shapes on
    first use.

    Args:
        group: The caller's sequence-parallel process group.
        sp: Sequence-parallel degree.
        implementation: The `attn_implementation` name to wrap, e.g.
            "flash_attention_2".
        packing: The batch layout. With `thd`, this rank's row holds several
            packed segments, so the all-to-all produces `sp` times as many of
            them; position ids must be gathered to match, exactly as verl's
            `_ulysses_flash_attention_forward` does. With `bshd`, each rank's
            positions are one increasing run and stay local: gathering them
            would introduce a spurious discontinuity that HuggingFace would
            read as a packed sequence.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    original = ALL_ATTENTION_FUNCTIONS.get_interface(implementation, None)
    if original is None:
        raise ValueError(f"No attention implementation registered as {implementation!r}.")

    def ulysses_attention(
        module: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if attention_mask is not None:
            raise ValueError(
                "Ulysses profiling attention does not support a padding mask; the "
                "profiler's synthetic batches are unpadded and causal."
            )
        query = scatter_heads_gather_seq(query.transpose(1, 2), group, sp)
        key = scatter_heads_gather_seq(key.transpose(1, 2), group, sp)
        value = scatter_heads_gather_seq(value.transpose(1, 2), group, sp)
        # THD packs several segments into this rank's row. HuggingFace derives
        # cu_seqlens from position ids, so the gathered sequence needs the gathered
        # ids; without this the flash path sees local ids against a `sp * local`
        # query and is not the varlen kernel the trainer runs.
        gathered_kwargs = kwargs
        if packing == "thd":
            position_ids = kwargs.get("position_ids")
            if position_ids is not None:
                gathered = [torch.empty_like(position_ids) for _ in range(sp)]
                dist.all_gather(gathered, position_ids.contiguous(), group=group)
                gathered_kwargs = dict(kwargs)
                gathered_kwargs["position_ids"] = torch.cat(gathered, dim=-1)
        output, _ = original(
            module,
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            None,
            *args,
            **gathered_kwargs,
        )
        # The HF interface takes `(b, h, s, d)` and returns `(b, s, h, d)`; the model body
        # then reshapes that straight into `(b, s_local, h * d)`. Redistribute in the
        # interface's own layout, and hand it back in the same one.
        output = gather_heads_scatter_seq(output, group, sp)
        return output, None

    ALL_ATTENTION_FUNCTIONS.register(implementation, ulysses_attention)


# Tokens per loss chunk. A 248k-vocab logit chunk this size costs ~2 GiB in bf16,
# and each chunk is recomputed in backward rather than retained, so the peak stays
# near one chunk instead of the full `global_sequence x vocab` tensor. The real
# trainer chunks its logits for the same reason.
# verl's fused head projects 512 tokens at a time (`FusedLinearForPPO`'s default). The
# chunk bounds the fp32 logit tensor to ~0.5 GiB at a 248k vocabulary.
_LOSS_CHUNK_TOKENS = 512

try:  # The trainer uses flash-attn's Triton cross-entropy when it is importable.
    from flash_attn.ops.triton.cross_entropy import cross_entropy_loss as _triton_cross_entropy
except ImportError:  # pragma: no cover - depends on the installed flash-attn
    _triton_cross_entropy = None


class _FusedLogProbs(torch.autograd.Function):
    """
    verl's `FusedLinearForPPO` torch backend, reproduced for measurement.

    The deployment trains with `use_fused_kernels=True`, so its vocabulary head is not
    the library cross-entropy: each chunk projects the hidden states, upcasts the logits
    to fp32, keeps the probabilities for the entropy term, and recomputes both the
    logits and their softmax on the backward pass. That is materially more work per
    token than `F.linear` plus `F.cross_entropy`, and the difference is the trainer's
    cost, so the harness must pay it too.

    Both outputs are returned because the trainer's forward always computes the
    entropy, whether or not the caller folds it into the loss.

    Args:
        hidden: `(tokens, hidden_size)` already sliced to this rank.
        weight: `(vocab_size, hidden_size)` output-head weights.
        targets: `(tokens,)` next-token ids.
        chunk_size: Tokens per projection chunk.
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        total = hidden.shape[0]
        log_probs = torch.empty(total, dtype=torch.float32, device=hidden.device)
        entropy = hidden.new_empty(total)
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            logits = (hidden[start:end] @ weight.t()).float()
            probs = logits.softmax(dim=-1)
            entropy[start:end] = torch.logsumexp(logits, dim=-1) - torch.sum(
                probs * logits, dim=-1
            )
            # flash-attn's Triton kernel is the trainer's path; it needs device tensors,
            # so a CPU test falls through to the same math in PyTorch.
            if _triton_cross_entropy is not None and logits.is_cuda:
                log_probs[start:end] = -_triton_cross_entropy(
                    logits, targets[start:end]
                )[0]
            else:
                log_probs[start:end] = (
                    logits.log_softmax(dim=-1)
                    .gather(-1, targets[start:end].unsqueeze(-1))
                    .squeeze(-1)
                )
        ctx.save_for_backward(hidden, weight, targets)
        ctx.chunk_size = chunk_size
        return log_probs, entropy

    @staticmethod
    def backward(
        ctx: Any, dlog_probs: torch.Tensor | None, dentropy: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        hidden, weight, targets = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        dhidden = torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None
        dweight = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
        if dlog_probs is None and dentropy is None:
            return dhidden, dweight, None, None
        total = hidden.shape[0]
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            chunk_hidden = hidden[start:end]
            logits = (chunk_hidden @ weight.t()).float()
            probs = logits.softmax(dim=-1)
            dlogits = torch.zeros_like(logits)
            if dlog_probs is not None:
                one_hot = torch.zeros_like(logits).scatter_(
                    -1, targets[start:end].unsqueeze(-1), 1
                )
                dlogits += dlog_probs[start:end].to(torch.float32).unsqueeze(-1) * (
                    one_hot - probs
                )
            if dentropy is not None:
                chunk_entropy = torch.logsumexp(logits, dim=-1) - torch.sum(
                    probs * logits, dim=-1
                )
                dlogits += (
                    probs
                    * (logits.log_softmax(dim=-1) + chunk_entropy.unsqueeze(-1))
                    * (-dentropy[start:end].to(torch.float32).unsqueeze(-1))
                )
            dlogits = dlogits.to(chunk_hidden.dtype)
            if dhidden is not None:
                dhidden[start:end] = dlogits @ weight
            if dweight is not None:
                dweight += dlogits.t() @ chunk_hidden
        return dhidden, dweight, None, None


def enable_local_loss(
    model: torch.nn.Module,
    group: dist.ProcessGroup | None,
    sp: int,
    *,
    chunk_tokens: int = _LOSS_CHUNK_TOKENS,
) -> None:
    """
    Compute the training loss over this rank's own tokens, as the trainer does.

    verl slices `input_ids` and the rolled labels to `1/sp` before the model
    (`transformer_impl.py`) and the fused head returns per-token log-probs on that
    slice; only the 1-D log-prob tensor is gathered afterwards. The hidden states
    never leave the rank. A harness that gathers them and projects on the global
    sequence runs the vocabulary head `sp` times over per rank, which is why this
    patch replaces that path rather than reproducing it.

    The head itself is `_FusedLogProbs`, the trainer's fused projection: fp32 logits,
    a retained probability tensor, an entropy term, and a backward that recomputes
    both. Using the library cross-entropy here would under-price every forward and
    backward pass through the head.

    Targets are the next token of the packed row, rolled the way the engine rolls
    `input_ids_rmpad` before slicing, so a packed microbatch scores every token it
    holds.

    The loss is this rank's mean log-prob, reduced across the group so every rank
    reports the same value while the backward flows only through its own head.

    Args:
        model: The causal LM, exposing `.model` (the backbone) and `.lm_head` or
            `get_output_embeddings()`.
        group: This rank's Ulysses process group, or None without sequence
            parallelism (the loss then stays local).
        sp: The Ulysses degree; accepted for symmetry with `enable_attention`.
        chunk_tokens: Tokens per projection chunk.

    Raises:
        ValueError: If the model does not expose a backbone and an output head.
    """
    from torch.distributed.tensor import DTensor
    from transformers.modeling_outputs import CausalLMOutputWithPast

    backbone = getattr(model, "model", None)
    # Not every class exposes `get_output_embeddings`; the head is still there under
    # its conventional attribute.
    getter = getattr(model, "get_output_embeddings", None)
    lm_head = getter() if callable(getter) else None
    if lm_head is None:
        lm_head = getattr(model, "lm_head", None)
    if backbone is None or lm_head is None:
        raise ValueError(
            "The model must expose `.model` (the backbone) and `.lm_head` / "
            "`get_output_embeddings()` for the local-loss forward."
        )
    weight = lm_head.weight

    def local_forward(*args: Any, **kwargs: Any) -> Any:
        if args:
            raise TypeError("The sequence-parallel forward expects keyword arguments.")
        input_ids = kwargs.get("input_ids")
        if input_ids is None:
            raise ValueError("The sequence-parallel forward needs input_ids.")
        outputs = backbone(
            input_ids=input_ids,
            attention_mask=None,
            position_ids=kwargs.get("position_ids"),
            use_cache=False,
        )
        hidden = outputs.last_hidden_state
        labels = kwargs.get("labels")
        if labels is None:
            return CausalLMOutputWithPast(logits=lm_head(hidden))

        # `full_tensor()` mirrors the trainer, which materializes the output-head
        # weights before the fused projection because they arrive as DTensors. The
        # dtype cast matches the all-gathered copy: FSDP's mixed-precision policy hands
        # the head bf16 weights, while this launcher stores the shard in the master
        # dtype for the memory inventory.
        head_weight = weight.full_tensor() if isinstance(weight, DTensor) else weight
        head_weight = head_weight.to(hidden.dtype)
        log_probs, _entropy = _FusedLogProbs.apply(
            hidden.reshape(-1, hidden.shape[-1]),
            head_weight,
            torch.roll(labels, shifts=-1, dims=1).reshape(-1),
            chunk_tokens,
        )
        mean = log_probs.mean()
        if group is not None:
            dist.all_reduce(mean, op=dist.ReduceOp.SUM, group=group)
            mean = mean / sp
        return CausalLMOutputWithPast(loss=-mean)

    model.forward = local_forward
