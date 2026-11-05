"""Ulysses sequence parallelism for the FSDP profiling launcher.

The real deployment this exists to price trains FSDP2 with
`ulysses_sequence_parallel_size=4` (verl's `FSDPUlyssesShardingManager`). Ulysses
trades sequence for heads inside attention: each rank holds one contiguous slice of
the sequence, an all-to-all redistributes it so every rank holds the full sequence
with `heads/sp` heads, attention runs locally, and a second all-to-all restores the
slice layout. The trainer also gathers the hidden states back to the full sequence
before `lm_head`, which is why the logits tensor is sized by the *global* sequence
even though every transformer block runs on the local slice.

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
* `enable_gathered_logits` — replaces the model's forward with one that gathers
  the sequence-parallel hidden states and computes the loss over chunks of the
  global sequence, which is what the real trainer's chunked/fused logits do. A
  full-sequence logit tensor is exactly the allocation the deployment says costs
  ~16 GiB and is why it chunks.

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
    "enable_gathered_logits",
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


class _GatherSequence(torch.autograd.Function):
    """All-gather each rank's sequence slice into the full sequence.

    The gathered tensor is identical on every rank, so the gradient of every rank's
    own slice already equals its slice of the upstream gradient; no collective is
    needed in the backward pass. The `1/sp` factor expresses that each rank's copy
    of the loss is one redundant view of the same objective, matching how the
    parallel loss is averaged in the real trainer.
    """

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, group: dist.ProcessGroup, sp: int) -> torch.Tensor:
        ctx.group = group
        ctx.sp = sp
        ctx.rank = dist.get_rank(group)
        ctx.slice = tensor.shape[1]
        parts = [
            torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
            for _ in range(sp)
        ]
        dist.all_gather(parts, tensor.contiguous(), group=group)
        return torch.cat(parts, dim=1)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        start = ctx.rank * ctx.slice
        return grad[:, start : start + ctx.slice] / ctx.sp, None, None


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


def enable_attention(group: dist.ProcessGroup, sp: int, implementation: str) -> None:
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
        output, _ = original(
            module,
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            None,
            *args,
            **kwargs,
        )
        output = gather_heads_scatter_seq(output.transpose(1, 2), group, sp)
        return output.transpose(1, 2), None

    ALL_ATTENTION_FUNCTIONS.register(implementation, ulysses_attention)


# Tokens per loss chunk. A 248k-vocab logit chunk this size costs ~2 GiB in bf16,
# and each chunk is recomputed in backward rather than retained, so the peak stays
# near one chunk instead of the full `global_sequence x vocab` tensor. The real
# trainer chunks its logits for the same reason.
_LOSS_CHUNK_TOKENS = 4096


def enable_gathered_logits(
    model: torch.nn.Module,
    group: dist.ProcessGroup,
    sp: int,
    *,
    chunk_tokens: int = _LOSS_CHUNK_TOKENS,
) -> None:
    """
    Replace the model's forward with a sequence-gathering, chunked-loss forward.

    The real trainer gathers the sequence-parallel hidden states back to the full
    global sequence before the vocabulary projection, then computes the loss over
    **chunks** of that sequence: the script that runs this deployment notes a ~16 GiB
    full-sequence logit allocation under sequence parallelism, and chunking is what
    keeps it from exhausting the device. Reproducing the gather without the chunking
    would make the profiler OOM on shapes the real trainer runs comfortably, so both
    halves are reproduced here.

    The patch sits on the root module's `forward` rather than on `lm_head`, because
    the chunked cross-entropy consumes the backbone's hidden states before any logit
    tensor exists. Calling the backbone submodule from inside the patched forward is
    safe under FSDP2: the root's pre-forward hook has already all-gathered the
    root-owned parameters by the time this code runs.

    Only the training path (`labels` present) is fused. A call without labels falls
    back to the ordinary full-logit head, which the profiler never exercises.
    """
    from torch.utils.checkpoint import checkpoint
    from transformers.modeling_outputs import CausalLMOutputWithPast

    backbone = getattr(model, "model", None)
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        # Not every HuggingFace class overrides `get_output_embeddings`; the head is
        # still there under its conventional attribute.
        lm_head = getattr(model, "lm_head", None)
    if backbone is None or lm_head is None:
        raise ValueError(
            "The model must expose `.model` (the backbone) and `.lm_head` / "
            "`get_output_embeddings()` for the chunked-loss forward."
        )
    vocab_size = int(lm_head.out_features)

    def chunked_cross_entropy(hidden: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        import torch.nn.functional as F

        logits = lm_head(hidden)
        loss = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        return loss, (targets != -100).sum()

    def sp_forward(*args: Any, **kwargs: Any) -> Any:
        if args:
            raise TypeError("The sequence-parallel forward expects keyword arguments.")
        input_ids = kwargs.get("input_ids")
        labels = kwargs.get("labels")
        if input_ids is None:
            raise ValueError("The sequence-parallel forward needs input_ids.")
        outputs = backbone(
            input_ids=input_ids,
            attention_mask=kwargs.get("attention_mask"),
            position_ids=kwargs.get("position_ids"),
            use_cache=False,
        )
        hidden = _GatherSequence.apply(outputs.last_hidden_state, group, sp)
        if labels is None:
            return CausalLMOutputWithPast(logits=lm_head(hidden))

        parts = [
            torch.empty(labels.shape, dtype=labels.dtype, device=labels.device)
            for _ in range(sp)
        ]
        dist.all_gather(parts, labels.contiguous(), group=group)
        gathered = torch.cat(parts, dim=1)

        # Position p predicts label p+1, so the usable logit span is [0, S-1).
        seq = hidden.shape[1]
        total = torch.zeros((), device=hidden.device, dtype=torch.float32)
        count = torch.zeros((), device=hidden.device, dtype=torch.int64)
        for start in range(0, max(seq - 1, 0), chunk_tokens):
            end = min(start + chunk_tokens, seq - 1)
            loss_sum, loss_count = checkpoint(
                chunked_cross_entropy,
                hidden[:, start:end],
                gathered[:, start + 1 : end + 1],
                use_reentrant=False,
            )
            total = total + loss_sum
            count = count + loss_count
        loss = total / count.clamp(min=1)
        return CausalLMOutputWithPast(loss=loss)

    model.forward = sp_forward
