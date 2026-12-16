"""
Time the `flash_attn` entry points HuggingFace `flash_attention_2` calls, forward and backward.

A BSHD batch goes through `flash_attn_func` and a THD pack through `flash_attn_varlen_func`.
Those are different kernels, so `layout` is a slice column and each point is timed through the
entry point its layout names. A THD point is one sequence from a `cu_seqlens` pack, which is
how the grid enumerates it, so `cu_seqlens` here is always `[0, seq_len]`.

**The backward must be isolated from the forward it needs.** `backward()` requires a forward to
have run, so the runner times `forward + backward` and subtracts the separately timed forward.
A combined row would be double-counted by any consumer that also charges the forward.

**The tables are written under the `hf` backend.** That is the directory `HfAttentionQuery`
resolves, so the writer's framework is `hf` rather than the library name. The flash-attn
version is the table version and `kernel_source` names the entry points the grid exercised.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...schema import ProfileValidationError
from ..grid.attention_hf import HfAttentionPoint, hf_attention_points
from .base import KernelRunner, WriterFactory

# The framework directory `HfAttentionQuery` resolves, which is not the library's own name.
_FRAMEWORK = "hf"
# Which `flash_attn` function each layout runs.
_ENTRY_POINT_BY_LAYOUT = {"bshd": "flash_attn_func", "thd": "flash_attn_varlen_func"}


@dataclass(frozen=True)
class HfAttentionRunner(KernelRunner):
    """Times `flash_attn` forward and backward against one set of tensors per point.

    `device` is a field so the shape and row contract can be exercised on CPU with a stand-in
    `flash_attn`. A real sweep leaves it at `cuda`.
    """

    device: str = "cuda"

    def run(self, *, writer_factory: WriterFactory) -> tuple[Path, ...]:
        """
        Time HF attention forward and backward across the configured grid.

        Args:
            writer_factory (WriterFactory): Builds a writer from
                `(framework, version, kernel_source)`.

        Returns:
            tuple[Path, ...]: The forward and backward parquet paths.

        Raises:
            ProfileValidationError: If the architecture is incomplete, or if the forward and
                combined measurements are not separable at some point.
        """
        import flash_attn
        import torch

        from ....cost.kernel.hardware import canonical_dtype
        from ..utils.timing import torch_dtype

        # Canonical so the stored slice equals the one `HfAttentionQuery.slice_key` builds.
        dtype_name = canonical_dtype(self.config.measurement.dtype)
        dtype = torch_dtype(dtype_name)
        points = hf_attention_points(self.model, self.config.sweep("hf_attention_forward"))

        forward_rows: list[dict[str, object]] = []
        backward_rows: list[dict[str, object]] = []
        for point in points:
            forward_s, backward_s = self._time_point(point, flash_attn=flash_attn, dtype=dtype)
            torch.cuda.empty_cache()
            slice_fields = {
                "num_key_value_heads": point.num_kv_heads,
                "head_dim": point.head_dim,
                "attn_dtype": dtype_name,
                "layout": point.layout,
                "num_heads": point.num_heads,
                "batch_size": point.batch_size,
                "seq_len": point.seq_len,
            }
            forward_rows.append(
                self.row("hf_attention_forward", latency_s=forward_s, **slice_fields)
            )
            backward_rows.append(
                self.row("hf_attention_backward", latency_s=backward_s, **slice_fields)
            )

        kernel_source = "+".join(sorted({_ENTRY_POINT_BY_LAYOUT[point.layout] for point in points}))
        writer = writer_factory(_FRAMEWORK, str(flash_attn.__version__), kernel_source)
        return (
            writer.write("hf_attention_forward", forward_rows),
            writer.write("hf_attention_backward", backward_rows),
        )

    def _time_point(
        self, point: HfAttentionPoint, *, flash_attn: Any, dtype: Any
    ) -> tuple[float, float]:
        """
        Time one point's forward and isolate its backward.

        The q/k/v tensors are function-locals so they die with this frame, before the caller
        empties the allocator cache for the next and possibly larger point.

        Args:
            point (HfAttentionPoint): Layout, head counts and shape to measure.
            flash_attn (Any): The imported `flash_attn` module.
            dtype (Any): The `torch.dtype` to allocate at.

        Returns:
            tuple[float, float]: `(forward_s, backward_s)`, the backward already isolated.

        Raises:
            ProfileValidationError: If the backward comes out non-positive, meaning the two
                measurements are not separable at this iteration count.
        """
        import torch

        if point.layout == "thd":
            # One packed row: tokens lead and there is no batch dimension.
            query_shape = (point.seq_len, point.num_heads, point.head_dim)
            kv_shape = (point.seq_len, point.num_kv_heads, point.head_dim)
        else:
            query_shape = (point.batch_size, point.seq_len, point.num_heads, point.head_dim)
            kv_shape = (point.batch_size, point.seq_len, point.num_kv_heads, point.head_dim)
        query, key, value = (
            torch.randn(shape, dtype=dtype, device=self.device, requires_grad=True)
            for shape in (query_shape, kv_shape, kv_shape)
        )
        attend = self._attention_call(point, flash_attn)

        output = attend(query, key, value)
        grad_output = torch.randn_like(output)

        forward_s = self.time(
            lambda a=attend, q=query, k=key, v=value: a(q, k, v), op_name="hf_attention_forward"
        )

        def forward_and_backward(a=attend, q=query, k=key, v=value, g=grad_output) -> None:
            # Cleared so every timed backward writes fresh gradients rather than accumulating.
            for tensor in (q, k, v):
                tensor.grad = None
            a(q, k, v).backward(g)

        combined_s = self.time(forward_and_backward, op_name="hf_attention_backward")
        backward_s = combined_s - forward_s
        if backward_s <= 0.0:
            raise ProfileValidationError(
                f"Backward time came out non-positive ({backward_s:.6g}s) at layout "
                f"{point.layout!r}, batch size {point.batch_size}, sequence length "
                f"{point.seq_len} and {point.num_heads} heads, so the forward and combined "
                f"measurements are not separable. Raise measurement.active_iterations."
            )
        return forward_s, backward_s

    def _attention_call(
        self, point: HfAttentionPoint, flash_attn: Any
    ) -> Callable[[Any, Any, Any], Any]:
        """Return `attend(q, k, v)`, the entry point this point's layout runs, causal."""
        if point.layout == "thd":
            import torch

            cu_seqlens = torch.tensor([0, point.seq_len], dtype=torch.int32, device=self.device)
            return lambda q, k, v: flash_attn.flash_attn_varlen_func(
                q, k, v, cu_seqlens, cu_seqlens,
                max_seqlen_q=point.seq_len, max_seqlen_k=point.seq_len, causal=True,
            )
        return lambda q, k, v: flash_attn.flash_attn_func(q, k, v, causal=True)
