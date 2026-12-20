"""Time the three kernels a gated-delta-net layer runs around the scan `gdn:` measures.

Two of the three are single fused launches and are timed by CUDA graph replay, matching the
`graph_replayed` flag each op declares: a decode step replays one FULL graph that contains the
convolution update, and the gated norm is not a splitting op so it stays inside the piecewise
graph a prefill or mixed batch captures. The state preparation is a chain of `aten` kernels run
eagerly inside `vllm::qwen_gdn_attention_core`, which IS a splitting op, so it is timed by
summing its kernels' device durations rather than by bracketing the whole chain once.

Each point's tensors are function-locals of the `_time_*` method, so they die with that frame
and the caller can empty the allocator cache between points.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..grid.gdn_aux import (
    GdnAuxDims,
    GdnConvPoint,
    GdnNormPoint,
    GdnStatePoint,
    gdn_aux_dims,
    gdn_conv_points,
    gdn_norm_points,
    gdn_state_points,
)
from .base import KernelRunner, WriterFactory

_NORM_EPS = 1.0e-6


@dataclass(frozen=True)
class GdnAuxRunner(KernelRunner):
    """Times the convolution update, the gated norm and the state preparation in one sweep."""

    def run(self, *, writer_factory: WriterFactory) -> tuple[Path, ...]:
        """
        Time all three auxiliary kernels across their grids and write three tables.

        Args:
            writer_factory (WriterFactory): Builds a writer from
                `(framework, version, kernel_source)`.

        Returns:
            tuple[Path, ...]: The three written parquet paths.
        """
        import torch
        import vllm

        from ....cost.kernel.hardware import canonical_dtype
        from ..utils.timing import torch_dtype

        dtype_name = canonical_dtype(self.config.measurement.dtype)
        dtype = torch_dtype(dtype_name)
        dims = gdn_aux_dims(self.model, tensor_parallel=self.config.tensor_parallel)

        conv_rows: list[dict[str, object]] = []
        for point in gdn_conv_points(self.config.sweep("gdn_conv_update")):
            latency_s = self._time_conv(point, dims=dims, dtype=dtype)
            torch.cuda.empty_cache()
            conv_rows.append(
                self.row(
                    "gdn_conv_update",
                    latency_s=latency_s,
                    num_key_heads=dims.num_key_heads,
                    num_value_heads=dims.num_value_heads,
                    head_dim=dims.head_dim,
                    conv_width=dims.conv_width,
                    conv_dtype=dtype_name,
                    batch_size=point.batch_size,
                )
            )

        norm_rows: list[dict[str, object]] = []
        for point in gdn_norm_points(self.config.sweep("gdn_norm_gated")):
            latency_s = self._time_norm(point, dims=dims, dtype=dtype)
            torch.cuda.empty_cache()
            norm_rows.append(
                self.row(
                    "gdn_norm_gated",
                    latency_s=latency_s,
                    num_value_heads=dims.num_value_heads,
                    head_dim=dims.head_dim,
                    norm_dtype=dtype_name,
                    num_tokens=point.num_tokens,
                )
            )

        state_rows: list[dict[str, object]] = []
        for point in gdn_state_points(self.config.sweep("gdn_state_prep")):
            latency_s = self._time_state(point, dims=dims, dtype=dtype)
            torch.cuda.empty_cache()
            state_rows.append(
                self.row(
                    "gdn_state_prep",
                    latency_s=latency_s,
                    num_value_heads=dims.num_value_heads,
                    head_dim=dims.head_dim,
                    state_dtype=dtype_name,
                    num_requests=point.num_requests,
                )
            )

        version = str(vllm.__version__)
        return (
            writer_factory(
                "vllm",
                version,
                "vllm.model_executor.layers.mamba.ops.causal_conv1d",
            ).write("gdn_conv_update", conv_rows),
            writer_factory(
                "vllm",
                version,
                "vllm.third_party.flash_linear_attention.ops.layernorm_guard",
            ).write("gdn_norm_gated", norm_rows),
            writer_factory("vllm", version, "torch").write("gdn_state_prep", state_rows),
        )

    def _time_conv(self, point: GdnConvPoint, *, dims: GdnAuxDims, dtype: Any) -> float:
        """
        Allocate, time and release one convolution-update point.

        Args:
            point (GdnConvPoint): The decode batch to measure at.
            dims (GdnAuxDims): Per-rank channel geometry.
            dtype (Any): The `torch.dtype` to allocate at.

        Returns:
            float: Mean per-call latency in seconds.
        """
        import torch
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

        channels = dims.conv_dim
        x = torch.randn(point.batch_size, channels, dtype=dtype, device="cuda")
        # Block 0 is the null block, and the kernel returns early for a sequence that maps to
        # it, so this batch's cache rows start at 1 exactly as the engine's block table does.
        indices = torch.arange(1, point.batch_size + 1, dtype=torch.int32, device="cuda")
        conv_state = torch.zeros(
            point.batch_size + 1, channels, dims.conv_width - 1, dtype=dtype, device="cuda"
        )
        weight = torch.randn(channels, dims.conv_width, dtype=dtype, device="cuda")
        bias = torch.randn(channels, dtype=dtype, device="cuda")

        def call(i=x, s=conv_state, w=weight, b=bias, n=indices) -> None:
            causal_conv1d_update(i, s, w, b, "silu", conv_state_indices=n, validate_data=False)

        return self.time(call, op_name="gdn_conv_update")

    def _time_norm(self, point: GdnNormPoint, *, dims: GdnAuxDims, dtype: Any) -> float:
        """
        Allocate, time and release one gated-normalisation point.

        The call is the fused entry point `RMSNormGated.forward_cuda` reaches, with the bias
        and group size the GDN layer builds it with.

        Args:
            point (GdnNormPoint): The token total to measure at.
            dims (GdnAuxDims): Per-rank width geometry.
            dtype (Any): The `torch.dtype` to allocate at.

        Returns:
            float: Mean per-call latency in seconds.
        """
        import torch
        from vllm.third_party.flash_linear_attention.ops.layernorm_guard import rmsnorm_fn

        # The layer reshapes to `(-1, head_v_dim)` before the call, so one row is one token's
        # head and the reduction runs over `head_v_dim` rather than over the packed width.
        rows = point.num_tokens * dims.num_value_heads
        x = torch.randn(rows, dims.head_dim, dtype=dtype, device="cuda")
        z = torch.randn(rows, dims.head_dim, dtype=dtype, device="cuda")
        weight = torch.ones(dims.head_dim, dtype=dtype, device="cuda")

        def call(i=x, g=z, w=weight) -> None:
            rmsnorm_fn(
                i,
                w,
                None,
                z=g,
                eps=_NORM_EPS,
                group_size=None,
                norm_before_gate=True,
                activation="silu",
            )

        return self.time(call, op_name="gdn_norm_gated")

    def _time_state(self, point: GdnStatePoint, *, dims: GdnAuxDims, dtype: Any) -> float:
        """
        Allocate, time and release one state-preparation point.

        The three statements are the layer's own: the gather, the masked zero-fill for the
        requests that carry no initial state, and the write-back of the recurrence's final
        state into the cache rows.

        Args:
            point (GdnStatePoint): The prefilling request count to measure at.
            dims (GdnAuxDims): Per-rank state geometry.
            dtype (Any): The cache dtype to allocate the state at.

        Returns:
            float: Mean device seconds per call.
        """
        import torch

        state = torch.randn(
            point.num_requests,
            dims.num_value_heads,
            dims.head_dim,
            dims.head_dim,
            dtype=dtype,
            device="cuda",
        )
        indices = torch.arange(point.num_requests, dtype=torch.long, device="cuda")
        has_initial = torch.zeros(point.num_requests, dtype=torch.bool, device="cuda")
        has_initial[::2] = True
        recurrence = torch.randn(
            point.num_requests,
            dims.num_value_heads,
            dims.head_dim,
            dims.head_dim,
            dtype=torch.float32,
            device="cuda",
        )

        def call(s=state, i=indices, h=has_initial, r=recurrence) -> None:
            initial_state = s[i]
            initial_state[~h, ...] = 0
            s[i] = r.to(s.dtype)

        return self.time(call, op_name="gdn_state_prep")
