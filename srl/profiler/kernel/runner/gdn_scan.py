"""
Time Megatron's gated-delta-net core: the causal convolution plus fla's chunked delta rule.

The shape is the one `megatron.core.ssm.GatedDeltaNet` runs after its projections: a mixed qkv of
`(batch, 2 * key_heads * head_dim + value_heads * head_dim)` channels goes through
`causal_conv1d_fn` with `silu`, is split, has query and key repeated to the value-head count, and
is handed to `chunk_gated_delta_rule` with `use_qk_l2norm_in_kernel=False`. The layer applies
l2norm separately, and that stays in the framework calibration's unnamed population; including
it here would price it twice.

**The backward must be isolated from the forward it needs.** `backward()` requires a forward to
have run, so the runner times a grad-enabled forward, then forward plus backward, and subtracts.
A combined row would be double-counted by any consumer that also charges the forward.

One table holds both directions; `direction` selects which file is read.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...schema import ProfileValidationError
from ..grid.gdn_scan import GdnScanPoint, gdn_scan_points
from .base import KernelRunner, WriterFactory

_FRAMEWORK = "fla"
# Both fla and Megatron's layer chunk at 64 and neither passes an override.
_CHUNK_SIZE = 64
# The layer's convolution width; `linear_conv_kernel_dim` in the checkpoint.
_CONV_WIDTH = 4


@dataclass(frozen=True)
class GdnScanRunner(KernelRunner):
    """Times the conv + scan core's forward and backward against one set of tensors per point.

    `device` is a field so the shape contract can be exercised on CPU with stand-in callables;
    a real sweep leaves it at `cuda`.
    """

    device: str = "cuda"

    def run(self, *, writer_factory: WriterFactory) -> tuple[Path, ...]:
        """
        Time the core forward and backward across the configured grid.

        Args:
            writer_factory (WriterFactory): Builds a writer from
                `(framework, version, kernel_source)`.

        Returns:
            tuple[Path, ...]: The forward and backward parquet paths.

        Raises:
            ProfileValidationError: If the backward is not separable from the combined call.
            ValueError: If `fla` or `causal_conv1d` is not importable, so the sweep would
                otherwise measure the torch fallback and file it under `fla`.
        """

        try:
            import fla
            from causal_conv1d import causal_conv1d_fn
            from fla.modules.l2norm import l2norm
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        except ImportError as error:  # pragma: no cover - depends on the installed stack
            raise ValueError(
                "The gdn_scan family times fla's chunked delta rule; install flash-linear-attention "
                "and causal-conv1d or do not configure this family."
            ) from error

        from ....cost.kernel.hardware import canonical_dtype
        from ..utils.timing import torch_dtype

        dtype_name = canonical_dtype(self.config.measurement.dtype)
        dtype = torch_dtype(dtype_name)
        points = gdn_scan_points(
            self.model,
            self.config.sweep("gdn_scan_forward"),
            tensor_parallel=self.config.tensor_parallel,
        )

        forward_rows: list[dict[str, object]] = []
        backward_rows: list[dict[str, object]] = []
        for point in points:
            forward_s, backward_s = self._time_point(
                point,
                dtype=dtype,
                conv_fn=causal_conv1d_fn,
                scan_fn=chunk_gated_delta_rule,
                norm_fn=l2norm,
            )
            import torch as _torch

            _torch.cuda.empty_cache()
            slice_fields = {
                "num_key_heads": point.num_key_heads,
                "num_value_heads": point.num_value_heads,
                "head_dim": point.head_dim,
                "attn_dtype": dtype_name,
                "chunk_size": _CHUNK_SIZE,
                "total_tokens": point.total_tokens,
            }
            forward_rows.append(self.row("gdn_scan_forward", latency_s=forward_s, **slice_fields))
            backward_rows.append(
                self.row("gdn_scan_backward", latency_s=backward_s, **slice_fields)
            )

        writer = writer_factory(_FRAMEWORK, str(fla.__version__), "fla")
        return (
            writer.write("gdn_scan_forward", forward_rows),
            writer.write("gdn_scan_backward", backward_rows),
        )

    def _time_point(
        self,
        point: GdnScanPoint,
        *,
        dtype: Any,
        conv_fn: Any,
        scan_fn: Any,
        norm_fn: Any,
    ) -> tuple[float, float]:
        """
        Time one point's core forward and isolate its backward.

        The tensors are function-locals so they die with this frame, before the caller empties
        the allocator cache for the next, possibly larger, point.

        Args:
            point (GdnScanPoint): Head counts and token count to measure.
            dtype (Any): The `torch.dtype` to allocate the activations at.
            conv_fn (Any): `causal_conv1d_fn`.
            scan_fn (Any): `chunk_gated_delta_rule`.
            norm_fn (Any): `fla.modules.l2norm`, which the layer applies to query and key
                before the scan and which is part of the core's cost.

        Returns:
            tuple[float, float]: `(forward_s, backward_s)`, the backward already isolated.

        Raises:
            ProfileValidationError: If the scan's output is not finite, or the backward comes
                out non-positive, meaning the two measurements are not separable here.
        """
        import torch

        tokens = point.total_tokens
        key_width = point.num_key_heads * point.head_dim
        value_width = point.num_value_heads * point.head_dim
        channels = 2 * key_width + value_width
        repeat = max(point.num_value_heads // point.num_key_heads, 1)

        q = torch.randn(1, tokens, key_width, dtype=dtype, device=self.device, requires_grad=True)
        k = torch.randn(1, tokens, key_width, dtype=dtype, device=self.device, requires_grad=True)
        v = torch.randn(1, tokens, value_width, dtype=dtype, device=self.device, requires_grad=True)
        weight = torch.randn(channels, _CONV_WIDTH, dtype=dtype, device=self.device, requires_grad=True)
        bias = torch.randn(channels, dtype=dtype, device=self.device, requires_grad=True)
        # The layer's decay is `-exp(A_log) * softplus(...)`, so it is non-positive; a positive
        # log-space decay overflows the recurrence. `beta` is a sigmoid, so it lies in (0, 1).
        g = -torch.rand(1, tokens, point.num_value_heads, dtype=torch.float32, device=self.device) * 4.0
        beta = torch.sigmoid(
            torch.randn(1, tokens, point.num_value_heads, dtype=dtype, device=self.device)
        )

        def core():
            mixed = torch.cat([q.reshape(1, tokens, -1), k.reshape(1, tokens, -1), v.reshape(1, tokens, -1)], dim=-1)
            convolved = conv_fn(
                x=mixed.transpose(1, 2).contiguous(),
                weight=weight,
                bias=bias,
                activation="silu",
            ).transpose(1, 2)
            query, key, value = torch.split(convolved, [key_width, key_width, value_width], dim=-1)
            query = query.reshape(1, tokens, point.num_key_heads, point.head_dim)
            key = key.reshape(1, tokens, point.num_key_heads, point.head_dim)
            value = value.reshape(1, tokens, point.num_value_heads, point.head_dim)
            # The layer normalizes first and repeats afterwards, so mirror that order.
            query = norm_fn(query.contiguous())
            key = norm_fn(key.contiguous())
            if repeat > 1:
                query = query.repeat_interleave(repeat, dim=2)
                key = key.repeat_interleave(repeat, dim=2)
            output, _ = scan_fn(
                query.contiguous(),
                key.contiguous(),
                value.contiguous(),
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=False,
            )
            return output

        with torch.no_grad():
            probe = core()
        if not bool(torch.isfinite(probe).all()):
            raise ProfileValidationError(
                f"The GDN core produced a non-finite output at {tokens} tokens, so its timing "
                "would not describe a working kernel."
            )
        del probe

        grad_output = torch.randn(1, tokens, point.num_value_heads, point.head_dim, dtype=dtype, device=self.device)

        def forward():
            core()

        def forward_and_backward():
            for tensor in (q, k, v, weight, bias):
                tensor.grad = None
            core().backward(grad_output)

        forward_s = self.time(forward, op_name="gdn_scan_forward")
        combined_s = self.time(forward_and_backward, op_name="gdn_scan_backward")
        backward_s = combined_s - forward_s
        if backward_s <= 0.0:
            raise ProfileValidationError(
                f"Backward time came out non-positive ({backward_s:.6g}s) at {tokens} tokens, "
                "so the forward and combined measurements are not separable. Raise "
                "measurement.active_iterations."
            )
        return forward_s, backward_s
