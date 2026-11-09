"""
Time the HuggingFace Qwen3.5 gated-delta-net layer, forward and backward, through `fla` or `eager`.

The FSDP path calls `Qwen3_5GatedDeltaNet.forward` on a packed row, so that is what is timed:
one layer, `hidden_states` of shape `(1, total_tokens, hidden)`, no cache and no mask. The layer
resolves its causal convolution and delta rule at construction, and `apply_gdn_impl` pins them
to `fla` or to the pure torch fallback exactly as the trainer does. `eager` pins only those
two callables, so the layer's gated norm stays whatever it was built with.

**The backward must be isolated from the forward it needs.** `backward()` requires a forward to
have run, so the runner times a grad-enabled forward, then forward plus backward, and subtracts.
A combined row would be double-counted by any consumer that also charges the forward.

**One table holds both implementations.** `gdn_impl` is a slice column and the writer replaces
the file on every write, so both implementations go through one writer. The `kernel_source` is
the implementations the grid exercised, and the tables land under the `hf` backend directory
`GdnTrainingQuery` resolves.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...schema import ProfileValidationError
from ..grid.gdn_training import GdnTrainingPoint, gdn_training_points
from .base import KernelRunner, WriterFactory

# The backend directory `GdnTrainingQuery` resolves, which is not the library's own name.
_FRAMEWORK = "hf"
# Both `fla` and the torch fallback chunk at 64 and the layer passes no override.
_CHUNK_SIZE = 64


@dataclass(frozen=True)
class GdnTrainingRunner(KernelRunner):
    """Times the HF GDN layer's forward and backward against one set of tensors per point.

    `device` is a field so the shape and row contract can be exercised on CPU with a stand-in
    layer. A real sweep leaves it at `cuda`.
    """

    device: str = "cuda"

    def run(self, *, writer_factory: WriterFactory) -> tuple[Path, ...]:
        """
        Time the GDN layer forward and backward across the configured grid.

        Args:
            writer_factory (WriterFactory): Builds a writer from
                `(framework, version, kernel_source)`.

        Returns:
            tuple[Path, ...]: The forward and backward parquet paths.

        Raises:
            ProfileValidationError: If the architecture is incomplete, if the built layer's
                geometry disagrees with the grid point, or if the forward and combined
                measurements are not separable at some point.
            ValueError: If `fla` is requested but is not importable in this process, so the
                layer would otherwise silently run the torch fallback.
        """
        import torch
        import transformers

        from ....cost.kernel.hardware import canonical_dtype
        from ..utils.timing import torch_dtype

        # Canonical so the stored slice equals the one `GdnTrainingQuery.slice_key` builds.
        dtype_name = canonical_dtype(self.config.measurement.dtype)
        dtype = torch_dtype(dtype_name)
        points = gdn_training_points(self.model, self.config.sweep("gdn_training_forward"))

        forward_rows: list[dict[str, object]] = []
        backward_rows: list[dict[str, object]] = []
        layer = None
        built_impl = None
        for point in points:
            # Points are implementation-major, so each implementation builds its layer once.
            if point.gdn_impl != built_impl:
                layer = None
                torch.cuda.empty_cache()
                layer = self._build_layer(point.gdn_impl, dtype=dtype)
                built_impl = point.gdn_impl
            self._check_geometry(layer, point)
            forward_s, backward_s = self._time_point(layer, point, dtype=dtype)
            torch.cuda.empty_cache()
            slice_fields = {
                "num_key_heads": point.num_key_heads,
                "num_value_heads": point.num_value_heads,
                "head_dim": point.head_dim,
                "attn_dtype": dtype_name,
                "chunk_size": _CHUNK_SIZE,
                "gdn_impl": point.gdn_impl,
                "total_tokens": point.total_tokens,
            }
            forward_rows.append(self.row("gdn_training_forward", latency_s=forward_s, **slice_fields))
            backward_rows.append(self.row("gdn_training_backward", latency_s=backward_s, **slice_fields))

        kernel_source = "+".join(sorted({point.gdn_impl for point in points}))
        writer = writer_factory(_FRAMEWORK, str(transformers.__version__), kernel_source)
        return (
            writer.write("gdn_training_forward", forward_rows),
            writer.write("gdn_training_backward", backward_rows),
        )

    def _build_layer(self, gdn_impl: str, *, dtype: Any) -> Any:
        """
        Build one trainable GDN layer from the checkpoint config and pin its implementation.

        The layer is constructed directly rather than through a whole model. Only its geometry
        matters, and a full model would allocate the embedding, head and vision tower to time a
        layer that reads none of them.

        Args:
            gdn_impl (str): `fla` or `eager`.
            dtype (Any): The `torch.dtype` of the layer's parameters.

        Returns:
            Any: A `Qwen3_5GatedDeltaNet` in train mode on `self.device`.

        Raises:
            ValueError: If `gdn_impl` is unknown, or is `fla` while `fla` is not importable.
        """
        import torch
        from transformers import AutoConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

        from ...adapters.fsdp.launch import apply_gdn_impl

        config = AutoConfig.from_pretrained(str(self.model.name))
        # A multimodal checkpoint nests the language backbone, and the layer reads its geometry there.
        text_config = getattr(config, "text_config", None) or config
        text_config.dtype = dtype
        with torch.device(self.device):
            layer = Qwen3_5GatedDeltaNet(text_config, layer_idx=0).to(dtype)
        layer.train()
        apply_gdn_impl(layer, gdn_impl)
        return layer

    @staticmethod
    def _check_geometry(layer: Any, point: GdnTrainingPoint) -> None:
        """Raise unless the built layer has the heads the point's table row will claim."""
        built = (layer.num_k_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim)
        expected = (point.num_key_heads, point.num_value_heads, point.head_dim, point.head_dim)
        if built != expected:
            raise ProfileValidationError(
                f"The built GDN layer has (key heads, value heads, key dim, value dim) {built}, "
                f"but the grid point expects {expected}, so a row would be filed under the wrong slice."
            )

    def _time_point(self, layer: Any, point: GdnTrainingPoint, *, dtype: Any) -> tuple[float, float]:
        """
        Time one point's forward and isolate its backward.

        The input and gradient tensors are function-locals so they die with this frame, before
        the caller empties the allocator cache for the next and possibly larger point.

        Args:
            layer (Any): The pinned GDN layer.
            point (GdnTrainingPoint): Implementation and packed token count to measure.
            dtype (Any): The `torch.dtype` to allocate the input at.

        Returns:
            tuple[float, float]: `(forward_s, backward_s)`, the backward already isolated.

        Raises:
            ProfileValidationError: If the layer's output is not finite, or if the backward comes
                out non-positive, meaning the two measurements are not separable here.
        """
        import torch

        hidden_states = torch.randn(
            1, point.total_tokens, layer.hidden_size, dtype=dtype, device=self.device, requires_grad=True
        )
        output = layer(hidden_states)
        if not bool(torch.isfinite(output).all()):
            raise ProfileValidationError(
                f"The GDN layer produced a non-finite output at implementation {point.gdn_impl!r} "
                f"and {point.total_tokens} tokens, so its timing would not describe a working kernel."
            )
        grad_output = torch.randn_like(output)
        del output

        def forward(module=layer, x=hidden_states) -> None:
            module(x)

        def forward_and_backward(module=layer, x=hidden_states, g=grad_output) -> None:
            # Cleared so every timed backward writes fresh gradients rather than accumulating.
            module.zero_grad(set_to_none=True)
            x.grad = None
            module(x).backward(g)

        forward_s = self.time(forward, op_name="gdn_training_forward")
        combined_s = self.time(forward_and_backward, op_name="gdn_training_backward")
        layer.zero_grad(set_to_none=True)
        backward_s = combined_s - forward_s
        if backward_s <= 0.0:
            raise ProfileValidationError(
                f"Backward time came out non-positive ({backward_s:.6g}s) at implementation "
                f"{point.gdn_impl!r} and {point.total_tokens} tokens, so the forward and combined "
                f"measurements are not separable. Raise measurement.active_iterations."
            )
        return forward_s, backward_s
