"""
The three kernels a gated-delta-net layer runs around the two ops `gdn` already prices.

`gdn_context` and `gdn_decode` measure the fused scan and the recurrent step. A GDN layer also
runs three kernels neither table contains, and nothing else in the tree prices them:

- `gdn_conv_update`: the single-token causal convolution over the packed `[q, k, v]`
  projection. Its state is a `(conv_dim, width - 1)` window per request rather than a KV
  cache, so it costs the same at any history depth.
- `gdn_norm_gated`: the gated RMS normalisation between the scan and the output projection.
- `gdn_state_prep`: the prefill path's recurrent-state gather, masked zero-fill and
  write-back. These bracket the `chunk_gated_delta_rule` call rather than sitting inside it,
  so they are absent from the `gdn_context` table.

All three live in one family and share one `gdn_aux:` sweep subtree and one runner, the way
the two `gdn` ops share `gdn:` and `profile_gdn`. They are a separate family rather than new
members of `gdn` because `srl-profile kernels run` calls `ops_for_family(family)[0].measure()`
once per family: an op added to `gdn` would sort after `gdn_context` and never have its table
written. Two existing tests also pin family `gdn` to exactly its two ops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..hardware import GpuSpec, dtype_bytes
from ..sol import SolComponents
from .base import register_op


def _parse_gdn_aux_sweep(value: dict[str, Any]) -> Any:
    """Parse the shared `gdn_aux:` sweep subtree."""
    # Imported lazily: the cost path prices kernels from parquet and must not load the
    # profiler package to do it. Four dots because this module is
    # `srl.cost.kernel.ops.gdn_aux`. `tests/test_kernel_package_imports.py` checks the depth.
    from ....profiler.kernel.sweep import GdnAuxSweep

    return GdnAuxSweep.from_dict(value)


def _measure_gdn_aux(model: Any, config: Any, *, writer_factory: Any) -> tuple[Any, ...]:
    """Measure all three ops and write three tables."""
    from ....profiler.kernel.runner.gdn_aux import GdnAuxRunner

    return GdnAuxRunner(model, config).run(writer_factory=writer_factory)


@dataclass(frozen=True)
class GdnConvUpdateKernelOp:
    """The single-token causal convolution of a gated-delta-net decode step.

    Frozen because the instance below is a registry singleton shared by every caller.
    """

    name = "gdn_conv_update"
    family = "gdn_aux"
    slice_columns = (
        "num_key_heads",
        "num_value_heads",
        "head_dim",
        "conv_width",
        "conv_dtype",
    )
    axis_columns = ("batch_size",)
    fits_floor = True
    # Inside `vllm::qwen_gdn_attention_core`, which a decode batch replays as part of the one
    # FULL graph spanning the forward pass.
    graph_replayed = True

    def sol(
        self,
        spec: GpuSpec,
        *,
        slice_key: tuple[Any, ...],
        coords: tuple[float, ...],
        floor_s: float = 0.0,
    ) -> SolComponents:
        """
        Return the roofline of one causal convolution update over a decode batch.

        Args:
            spec (GpuSpec): Hardware the roofline is evaluated against.
            slice_key (tuple[Any, ...]): This op's `slice_columns` values.
            coords (tuple[float, ...]): `(batch_size,)`.
            floor_s (float): Fitted dispatch floor in seconds, applied inside the `max`.

        Returns:
            SolComponents: Compute, memory, and floor components in seconds.

        Raises:
            ValueError: If `batch_size` is not positive or `conv_width` is below 2.
        """
        key_heads, value_heads, head_dim, conv_width, conv_dtype = slice_key
        batch_size = float(coords[0])
        width = int(conv_width)
        if batch_size <= 0.0:
            raise ValueError(f"batch_size must be positive, got {batch_size!r}.")
        if width < 2:
            raise ValueError(f"conv_width must be at least 2, got {width!r}.")
        channels = 2 * int(key_heads) * int(head_dim) + int(value_heads) * int(head_dim)
        nbytes = dtype_bytes(conv_dtype)
        # `causal_conv1d_update` overwrites `x` in place, so the activation is read and written.
        activation_bytes = 2.0 * batch_size * channels
        # Each request's window is read, shifted and written back.
        state_bytes = 2.0 * batch_size * channels * (width - 1)
        parameter_bytes = float(channels * width + channels)
        memory_s = (
            nbytes * (activation_bytes + state_bytes + parameter_bytes)
            / spec.memory_bandwidth_bytes_per_s
        )
        math_s = 2.0 * batch_size * channels * width / spec.flops_for(conv_dtype)
        return SolComponents(math_s=math_s, memory_s=memory_s, floor_s=floor_s)

    def parse_sweep(self, value: dict[str, Any]) -> Any:
        """Parse the shared `gdn_aux:` sweep subtree."""
        return _parse_gdn_aux_sweep(value)

    def table_columns(self) -> tuple[str, ...]:
        """Return this op's non-provenance table columns, latency last."""
        return self.slice_columns + self.axis_columns + ("latency_s",)

    def measure(self, model: Any, config: Any, *, writer_factory: Any) -> tuple[Any, ...]:
        """Measure all three auxiliary ops."""
        return _measure_gdn_aux(model, config, writer_factory=writer_factory)


@dataclass(frozen=True)
class GdnNormGatedKernelOp:
    """The gated RMS normalisation a gated-delta-net layer applies before its output projection.

    Frozen because the instance below is a registry singleton shared by every caller.
    """

    name = "gdn_norm_gated"
    family = "gdn_aux"
    slice_columns = ("num_value_heads", "head_dim", "norm_dtype")
    axis_columns = ("num_tokens",)
    fits_floor = True
    # Not a splitting op, so it stays inside the captured graph in both the FULL decode graph
    # and the PIECEWISE prefill and mixed graphs.
    graph_replayed = True

    def sol(
        self,
        spec: GpuSpec,
        *,
        slice_key: tuple[Any, ...],
        coords: tuple[float, ...],
        floor_s: float = 0.0,
    ) -> SolComponents:
        """
        Return the roofline of one gated RMS normalisation call.

        Args:
            spec (GpuSpec): Hardware the roofline is evaluated against.
            slice_key (tuple[Any, ...]): This op's `slice_columns` values.
            coords (tuple[float, ...]): `(num_tokens,)`.
            floor_s (float): Fitted dispatch floor in seconds, applied inside the `max`.

        Returns:
            SolComponents: A zero compute term, the bandwidth term, and the floor.

        Raises:
            ValueError: If `num_tokens` is not positive.
        """
        value_heads, head_dim, norm_dtype = slice_key
        num_tokens = float(coords[0])
        if num_tokens <= 0.0:
            raise ValueError(f"num_tokens must be positive, got {num_tokens!r}.")
        width = int(value_heads) * int(head_dim)
        nbytes = dtype_bytes(norm_dtype)
        # The activation and the gate are read, the normalised output is written.
        memory_s = (
            nbytes * (3.0 * num_tokens * width + width) / spec.memory_bandwidth_bytes_per_s
        )
        return SolComponents(math_s=0.0, memory_s=memory_s, floor_s=floor_s)

    def parse_sweep(self, value: dict[str, Any]) -> Any:
        """Parse the shared `gdn_aux:` sweep subtree."""
        return _parse_gdn_aux_sweep(value)

    def table_columns(self) -> tuple[str, ...]:
        """Return this op's non-provenance table columns, latency last."""
        return self.slice_columns + self.axis_columns + ("latency_s",)

    def measure(self, model: Any, config: Any, *, writer_factory: Any) -> tuple[Any, ...]:
        """Measure all three auxiliary ops."""
        return _measure_gdn_aux(model, config, writer_factory=writer_factory)


@dataclass(frozen=True)
class GdnStatePrepKernelOp:
    """The prefill path's recurrent-state gather, masked zero-fill and write-back.

    Frozen because the instance below is a registry singleton shared by every caller.
    """

    name = "gdn_state_prep"
    family = "gdn_aux"
    slice_columns = ("num_value_heads", "head_dim", "state_dtype")
    axis_columns = ("num_requests",)
    fits_floor = True
    # Runs eagerly inside `vllm::qwen_gdn_attention_core`, which is a splitting op, and a
    # decode step never reaches it.
    graph_replayed = False
    # Kernel device time, not wall: the chain is several `aten` launches and an event pair
    # around all of them would charge the gaps between them as well.
    device_timed = True

    def sol(
        self,
        spec: GpuSpec,
        *,
        slice_key: tuple[Any, ...],
        coords: tuple[float, ...],
        floor_s: float = 0.0,
    ) -> SolComponents:
        """
        Return the roofline of one layer's state preparation over the prefilling requests.

        Args:
            spec (GpuSpec): Hardware the roofline is evaluated against.
            slice_key (tuple[Any, ...]): This op's `slice_columns` values.
            coords (tuple[float, ...]): `(num_requests,)`.
            floor_s (float): Fitted dispatch floor in seconds, applied inside the `max`.

        Returns:
            SolComponents: A zero compute term, the bandwidth term, and the floor.

        Raises:
            ValueError: If `num_requests` is not positive.
        """
        value_heads, head_dim, state_dtype = slice_key
        num_requests = float(coords[0])
        if num_requests <= 0.0:
            raise ValueError(f"num_requests must be positive, got {num_requests!r}.")
        block = int(value_heads) * int(head_dim) * int(head_dim)
        state_bytes = dtype_bytes(state_dtype)
        gather_bytes = 2.0 * num_requests * block * state_bytes
        # Only the rows without an initial state are zeroed. Charging every row is an upper
        # bound the fitted utility absorbs.
        zero_fill_bytes = num_requests * block * state_bytes
        # The write-back reads the fp32 recurrence output and writes the cache rows.
        write_back_bytes = num_requests * block * (4 + state_bytes)
        memory_s = (
            gather_bytes + zero_fill_bytes + write_back_bytes
        ) / spec.memory_bandwidth_bytes_per_s
        return SolComponents(math_s=0.0, memory_s=memory_s, floor_s=floor_s)

    def parse_sweep(self, value: dict[str, Any]) -> Any:
        """Parse the shared `gdn_aux:` sweep subtree."""
        return _parse_gdn_aux_sweep(value)

    def table_columns(self) -> tuple[str, ...]:
        """Return this op's non-provenance table columns, latency last."""
        return self.slice_columns + self.axis_columns + ("latency_s",)

    def measure(self, model: Any, config: Any, *, writer_factory: Any) -> tuple[Any, ...]:
        """Measure all three auxiliary ops."""
        return _measure_gdn_aux(model, config, writer_factory=writer_factory)


GDN_CONV_UPDATE_OP = GdnConvUpdateKernelOp()
GDN_NORM_GATED_OP = GdnNormGatedKernelOp()
GDN_STATE_PREP_OP = GdnStatePrepKernelOp()

register_op(GDN_CONV_UPDATE_OP)
register_op(GDN_NORM_GATED_OP)
register_op(GDN_STATE_PREP_OP)
