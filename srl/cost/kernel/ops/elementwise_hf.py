"""
HF elementwise: the `aten` multiply, add, copy and cat kernels eager PyTorch runs.

An FSDP model built on `transformers` runs no fused norm or activation kernels between its
GEMMs. What fills the gaps is generic `aten` work: residual adds, scaling multiplies, dtype and
contiguity copies, and the concatenations around rotary embedding. Those are different kernels
than the vLLM model kernels `elementwise` measures, so this is its own family under the `hf`
backend with its own floors.

`op_kind` is a slice column because each `aten` operator is a different kernel with its own
launch cost and bandwidth curve, while the roofline shape is shared. `n_elements` is the size of
one operand, so kinds that touch more bytes than a single read and write (`mul` and `add` read
two operands, `cat` reads and writes two) land on a lower utility, which the per-kind surface
absorbs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..hardware import GpuSpec, dtype_bytes
from ..sol import SolComponents
from .base import register_op

# `mul` is `torch.mul`, `add` is `torch.add`, `copy` is `Tensor.copy_`, `cat` is `torch.cat`.
HF_ELEMENTWISE_KINDS: tuple[str, ...] = ("mul", "add", "copy", "cat", "reduce", "pow", "neg")


@dataclass(frozen=True)
class HfElementwiseKernelOp:
    """Bandwidth-bound `aten` pointwise and copy kernels, sliced by dtype and kind.

    Frozen because the instance below is a registry singleton shared by every caller, so a
    mutation anywhere would silently change which columns every table is read against.
    """

    name = "elementwise_hf"
    family = "elementwise_hf"
    slice_columns = ("dtype", "op_kind")
    axis_columns = ("n_elements",)
    fits_floor = True
    # HF training runs no CUDA graphs, so every launch cost here is on the critical path.
    graph_replayed = False

    def sol(
        self,
        spec: GpuSpec,
        *,
        slice_key: tuple[Any, ...],
        coords: tuple[float, ...],
        floor_s: float = 0.0,
    ) -> SolComponents:
        """
        Return the roofline of one `aten` pointwise or copy call.

        The byte traffic is one read and one write of `n_elements`, the same simplification
        `ElementwiseKernelOp` makes. The fitted utility absorbs the extra operands.

        Args:
            spec (GpuSpec): Hardware the roofline is evaluated against.
            slice_key (tuple[Any, ...]): `(dtype, op_kind)`.
            coords (tuple[float, ...]): `(n_elements,)`.
            floor_s (float): Fitted dispatch floor in seconds, applied inside the `max`.

        Returns:
            SolComponents: A zero compute term, the bandwidth term, and the floor.

        Raises:
            ValueError: If `n_elements` is not positive or `op_kind` is unknown.
        """
        dtype, op_kind = slice_key[0], slice_key[1]
        if op_kind not in HF_ELEMENTWISE_KINDS:
            known = ", ".join(HF_ELEMENTWISE_KINDS)
            raise ValueError(f"Unknown HF elementwise op_kind {op_kind!r}. Known kinds: {known}.")
        n_elements = float(coords[0])
        if n_elements <= 0.0:
            raise ValueError(f"n_elements must be positive, got {n_elements!r}.")
        memory_s = 2.0 * n_elements * dtype_bytes(dtype) / spec.memory_bandwidth_bytes_per_s
        return SolComponents(math_s=0.0, memory_s=memory_s, floor_s=floor_s)

    def parse_sweep(self, value: dict[str, Any]) -> Any:
        """Parse the `elementwise_hf:` sweep subtree into an `HfElementwiseSweep`."""
        from ....profiler.kernel.sweep import HfElementwiseSweep

        return HfElementwiseSweep.from_dict(value)

    def measure(self, model: Any, config: Any, *, writer_factory: Any) -> tuple[Any, ...]:
        """Time every HF elementwise kind across the element grid and write one table."""
        from ....profiler.kernel.runner.elementwise_hf import HfElementwiseRunner

        return HfElementwiseRunner(model, config).run(writer_factory=writer_factory)

    def table_columns(self) -> tuple[str, ...]:
        """Return this op's non-provenance table columns, latency last."""
        return self.slice_columns + self.axis_columns + ("latency_s",)


HF_ELEMENTWISE_OP = HfElementwiseKernelOp()
register_op(HF_ELEMENTWISE_OP)
