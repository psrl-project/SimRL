"""
Time the `aten` multiply, add, copy and cat kernels an eager HuggingFace model runs.

These are the calls the plumbing between an FSDP model's GEMMs is made of, so each is timed
through the same torch entry point the model reaches rather than through a vLLM kernel:

- `mul` is `torch.mul(a, b, out=out)`.
- `add` is `torch.add(a, b, out=out)`.
- `copy` is `out.copy_(a)`, the dtype and contiguity copy.
- `cat` is `torch.cat((a, b))`, which allocates and fills a result of twice the input size.

**`n_elements` is the size of one operand for every kind.** For `cat` that means the two inputs
hold `n_elements` each and the result holds `2 * n_elements`, so the row is keyed by the input
size the cost side computes and the kind's larger write lands in its fitted utility.

**`cat` is timed with a fresh allocation per call, and the other kinds write into a held
`out`.** That is how eager model code issues them: `cat` has no preallocated destination, while
the pointwise kernels in a training step write into tensors the autograd graph already owns.

**The tables are written under the `hf` backend.** That is the directory `HfElementwiseQuery`
resolves. The torch version is the table version and the kernel source is `torch`.

Each point's tensors are allocated inside `_time_point`, so they die with that frame and the
caller can empty the allocator cache knowing nothing still holds them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..grid.elementwise_hf import HfElementwisePoint, hf_elementwise_points
from .base import KernelRunner, WriterFactory

# The framework directory `HfElementwiseQuery` resolves, which is not the library's own name.
_FRAMEWORK = "hf"
_KERNEL_SOURCE = "torch"


@dataclass(frozen=True)
class HfElementwiseRunner(KernelRunner):
    """Times every HF elementwise kind across the element grid, one point at a time.

    `device` is a field so the row contract can be exercised on CPU with the real torch ops and
    a scripted timer. A real sweep leaves it at `cuda`.
    """

    device: str = "cuda"

    def run(self, *, writer_factory: WriterFactory) -> tuple[Path, ...]:
        """
        Time every HF elementwise kind across the configured element grid.

        Args:
            writer_factory (WriterFactory): Builds a writer from
                `(framework, version, kernel_source)`.

        Returns:
            tuple[Path, ...]: The single written parquet path.

        Raises:
            ValueError: If the grid names a kind this runner cannot measure.
        """
        import torch

        from ....cost.kernel.hardware import canonical_dtype
        from ..utils.timing import torch_dtype

        # Canonical so the stored slice equals the one `HfElementwiseQuery.slice_key` builds.
        dtype_name = canonical_dtype(self.config.measurement.dtype)
        dtype = torch_dtype(dtype_name)
        points = hf_elementwise_points(self.config.sweep("elementwise_hf"))

        rows: list[dict[str, object]] = []
        for point in points:
            latency_s = self._time_point(point, dtype=dtype)
            # Safe here and not inside `_time_point`: that frame's tensors are gone by the time
            # it returns, so there is nothing left holding the blocks being released.
            torch.cuda.empty_cache()
            rows.append(
                self.row(
                    "elementwise_hf",
                    dtype=dtype_name,
                    op_kind=point.op_kind,
                    n_elements=point.n_elements,
                    latency_s=latency_s,
                )
            )

        writer = writer_factory(_FRAMEWORK, str(torch.__version__), _KERNEL_SOURCE)
        return (writer.write("elementwise_hf", rows),)

    def _time_point(self, point: HfElementwisePoint, *, dtype: Any) -> float:
        """
        Allocate, time, and release one `(op_kind, n_elements)` point.

        Args:
            point (HfElementwisePoint): The kind and operand size to measure.
            dtype (Any): The `torch.dtype` to allocate at.

        Returns:
            float: Mean per-call latency in seconds.

        Raises:
            ValueError: If `point.op_kind` has no measurement here. Reachable only by adding a
                kind to `HF_ELEMENTWISE_KINDS` without adding its measurement, which would
                otherwise write a table silently missing that kind.
        """
        import torch

        kind = point.op_kind
        shape = (point.n_elements,)
        # Tensors below are bound into each lambda as default arguments rather than captured, so
        # the callable holds its own reference rather than a cell in this frame.
        left = torch.randn(shape, dtype=dtype, device=self.device)
        right = torch.randn(shape, dtype=dtype, device=self.device)
        if kind == "cat":
            return self.time(lambda a=left, b=right: torch.cat((a, b)), op_name="elementwise_hf", cold=True)
        out = torch.empty(shape, dtype=dtype, device=self.device)
        if kind == "mul":
            return self.time(
                lambda a=left, b=right, o=out: torch.mul(a, b, out=o), op_name="elementwise_hf"
            )
        if kind == "add":
            return self.time(
                lambda a=left, b=right, o=out: torch.add(a, b, out=o), op_name="elementwise_hf"
            )
        if kind == "copy":
            return self.time(lambda a=left, o=out: o.copy_(a), op_name="elementwise_hf", cold=True)
        if kind == "reduce":
            return self.time(lambda a=left: torch.sum(a), op_name="elementwise_hf", cold=True)
        if kind == "pow":
            return self.time(
                lambda a=left, o=out: torch.pow(a, 2.0, out=o), op_name="elementwise_hf"
            )
        if kind == "neg":
            return self.time(lambda a=left, o=out: torch.neg(a, out=o), op_name="elementwise_hf", cold=True)
        raise ValueError(
            f"No measurement is implemented for HF elementwise kind {kind!r}. Add one here when "
            f"adding it to HF_ELEMENTWISE_KINDS."
        )
