"""
Enumerate the HF elementwise kernels to measure, every kind at every element count.

Unlike `grid/elementwise.py` this needs no model: the `aten` kernels are sized by the tensor
they touch rather than by an architecture dimension, and the FSDP cost side chooses
`n_elements` itself (`tokens * hidden_size`). The sweep therefore declares element counts
directly and the grid is a plain cross product.

`HF_ELEMENTWISE_KINDS` is not redeclared here: `cost/kernel/ops/elementwise_hf.py` owns it, and
a second list would let the two drift into measuring a kind nothing prices.

Points are ordered element-major, then kind in `HF_ELEMENTWISE_KINDS` order, so a runner can
allocate once per size and time every kind against it.
"""

from __future__ import annotations

from typing import NamedTuple

from ....cost.kernel.ops.elementwise_hf import HF_ELEMENTWISE_KINDS
from ..sweep.elementwise_hf import HfElementwiseSweep


class HfElementwisePoint(NamedTuple):
    """One HF elementwise kernel call to measure, with the operand size it touches."""

    op_kind: str
    n_elements: int


def hf_elementwise_points(sweep: HfElementwiseSweep) -> tuple[HfElementwisePoint, ...]:
    """
    Enumerate every `(op_kind, n_elements)` pair.

    Args:
        sweep (HfElementwiseSweep): Element counts to measure at.

    Returns:
        tuple[HfElementwisePoint, ...]: One point per kind per element count, in the order the
            measurement loop issues them.
    """
    return tuple(
        HfElementwisePoint(op_kind=op_kind, n_elements=int(n_elements))
        for n_elements in sweep.n_elements
        for op_kind in HF_ELEMENTWISE_KINDS
    )
