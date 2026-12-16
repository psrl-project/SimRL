"""Summary statistics shared by the joint and agentic workload traces."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def summary_stats(
    values: Sequence[float] | Sequence[int],
    *,
    n_bins: int = 20,
    empty_ok: bool = False,
    integral_bounds: bool = False,
) -> dict[str, Any]:
    """Summarize a series as one histogram plus five scalars.

    Args:
        values: The series to summarize.
        n_bins: Histogram bins.
        empty_ok: Return `{}` for an empty series instead of raising. An agentic
            axis can have no observation when no trajectory has a turn.
        integral_bounds: Cast `min` and `max` to `int`. Joint trace lengths are
            integers and its header records them as such.

    Returns:
        `mean`, `median`, `p95`, `min`, `max`, and a `histogram` with `bin_edges`
        and `counts`.

    Raises:
        ValueError: The series is empty and `empty_ok` is false.
    """
    if len(values) == 0:
        if empty_ok:
            return {}
        raise ValueError("summary_stats needs at least one value.")
    array = np.asarray(values, dtype=np.float64)
    counts, bin_edges = np.histogram(array, bins=n_bins)
    bound = int if integral_bounds else float
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "min": bound(array.min()),
        "max": bound(array.max()),
        "histogram": {
            "bin_edges": [float(edge) for edge in bin_edges],
            "counts": [int(count) for count in counts],
        },
    }
