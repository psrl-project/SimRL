"""Shared summary statistics for both workload trace formats."""

from __future__ import annotations

import pytest

from srl.workload.stats import summary_stats
from srl.workload.trace import compute_length_stats


def test_integral_bounds_preserve_the_joint_trace_header_types():
    stats = summary_stats([10, 20, 30, 40, 50], n_bins=5, integral_bounds=True)
    assert stats["mean"] == 30.0
    assert stats["median"] == 30.0
    assert stats["min"] == 10
    assert stats["max"] == 50
    assert isinstance(stats["min"], int)
    assert isinstance(stats["max"], int)
    assert len(stats["histogram"]["counts"]) == 5

    assert stats["p95"] == 48.0
    assert stats["histogram"]["counts"] == [1, 1, 1, 1, 1]
    assert stats["histogram"]["bin_edges"] == [10.0, 18.0, 26.0, 34.0, 42.0, 50.0]

    header_stats = compute_length_stats([10, 20, 30, 40, 50], n_bins=5)
    assert isinstance(header_stats["min"], int)
    assert isinstance(header_stats["max"], int)


def test_empty_ok_returns_an_empty_mapping():
    assert summary_stats([], n_bins=5, empty_ok=True) == {}


def test_empty_without_empty_ok_raises():
    with pytest.raises(ValueError, match="at least one value"):
        summary_stats([], n_bins=5)


def test_float_series_keep_float_bounds():
    stats = summary_stats([1.5, 2.5], n_bins=2)
    assert isinstance(stats["min"], float)
    assert isinstance(stats["max"], float)
