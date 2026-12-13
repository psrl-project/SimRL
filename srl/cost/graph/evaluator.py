"""Resolve kernel queries and schedule the resulting graph.

The evaluator is the only place that knows how a typed query reaches
`KernelDatabase`. Keeping that dispatch here lets graph builders stay data-only
and lets tests substitute a resolver without a measured table.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Protocol

from srl.cost.kernel.database import (
    AttentionQuery,
    CommQuery,
    ElementwiseQuery,
    GdnQuery,
    GdnScanQuery,
    GdnTrainingQuery,
    GemmQuery,
    HfAttentionQuery,
    HfElementwiseQuery,
    MoeQuery,
    OptimizerQuery,
    TrainingAttentionQuery,
)

from .node import ExecutionGraph, Unpriced
from .quote import CostQuote, UnpricedError
from .scheduler import ScheduleResult, StreamScheduler

_MIN_TABLE_PRICE_S = 1e-8


class QueryResolver(Protocol):
    """Return one kernel query's latency in seconds."""

    def __call__(self, query: Any) -> float:
        """Resolve one query."""
        ...


class _DatabaseResolver:
    """Dispatch each typed query to the matching `KernelDatabase` method."""

    def __init__(self, database: Any) -> None:
        self._database = database

    def __call__(self, query: Any) -> float:
        if isinstance(query, GemmQuery):
            return self._database.query_gemm(query)
        if isinstance(query, AttentionQuery):
            return self._database.query_attention(query)
        if isinstance(query, TrainingAttentionQuery):
            return self._database.query_training_attention(query)
        if isinstance(query, HfAttentionQuery):
            return self._database.query_hf_attention(query)
        if isinstance(query, HfElementwiseQuery):
            return self._database.query_hf_elementwise(query)
        if isinstance(query, ElementwiseQuery):
            return self._database.query_elementwise(query)
        if isinstance(query, GdnTrainingQuery):
            return self._database.query_gdn_training(query)
        if isinstance(query, GdnScanQuery):
            return self._database.query_gdn_scan(query)
        if isinstance(query, GdnQuery):
            return self._database.query_gdn(query)
        if isinstance(query, MoeQuery):
            return self._database.query_moe(query)
        if isinstance(query, OptimizerQuery):
            return self._database.query_optimizer(query)
        if isinstance(query, CommQuery):
            return self._database.query_comm(query)
        raise TypeError(f"Unsupported kernel query type {type(query).__name__!r}.")


class GraphEvaluator:
    """Resolve every node's query and schedule the graph."""

    def __init__(self, resolve: QueryResolver) -> None:
        self._resolve = resolve

    @classmethod
    def from_database(cls, database: Any) -> GraphEvaluator:
        """Build an evaluator backed by a `KernelDatabase`."""
        return cls(_DatabaseResolver(database))

    def evaluate(self, graph: ExecutionGraph) -> ScheduleResult:
        """Resolve node durations and return the schedule.

        A node with no price is charged zero and listed in `ScheduleResult.unpriced`, so a
        missing price shows up as an incomplete estimate rather than as a suspiciously fast
        step. That keeps a graph coverage gap from hiding inside a plausible total.

        Args:
            graph (ExecutionGraph): Validated kernel graph.

        Returns:
            ScheduleResult: Timeline, critical-path attribution and the unpriced nodes.

        Raises:
            ValueError: If a resolved or explicit duration is invalid.
        """
        durations: dict[str, float] = {}
        quotes: dict[str, CostQuote] = {}
        unpriced: list[str] = []
        for node in graph.nodes:
            if isinstance(node.query, Unpriced):
                # A node that says it has no price is unpriced whatever the resolver does, so
                # an alternate resolver cannot turn a declared gap into a number.
                durations[node.name] = 0.0
                unpriced.append(node.name)
                continue
            if node.query is not None:
                try:
                    base = float(self._resolve(node.query))
                except UnpricedError:
                    durations[node.name] = 0.0
                    unpriced.append(node.name)
                    continue
                if 0.0 < base < _MIN_TABLE_PRICE_S:
                    # Exactly zero is left alone: a stub resolver and a deliberately zero
                    # price both mean "this node costs nothing here". A tiny positive number
                    # does not mean that; it means the table's unit is wrong by orders of
                    # magnitude, and charging it would erase the node from the step.
                    raise ValueError(
                        f"Node {node.name!r} resolved to {base!r} s from {type(node.query).__name__}, "
                        f"below the {_MIN_TABLE_PRICE_S:g} s plausibility floor. A price that "
                        "small is a unit error rather than a fast kernel."
                    )
            else:
                assert node.duration_s is not None, f"Node {node.name!r} without a query must carry a duration."
                base = float(node.duration_s)
            if not math.isfinite(base) or base < 0.0:
                raise ValueError(f"Node {node.name!r} duration must be finite and non-negative, got {base!r}.")
            # The surcharge is added after the table price, not folded into it, so a quote still
            # reports the measured kernel time and the extra cost stays attributable.
            durations[node.name] = base + node.surcharge_s
            quote = getattr(node, "quote", None)
            if isinstance(quote, CostQuote):
                quotes[node.name] = quote
        result = StreamScheduler().schedule(graph, durations)
        return replace(result, unpriced=tuple(sorted(unpriced)), quotes=quotes)
