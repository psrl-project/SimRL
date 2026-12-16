"""Adapt a graph builder and evaluator to the training latency interface."""

from __future__ import annotations

from typing import Protocol

from ..base import TrainingLatencyModel, TrainingParallelism, TrainingWorkload
from .evaluator import GraphEvaluator
from .nodes import TrainingGraph
from .scheduler import ScheduleResult


class TrainingGraphBuilder(Protocol):
    """Build one training step's kernel graph for a workload."""

    def build(
        self,
        workload: TrainingWorkload,
        parallelism: TrainingParallelism,
    ) -> TrainingGraph:
        """Return the graph for one step."""


class TrainingGraphLatencyModel(TrainingLatencyModel):
    """Predict latency by building and scheduling a kernel graph.

    Args:
        builder (TrainingGraphBuilder): Emits the graph for a workload.
        evaluator (GraphEvaluator): Resolves queries and schedules the graph.
    """

    def __init__(
        self,
        builder: TrainingGraphBuilder,
        evaluator: GraphEvaluator,
    ) -> None:
        self._builder = builder
        self._evaluator = evaluator

    def predict(
        self,
        workload: TrainingWorkload,
        parallelism: TrainingParallelism,
    ) -> float:
        """Return the critical-path latency in seconds."""
        return self.predict_with_result(workload, parallelism).total_s

    def predict_with_result(
        self,
        workload: TrainingWorkload,
        parallelism: TrainingParallelism,
    ) -> ScheduleResult:
        """Return the full schedule, including attribution and slack."""
        graph = self._builder.build(workload, parallelism)
        return self._evaluator.evaluate(graph)

    def decompose(
        self,
        workload: TrainingWorkload,
        parallelism: TrainingParallelism,
    ) -> dict[str, float]:
        """Return critical-path seconds per kernel family."""
        return dict(self.predict_with_result(workload, parallelism).attribution)
