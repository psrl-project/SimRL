"""The graph model satisfies `TrainingLatencyModel` without a builder in core."""

from __future__ import annotations

from srl.cost.training.base import TrainingParallelism, TrainingWorkload
from srl.cost.training.graph.evaluator import GraphEvaluator
from srl.cost.training.graph.model import TrainingGraphLatencyModel
from srl.cost.training.graph.nodes import KernelNode, Phase, Stream, TrainingGraph

_WORKLOAD = TrainingWorkload(sequence_lengths=(8,), micro_batch_size=1)
_PARALLELISM = TrainingParallelism()


class _Builder:
    """Return one fixed graph and record the call arguments."""

    def __init__(self) -> None:
        self.calls: list[tuple[TrainingWorkload, TrainingParallelism]] = []

    def build(
        self,
        workload: TrainingWorkload,
        parallelism: TrainingParallelism,
    ) -> TrainingGraph:
        self.calls.append((workload, parallelism))
        return TrainingGraph(
            (
                KernelNode(
                    name="fixed",
                    stream=Stream.COMPUTE,
                    phase=Phase.FORWARD,
                    duration_s=2.0,
                ),
            )
        )


def test_predict_returns_the_schedule_total():
    model = TrainingGraphLatencyModel(_Builder(), GraphEvaluator(lambda query: 0.0))
    assert model.predict(_WORKLOAD, _PARALLELISM) == 2.0


def test_predict_with_result_exposes_the_breakdown():
    model = TrainingGraphLatencyModel(_Builder(), GraphEvaluator(lambda query: 0.0))
    result = model.predict_with_result(_WORKLOAD, _PARALLELISM)
    assert result.total_s == 2.0
    assert result.attribution == {"fixed": 2.0}


def test_decompose_returns_the_attribution():
    model = TrainingGraphLatencyModel(_Builder(), GraphEvaluator(lambda query: 0.0))
    assert model.decompose(_WORKLOAD, _PARALLELISM) == {"fixed": 2.0}


def test_the_builder_receives_the_workload_and_parallelism():
    builder = _Builder()
    model = TrainingGraphLatencyModel(builder, GraphEvaluator(lambda query: 0.0))
    model.predict(_WORKLOAD, _PARALLELISM)
    assert builder.calls == [(_WORKLOAD, _PARALLELISM)]


class _OverlapBuilder:
    """Return two independent streams, compute 2.0 seconds and comm 3.0 seconds."""

    def build(
        self,
        workload: TrainingWorkload,
        parallelism: TrainingParallelism,
    ) -> TrainingGraph:
        return TrainingGraph(
            (
                KernelNode(name="compute", stream=Stream.COMPUTE, phase=Phase.FORWARD, duration_s=2.0),
                KernelNode(name="comm", stream=Stream.COMM, phase=Phase.SYNC, duration_s=3.0),
            )
        )


def test_predict_is_the_makespan_not_the_raw_sum_of_overlapped_streams():
    model = TrainingGraphLatencyModel(_OverlapBuilder(), GraphEvaluator(lambda query: 0.0))
    result = model.predict_with_result(_WORKLOAD, _PARALLELISM)
    assert result.raw_sum_s == 5.0
    assert model.predict(_WORKLOAD, _PARALLELISM) == 3.0


def test_decompose_holds_only_the_critical_path_families():
    model = TrainingGraphLatencyModel(_OverlapBuilder(), GraphEvaluator(lambda query: 0.0))
    assert model.decompose(_WORKLOAD, _PARALLELISM) == {"comm": 3.0}
