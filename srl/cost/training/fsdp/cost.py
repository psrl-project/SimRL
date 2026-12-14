"""
Kernel-composed FSDP training cost: a graph-built latency plus analytic peak memory.

`ComposedTraining` sums pre-multiplied Megatron terms; this model builds an FSDP step as
a stream graph (`FsdpGraphBuilder`), schedules it against measured kernel tables, and
prices memory from the allocator's live-set terms (`analytic_fsdp_memory`). Neither half
is fitted to end-to-end training records, so a configuration that was never profiled can
be answered as long as its kernel shapes are covered.

The two halves share one microbatch plan. The graph builds the plan it schedules, and the
memory model asks the same builder, so a retention term is never priced on a batch the
graph did not run.
"""

from __future__ import annotations

from collections.abc import Sequence

from ....profiler.schema import ModelDescriptor, SequenceStats
from ...graph import GraphEvaluator, ScheduleResult
from ..base import (
    TrainingCostModel,
    TrainingLatencyModel,
    TrainingMemoryModel,
    TrainingParallelism,
    TrainingWorkload,
)
from .builder import FsdpGraphBuilder
from .memory import analytic_fsdp_memory


class FsdpGraphLatencyModel(TrainingLatencyModel):
    """Predict latency by building and scheduling a kernel graph.

    Args:
        builder (FsdpGraphBuilder): Emits the graph for a workload.
        evaluator (GraphEvaluator): Resolves queries and schedules the graph.
    """

    def __init__(
        self,
        builder: FsdpGraphBuilder,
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


class AnalyticFsdpMemory(TrainingMemoryModel):
    """Peak allocation predicted from the architectural terms of one FSDP step.

    Args:
        model (ModelDescriptor): Architecture the step trains.
        builder (FsdpGraphBuilder): Builds the same microbatch plan the latency model
            schedules, so the retained checkpoints describe that step.
        shard_size (int): Ranks inside one sharding group.
        compute_dtype (str): Activation dtype.
        gradient_dtype (str): Gradient dtype.
        state_dtype (str): Master dtype.
        optimizer_offload (bool): Whether `CPUOffloadPolicy` moved parameters and state
            to the host.
        recompute (str): Recompute mode. Only ``"full"`` is modelled.
        packing (str): Layout. Only ``"thd"`` is modelled.
    """

    def __init__(
        self,
        model: ModelDescriptor,
        *,
        builder: FsdpGraphBuilder,
        shard_size: int,
        compute_dtype: str = "bfloat16",
        gradient_dtype: str = "float32",
        state_dtype: str = "float32",
        optimizer_offload: bool = True,
        recompute: str = "full",
        packing: str = "thd",
        gdn_impl: str = "eager",
    ) -> None:
        self._model = model
        self._builder = builder
        self._shard_size = shard_size
        self._compute_dtype = compute_dtype
        self._gradient_dtype = gradient_dtype
        self._state_dtype = state_dtype
        self._optimizer_offload = optimizer_offload
        self._recompute = recompute
        self._packing = packing
        self._gdn_impl = gdn_impl

    def predict(
        self,
        workload: TrainingWorkload,
        parallelism: TrainingParallelism,
    ) -> int:
        """Return the predicted peak allocated bytes on the most loaded rank."""
        microbatches: Sequence[SequenceStats] = self._builder.plan(workload, parallelism)
        tokens = max(item.sum_tokens for item in microbatches)
        prediction = analytic_fsdp_memory(
            self._model,
            tokens_per_microbatch=tokens,
            shard_size=self._shard_size,
            compute_dtype=self._compute_dtype,
            gradient_dtype=self._gradient_dtype,
            state_dtype=self._state_dtype,
            optimizer_offload=self._optimizer_offload,
            recompute=self._recompute,
            layout=self._packing,
            gdn_impl=self._gdn_impl,
        )
        return int(round(prediction.allocated_bytes))


def build_composed_fsdp_cost(
    model: ModelDescriptor,
    *,
    database: object,
    builder: FsdpGraphBuilder,
    world_size: int,
    replicate_size: int,
    compute_dtype: str = "bfloat16",
    gradient_dtype: str = "float32",
    state_dtype: str = "float32",
    optimizer_offload: bool = True,
    recompute: str = "full",
    packing: str = "thd",
    gdn_impl: str = "eager",
) -> TrainingCostModel:
    """
    Compose the graph latency and the analytic memory into one training cost model.

    Args:
        model (ModelDescriptor): Architecture both halves describe.
        database (object): A `KernelDatabase` the graph evaluator dispatches to.
        builder (FsdpGraphBuilder): The step's graph builder, including its planner.
        world_size (int): Data-parallel ranks, which must equal ``shard * replicate``.
        replicate_size (int): Ranks per shard group, one for pure FSDP.
        compute_dtype (str): Activation dtype.
        gradient_dtype (str): Gradient dtype.
        state_dtype (str): Master dtype.
        optimizer_offload (bool): Whether the optimizer runs on the host.
        recompute (str): Only ``"full"`` is modelled by the memory half.
        packing (str): Only ``"thd"`` is modelled by the memory half.

    Returns:
        TrainingCostModel: The composed latency and memory model.

    Raises:
        ValueError: If `world_size` is not `shard_size * replicate_size`.
    """
    if world_size <= 0 or replicate_size <= 0 or world_size % replicate_size:
        raise ValueError(
            f"world_size {world_size!r} must be a positive multiple of replicate_size "
            f"{replicate_size!r}."
        )
    shard_size = world_size // replicate_size
    latency = FsdpGraphLatencyModel(builder, GraphEvaluator.from_database(database))
    memory = AnalyticFsdpMemory(
        model,
        builder=builder,
        shard_size=shard_size,
        compute_dtype=compute_dtype,
        gradient_dtype=gradient_dtype,
        state_dtype=state_dtype,
        optimizer_offload=optimizer_offload,
        recompute=recompute,
        packing=packing,
        gdn_impl=gdn_impl,
    )
    return TrainingCostModel(latency, memory, model=model)
