"""
Kernel-composed Megatron training step latency, scheduled as a 1F1B graph.

The step is built as a DAG: each pipeline stage owns a compute stream carrying its share of
every microbatch's kernels in 1F1B issue order, and the stage boundaries are `p2p` handoffs on
communication streams. The critical path of that schedule is the prediction; the pipeline
bubble is the idle time the schedule derives rather than a formula applied to a sum. This is
the same structure `cost/training/fsdp/` uses, so the two frameworks share one graph IR,
scheduler and evaluator.

The per-term decomposition is normalised to one rank's work so it can be compared with the
pre-graph model's pinned shares: work that every stage executes is divided by `pp`, while the
step-level terms (logits on the last stage, the optimizer) are not, and `bubble` is what the
makespan carries beyond that work.

The kernel choices and their evidence are unchanged from the pre-graph model, which validated
them against a traced step:

- Attention reads `attention_training` (TE THD), not rollout `context_attention`: the
  substitution was 1.59-1.84x low forward and 2.24-2.42x low backward.
- Uncalibrated, elementwise includes a *traced* tensor-plumbing count (158.7 launches per
  layer-microbatch): at 4096 tokens 85% of that term is launch floor, so scaling the model
  kernels by the observed ratio would have priced the wrong thing. A `FrameworkCalibration`
  replaces that proxy with the traced unnamed population's own per-token rate, measured on
  the same step.
- The bubble appears on the GPU as `ncclDevKernel_SendRecv` blocking at the stage boundary
  (2.859 s over 2 calls for a 48 MiB handoff), which is a wait, not a transfer.

On the 22 pinned THD records the pre-graph model scored MRE 8.13% (signed -8.13%) with a
uniform under-prediction; that benchmark is kept in `tests/test_training_composed_accuracy.py`
and is the acceptance gate for this graph.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ....profiler.schema import SequenceStats
from ..base import TrainingLatencyModel, TrainingParallelism, TrainingWorkload
from ..framework_calibration import FrameworkCalibration
from ..graph.evaluator import GraphEvaluator
from ..graph.scheduler import ScheduleResult
from .builder import MegatronGraphBuilder
from .ops import MegatronTrainingOps

# Families whose nodes run on every pipeline stage, so one rank's share of the term is the
# summed duration over all stages divided by `pp`.
_PER_STAGE_FAMILIES = (
    "gemm_fwd",
    "gemm_bwd",
    "attn_fwd",
    "attn_bwd",
    "gdn",
    "elementwise",
    "tp_collective",
)
# Every family the decomposition reports, in a stable order. Zero-valued families are
# present so a missing term cannot hide as an absent key.
_ALL_FAMILIES = (*_PER_STAGE_FAMILIES, "pp_comm", "logits", "optimizer", "bubble")


class ComposedTraining(TrainingLatencyModel):
    """
    Predict one Megatron training step's wall time from a scheduled kernel graph.

    Args:
        database: Kernel tables for the target GPU.
        ops: Per-microbatch kernels sharded for the intended TP/CP degree.
        charge_optimizer: Whether to emit the fused Adam node. Set False to score a
            configuration whose optimizer table has not been swept; the term is then absent
            rather than silently zero, and the decomposition shows the omission.

    Example::

        db = KernelDatabase.from_root("outputs/profile/qwen3_8b/kernel_tp2/kernel", gpu="h20")
        ops = MegatronTrainingOps.from_checkpoint(
            "/path/to/Qwen3-8B", tensor_parallel=2, recompute="full"
        )
        model = ComposedTraining(db, ops)
        latency = model.predict(workload, TrainingParallelism(tp=2, pp=3, dp=1))
    """

    def __init__(
        self,
        database: Any,
        ops: MegatronTrainingOps,
        *,
        packing: str = "thd",
        charge_optimizer: bool = True,
    ) -> None:
        self._ops = ops
        self._charge_optimizer = charge_optimizer
        self._builder = MegatronGraphBuilder(
            ops, packing=packing, charge_optimizer=charge_optimizer
        )
        self._evaluator = GraphEvaluator.from_database(database)

    @classmethod
    def from_checkpoint(
        cls,
        table_root: str | Path,
        checkpoint: str | Path,
        *,
        gpu: str,
        tensor_parallel: int = 1,
        context_parallel: int = 1,
        recompute: str = "none",
        dtype: str = "bfloat16",
        gradient_dtype: str = "float32",
        distributed_optimizer: bool = True,
        utility_surface: str = "pchip",
        packing: str = "thd",
        charge_optimizer: bool = True,
        base_dir: Path | None = None,
        calibration: FrameworkCalibration | None = None,
    ) -> ComposedTraining:
        """Convenience constructor that reads tables and checkpoint from disk."""
        from ...kernel.database import KernelDatabase

        database = KernelDatabase.from_root(
            table_root, gpu=gpu, utility_surface=utility_surface
        )
        ops = MegatronTrainingOps.from_checkpoint(
            checkpoint,
            tensor_parallel=tensor_parallel,
            context_parallel=context_parallel,
            recompute=recompute,
            dtype=dtype,
            gradient_dtype=gradient_dtype,
            distributed_optimizer=distributed_optimizer,
            base_dir=base_dir,
            calibration=calibration,
        )
        return cls(database, ops, packing=packing, charge_optimizer=charge_optimizer)

    def predict(
        self,
        workload: TrainingWorkload,
        parallelism: TrainingParallelism,
    ) -> float:
        """Predict wall-clock latency in seconds, planning the workload first."""
        graph = self._builder.build(workload, parallelism)
        return self._evaluator.evaluate(graph).total_s

    def predict_microbatches(
        self,
        microbatches: Sequence[SequenceStats],
        parallelism: TrainingParallelism,
    ) -> float:
        """Predict latency for an already-planned microbatch sequence."""
        return self._schedule(microbatches, parallelism).total_s

    def decompose(
        self,
        workload: TrainingWorkload,
        parallelism: TrainingParallelism,
    ) -> dict[str, float]:
        """Return the per-term decomposition for a workload, planning it first."""
        graph = self._builder.build(workload, parallelism)
        return self._terms(self._evaluator.evaluate(graph), parallelism.pp)

    def decompose_microbatches(
        self,
        microbatches: Sequence[SequenceStats],
        parallelism: TrainingParallelism,
    ) -> dict[str, float]:
        """
        Return one rank's seconds per op family for an already-planned microbatch sequence.

        Args:
            microbatches (Sequence[SequenceStats]): The plan Megatron actually executed.
            parallelism (TrainingParallelism): TP/PP/DP degrees.

        Returns:
            dict[str, float]: Seconds per family. The values sum to `predict_microbatches`.
        """
        return self._terms(self._schedule(microbatches, parallelism), parallelism.pp)

    def _schedule(
        self,
        microbatches: Sequence[SequenceStats],
        parallelism: TrainingParallelism,
    ) -> ScheduleResult:
        graph = self._builder.build_microbatches(microbatches, parallelism)
        return self._evaluator.evaluate(graph)

    @staticmethod
    def _terms(result: ScheduleResult, pipeline_parallel: int) -> dict[str, float]:
        """Normalise the schedule to one rank's work plus the residual idle (bubble)."""
        raw: dict[str, float] = {}
        for timing in result.timings:
            raw[timing.family] = raw.get(timing.family, 0.0) + timing.duration_s
        # A calibrated model adds an `unmatched` family; an uncalibrated one must not grow a
        # zero-valued key, because the pinned share sets are compared exactly.
        families = [*_ALL_FAMILIES, *sorted(set(raw) - set(_ALL_FAMILIES))]
        terms = {
            family: (
                raw.get(family, 0.0) / pipeline_parallel
                if family in _PER_STAGE_FAMILIES or family in ("unmatched", "dispatch")
                else raw.get(family, 0.0)
            )
            for family in families
            if family != "bubble"
        }
        terms["bubble"] = max(result.total_s - sum(terms.values()), 0.0)
        return terms
