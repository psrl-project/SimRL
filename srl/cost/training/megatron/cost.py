"""
Kernel-composed Megatron training cost: graph latency plus a memory model.

Latency is the scheduled 1F1B graph from `megatron/composed.py`; the memory half is the
fitted Hydraulis model from §artifact, because the 1F1B peak depends on which stage is in
flight and how many microbatches it holds, and no analytic treatment of that is validated.
The composed FSDP model has both halves unfitted; this one trades that for a memory model
that was measured on this framework.
"""

from __future__ import annotations

from ....profiler.schema import ModelDescriptor
from ..base import TrainingCostModel, TrainingMemoryModel
from .composed import ComposedTraining
from .ops import MegatronTrainingOps


def build_composed_megatron_cost(
    model: ModelDescriptor,
    *,
    database: object,
    ops: MegatronTrainingOps,
    memory_model: TrainingMemoryModel,
    packing: str = "thd",
    charge_optimizer: bool = True,
) -> TrainingCostModel:
    """Compose the Megatron graph latency with a fitted memory model.

    Args:
        model (ModelDescriptor): Architecture the step trains.
        database (object): Kernel tables for the target GPU.
        ops (MegatronTrainingOps): Per-microbatch kernels sharded for the intended TP/CP.
        memory_model (TrainingMemoryModel): The measured memory model to pair with it.
        packing (str): ``"thd"`` or ``"bshd"``, matching the cells being priced.
        charge_optimizer (bool): Emit the fused Adam node in the latency graph.

    Returns:
        TrainingCostModel: Latency from the graph, memory from `memory_model`.
    """
    latency = ComposedTraining(
        database, ops, packing=packing, charge_optimizer=charge_optimizer
    )
    return TrainingCostModel(latency, memory_model, model=model)
