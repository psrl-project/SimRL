"""Training latency and memory models."""

from .analytical import (
    AnalyticalTrainingCost,
    AnalyticalTrainingLatency,
    AnalyticalTrainingMemory,
)
from .base import (
    TrainingCostEstimate,
    TrainingCostModel,
    TrainingLatencyModel,
    TrainingMemoryModel,
    TrainingOutOfDomainError,
    TrainingParallelism,
    TrainingWorkload,
)
from .fixed import (
    FixedTrainingCost,
    FixedTrainingLatency,
    FixedTrainingMemory,
)
from .fsdp.fitted import FsdpLatencyModel, FsdpMemoryModel, FsdpTrainingCost
from .fsdp.inventory import FsdpInventory, fsdp_inventory
from .fsdp.memory import FsdpMemoryPrediction, analytic_fsdp_memory
from .inventory import ParameterInventory, dtype_bytes, parameter_inventory
from .linear import (
    LinearTrainingCost,
    LinearTrainingLatency,
    LinearTrainingMemory,
)
from .megatron.fitted import (
    HydraulisLatencyModel,
    HydraulisMemoryModel,
    HydraulisTrainingCost,
)
from .microbatch import BatchingMode, MicrobatchPlanner, verl_workload

TRAINING_MODEL_REGISTRY = {
    "hydraulis": HydraulisTrainingCost,
    "fsdp": FsdpTrainingCost,
}

__all__ = [
    "AnalyticalTrainingCost",
    "AnalyticalTrainingLatency",
    "AnalyticalTrainingMemory",
    "BatchingMode",
    "FixedTrainingCost",
    "FixedTrainingLatency",
    "FixedTrainingMemory",
    "FsdpInventory",
    "FsdpLatencyModel",
    "FsdpMemoryModel",
    "FsdpMemoryPrediction",
    "FsdpTrainingCost",
    "HydraulisLatencyModel",
    "HydraulisMemoryModel",
    "HydraulisTrainingCost",
    "LinearTrainingCost",
    "LinearTrainingLatency",
    "LinearTrainingMemory",
    "MicrobatchPlanner",
    "ParameterInventory",
    "TRAINING_MODEL_REGISTRY",
    "analytic_fsdp_memory",
    "TrainingCostEstimate",
    "TrainingCostModel",
    "TrainingLatencyModel",
    "TrainingMemoryModel",
    "TrainingOutOfDomainError",
    "TrainingParallelism",
    "TrainingWorkload",
    "dtype_bytes",
    "fsdp_inventory",
    "parameter_inventory",
    "verl_workload",
]
