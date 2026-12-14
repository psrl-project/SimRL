"""Rollout latency models and workload vocabulary."""

from .base import AggregateCostModel, RolloutCostModel, RolloutWorkload, ScheduledCostModel, ScheduledRequest
from .composed import ComposedRollout
from .distserve import DistServe
from .program import RolloutProgram
from .psrl import PSRLFitted
from .roofline import LinearLPS, UnifiedRoofline

ROLLOUT_MODEL_REGISTRY = {
    "roofline": UnifiedRoofline,
    "psrl": PSRLFitted,
    "distserve": DistServe,
    "composed": ComposedRollout,
    "program": RolloutProgram,
}

__all__ = [
    "AggregateCostModel",
    "ComposedRollout",
    "DistServe",
    "LinearLPS",
    "PSRLFitted",
    "ROLLOUT_MODEL_REGISTRY",
    "RolloutCostModel",
    "RolloutProgram",
    "RolloutWorkload",
    "ScheduledCostModel",
    "ScheduledRequest",
    "UnifiedRoofline",
]
