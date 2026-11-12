"""Versioned rollout and training cost models."""

from .artifact import ArtifactEntry, CostArtifact, FitMetrics
from .rollout import (
    DistServe,
    LinearLPS,
    PSRLFitted,
    RolloutCostModel,
    RolloutWorkload,
    UnifiedRoofline,
)

# The training package is exposed lazily. Its ops modules import the kernel tables and the
# parquet stack, and `srl.cost` is imported by every simulator run even when it selects a
# fitted rollout model. Eagerly importing it here made `import srl.cost.rollout` pull
# `srl.cost.kernel`, which `tests/test_rollout_composed.py` guards against because it costs
# a 1.9 s import and a pyarrow load the fitted path never uses. PEP 562 keeps the names on
# the package without paying for them until someone asks.
_TRAINING_EXPORTS = frozenset(
    {
        "HydraulisTrainingCost",
        "TrainingCostEstimate",
        "TrainingCostModel",
        "TrainingParallelism",
        "TrainingWorkload",
    }
)


def __getattr__(name: str):
    """Resolve the training exports on first access."""
    if name in _TRAINING_EXPORTS:
        from . import training

        return getattr(training, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ArtifactEntry",
    "CostArtifact",
    "DistServe",
    "FitMetrics",
    "HydraulisTrainingCost",
    "LinearLPS",
    "PSRLFitted",
    "RolloutCostModel",
    "RolloutWorkload",
    "TrainingCostEstimate",
    "TrainingCostModel",
    "TrainingParallelism",
    "TrainingWorkload",
    "UnifiedRoofline",
]
