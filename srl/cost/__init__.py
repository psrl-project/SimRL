"""Versioned rollout and training cost models."""

from .artifact import ArtifactEntry, CostArtifact, FitMetrics

# Keep the two registries independent. Shared graph imports must not construct
# either registry, and a fitted rollout must not load the training tables.
_ROLLOUT_EXPORTS = frozenset(
    {
        "DistServe",
        "LinearLPS",
        "PSRLFitted",
        "RolloutCostModel",
        "RolloutWorkload",
        "UnifiedRoofline",
    }
)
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
    """Resolve the selected family on first access."""
    if name in _ROLLOUT_EXPORTS:
        from . import rollout

        return getattr(rollout, name)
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
