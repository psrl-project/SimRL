"""Training graph model over the shared kernel-node graph core.

The node, scheduler and evaluator primitives live in `srl.cost.graph`; this package
keeps only the training-specific adapter that turns a `TrainingWorkload` and a
`TrainingParallelism` into an `ExecutionGraph` and schedules it.
"""

from .model import TrainingGraphBuilder, TrainingGraphLatencyModel

__all__ = [
    "TrainingGraphBuilder",
    "TrainingGraphLatencyModel",
]
