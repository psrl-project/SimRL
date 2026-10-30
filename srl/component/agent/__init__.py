"""Agent component: multi-turn trajectory orchestration.

Depends on `component.rollout.engine`'s `Request` (one turn's live, engine-
visible unit of work); the rollout engine depends on nothing here and knows
nothing of trajectories, turns, or tool calls.
"""

from .trajectory import PendingToolCall, Trajectory

__all__ = [
    "PendingToolCall",
    "Trajectory",
]
