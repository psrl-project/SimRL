"""Agent component: multi-turn trajectory orchestration.

Depends on `component.rollout.engine`'s `Request` (one turn's live, engine-
visible unit of work); the rollout engine depends on nothing here and knows
nothing of trajectories, turns, or tool calls.
"""

from .proxy import AgentEvent, AgentProxy
from .trajectory import PendingToolCall, Trajectory

__all__ = [
    "AgentEvent",
    "AgentProxy",
    "PendingToolCall",
    "Trajectory",
]
