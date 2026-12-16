"""Agent component: multi-turn trajectory orchestration.

Depends on `component.rollout.engine`'s `Request` (one turn's live, engine-
visible unit of work); the rollout engine depends on nothing here and knows
nothing of trajectories, turns, or tool calls.

Importing this package registers every built-in session scheduler, which is
the only registration path.
"""

from . import session as _session  # noqa: F401  (populates SESSION_SCHEDULER_REGISTRY)
from .proxy import AgentEvent, AgentEventKind, AgentProxy, HangResult, SessionState
from .session import (
    SESSION_SCHEDULER_REGISTRY,
    InstanceCapacity,
    PassthroughScheduler,
    SessionInfo,
    SessionScheduler,
    ShadowLengthAgentScheduler,
    ThunderAgentScheduler,
    build_session_scheduler,
    register_session_scheduler,
)
from .trajectory import PendingToolCall, Trajectory, remaining_generation

__all__ = [
    "SESSION_SCHEDULER_REGISTRY",
    "AgentEvent",
    "AgentEventKind",
    "AgentProxy",
    "HangResult",
    "InstanceCapacity",
    "PassthroughScheduler",
    "PendingToolCall",
    "SessionInfo",
    "SessionScheduler",
    "SessionState",
    "ShadowLengthAgentScheduler",
    "ThunderAgentScheduler",
    "Trajectory",
    "build_session_scheduler",
    "register_session_scheduler",
    "remaining_generation",
]
