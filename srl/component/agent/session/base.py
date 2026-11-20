"""What a session scheduler is, and how one is looked up by name.

Named and shaped after PSRL's own session-router mechanism rather than
ThunderAgent's upstream vocabulary: PSRL already ported ThunderAgent into this
same two-layer split (a session router holding trajectories, a scheduler
deciding which ones hang and which continue), and `AgentProxy` plays that
session router's role here. A scheduler sees only `InstanceCapacity` and
`SessionInfo`, never an engine, so it is checkable with no `Simulator` at all.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, ClassVar

SESSION_RUNNING = "running"
SESSION_HUNG = "hung"
"""A session's `hang_state`. Hung means the agent proxy is withholding it: it
will not be handed back to the router until a scheduler continues it."""

STATUS_GENERATE = "generate"
STATUS_ENV = "env"
"""A session's `status`. Generate while one of its turns is on an instance,
env while it is parked for a tool call, whether hung or not."""


@dataclass(frozen=True)
class InstanceCapacity:
    """One instance's KV budget, as a scheduler is allowed to see it."""

    instance_id: int
    total_kv_tokens: int
    used_tokens: int


@dataclass(frozen=True)
class SessionInfo:
    """One session, as a scheduler is allowed to see it.

    A session is one `Trajectory`, identified by its `rid`. `total_tokens` is a
    high-water mark of `prompt_len + generated`, not a running sum, matching
    PSRL's own session footprint.

    `tool_returned` separates the two kinds of hung session. A session parked
    in `AgentProxy.pending` is waiting for its tool call and cannot be resumed
    yet; one in `AgentProxy.hung` has already returned and is ready to run.
    `has_run` separates a brand-new unplaced session from one the engine
    preempted back into the router: the latter has cache and belongs with the
    ready tier. Both default to True so a scheduler built from an older
    `SessionInfo` keeps its previous meaning.
    """

    session_id: int
    instance_id: int | None
    status: str
    hang_state: str
    total_tokens: int
    tool_returned: bool = True
    has_run: bool = True


class SessionScheduler(ABC):
    """Decides which sessions to hang and which to let back in.

    Implementations are pure functions of the two snapshots below, so a
    scheduler never touches the fleet, the router or the agent proxy's own
    containers directly.
    """

    name: ClassVar[str]
    check_interval_in_ms: float = 0.0
    """How often `Simulator` ticks this scheduler. 0 means never, which is
    what `passthrough` uses: the agent proxy then behaves exactly as it did
    before this package existed. Each tick realigns the whole fleet
    (`Simulator._rollback_rollout_fleet_and_align`), so a far smaller interval than
    the workload's own tool latencies turns into real wall-clock cost for no
    scheduling benefit."""

    @abstractmethod
    def decide(
        self,
        instances: list[InstanceCapacity],
        sessions: list[SessionInfo],
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """Choose sessions to hang and sessions to continue.

        Args:
            instances: One `InstanceCapacity` per fleet member.
            sessions: Every session the agent proxy and the fleet currently
                know about, generate and env status both.

        Returns:
            `(session_ids_to_hang, [(session_id, continue_instance_id), ...])`.
            A session named in the first list that is already hung is a no-op.
            A session named in the second list must currently be hung, and the
            instance id is where it resumes, which for a session not already
            pinned to one instance is this scheduler's own choice to make.
        """
        ...

    def peek_wants_tick(
        self,
        instances: list[InstanceCapacity],
        sessions: list[SessionInfo],
    ) -> bool:
        """Whether this tick could decide anything, from a cheap read.

        `decide` is authoritative but can only run once the fleet has been
        rolled back and aligned to one instant, which perturbs it: a tick that
        aligns the fleet and then finds nothing to do is not free, it truncates
        whatever batching was in progress. So a tick first asks this, on state
        read as-is, and only pays for the alignment when the answer is yes.

        This is a filter, not a decision. Answering False skips one tick, and
        the next one is at most `check_interval_in_ms` later, so a conservative
        False costs responsiveness rather than correctness. The default is True
        because that is always sound, and a scheduler whose trigger is not
        expressible as a cheap read simply does not override it.
        """
        return True


SESSION_SCHEDULER_REGISTRY: dict[str, Callable[..., SessionScheduler]] = {}
"""Scheduler name -> constructor. Populated by `register_session_scheduler`."""


def register_session_scheduler(name: str) -> Callable[[type], type]:
    """Class decorator adding a session scheduler to the registry under `name`.

    Raises:
        ValueError: If `name` is already registered, so two schedulers cannot
            silently shadow each other.
    """

    def wrap(cls: type) -> type:
        if name in SESSION_SCHEDULER_REGISTRY:
            raise ValueError(f"Session scheduler {name!r} is already registered.")
        SESSION_SCHEDULER_REGISTRY[name] = cls
        cls.name = name
        return cls

    return wrap


def build_session_scheduler(name: str, **kwargs) -> SessionScheduler:
    """Construct the registered session scheduler called `name`.

    Raises:
        KeyError: If no scheduler is registered under that name, listing the
            ones that are.
    """
    if name not in SESSION_SCHEDULER_REGISTRY:
        raise KeyError(
            f"Unknown session scheduler {name!r}. Available: {sorted(SESSION_SCHEDULER_REGISTRY)}."
        )
    return SESSION_SCHEDULER_REGISTRY[name](**kwargs)
