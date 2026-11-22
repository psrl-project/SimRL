"""The simulator's workload source for multi-turn agentic trajectories.

Parallel to `srl/workload/grouped.py`/`srl/workload/trace.py`, not a modification of either: a single-turn
`GroupedWorkload` request pairs one `prompt_len` with one `output_len`, which has
no room for a trajectory that pauses for a simulated tool call and resumes with
more context. An `AgenticTrajectory` instead carries an ordered list of turns, so
a group can mix single-turn and multi-turn members without disturbing the
existing workload path at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..sequence import GroupedSequence


@dataclass(frozen=True)
class ToolTurn:
    """One simulated tool round between two generation turns.

    Attributes:
        tool_tokens: Tokens the simulated tool response injects into the
            context before the next turn starts.
        tool_latency: Simulated wall-clock seconds the tool call takes.
        next_gen_len: Tokens the following turn generates.
    """

    tool_tokens: int
    tool_latency: float
    next_gen_len: int


@dataclass(frozen=True)
class AgenticTrajectory:
    """One full multi-turn plan for one group member.

    Attributes:
        first_gen_len: Tokens the first turn generates.
        turns: Tool rounds after each non-final turn, in order. Empty means an
            ordinary single-turn trajectory.
        trajectory_id: The sampler's own identifier for this sample, when the
            trace recorded one. Order inside a group is only meaningful through
            this field: a recording stores siblings in completion order, which
            correlates with length, and a router that dispatches in list order
            would then hand the longest siblings of every group to the same
            instance. `read_agentic_trace` sorts by it for exactly that reason.
    """

    first_gen_len: int
    turns: tuple[ToolTurn, ...] = ()
    trajectory_id: str | None = None


@dataclass(frozen=True)
class AgenticGroup:
    """One DAPO-style group of agentic trajectories sharing a prompt."""

    group_id: int
    prompt_len: int
    trajectories: tuple[AgenticTrajectory, ...]


class AgenticWorkload:
    """An ordered, cycling sequence of agentic trajectories grouped by shared prompt."""

    def __init__(self, groups: list[AgenticGroup]):
        self._sequence = GroupedSequence(
            groups,
            payload_attr="trajectories",
            unit_noun="trajectories",
            owner_label="An agentic workload",
        )

    @classmethod
    def from_groups(cls, groups: list[AgenticGroup]) -> "AgenticWorkload":
        """
        Build from explicit groups.

        Args:
            groups (list[AgenticGroup]): Groups in the order requests are issued.

        Returns:
            AgenticWorkload: The workload over those groups.
        """
        return cls(list(groups))

    @classmethod
    def from_trace(cls, path: str | Path, n_groups: int = 0) -> "AgenticWorkload":
        """
        Build from an agentic trace artifact.

        Args:
            path (str | Path): JSONL trace written by `write_agentic_trace`.
            n_groups (int): Cap on groups read. 0 reads every group.

        Returns:
            AgenticWorkload: The workload over the trace's groups.
        """
        from .trace import read_agentic_trace

        return cls(read_agentic_trace(path, n_groups=n_groups))

    @property
    def groups(self) -> list[AgenticGroup]:
        return self._sequence.groups

    @property
    def n_groups(self) -> int:
        return self._sequence.n_groups

    @property
    def n_requests(self) -> int:
        return self._sequence.n_requests

    @property
    def group_size(self) -> int:
        return self._sequence.group_size

    @property
    def mean_prompt_len(self) -> float:
        """Mean prompt length per request, so larger groups weigh more."""
        return self._sequence.mean_prompt_len

    def request(self, index: int) -> tuple[int, int, AgenticTrajectory]:
        """
        Return `(group_id, prompt_len, trajectory)` for a request index.

        Indices beyond the workload wrap around. Because the sequence is
        group-ordered and complete, wraparound restarts at a group boundary.

        Args:
            index (int): Zero-based request index, unbounded above.

        Returns:
            tuple[int, int, AgenticTrajectory]: The group id, the prompt
            length, and the trajectory's turn plan.
        """
        return self._sequence.request(index)
