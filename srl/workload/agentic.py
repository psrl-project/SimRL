"""The simulator's workload source for multi-turn agentic trajectories.

Parallel to `grouped.py`/`trace.py`, not a modification of either: a single-turn
`GroupedWorkload` request pairs one `prompt_len` with one `output_len`, which has
no room for a trajectory that pauses for a simulated tool call and resumes with
more context. An `AgenticTrajectory` instead carries an ordered list of turns, so
a group can mix single-turn and multi-turn members without disturbing the
existing workload path at all.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .trace_io import iter_trace_records, write_jsonl_trace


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
    """

    first_gen_len: int
    turns: tuple[ToolTurn, ...] = ()


@dataclass(frozen=True)
class AgenticGroup:
    """One DAPO-style group of agentic trajectories sharing a prompt."""

    group_id: int
    prompt_len: int
    trajectories: tuple[AgenticTrajectory, ...]


class AgenticWorkload:
    """An ordered, cycling sequence of agentic trajectories grouped by shared prompt."""

    def __init__(self, groups: list[AgenticGroup]):
        if not groups:
            raise ValueError("An agentic workload needs at least one group.")
        group_size = len(groups[0].trajectories)
        if group_size == 0:
            raise ValueError(
                f"Every group must hold the same number of trajectories, expected {group_size}."
            )
        if any(len(group.trajectories) != group_size for group in groups):
            offending = next(
                len(g.trajectories) for g in groups if len(g.trajectories) != group_size
            )
            raise ValueError(
                f"Every group must hold the same number of trajectories, expected {group_size}, "
                f"got {offending}."
            )
        self.groups = groups
        # Flatten once so `request()` is a list index rather than a scan, and so
        # wraparound is modulo the whole group-ordered sequence.
        self._requests: list[tuple[int, int, AgenticTrajectory]] = [
            (group.group_id, group.prompt_len, trajectory)
            for group in groups
            for trajectory in group.trajectories
        ]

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
        return cls(read_agentic_trace(path, n_groups=n_groups))

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def n_requests(self) -> int:
        return len(self._requests)

    @property
    def group_size(self) -> int:
        return len(self.groups[0].trajectories)

    @property
    def mean_prompt_len(self) -> float:
        """Mean prompt length per request, so larger groups weigh more."""
        return sum(prompt_len for _, prompt_len, _ in self._requests) / len(self._requests)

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
        return self._requests[index % len(self._requests)]


def turn_to_dict(turn: ToolTurn) -> dict[str, Any]:
    return {
        "tool_tokens": turn.tool_tokens,
        "tool_latency": turn.tool_latency,
        "next_gen_len": turn.next_gen_len,
    }


def trajectory_to_dict(trajectory: AgenticTrajectory) -> dict[str, Any]:
    return {
        "first_gen_len": trajectory.first_gen_len,
        "turns": [turn_to_dict(turn) for turn in trajectory.turns],
    }


def trajectory_from_dict(value: dict[str, Any]) -> AgenticTrajectory:
    return AgenticTrajectory(
        first_gen_len=int(value["first_gen_len"]),
        turns=tuple(
            ToolTurn(
                tool_tokens=int(turn["tool_tokens"]),
                tool_latency=float(turn["tool_latency"]),
                next_gen_len=int(turn["next_gen_len"]),
            )
            for turn in value["turns"]
        ),
    )


def group_to_dict(group: AgenticGroup) -> dict[str, Any]:
    return {
        "group_id": group.group_id,
        "prompt_len": group.prompt_len,
        "trajectories": [trajectory_to_dict(trajectory) for trajectory in group.trajectories],
    }


def group_from_dict(value: dict[str, Any]) -> AgenticGroup:
    return AgenticGroup(
        group_id=int(value["group_id"]),
        prompt_len=int(value["prompt_len"]),
        trajectories=tuple(trajectory_from_dict(item) for item in value["trajectories"]),
    )


def write_agentic_trace(
    groups: list[AgenticGroup],
    output_path: str | Path,
    metadata: dict[str, Any],
) -> Path:
    """
    Write an agentic trace artifact.

    Args:
        groups (list[AgenticGroup]): Groups to write, one JSONL line each.
        output_path (str | Path): Destination JSONL path. Parents are created.
        metadata (dict[str, Any]): Provenance merged into the `_meta` header.

    Returns:
        Path: The path written to.
    """
    if not groups:
        raise ValueError("An agentic trace needs at least one group.")
    group_size = len(groups[0].trajectories)
    if any(len(group.trajectories) != group_size for group in groups):
        raise ValueError(
            f"Every group must hold the same number of trajectories, expected {group_size}."
        )

    output = Path(output_path)
    header = {
        "n_groups": len(groups),
        "group_size": group_size,
        **metadata,
    }
    return write_jsonl_trace(output, header, (group_to_dict(group) for group in groups))


def read_agentic_trace(path: str | Path, n_groups: int = 0) -> list[AgenticGroup]:
    """
    Read an agentic trace artifact.

    Args:
        path (str | Path): JSONL trace written by `write_agentic_trace`.
        n_groups (int): Cap on groups read. 0 reads every group.

    Returns:
        list[AgenticGroup]: Groups in file order.
    """
    groups: list[AgenticGroup] = []
    for record in iter_trace_records(path):
        if "trajectories" not in record:
            continue
        groups.append(group_from_dict(record))
        if n_groups and len(groups) >= n_groups:
            break
    return groups
