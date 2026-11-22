"""Trace artifact I/O for agentic workloads.

The JSONL file contains a `_meta` header followed by one record per `AgenticGroup`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..trace_io import iter_trace_records, write_jsonl_trace
from .source import AgenticGroup, AgenticTrajectory, ToolTurn


def turn_to_dict(turn: ToolTurn) -> dict[str, Any]:
    return {
        "tool_tokens": turn.tool_tokens,
        "tool_latency": turn.tool_latency,
        "next_gen_len": turn.next_gen_len,
    }


def trajectory_to_dict(trajectory: AgenticTrajectory) -> dict[str, Any]:
    record = {
        "first_gen_len": trajectory.first_gen_len,
        "turns": [turn_to_dict(turn) for turn in trajectory.turns],
    }
    if trajectory.trajectory_id is not None:
        record["trajectory_id"] = trajectory.trajectory_id
    return record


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
        trajectory_id=value.get("trajectory_id"),
    )


def group_to_dict(group: AgenticGroup) -> dict[str, Any]:
    return {
        "group_id": group.group_id,
        "prompt_len": group.prompt_len,
        "trajectories": [trajectory_to_dict(item) for item in group.trajectories],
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

    Raises:
        ValueError: `groups` is empty or ragged.
    """
    if not groups:
        raise ValueError("An agentic trace needs at least one group.")
    group_size = len(groups[0].trajectories)
    if any(len(group.trajectories) != group_size for group in groups):
        raise ValueError(
            f"Every group must hold the same number of trajectories, expected {group_size}."
        )
    header = {
        "n_groups": len(groups),
        "group_size": group_size,
        **metadata,
    }
    return write_jsonl_trace(output_path, header, (group_to_dict(group) for group in groups))


def read_agentic_trace(path: str | Path, n_groups: int = 0) -> list[AgenticGroup]:
    """
    Read an agentic trace artifact.

    A group's trajectories are sorted by `trajectory_id` when every member of that
    group carries one, because file order alone is not a meaningful sibling order:
    recorders write siblings as they finish, so file order tracks length, and a
    router that dispatches in list order then gives the longest siblings of every
    group to the same instance. A trace without ids keeps file order.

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
        groups.append(_ordered_by_id(group_from_dict(record)))
        if n_groups and len(groups) >= n_groups:
            break
    return groups


def _ordered_by_id(group: AgenticGroup) -> AgenticGroup:
    """Sort one group's trajectories by their sampler id, keeping file order when
    any member lacks an id."""
    if any(item.trajectory_id is None for item in group.trajectories):
        return group
    ordered = tuple(sorted(group.trajectories, key=lambda item: item.trajectory_id))
    if ordered == group.trajectories:
        return group
    return AgenticGroup(
        group_id=group.group_id,
        prompt_len=group.prompt_len,
        trajectories=ordered,
    )
