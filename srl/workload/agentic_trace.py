"""Parse psrl's batch-rollout output into agentic trace data.

Mirrors `srl/workload/trace.py`'s role for the non-agentic case: this module
is the bridge between a real collection and the already-existing
`AgenticGroup`/`AgenticTrajectory`/`ToolTurn` dataclasses and trace I/O in
`srl/workload/agentic.py`, which this module never modifies.

The source is `session_turns/*.jsonl` (one file per TITO session, written by
psrl's `TurnOutputWriter` when `psrl.agentic_rl.turn_output.enable` is set),
joined to `rollout.jsonl` by `extra_fields.tito_session_id`. Every served
response carries an OpenAI-style `usage` block, so every `ToolTurn` field is
exact arithmetic over consecutive turns, with no tokenizer involved:

    next_gen_len(turn i)    = turn[i].response.usage.completion_tokens
    tool_tokens(before i+1) = turn[i+1].response.usage.prompt_tokens
                               - (turn[i].response.usage.prompt_tokens
                                  + turn[i].response.usage.completion_tokens)
    tool_latency(before i+1) = turn[i+1].tool_latency_s
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from srl.workload.agentic import AgenticGroup, AgenticTrajectory, ToolTurn


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _trajectory_from_turns(turns: list[dict[str, Any]]) -> AgenticTrajectory:
    turns = sorted(turns, key=lambda t: t["turn"])
    first_usage = turns[0]["response"]["usage"]
    tool_turns = []
    for i in range(len(turns) - 1):
        usage_i = turns[i]["response"]["usage"]
        usage_next = turns[i + 1]["response"]["usage"]
        tool_tokens = usage_next["prompt_tokens"] - (usage_i["prompt_tokens"] + usage_i["completion_tokens"])
        tool_turns.append(
            ToolTurn(
                tool_tokens=tool_tokens,
                tool_latency=turns[i + 1]["tool_latency_s"],
                next_gen_len=usage_next["completion_tokens"],
            )
        )
    return AgenticTrajectory(first_gen_len=first_usage["completion_tokens"], turns=tuple(tool_turns))


def parse_batch_rollout(rollout_jsonl_path: str | Path, session_turns_dir: str | Path) -> list[AgenticGroup]:
    """
    Parse one batch-rollout collection into agentic trace groups.

    Args:
        rollout_jsonl_path (str | Path): `rollout.jsonl` written by
            `psrl.batch_rollout.main_batch_rollout`.
        session_turns_dir (str | Path): Directory of `{session_id}.jsonl`
            turn files written by psrl's `TurnOutputWriter`.

    Returns:
        list[AgenticGroup]: One group per distinct `parent_id`, each holding
        one `AgenticTrajectory` per `uid` that shares it, ordered by `uid`.
        Records with no `extra_fields.tito_session_id` (failures, or a
        non-mini-swe-agent loop) are skipped.
    """
    session_turns_dir = Path(session_turns_dir)
    by_parent: dict[int, list[tuple[int, AgenticTrajectory]]] = {}
    prompt_len_by_parent: dict[int, int] = {}

    for record in _read_jsonl(rollout_jsonl_path):
        session_id = record.get("extra_fields", {}).get("tito_session_id")
        if session_id is None:
            continue
        turns = _read_jsonl(session_turns_dir / f"{session_id}.jsonl")
        trajectory = _trajectory_from_turns(turns)

        parent_id = record["parent_id"]
        by_parent.setdefault(parent_id, []).append((record["uid"], trajectory))
        prompt_len_by_parent[parent_id] = record["prompt_len"]

    groups = []
    for parent_id in sorted(by_parent):
        trajectories = [traj for _, traj in sorted(by_parent[parent_id], key=lambda pair: pair[0])]
        groups.append(
            AgenticGroup(
                group_id=parent_id,
                prompt_len=prompt_len_by_parent[parent_id],
                trajectories=tuple(trajectories),
            )
        )
    return groups


def _stats(values: list[float], n_bins: int = 20) -> dict[str, Any]:
    """Summary statistics and a histogram, empty-safe for an empty series."""
    if not values:
        return {}
    array = np.asarray(values, dtype=np.float64)
    counts, bin_edges = np.histogram(array, bins=n_bins)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "min": float(array.min()),
        "max": float(array.max()),
        "histogram": {
            "bin_edges": [float(edge) for edge in bin_edges],
            "counts": [int(count) for count in counts],
        },
    }


def compute_agentic_stats(groups: list[AgenticGroup], n_bins: int = 20) -> dict[str, Any]:
    """
    Summarize turn counts and per-turn fields across an agentic group set.

    Args:
        groups (list[AgenticGroup]): Groups to summarize.
        n_bins (int): Histogram bins per dimension.

    Returns:
        dict[str, Any]: `n_groups`, `n_trajectories`, `turns_per_trajectory`,
        and `tool_tokens`/`tool_latency`/`next_gen_len` stat blocks. The
        latter three are `{}` when no trajectory in `groups` has any turns.
    """
    trajectories = [t for group in groups for t in group.trajectories]
    turn_counts = [float(len(t.turns)) for t in trajectories]
    tool_tokens = [float(turn.tool_tokens) for t in trajectories for turn in t.turns]
    tool_latency = [turn.tool_latency for t in trajectories for turn in t.turns]
    next_gen_len = [float(turn.next_gen_len) for t in trajectories for turn in t.turns]

    return {
        "n_groups": len(groups),
        "n_trajectories": len(trajectories),
        "turns_per_trajectory": _stats(turn_counts, n_bins=n_bins),
        "tool_tokens": _stats(tool_tokens, n_bins=n_bins),
        "tool_latency": _stats(tool_latency, n_bins=n_bins),
        "next_gen_len": _stats(next_gen_len, n_bins=n_bins),
    }
