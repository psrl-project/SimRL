"""Tests for the agentic (multi-turn) workload source."""

from __future__ import annotations

import pytest

from srl.workload.agentic import (
    AgenticGroup,
    AgenticTrajectory,
    AgenticWorkload,
    ToolTurn,
    read_agentic_trace,
    write_agentic_trace,
)


def _groups() -> list[AgenticGroup]:
    return [
        AgenticGroup(
            group_id=0,
            prompt_len=100,
            trajectories=(
                AgenticTrajectory(first_gen_len=11),
                AgenticTrajectory(
                    first_gen_len=12,
                    turns=(ToolTurn(tool_tokens=3, tool_latency=1.5, next_gen_len=9),),
                ),
            ),
        ),
        AgenticGroup(
            group_id=1,
            prompt_len=200,
            trajectories=(
                AgenticTrajectory(first_gen_len=21),
                AgenticTrajectory(first_gen_len=22),
            ),
        ),
    ]


class TestFromGroups:
    def test_counts(self):
        workload = AgenticWorkload.from_groups(_groups())
        assert workload.n_groups == 2
        assert workload.n_requests == 4

    def test_requests_are_group_ordered(self):
        workload = AgenticWorkload.from_groups(_groups())
        groups = _groups()
        assert [workload.request(i) for i in range(4)] == [
            (0, 100, groups[0].trajectories[0]),
            (0, 100, groups[0].trajectories[1]),
            (1, 200, groups[1].trajectories[0]),
            (1, 200, groups[1].trajectories[1]),
        ]

    def test_wraparound_restarts_at_a_group_boundary(self):
        workload = AgenticWorkload.from_groups(_groups())
        assert workload.request(4) == workload.request(0)
        assert workload.request(5) == workload.request(1)

    def test_group_size_reports_trajectories_per_group(self):
        workload = AgenticWorkload.from_groups(_groups())
        assert workload.group_size == 2

    def test_mean_prompt_len_weights_every_request(self):
        workload = AgenticWorkload.from_groups(_groups())
        assert workload.mean_prompt_len == pytest.approx(150.0)

    def test_a_trajectory_with_turns_carries_them_in_order(self):
        workload = AgenticWorkload.from_groups(_groups())
        _, _, trajectory = workload.request(1)
        assert trajectory.first_gen_len == 12
        assert len(trajectory.turns) == 1
        assert trajectory.turns[0] == ToolTurn(tool_tokens=3, tool_latency=1.5, next_gen_len=9)

    def test_empty_workload_is_rejected(self):
        with pytest.raises(ValueError, match="at least one group"):
            AgenticWorkload.from_groups([])

    def test_group_with_zero_trajectories_is_rejected(self):
        with pytest.raises(ValueError, match="same number of trajectories"):
            AgenticWorkload.from_groups(
                [
                    AgenticGroup(group_id=0, prompt_len=100, trajectories=(AgenticTrajectory(first_gen_len=1),)),
                    AgenticGroup(group_id=1, prompt_len=200, trajectories=()),
                ]
            )

    def test_mismatched_group_sizes_are_rejected(self):
        with pytest.raises(ValueError, match="same number of trajectories"):
            AgenticWorkload.from_groups(
                [
                    AgenticGroup(
                        group_id=0,
                        prompt_len=100,
                        trajectories=(AgenticTrajectory(first_gen_len=1), AgenticTrajectory(first_gen_len=2)),
                    ),
                    AgenticGroup(group_id=1, prompt_len=200, trajectories=(AgenticTrajectory(first_gen_len=3),)),
                ]
            )


class TestTraceRoundTrip:
    def test_write_then_read_reproduces_every_group(self, tmp_path):
        groups = _groups()
        path = tmp_path / "agentic.jsonl"
        write_agentic_trace(groups, path, metadata={"source": "test"})
        back = read_agentic_trace(path)
        assert back == groups

    def test_from_trace_builds_a_usable_workload(self, tmp_path):
        path = tmp_path / "agentic.jsonl"
        write_agentic_trace(_groups(), path, metadata={})
        workload = AgenticWorkload.from_trace(path)
        assert workload.n_groups == 2
        assert workload.request(0)[2].first_gen_len == 11

    def test_n_groups_caps_how_many_are_read(self, tmp_path):
        path = tmp_path / "agentic.jsonl"
        write_agentic_trace(_groups(), path, metadata={})
        back = read_agentic_trace(path, n_groups=1)
        assert len(back) == 1

    def test_the_header_line_is_not_mistaken_for_a_group(self, tmp_path):
        path = tmp_path / "agentic.jsonl"
        write_agentic_trace(_groups(), path, metadata={"note": "x"})
        with path.open(encoding="utf-8") as fh:
            header = fh.readline()
        assert '"_meta": true' in header.lower()

    def test_an_empty_group_list_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="at least one group"):
            write_agentic_trace([], tmp_path / "agentic.jsonl", metadata={})
