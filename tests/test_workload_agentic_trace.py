"""Tests for parsing psrl's batch-rollout output into agentic trace data."""

from __future__ import annotations

import json

import pytest

from srl.workload.agentic.collect import compute_agentic_stats, parse_batch_rollout


def _usage(prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _turn_record(turn: int, prompt_tokens: int, completion_tokens: int, tool_latency_s: float | None) -> dict:
    record = {
        "turn": turn,
        "session_id": "sess-0",
        "request": {"model": "m", "messages": []},
        "response": {
            "choices": [{"message": {"role": "assistant", "content": f"turn {turn}"}}],
            "usage": _usage(prompt_tokens, completion_tokens),
        },
    }
    if tool_latency_s is not None:
        record["tool_latency_s"] = tool_latency_s
    return record


def _write_session_turns(path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")


def _write_rollout(path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")


def test_two_turn_trajectory_recovers_exact_tool_tokens_and_latency(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [{"uid": 0, "parent_id": 0, "prompt_len": 100, "extra_fields": {"tito_session_id": "sess-0"}}],
    )
    session_turns_dir = tmp_path / "session_turns"
    _write_session_turns(
        session_turns_dir / "sess-0.jsonl",
        [
            _turn_record(0, prompt_tokens=100, completion_tokens=20, tool_latency_s=None),
            # The tool injected 15 tokens: 135 - (100 + 20) = 15.
            _turn_record(1, prompt_tokens=135, completion_tokens=10, tool_latency_s=2.5),
        ],
    )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    assert len(groups) == 1
    group = groups[0]
    assert group.group_id == 0
    assert group.prompt_len == 100
    assert len(group.trajectories) == 1
    trajectory = group.trajectories[0]
    assert trajectory.first_gen_len == 20
    assert len(trajectory.turns) == 1
    turn = trajectory.turns[0]
    assert turn.tool_tokens == 15
    assert turn.tool_latency == 2.5
    assert turn.next_gen_len == 10


def test_a_trajectory_with_no_further_turns_has_no_tool_turns(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [{"uid": 0, "parent_id": 0, "prompt_len": 50, "extra_fields": {"tito_session_id": "sess-1"}}],
    )
    session_turns_dir = tmp_path / "session_turns"
    _write_session_turns(
        session_turns_dir / "sess-1.jsonl",
        [_turn_record(0, prompt_tokens=50, completion_tokens=8, tool_latency_s=None)],
    )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    trajectory = groups[0].trajectories[0]
    assert trajectory.first_gen_len == 8
    assert trajectory.turns == ()


def test_multiple_uids_sharing_a_parent_id_become_one_group(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [
            {"uid": uid, "parent_id": 0, "prompt_len": 50, "extra_fields": {"tito_session_id": f"sess-{uid}"}}
            for uid in (0, 1)
        ],
    )
    session_turns_dir = tmp_path / "session_turns"
    for uid in (0, 1):
        _write_session_turns(
            session_turns_dir / f"sess-{uid}.jsonl",
            [_turn_record(0, prompt_tokens=50, completion_tokens=8 + uid, tool_latency_s=None)],
        )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    assert len(groups) == 1
    assert len(groups[0].trajectories) == 2
    assert {t.first_gen_len for t in groups[0].trajectories} == {8, 9}


def test_a_failure_record_with_no_session_id_is_skipped(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [
            {"uid": 0, "parent_id": 0, "terminate_reason": "rollout_error", "successful": False},
            {"uid": 1, "parent_id": 1, "prompt_len": 50, "extra_fields": {"tito_session_id": "sess-1"}},
        ],
    )
    session_turns_dir = tmp_path / "session_turns"
    _write_session_turns(
        session_turns_dir / "sess-1.jsonl",
        [_turn_record(0, prompt_tokens=50, completion_tokens=8, tool_latency_s=None)],
    )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    assert len(groups) == 1
    assert groups[0].group_id == 1


def test_compute_agentic_stats_summarizes_turn_counts_and_latency():
    from srl.workload.agentic import AgenticGroup, AgenticTrajectory, ToolTurn

    groups = [
        AgenticGroup(
            group_id=0,
            prompt_len=100,
            trajectories=(
                AgenticTrajectory(
                    first_gen_len=20,
                    turns=(ToolTurn(tool_tokens=15, tool_latency=2.5, next_gen_len=10),),
                ),
            ),
        ),
    ]
    stats = compute_agentic_stats(groups)
    assert stats["n_groups"] == 1
    assert stats["n_trajectories"] == 1
    assert stats["turns_per_trajectory"]["mean"] == 1.0
    assert stats["tool_latency"]["mean"] == pytest.approx(2.5)


def test_compute_agentic_stats_handles_no_multi_turn_trajectories():
    from srl.workload.agentic import AgenticGroup, AgenticTrajectory

    groups = [AgenticGroup(group_id=0, prompt_len=100, trajectories=(AgenticTrajectory(first_gen_len=20),))]
    stats = compute_agentic_stats(groups)
    assert stats["tool_latency"] == {}
    assert stats["tool_tokens"] == {}


def test_parsed_groups_round_trip_through_the_existing_trace_writer(tmp_path):
    from srl.workload.agentic import read_agentic_trace, write_agentic_trace

    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [{"uid": 0, "parent_id": 0, "prompt_len": 100, "extra_fields": {"tito_session_id": "sess-0"}}],
    )
    session_turns_dir = tmp_path / "session_turns"
    _write_session_turns(
        session_turns_dir / "sess-0.jsonl",
        [
            _turn_record(0, prompt_tokens=100, completion_tokens=20, tool_latency_s=None),
            _turn_record(1, prompt_tokens=135, completion_tokens=10, tool_latency_s=2.5),
        ],
    )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)
    stats = compute_agentic_stats(groups)
    trace_path = write_agentic_trace(groups, tmp_path / "agentic.jsonl", metadata={"stats": stats})
    back = read_agentic_trace(trace_path)

    assert back == groups


def test_negative_tool_tokens_and_latency_are_floored_at_zero(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [{"uid": 0, "parent_id": 0, "prompt_len": 100, "extra_fields": {"tito_session_id": "sess-0"}}],
    )
    session_turns_dir = tmp_path / "session_turns"
    _write_session_turns(
        session_turns_dir / "sess-0.jsonl",
        [
            _turn_record(0, prompt_tokens=100, completion_tokens=20, tool_latency_s=None),
            # Context truncation near the model's length limit: the next
            # request's prompt (90) is shorter than this response's own
            # context (100 + 20 = 120), which would make the naive
            # subtraction negative without flooring.
            _turn_record(1, prompt_tokens=90, completion_tokens=10, tool_latency_s=-1.0),
        ],
    )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    turn = groups[0].trajectories[0].turns[0]
    assert turn.tool_tokens == 0
    assert turn.tool_latency == 0.0


def test_a_malformed_session_is_skipped_not_raised(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [
            {"uid": 0, "parent_id": 0, "prompt_len": 50, "extra_fields": {"tito_session_id": "sess-missing"}},
            {"uid": 1, "parent_id": 1, "prompt_len": 50, "extra_fields": {"tito_session_id": "sess-1"}},
        ],
    )
    session_turns_dir = tmp_path / "session_turns"
    # sess-missing.jsonl is deliberately never written: the session file does not exist.
    _write_session_turns(
        session_turns_dir / "sess-1.jsonl",
        [_turn_record(0, prompt_tokens=50, completion_tokens=8, tool_latency_s=None)],
    )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    assert len(groups) == 1
    assert groups[0].group_id == 1


def test_a_ragged_group_is_dropped_not_raised(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [
            # Two well-formed, size-2 groups.
            {"uid": 0, "parent_id": 0, "prompt_len": 50, "extra_fields": {"tito_session_id": "sess-0"}},
            {"uid": 1, "parent_id": 0, "prompt_len": 50, "extra_fields": {"tito_session_id": "sess-1"}},
            {"uid": 2, "parent_id": 1, "prompt_len": 50, "extra_fields": {"tito_session_id": "sess-2"}},
            {"uid": 3, "parent_id": 1, "prompt_len": 50, "extra_fields": {"tito_session_id": "sess-3"}},
            # One ragged, size-1 group (its sibling's session never completed).
            {"uid": 4, "parent_id": 2, "prompt_len": 50, "extra_fields": {"tito_session_id": "sess-4"}},
        ],
    )
    session_turns_dir = tmp_path / "session_turns"
    for uid in range(5):
        _write_session_turns(
            session_turns_dir / f"sess-{uid}.jsonl",
            [_turn_record(0, prompt_tokens=50, completion_tokens=8, tool_latency_s=None)],
        )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    assert {g.group_id for g in groups} == {0, 1}


def test_every_record_failing_to_parse_raises(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [{"uid": 0, "parent_id": 0, "terminate_reason": "rollout_error", "successful": False}],
    )
    session_turns_dir = tmp_path / "session_turns"

    with pytest.raises(ValueError, match="No trajectory could be parsed"):
        parse_batch_rollout(rollout_path, session_turns_dir)


def test_a_context_overflow_turn_keeps_prior_completed_turns(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [{"uid": 0, "parent_id": 0, "prompt_len": 100, "extra_fields": {"tito_session_id": "sess-0"}}],
    )
    session_turns_dir = tmp_path / "session_turns"
    overflow_turn = {
        "turn": 1,
        "session_id": "sess-0",
        "status": 400,
        "request": {"model": "m", "messages": []},
        "response": {"error": "context length exceeded"},
        "tool_latency_s": 3.0,
    }
    _write_session_turns(
        session_turns_dir / "sess-0.jsonl",
        [
            _turn_record(0, prompt_tokens=100, completion_tokens=20, tool_latency_s=None),
            overflow_turn,
        ],
    )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    trajectory = groups[0].trajectories[0]
    assert trajectory.first_gen_len == 20
    assert trajectory.turns == ()


def test_a_transient_failure_followed_by_a_retry_uses_the_first_attempts_latency(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [{"uid": 0, "parent_id": 0, "prompt_len": 100, "extra_fields": {"tito_session_id": "sess-0"}}],
    )
    session_turns_dir = tmp_path / "session_turns"
    failed_attempt = {
        "turn": 1,
        "session_id": "sess-0",
        "status": 503,
        "request": {"model": "m", "messages": []},
        "response": {"error": "upstream unavailable"},
        "tool_latency_s": 5.0,
    }
    retry = _turn_record(1, prompt_tokens=135, completion_tokens=10, tool_latency_s=0.1)
    _write_session_turns(
        session_turns_dir / "sess-0.jsonl",
        [
            _turn_record(0, prompt_tokens=100, completion_tokens=20, tool_latency_s=None),
            failed_attempt,
            retry,
        ],
    )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    turn = groups[0].trajectories[0].turns[0]
    assert turn.tool_tokens == 15
    assert turn.tool_latency == 5.0


def test_a_raw_text_error_body_is_treated_like_a_failed_attempt(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [{"uid": 0, "parent_id": 0, "prompt_len": 100, "extra_fields": {"tito_session_id": "sess-0"}}],
    )
    session_turns_dir = tmp_path / "session_turns"
    raw_text_failure = {
        "turn": 1,
        "session_id": "sess-0",
        "status": 500,
        "request": {"model": "m", "messages": []},
        "response": "Internal Server Error",
        "tool_latency_s": 2.0,
    }
    _write_session_turns(
        session_turns_dir / "sess-0.jsonl",
        [
            _turn_record(0, prompt_tokens=100, completion_tokens=20, tool_latency_s=None),
            raw_text_failure,
        ],
    )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    trajectory = groups[0].trajectories[0]
    assert trajectory.turns == ()


def test_all_zero_turn_indices_still_preserve_each_turns_own_latency(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [{"uid": 0, "parent_id": 0, "prompt_len": 100, "extra_fields": {"tito_session_id": "sess-0"}}],
    )
    session_turns_dir = tmp_path / "session_turns"
    # psrl's trajectory_id_strategy=auto (this project's default
    # collection config) never advances the `turn` field, so every
    # record in a real collection can carry the same index.
    _write_session_turns(
        session_turns_dir / "sess-0.jsonl",
        [
            _turn_record(0, prompt_tokens=100, completion_tokens=20, tool_latency_s=None),
            _turn_record(0, prompt_tokens=135, completion_tokens=10, tool_latency_s=2.5),
            _turn_record(0, prompt_tokens=170, completion_tokens=5, tool_latency_s=7.25),
        ],
    )

    groups = parse_batch_rollout(rollout_path, session_turns_dir)

    turns = groups[0].trajectories[0].turns
    assert len(turns) == 2
    assert turns[0].tool_latency == 2.5
    assert turns[1].tool_latency == 7.25


def test_a_session_with_multiple_trajectory_ids_is_skipped_not_merged(tmp_path):
    rollout_path = tmp_path / "rollout.jsonl"
    _write_rollout(
        rollout_path,
        [{"uid": 0, "parent_id": 0, "prompt_len": 50, "extra_fields": {"tito_session_id": "sess-multi"}}],
    )
    session_turns_dir = tmp_path / "session_turns"
    turn_a = _turn_record(0, prompt_tokens=50, completion_tokens=8, tool_latency_s=None)
    turn_a["trajectory_id"] = 0
    turn_b = _turn_record(0, prompt_tokens=50, completion_tokens=9, tool_latency_s=None)
    turn_b["trajectory_id"] = 1
    _write_session_turns(session_turns_dir / "sess-multi.jsonl", [turn_a, turn_b])

    with pytest.raises(ValueError, match="No trajectory could be parsed"):
        parse_batch_rollout(rollout_path, session_turns_dir)
