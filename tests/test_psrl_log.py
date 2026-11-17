"""Tests that a PSRL log directory converts into simulator-shaped telemetry streams."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone

import pytest

import srl.cli.psrl_plot as psrl_plot
from srl.telemetry.manifest import read_manifest
from srl.telemetry.psrl_log import (
    PsrlLogLayout,
    convert_psrl_logs,
    extract_agentic_workload_trace,
    extract_workload_trace,
)
from srl.telemetry.store import JsonlStore
from srl.visualizer.plots import SimPlotter
from srl.workload.agentic import read_agentic_trace
from srl.workload.trace import read_group_trace

# The fixture writes UTC into the JSON sinks and this offset into the text logs,
# exactly as PSRL does, so the converter has a real offset to recover.
_OFFSET_HOURS = 8
_ORIGIN = datetime(2026, 9, 3, 17, 0, 0, tzinfo=timezone.utc)

# One block per step: recompute, then the optimizer step, then the weight push.
_RECOMPUTE_S = 30.0
_TRAIN_S = 110.0
_SYNC_S = 0.5
_STEP_PERIOD_S = 300.0
_N_STEPS = 3
_N_SAMPLES = 1000


def _utc(offset_s: float) -> str:
    return (_ORIGIN + timedelta(seconds=offset_s)).isoformat().replace("+00:00", "+00:00")


def _local_line(offset_s: float, message: str) -> str:
    """A `ray_logger`-style line stamped in local time rather than UTC."""
    stamp = _ORIGIN + timedelta(seconds=offset_s, hours=_OFFSET_HOURS)
    return f"{stamp.strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]} - ray_logger.py - 68 - {message}\n"


def _write_stats(path, instance_id: int, busy: bool) -> None:
    with path.open("w", encoding="utf-8") as f:
        for i in range(_N_SAMPLES):
            f.write(
                json.dumps(
                    {
                        "ts": _utc(i),
                        "total_elapsed_time": 400.0 + i,
                        "model_version": 0,
                        "num_running_reqs": (i % 64) if busy else 0,
                        "num_waiting_reqs": 0,
                        "kv_cache_usage": (i % 64) / 64.0 if busy else 0.0,
                        "generation_throughput": 0.0,
                        "avg_ttft": None,
                        "avg_itl": None,
                    }
                )
                + "\n"
            )


def _step_offsets(step: int) -> tuple[float, float, float, float]:
    """`(recompute_start, train_begin, train_end, sync_end)` for one step."""
    start = 100.0 + step * _STEP_PERIOD_S
    train_begin = start + _RECOMPUTE_S
    train_end = train_begin + _TRAIN_S
    return start, train_begin, train_end, train_end + _SYNC_S


def _build_log_dir(tmp_path, n_ranks: int = 2, rank_skew_s: float = 0.2):
    """A miniature PSRL log directory: 2 rollout replicas, 1 paused validate one."""
    log_dir = tmp_path / "psrl_log"
    log_dir.mkdir()

    for instance_id, busy in ((0, True), (2, True), (1, False)):
        _write_stats(log_dir / f"stats_r{instance_id}_dp0.jsonl", instance_id, busy)
        role = "rollout" if busy else "validate"
        (log_dir / f"DPLBStatCollector_{role}_I{instance_id}.log").write_text(
            "2026-09-04 01:06:57,197 - stats_collector.py - 360 - Engine ready\n", encoding="utf-8"
        )

    with (log_dir / "smg_routing_status.jsonl").open("w", encoding="utf-8") as f:
        for i in range(_N_SAMPLES):
            f.write(
                json.dumps(
                    {
                        "ts": _utc(i),
                        "queue_len": i % 17,
                        "pending_request_num": i % 17,
                        "running_request_num": 128,
                    }
                )
                + "\n"
            )

    phase_lines = []
    for step in range(_N_STEPS):
        start, _, _, _ = _step_offsets(step)
        phase_lines.append(_local_line(start, "[SWITCH] switch_to_trainer_mode called: foo=True"))
    (log_dir / "MainRayTrainer.log").write_text("".join(phase_lines), encoding="utf-8")

    # Ranks are deliberately skewed, so the converter has to union them rather
    # than trust one rank.
    for rank in range(n_ranks):
        lines = []
        for step in range(_N_STEPS):
            _, train_begin, train_end, sync_end = _step_offsets(step)
            skew = rank * rank_skew_s
            lines.append(_local_line(train_begin + skew, "[Begin Event] TRAIN - Train actor"))
            lines.append(_local_line(train_end + skew, "[End Event] TRAIN - Train actor - Time taken: 1.0 seconds"))
            lines.append(_local_line(sync_end + skew, "[End Event] PUSH - Push model - Time taken: 0.5 seconds"))
        (log_dir / f"TrainWorker_R{rank}.log").write_text("".join(lines), encoding="utf-8")

    return log_dir


def _convert(tmp_path, log_dir, **kwargs):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    summary = convert_psrl_logs(log_dir, store, **kwargs)
    store.close()
    return summary, JsonlStore(tmp_path / "logs")


class TestRoleSelection:
    def test_validate_replicas_are_dropped(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        summary, store = _convert(tmp_path, log_dir)
        assert summary.instance_ids == [0, 2]
        assert summary.dropped_instance_ids == [1]
        assert "instance/1" not in store.list_streams()

    def test_explicit_instances_override_the_role(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        summary, _ = _convert(tmp_path, log_dir, instance_ids=[0])
        assert summary.instance_ids == [0]
        assert summary.dropped_instance_ids == [1, 2]

    def test_selecting_the_validate_role_picks_the_other_replicas(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        summary, _ = _convert(tmp_path, log_dir, layout=PsrlLogLayout(role="validate"))
        assert summary.instance_ids == [1]

    def test_missing_role_logs_raise_rather_than_guess(self, tmp_path):
        """An idle rollout replica must not be mistaken for a paused validate one."""
        log_dir = _build_log_dir(tmp_path)
        for path in log_dir.glob("DPLBStatCollector_*.log"):
            path.unlink()
        with pytest.raises(ValueError, match="cannot be told apart"):
            _convert(tmp_path, log_dir)

    def test_naming_an_absent_replica_raises(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        with pytest.raises(ValueError, match=r"Replicas \[7\]"):
            _convert(tmp_path, log_dir, instance_ids=[7])


class TestClockAlignment:
    def test_offset_is_recovered_from_the_two_clocks(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        summary, _ = _convert(tmp_path, log_dir)
        assert summary.utc_offset_hours == pytest.approx(_OFFSET_HOURS)

    def test_an_explicit_offset_is_used_verbatim(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        summary, _ = _convert(tmp_path, log_dir, utc_offset_hours=0.0)
        assert summary.utc_offset_hours == 0.0

    def test_a_wrong_offset_is_reported_as_out_of_span(self, tmp_path, caplog):
        log_dir = _build_log_dir(tmp_path)
        with caplog.at_level("WARNING", logger="srl"):
            _convert(tmp_path, log_dir, utc_offset_hours=0.0)
        assert "offset is probably wrong" in caplog.text

    def test_instance_time_starts_at_zero(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        _, store = _convert(tmp_path, log_dir)
        assert next(iter(store.iter("instance/0")))["t"] == pytest.approx(0.0)


class TestTrainPhases:
    def test_phases_are_contiguous_and_sum_to_the_block(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        _, store = _convert(tmp_path, log_dir)
        rows = list(store.iter("train"))
        assert len(rows) == _N_STEPS
        for row in rows:
            parts = row["recompute_time"] + row["train_time"] + row["sync_time"]
            assert parts == pytest.approx(row["end"] - row["start"])

    def test_ranks_are_unioned_not_sampled(self, tmp_path):
        """The block must cover every rank's busy time, not just rank 0's."""
        skew = 5.0
        log_dir = _build_log_dir(tmp_path, n_ranks=3, rank_skew_s=skew)
        _, store = _convert(tmp_path, log_dir)
        row = next(iter(store.iter("train")))
        # Earliest begin, latest end: recompute shrinks by nothing, the block
        # grows by the skew of the last rank.
        assert row["recompute_time"] == pytest.approx(_RECOMPUTE_S)
        assert row["train_time"] == pytest.approx(_TRAIN_S + 2 * skew)

    def test_phase_durations_match_the_fixture(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        summary, _ = _convert(tmp_path, log_dir)
        assert summary.mean_recompute_s == pytest.approx(_RECOMPUTE_S)
        assert summary.mean_sync_s == pytest.approx(_SYNC_S)

    def test_disagreeing_ranks_raise(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        path = log_dir / "TrainWorker_R1.log"
        path.write_text(
            "".join(path.read_text(encoding="utf-8").splitlines(keepends=True)[:-1]), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="disagree on how many training steps"):
            _convert(tmp_path, log_dir)

    def test_a_trailing_incomplete_block_is_dropped(self, tmp_path):
        """A run killed mid-step leaves a recompute marker with no step behind it."""
        log_dir = _build_log_dir(tmp_path)
        phase_path = log_dir / "MainRayTrainer.log"
        start, _, _, _ = _step_offsets(_N_STEPS)
        with phase_path.open("a", encoding="utf-8") as f:
            f.write(_local_line(start, "[SWITCH] switch_to_trainer_mode called: foo=True"))
        summary, _ = _convert(tmp_path, log_dir)
        assert summary.n_train_steps == _N_STEPS

    def test_a_trailing_train_begin_without_an_end_is_dropped(self, tmp_path):
        """A run killed mid-optimizer-step leaves a begin with no end behind it."""
        log_dir = _build_log_dir(tmp_path)
        _, train_begin, _, _ = _step_offsets(_N_STEPS)
        for path in log_dir.glob("TrainWorker_R*.log"):
            with path.open("a", encoding="utf-8") as f:
                f.write(_local_line(train_begin, "[Begin Event] TRAIN - Train actor"))
        summary, _ = _convert(tmp_path, log_dir)
        assert summary.n_train_steps == _N_STEPS

    def test_missing_train_begin_with_a_finished_end_raises(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        for path in log_dir.glob("TrainWorker_R*.log"):
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            starts = [i for i, line in enumerate(lines) if "[Begin Event] TRAIN" in line]
            del lines[starts[-1]]
            path.write_text("".join(lines), encoding="utf-8")
        with pytest.raises(ValueError, match="train-begin"):
            _convert(tmp_path, log_dir)

    def test_an_extra_switch_does_not_shift_the_pairing(self, tmp_path):
        """A trainer switch with no step behind it must not re-pair later blocks."""
        log_dir = _build_log_dir(tmp_path)
        phase_path = log_dir / "MainRayTrainer.log"
        early = _step_offsets(0)[0] - 120.0
        content = phase_path.read_text(encoding="utf-8")
        phase_path.write_text(
            _local_line(early, "[SWITCH] switch_to_trainer_mode called: foo=True") + content,
            encoding="utf-8",
        )
        _, store = _convert(tmp_path, log_dir)
        rows = list(store.iter("train"))
        assert rows[0]["recompute_time"] == pytest.approx(_RECOMPUTE_S)
        assert len(rows) == _N_STEPS

    def test_missing_train_worker_logs_raise(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        for path in log_dir.glob("TrainWorker_R*.log"):
            path.unlink()
        with pytest.raises(ValueError, match="train worker logs"):
            _convert(tmp_path, log_dir)


class TestGatewayStream:
    def test_gateway_rows_are_converted(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        summary, store = _convert(tmp_path, log_dir)
        assert summary.n_gateway_rows == _N_SAMPLES
        assert next(iter(store.iter("gateway")))["queue_len"] == 0

    def test_a_missing_gateway_file_is_not_fatal(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        (log_dir / "smg_routing_status.jsonl").unlink()
        summary, store = _convert(tmp_path, log_dir)
        assert summary.n_gateway_rows == 0
        assert list(store.iter("gateway")) == []


class TestRendersWithTheSharedPlotter:
    def test_converted_logs_render_the_instance_load_figure(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        _, store = _convert(tmp_path, log_dir)
        plotter = SimPlotter(store, tmp_path / "plots", time_label="Wall-clock Time (s)")
        path = plotter.plot_instance_load()
        assert path.exists() and path.stat().st_size > 0

    def test_the_field_names_are_the_ones_the_plotter_reads(self, tmp_path):
        """The whole point of the conversion: no plotter branching on provenance."""
        log_dir = _build_log_dir(tmp_path)
        _, store = _convert(tmp_path, log_dir)
        row = next(iter(store.iter("instance/0")))
        assert {"t", "instance_id", "num_running_reqs", "num_waiting_reqs", "kv_cache_usage"} <= set(row)


class TestBadInput:
    def test_a_missing_directory_raises(self, tmp_path):
        with pytest.raises(ValueError, match="No PSRL log directory"):
            _convert(tmp_path, tmp_path / "nope")

    def test_a_directory_without_stats_raises(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(ValueError, match="No stats files matching"):
            _convert(tmp_path, empty)


def _route(t: str, rid: int, pid: int, prompt_tokens: int) -> str:
    return f'{t}  INFO route_trace: route event="route" request_id={rid} prompt_id={pid} prompt_tokens={prompt_tokens}'


def _pop(t: str, rid: int, pid: int, prompt_tokens: int, response_tokens: int, status: str = "completed") -> str:
    return (
        f'{t}  INFO route_trace: pop event="pop" request_id={rid} prompt_id={pid} '
        f'prompt_tokens={prompt_tokens} response_tokens={response_tokens} status="{status}" '
        f'finish_reason="stop" iteration_count=1'
    )


class TestWorkloadTraceExtraction:
    def test_prompt_id_grouping_keeps_responses_of_one_prompt_together(self, tmp_path):
        log_dir = tmp_path / "log"
        log_dir.mkdir()
        lines = [
            _route("2026-01-01 00:00:00", rid=1, pid=10, prompt_tokens=50),
            _route("2026-01-01 00:00:01", rid=2, pid=20, prompt_tokens=60),
            _pop("2026-01-01 00:00:02", rid=1, pid=10, prompt_tokens=50, response_tokens=100),
            _pop("2026-01-01 00:00:03", rid=2, pid=20, prompt_tokens=60, response_tokens=200),
            _pop("2026-01-01 00:00:04", rid=3, pid=10, prompt_tokens=50, response_tokens=101),
            _pop("2026-01-01 00:00:05", rid=4, pid=20, prompt_tokens=60, response_tokens=201),
        ]
        (log_dir / "route_trace.log").write_text("\n".join(lines) + "\n")

        out = tmp_path / "trace.jsonl"
        extract_workload_trace(log_dir, out, group_size=2)
        groups = read_group_trace(out)
        assert [group.prompt_len for group in groups] == [50, 60]
        assert [group.output_lens for group in groups] == [(100, 101), (200, 201)]

    def test_a_partial_prompt_is_dropped_not_chunked_into_the_next_prompt(self, tmp_path):
        log_dir = tmp_path / "log"
        log_dir.mkdir()
        lines = [
            _route("2026-01-01 00:00:00", rid=1, pid=10, prompt_tokens=50),
            _pop("2026-01-01 00:00:01", rid=1, pid=10, prompt_tokens=50, response_tokens=100),
            _route("2026-01-01 00:00:02", rid=2, pid=20, prompt_tokens=60),
            _pop("2026-01-01 00:00:03", rid=2, pid=20, prompt_tokens=60, response_tokens=200),
            _pop("2026-01-01 00:00:04", rid=3, pid=20, prompt_tokens=60, response_tokens=201),
        ]
        (log_dir / "route_trace.log").write_text("\n".join(lines) + "\n")

        out = tmp_path / "trace.jsonl"
        extract_workload_trace(log_dir, out, group_size=2)
        groups = read_group_trace(out)
        assert [group.output_lens for group in groups] == [(200, 201)], (
            "the one-response prompt 10 must not contribute a response to prompt 20's group"
        )


class TestAgenticWorkloadTraceExtraction:
    """`extract_agentic_workload_trace` pairs route/pop events by request_id.

    Fixtures below write only the fields the extractor reads; a real
    route_trace.log line carries many more (dst_instance, kv_cache_usage,
    ...) that are irrelevant here.
    """

    def test_a_two_turn_trajectory_reconstructs_tool_tokens_and_latency(self, tmp_path):
        log_dir = tmp_path / "log"
        log_dir.mkdir()
        lines = [
            _route("2026-01-01 00:00:00", rid=1, pid=100, prompt_tokens=50),
            _pop("2026-01-01 00:00:01", rid=1, pid=100, prompt_tokens=50, response_tokens=10),
            _route("2026-01-01 00:00:03", rid=1, pid=100, prompt_tokens=65),
            _pop("2026-01-01 00:00:05", rid=1, pid=100, prompt_tokens=65, response_tokens=8),
        ]
        (log_dir / "route_trace.log").write_text("\n".join(lines) + "\n")

        out = extract_agentic_workload_trace(log_dir, tmp_path / "trace.jsonl", group_size=1)
        [group] = read_agentic_trace(out)
        assert group.prompt_len == 50
        [traj] = group.trajectories
        assert traj.first_gen_len == 10
        [turn] = traj.turns
        # tool_tokens = next route's prompt_tokens (65) - this pop's total (50+10=60).
        assert turn.tool_tokens == 5
        assert turn.tool_latency == pytest.approx(2.0)  # 00:00:03 - 00:00:01
        assert turn.next_gen_len == 8

    def test_only_prompt_ids_with_exactly_group_size_siblings_are_kept(self, tmp_path):
        log_dir = tmp_path / "log"
        log_dir.mkdir()
        lines = [
            # prompt_id=100: 2 siblings, matches group_size=2.
            _route("2026-01-01 00:00:00", rid=1, pid=100, prompt_tokens=50),
            _pop("2026-01-01 00:00:01", rid=1, pid=100, prompt_tokens=50, response_tokens=10),
            _route("2026-01-01 00:00:00", rid=2, pid=100, prompt_tokens=50),
            _pop("2026-01-01 00:00:01", rid=2, pid=100, prompt_tokens=50, response_tokens=20),
            # prompt_id=200: a single sibling, a validation-shaped group that
            # does not match group_size=2 and must be dropped.
            _route("2026-01-01 00:00:00", rid=3, pid=200, prompt_tokens=90),
            _pop("2026-01-01 00:00:01", rid=3, pid=200, prompt_tokens=90, response_tokens=5),
        ]
        (log_dir / "route_trace.log").write_text("\n".join(lines) + "\n")

        out = extract_agentic_workload_trace(log_dir, tmp_path / "trace.jsonl", group_size=2)
        [group] = read_agentic_trace(out)
        assert group.prompt_len == 50
        assert {t.first_gen_len for t in group.trajectories} == {10, 20}

    def test_a_turn_boundary_crossing_the_context_limit_floors_and_absorbs(self, tmp_path):
        """A later route's prompt_tokens can come back *smaller* than the prior
        pop's total once the engine truncates context near its length limit.
        The naive gap would be negative; `tool_tokens` floors at 0, and the
        deficit is paid for by shrinking the most recent prior turn's
        generation (here, since the deficit occurs at the very first
        boundary, `first_gen_len` -- the only thing built so far) rather than
        silently discarded, so the reconstructed total still lands exactly on
        the next real observed prompt_tokens (55)."""
        log_dir = tmp_path / "log"
        log_dir.mkdir()
        lines = [
            _route("2026-01-01 00:00:00", rid=1, pid=100, prompt_tokens=50),
            _pop("2026-01-01 00:00:01", rid=1, pid=100, prompt_tokens=50, response_tokens=10),
            # Honest next prompt would be 60 (50+10); the engine truncated it to 55,
            # a deficit of 5.
            _route("2026-01-01 00:00:02", rid=1, pid=100, prompt_tokens=55),
            _pop("2026-01-01 00:00:03", rid=1, pid=100, prompt_tokens=55, response_tokens=7),
        ]
        (log_dir / "route_trace.log").write_text("\n".join(lines) + "\n")

        out = extract_agentic_workload_trace(log_dir, tmp_path / "trace.jsonl", group_size=1)
        [group] = read_agentic_trace(out)
        [traj] = group.trajectories
        # first_gen_len absorbed the 5-token deficit: 10 - 5 = 5.
        assert traj.first_gen_len == 5
        assert traj.turns[0].tool_tokens == 0
        assert traj.turns[0].next_gen_len == 7
        # The reconstructed total at this checkpoint matches the real observed
        # prompt_tokens (55) exactly: prompt(50) + first_gen_len(5) + tool_tokens(0).
        assert group.prompt_len + traj.first_gen_len + traj.turns[0].tool_tokens == 55

    def test_a_deficit_is_absorbed_from_the_most_recent_prior_turn_first(self, tmp_path):
        """With turns already built, the deficit comes out of the most recent
        turn's `next_gen_len` before touching `first_gen_len`, so a
        truncation late in a trajectory does not retroactively shrink its
        opening turn."""
        log_dir = tmp_path / "log"
        log_dir.mkdir()
        lines = [
            _route("2026-01-01 00:00:00", rid=1, pid=100, prompt_tokens=50),
            _pop("2026-01-01 00:00:01", rid=1, pid=100, prompt_tokens=50, response_tokens=10),
            _route("2026-01-01 00:00:02", rid=1, pid=100, prompt_tokens=60),
            _pop("2026-01-01 00:00:03", rid=1, pid=100, prompt_tokens=60, response_tokens=20),
            # Honest next prompt would be 80 (60+20); truncated to 70, a
            # deficit of 10 -- comes out of turns[0].next_gen_len (20), not
            # first_gen_len (10).
            _route("2026-01-01 00:00:04", rid=1, pid=100, prompt_tokens=70),
            _pop("2026-01-01 00:00:05", rid=1, pid=100, prompt_tokens=70, response_tokens=4),
        ]
        (log_dir / "route_trace.log").write_text("\n".join(lines) + "\n")

        out = extract_agentic_workload_trace(log_dir, tmp_path / "trace.jsonl", group_size=1)
        [group] = read_agentic_trace(out)
        [traj] = group.trajectories
        assert traj.first_gen_len == 10  # untouched
        assert traj.turns[0].next_gen_len == 10  # 20 - 10 deficit
        assert traj.turns[1].tool_tokens == 0
        assert traj.turns[1].next_gen_len == 4
        # Reconstructed total (prompt + first_gen_len + every turn's
        # tool_tokens and next_gen_len) lands exactly on the real final
        # checkpoint: the last route's prompt_tokens (70) plus the trajectory's
        # own last generation (4) == 50+10+0+10+0+4 == 74.
        total = group.prompt_len + traj.first_gen_len
        for turn in traj.turns:
            total += turn.tool_tokens + turn.next_gen_len
        assert total == 74

    def test_a_forked_route_and_its_pop_are_discarded_not_spliced_in(self, tmp_path):
        """SMG can fork a trajectory on a reasoning-replay miss: two routes
        race for the same turn, both complete, and `thinking_template=
        longest_traj` keeps one logically -- but route_trace.log still has
        both route/pop pairs under the same request_id. Pattern reproduced
        from a real trajectory (rid=72) in the run this extractor was
        rewritten against: the second route (2622) and its pop (2622, 71)
        must both be discarded, not treated as a genuine next turn."""
        log_dir = tmp_path / "log"
        log_dir.mkdir()
        lines = [
            _route("2026-01-01 00:00:00", rid=1, pid=100, prompt_tokens=1849),
            _pop("2026-01-01 00:00:01", rid=1, pid=100, prompt_tokens=1849, response_tokens=204),
            # Two routes race for turn 2; only the first (2406) is accepted.
            _route("2026-01-01 00:00:02", rid=1, pid=100, prompt_tokens=2406),
            _route("2026-01-01 00:00:02", rid=1, pid=100, prompt_tokens=2622),
            # Both branches complete. The accepted pop (2406) matches the
            # accepted route exactly; the forked pop (2622) does not match
            # anything pending and must be discarded.
            _pop("2026-01-01 00:00:03", rid=1, pid=100, prompt_tokens=2406, response_tokens=86),
            _pop("2026-01-01 00:00:03", rid=1, pid=100, prompt_tokens=2622, response_tokens=71),
            _route("2026-01-01 00:00:04", rid=1, pid=100, prompt_tokens=2492),
            _pop("2026-01-01 00:00:05", rid=1, pid=100, prompt_tokens=2492, response_tokens=10),
        ]
        (log_dir / "route_trace.log").write_text("\n".join(lines) + "\n")

        out = extract_agentic_workload_trace(log_dir, tmp_path / "trace.jsonl", group_size=1)
        [group] = read_agentic_trace(out)
        [traj] = group.trajectories
        assert traj.first_gen_len == 204
        # Exactly two turns: the forked (2622, 71) pair contributes nothing.
        assert len(traj.turns) == 2
        assert traj.turns[0].tool_tokens == 2406 - (1849 + 204)  # == 353
        assert traj.turns[0].next_gen_len == 86
        assert traj.turns[1].tool_tokens == 2492 - (2406 + 86)  # == 0
        assert traj.turns[1].next_gen_len == 10
        # The forked pop's 71 response tokens never enter the reconstruction.
        total = group.prompt_len + traj.first_gen_len
        for turn in traj.turns:
            total += turn.tool_tokens + turn.next_gen_len
        assert total == 2492 + 10

    def test_a_non_completed_pop_is_not_a_turn_boundary(self, tmp_path):
        """Mirrors extract_workload_trace's own filter: an engine-level
        interruption (not status="completed") must not be read as a tool-call
        turn boundary."""
        log_dir = tmp_path / "log"
        log_dir.mkdir()
        lines = [
            _route("2026-01-01 00:00:00", rid=1, pid=100, prompt_tokens=50),
            _pop("2026-01-01 00:00:01", rid=1, pid=100, prompt_tokens=50, response_tokens=3, status="interrupted"),
            _route("2026-01-01 00:00:02", rid=1, pid=100, prompt_tokens=50),
            _pop("2026-01-01 00:00:03", rid=1, pid=100, prompt_tokens=50, response_tokens=10),
        ]
        (log_dir / "route_trace.log").write_text("\n".join(lines) + "\n")

        out = extract_agentic_workload_trace(log_dir, tmp_path / "trace.jsonl", group_size=1)
        [group] = read_agentic_trace(out)
        [traj] = group.trajectories
        assert traj.first_gen_len == 10
        assert traj.turns == ()

    def test_a_missing_route_trace_raises(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(ValueError, match="No route trace"):
            extract_agentic_workload_trace(empty, tmp_path / "trace.jsonl", group_size=1)

    def test_no_matching_group_size_raises(self, tmp_path):
        log_dir = tmp_path / "log"
        log_dir.mkdir()
        lines = [
            _route("2026-01-01 00:00:00", rid=1, pid=100, prompt_tokens=50),
            _pop("2026-01-01 00:00:01", rid=1, pid=100, prompt_tokens=50, response_tokens=10),
        ]
        (log_dir / "route_trace.log").write_text("\n".join(lines) + "\n")
        with pytest.raises(ValueError, match="no agentic group could be built"):
            extract_agentic_workload_trace(log_dir, tmp_path / "trace.jsonl", group_size=2)


class TestConvertWritesAgenticTurns:
    """`include_agentic_turns` writes the park/resume pairs the timeline plot reads."""

    def _log_with_route_trace(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        stamp = _ORIGIN.strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            _route(stamp, rid=1, pid=100, prompt_tokens=50),
            _pop(stamp, rid=1, pid=100, prompt_tokens=50, response_tokens=10),
            _route(stamp, rid=1, pid=100, prompt_tokens=65),
            _pop(stamp, rid=1, pid=100, prompt_tokens=65, response_tokens=8),
        ]
        (log_dir / "route_trace.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return log_dir

    def test_one_park_and_one_resume_per_tool_wait(self, tmp_path):
        log_dir = self._log_with_route_trace(tmp_path)
        summary, store = _convert(tmp_path, log_dir, include_agentic_turns=True)
        assert summary.n_agentic_turn_events == 2
        rows = list(store.iter("request"))
        assert sorted(row["event"] for row in rows) == ["park", "resume"]
        assert {row["rid"] for row in rows} == {1}
        assert {row["group_id"] for row in rows} == {100}
        # The route trace is stamped in UTC like the stats sinks, so a turn at the
        # run's first stats sample rebases to zero rather than shifting by the
        # host's local offset.
        assert all(0.0 <= row["t"] < 5.0 for row in rows)

    def test_off_by_default(self, tmp_path):
        log_dir = self._log_with_route_trace(tmp_path)
        summary, store = _convert(tmp_path, log_dir)
        assert summary.n_agentic_turn_events == 0
        assert list(store.iter("request")) == []

    def test_agent_rows_count_the_trajectories_in_a_tool_call(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)

        def at(seconds):
            return (_ORIGIN + timedelta(seconds=seconds)).strftime("%Y-%m-%d %H:%M:%S")

        lines = [
            _route(at(0), rid=1, pid=100, prompt_tokens=50),
            _route(at(0), rid=2, pid=100, prompt_tokens=50),
            _pop(at(5), rid=1, pid=100, prompt_tokens=50, response_tokens=10),
            _pop(at(8), rid=2, pid=100, prompt_tokens=50, response_tokens=10),
            _route(at(12), rid=2, pid=100, prompt_tokens=65),
            _pop(at(14), rid=2, pid=100, prompt_tokens=65, response_tokens=8),
            _route(at(15), rid=1, pid=100, prompt_tokens=65),
            _pop(at(20), rid=1, pid=100, prompt_tokens=65, response_tokens=8),
        ]
        (log_dir / "route_trace.log").write_text("\n".join(lines) + "\n")
        _, store = _convert(tmp_path, log_dir, include_agentic_turns=True)
        rows = sorted(store.iter("agent"), key=lambda r: r["t"])
        in_tool = sum(a["n_in_tool"] * (b["t"] - a["t"]) for a, b in zip(rows, rows[1:]))
        assert in_tool == pytest.approx(10.0 + 4.0)
        # Pin the full returns sequence: parks at t=5,8 give returns=0,0;
        # resumes at t=12,15 increment returns to 1,2.
        assert [r["returns"] for r in rows] == [0, 0, 1, 2]
        assert rows[-1]["returns"] == 2 and rows[-1]["n_in_tool"] == 0
        # All four null fields must remain None on a converted run (not present
        # in the PSRL log, only in simulated runs).
        assert all(
            r["n_held"] is None
            and r["n_sessions"] is None
            and r["continues"] is None
            and r["hangs"] is None
            for r in rows
        )


class TestPsrlPlotCLIWritesAManifest:
    def test_the_bundle_manifest_names_the_source_and_the_raw_log_dir(self, tmp_path, monkeypatch):
        log_dir = _build_log_dir(tmp_path)
        output_dir = tmp_path / "bundle"
        monkeypatch.setattr(sys, "argv", ["srl-psrl-plot", str(log_dir), "--output-dir", str(output_dir)])
        psrl_plot.main()
        manifest = read_manifest(output_dir)
        assert manifest["source"] == "psrl"
        assert manifest["origin"] == str(log_dir)
