"""Tests that a verl separate_async run's telemetry directory converts into
simulator-shaped telemetry streams and a workload trace."""

from __future__ import annotations

import json
import sys

import pytest

import srl.cli.verl_plot as verl_plot
from srl.telemetry.manifest import read_manifest
from srl.telemetry.store import JsonlStore
from srl.telemetry.verl_log import convert_verl_logs, extract_workload_trace
from srl.workload.trace import read_group_trace

_N_SAMPLES = 50


def _write_stats(path, busy: bool) -> None:
    with path.open("w", encoding="utf-8") as f:
        for i in range(_N_SAMPLES):
            f.write(
                json.dumps(
                    {
                        "ts": 1000.0 + i,
                        "num_running_reqs": (i % 16) if busy else 0,
                        "num_waiting_reqs": 0,
                        "kv_cache_usage": (i % 16) / 16.0 if busy else 0.0,
                    }
                )
                + "\n"
            )


def _write_requests(path, start_id: int, n: int) -> None:
    with path.open("w", encoding="utf-8") as f:
        for i in range(n):
            f.write(
                json.dumps(
                    {
                        "request_id": f"req-{start_id + i:04d}",
                        "prompt_tokens": 100,
                        "response_tokens": 200 + i,
                        "stop_reason": "stop",
                        "num_preempted": 0,
                        "ts": 1000.0 + i,
                    }
                )
                + "\n"
            )


def _build_log_dir(tmp_path):
    log_dir = tmp_path / "verl_telemetry"
    log_dir.mkdir()
    _write_stats(log_dir / "stats_r0.jsonl", busy=True)
    _write_stats(log_dir / "stats_r1.jsonl", busy=True)
    _write_requests(log_dir / "request_trace_pid111.jsonl", start_id=0, n=8)
    _write_requests(log_dir / "request_trace_pid222.jsonl", start_id=8, n=8)
    return log_dir


def _convert(tmp_path, log_dir, **kwargs):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    summary = convert_verl_logs(log_dir, store, **kwargs)
    store.close()
    return summary, JsonlStore(tmp_path / "logs")


def _write_train_metrics(path, steps: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in steps:
            f.write(json.dumps(row) + "\n")


class TestInstanceStreams:
    def test_all_replicas_are_converted(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        summary, _ = _convert(tmp_path, log_dir)
        assert summary.instance_ids == [0, 1]
        assert summary.n_instance_rows == 2 * _N_SAMPLES

    def test_instance_time_starts_at_zero(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        _, store = _convert(tmp_path, log_dir)
        assert next(iter(store.iter("instance/0")))["t"] == pytest.approx(0.0)

    def test_the_field_names_are_the_ones_the_plotter_reads(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        _, store = _convert(tmp_path, log_dir)
        row = next(iter(store.iter("instance/0")))
        assert {"t", "instance_id", "num_running_reqs", "num_waiting_reqs", "kv_cache_usage"} <= set(row)


class TestRequestCounting:
    def test_requests_across_processes_are_summed(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        summary, _ = _convert(tmp_path, log_dir)
        assert summary.n_request_rows == 16


class TestTrainStream:
    def test_absent_train_metrics_writes_nothing(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        summary, store = _convert(tmp_path, log_dir)
        assert summary.n_train_rows == 0
        assert list(store.iter("train")) == []

    def test_train_metrics_map_onto_the_three_phase_breakdown(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        _write_train_metrics(
            log_dir / "train_metrics.jsonl",
            [
                {
                    "step": 1,
                    "ts": 1100.0,
                    "timing_s/gen": 60.0,
                    "timing_s/old_log_prob": 5.0,
                    "timing_s/adv": 0.1,
                    "timing_s/update_actor": 20.0,
                    "timing_s/update_weights": 1.0,
                },
                {
                    "step": 2,
                    "ts": 1200.0,
                    "timing_s/gen": 55.0,
                    "timing_s/old_log_prob": 6.0,
                    "timing_s/adv": 0.1,
                    "timing_s/update_actor": 22.0,
                    "timing_s/update_weights": 1.5,
                },
            ],
        )

        summary, store = _convert(tmp_path, log_dir)

        assert summary.n_train_rows == 2
        rows = sorted(store.iter("train"), key=lambda r: r["start"])
        first, second = rows
        # Origin is 1000.0, the earliest stats_r*.jsonl sample.
        assert first["end"] == pytest.approx(100.0)
        assert first["recompute_time"] == pytest.approx(5.0)
        assert first["train_time"] == pytest.approx(20.0)
        assert first["sync_time"] == pytest.approx(1.0)
        assert first["start"] == pytest.approx(100.0 - (5.0 + 20.0 + 1.0))
        assert first["version"] == 1
        assert second["version"] == 2

    def test_timing_s_gen_is_excluded_from_the_block(self, tmp_path):
        """`gen` is rollout time, not training: including it would make the
        train block overlap the instance stream's own busy period instead of
        sitting after it."""
        log_dir = _build_log_dir(tmp_path)
        _write_train_metrics(
            log_dir / "train_metrics.jsonl",
            [
                {
                    "step": 1,
                    "ts": 1100.0,
                    "timing_s/gen": 1000.0,
                    "timing_s/old_log_prob": 5.0,
                    "timing_s/update_actor": 20.0,
                    "timing_s/update_weights": 1.0,
                }
            ],
        )

        _, store = _convert(tmp_path, log_dir)

        [row] = list(store.iter("train"))
        assert row["end"] - row["start"] == pytest.approx(26.0)


class TestBadInput:
    def test_a_missing_directory_raises(self, tmp_path):
        with pytest.raises(ValueError, match="No verl telemetry directory"):
            _convert(tmp_path, tmp_path / "nope")

    def test_a_directory_without_stats_raises(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(ValueError, match="No stats files matching"):
            _convert(tmp_path, empty)


class TestWorkloadTraceExtraction:
    def test_groups_are_chunked_by_group_size(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        out = tmp_path / "trace.jsonl"
        extract_workload_trace(log_dir, out, group_size=4)
        groups = read_group_trace(out)
        assert len(groups) == 4
        assert len(groups[0].output_lens) == 4

    def test_prompt_tokens_grouping_keeps_length_buckets_together(self, tmp_path):
        log_dir = tmp_path / "prompt_grouping"
        log_dir.mkdir()
        rows = []
        for i in range(8):
            rows.append(
                {"request_id": f"b-{7 - i}", "prompt_tokens": 100, "response_tokens": 1000 + i,
                 "ts": 100.0 + i}
            )
        for i in range(4):
            rows.append(
                {"request_id": f"a-{3 - i}", "prompt_tokens": 200, "response_tokens": 2000 + i,
                 "ts": 200.0 + i}
            )
        with (log_dir / "request_trace_pid1.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

        out = tmp_path / "trace.jsonl"
        extract_workload_trace(log_dir, out, group_size=4, grouping="prompt_tokens")
        groups = read_group_trace(out)
        assert sorted(group.prompt_len for group in groups) == [100, 100, 200]
        assert sorted(group.output_lens for group in groups) == [
            (1000, 1001, 1002, 1003),
            (1004, 1005, 1006, 1007),
            (2000, 2001, 2002, 2003),
        ]

    def test_uid_grouping_uses_the_prompt_identity(self, tmp_path):
        log_dir = tmp_path / "uid_grouping"
        log_dir.mkdir()
        rows = [
            {"request_id": "r1", "prompt_uid": "p1", "prompt_tokens": 100, "response_tokens": 11, "ts": 1.0},
            {"request_id": "r2", "prompt_uid": "p1", "prompt_tokens": 100, "response_tokens": 12, "ts": 2.0},
            {"request_id": "r3", "prompt_uid": "p2", "prompt_tokens": 100, "response_tokens": 21, "ts": 3.0},
            {"request_id": "r4", "prompt_uid": "p2", "prompt_tokens": 100, "response_tokens": 22, "ts": 4.0},
        ]
        with (log_dir / "request_trace_pid1.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

        out = tmp_path / "trace.jsonl"
        extract_workload_trace(log_dir, out, group_size=2, grouping="uid")
        groups = read_group_trace(out)
        assert [group.output_lens for group in groups] == [(11, 12), (21, 22)]

    def test_uid_grouping_without_uid_raises(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        with pytest.raises(ValueError, match="needs a prompt_uid"):
            extract_workload_trace(log_dir, tmp_path / "trace.jsonl", group_size=4, grouping="uid")

    def test_uid_admission_orders_groups_by_earliest_attempt_begin(self, tmp_path):
        log_dir = tmp_path / "uid_admission"
        log_dir.mkdir()
        # p2 completes first (lower ts) but was admitted second (higher attempt begin ts):
        # uid_admission must order by admission, uid must order by completion.
        rows = [
            {"request_id": "r1", "prompt_uid": "p1", "prompt_tokens": 100, "response_tokens": 11, "ts": 10.0},
            {"request_id": "r2", "prompt_uid": "p1", "prompt_tokens": 100, "response_tokens": 12, "ts": 11.0},
            {"request_id": "r3", "prompt_uid": "p2", "prompt_tokens": 100, "response_tokens": 21, "ts": 1.0},
            {"request_id": "r4", "prompt_uid": "p2", "prompt_tokens": 100, "response_tokens": 22, "ts": 2.0},
        ]
        with (log_dir / "request_trace_pid1.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        attempts = [
            {"event": "begin", "request_id": "r1", "prompt_uid": "p1", "attempt": 0, "ts": 0.1},
            {"event": "begin", "request_id": "r2", "prompt_uid": "p1", "attempt": 0, "ts": 0.2},
            {"event": "begin", "request_id": "r3", "prompt_uid": "p2", "attempt": 0, "ts": 0.5},
            {"event": "begin", "request_id": "r4", "prompt_uid": "p2", "attempt": 0, "ts": 0.6},
        ]
        with (log_dir / "attempt_trace_pid1.jsonl").open("w", encoding="utf-8") as f:
            for row in attempts:
                f.write(json.dumps(row) + "\n")

        out = tmp_path / "trace.jsonl"
        extract_workload_trace(log_dir, out, group_size=2, grouping="uid_admission")
        groups = read_group_trace(out)
        assert [group.output_lens for group in groups] == [(11, 12), (21, 22)]

        out_completion = tmp_path / "trace_completion.jsonl"
        extract_workload_trace(log_dir, out_completion, group_size=2, grouping="uid")
        groups_completion = read_group_trace(out_completion)
        assert [group.output_lens for group in groups_completion] == [(21, 22), (11, 12)]

    def test_uid_admission_without_attempt_trace_raises(self, tmp_path):
        log_dir = tmp_path / "uid_admission_missing"
        log_dir.mkdir()
        rows = [
            {"request_id": "r1", "prompt_uid": "p1", "prompt_tokens": 100, "response_tokens": 11, "ts": 1.0},
            {"request_id": "r2", "prompt_uid": "p1", "prompt_tokens": 100, "response_tokens": 12, "ts": 2.0},
        ]
        with (log_dir / "request_trace_pid1.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

        with pytest.raises(ValueError, match="No attempt trace files"):
            extract_workload_trace(log_dir, tmp_path / "trace.jsonl", group_size=2, grouping="uid_admission")

    def test_uid_admission_with_unmatched_uid_raises(self, tmp_path):
        log_dir = tmp_path / "uid_admission_unmatched"
        log_dir.mkdir()
        rows = [
            {"request_id": "r1", "prompt_uid": "p1", "prompt_tokens": 100, "response_tokens": 11, "ts": 1.0},
            {"request_id": "r2", "prompt_uid": "p1", "prompt_tokens": 100, "response_tokens": 12, "ts": 2.0},
        ]
        with (log_dir / "request_trace_pid1.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        # Attempt trace exists but never mentions p1's requests.
        with (log_dir / "attempt_trace_pid1.jsonl").open("w", encoding="utf-8") as f:
            f.write(json.dumps(
                {"event": "begin", "request_id": "other", "prompt_uid": "p2", "attempt": 0, "ts": 0.1}
            ) + "\n")

        with pytest.raises(ValueError, match="no attempt-0 begin event"):
            extract_workload_trace(log_dir, tmp_path / "trace.jsonl", group_size=2, grouping="uid_admission")

    def test_a_count_not_divisible_by_group_size_drops_the_trailing_stragglers(self, tmp_path):
        log_dir = _build_log_dir(tmp_path)
        out = tmp_path / "trace.jsonl"
        extract_workload_trace(log_dir, out, group_size=5)
        groups = read_group_trace(out)
        assert len(groups) == 3
        assert all(len(group.output_lens) == 5 for group in groups)

    def test_no_completed_requests_raises(self, tmp_path):
        log_dir = tmp_path / "empty_trace"
        log_dir.mkdir()
        (log_dir / "stats_r0.jsonl").write_text(
            '{"ts": 0, "num_running_reqs": 0, "num_waiting_reqs": 0, "kv_cache_usage": 0.0}\n'
        )
        (log_dir / "request_trace_pid1.jsonl").write_text("")
        with pytest.raises(ValueError, match="No completed requests"):
            extract_workload_trace(log_dir, tmp_path / "trace.jsonl", group_size=4)

    def test_missing_trace_files_raise(self, tmp_path):
        log_dir = tmp_path / "no_trace"
        log_dir.mkdir()
        (log_dir / "stats_r0.jsonl").write_text(
            '{"ts": 0, "num_running_reqs": 0, "num_waiting_reqs": 0, "kv_cache_usage": 0.0}\n'
        )
        with pytest.raises(ValueError, match="No request trace files"):
            extract_workload_trace(log_dir, tmp_path / "trace.jsonl", group_size=4)


class TestVerlPlotCLIWritesAManifest:
    def test_the_bundle_manifest_names_the_source_and_the_raw_log_dir(self, tmp_path, monkeypatch):
        log_dir = _build_log_dir(tmp_path)
        output_dir = tmp_path / "bundle"
        monkeypatch.setattr(sys, "argv", ["srl-verl-plot", str(log_dir), "--output-dir", str(output_dir)])
        verl_plot.main()
        manifest = read_manifest(output_dir)
        assert manifest["source"] == "verl"
        assert manifest["origin"] == str(log_dir)
