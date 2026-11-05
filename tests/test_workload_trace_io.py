"""The JSONL envelope shared by both trace formats."""

from __future__ import annotations

import json

from srl.workload.trace_io import iter_trace_records, write_jsonl_trace


def test_round_trip_writes_the_header_first_and_skips_it_on_read(tmp_path):
    path = write_jsonl_trace(
        tmp_path / "trace.jsonl",
        {"n_groups": 2, "note": "x"},
        [{"group_id": 0}, {"group_id": 1}],
    )
    lines = path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0]) == {"_meta": True, "n_groups": 2, "note": "x"}
    assert list(iter_trace_records(path)) == [{"group_id": 0}, {"group_id": 1}]


def test_iter_skips_blank_lines(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text('{"_meta": true}\n\n{"group_id": 0}\n', encoding="utf-8")
    assert list(iter_trace_records(path)) == [{"group_id": 0}]
