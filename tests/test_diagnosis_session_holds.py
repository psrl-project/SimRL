"""`session_holds` and `instance_series` read the request and instance streams directly."""

from __future__ import annotations

from pathlib import Path

import pytest

from srl.diagnosis.readers.base import ReaderContext, build_reader
from srl.telemetry.store import JsonlStore


def _ctx(store: JsonlStore) -> ReaderContext:
    return ReaderContext(store=store, pricer=None, tp_by_instance={}, staleness_horizon=0, cfg=None)


def test_hold_episodes_count_moves_and_overlap(tmp_path: Path) -> None:
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    rows = [
        {"t": 10.0, "event": "hold", "rid": 1, "instance_id": 0},
        {"t": 12.0, "event": "hold", "rid": 2, "instance_id": 0},
        {"t": 14.0, "event": "resume", "rid": 2, "instance_id": 0},
        {"t": 15.0, "event": "resume", "rid": 1, "instance_id": 1},
    ]
    for row in rows:
        store.write("request", **row)

    out = build_reader("session_holds").read(_ctx(store))["session_holds"]

    assert out["episodes"] == 2
    assert out["sessions_held"] == 2
    assert out["peak_concurrent_held"] == 2
    assert out["held_session_seconds"] == pytest.approx(7.0)
    assert out["released_on_another_instance"] == {"episodes": 1, "share": 0.5}
    assert out["unreleased_at_end"] == 0
    assert out["held_seconds_by_origin_instance"] == {0: pytest.approx(7.0)}


def test_a_hold_still_open_at_the_end_is_not_an_episode(tmp_path: Path) -> None:
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    store.write("request", t=1.0, event="hold", rid=7, instance_id=0)
    store.write("request", t=2.0, event="hold", rid=8, instance_id=0)
    store.write("request", t=3.0, event="resume", rid=8, instance_id=0)

    out = build_reader("session_holds").read(_ctx(store))["session_holds"]

    assert out["episodes"] == 1
    assert out["unreleased_at_end"] == 1


def test_instance_series_reports_occupancy_and_saturation(tmp_path: Path) -> None:
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    for t, running, waiting, kv in ((0.0, 1, 0, 0.2), (1.0, 4, 2, 0.95), (2.0, 2, 0, 0.5)):
        store.write(
            "instance/0",
            t=t,
            instance_id=0,
            tp=1,
            num_running_reqs=running,
            num_waiting_reqs=waiting,
            kv_cache_usage=kv,
            num_preemptions=0,
        )

    out = build_reader("instance_series").read(_ctx(store))["instance_series"]["0"]

    assert out["span"] == [0.0, 2.0]
    assert out["running_max"] == 4
    assert out["waiting_max"] == 2
    assert out["share_of_time_kv_at_least_0_9"] == pytest.approx(1 / 3)
    assert len(out["points"]) == build_reader("instance_series").samples
    assert out["points"][0]["running"] == 1
    assert out["points"][-1]["running"] == 2
