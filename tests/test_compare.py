"""`srl-compare` summarises a run's occupancy, time-weighted."""

from __future__ import annotations

import pytest

from srl.cli.compare import Series
from srl.telemetry.store import JsonlStore


def _store(tmp_path, colocated: bool):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    for t, running in ((0.0, 2), (4.0, 0), (10.0, 1), (12.0, 1)):
        store.write("instance/0", t=t, instance_id=0, num_running_reqs=running, num_waiting_reqs=0,
                    kv_cache_usage=0.5)
    if colocated:
        store.write("offline", t=10.0, start=4.0, end=10.0, version=1, rollout_to_train_time=0.0,
                    train_to_rollout_time=0.0, n_interrupted=2, reprefill_tokens=10)
    store.close()
    return JsonlStore(tmp_path / "logs")


def test_offline_time_is_neither_idle_nor_busy(tmp_path):
    series = Series.from_store(_store(tmp_path, colocated=True), "sim")
    assert series.idle_fraction == 0.0
    assert series.offline_fraction == pytest.approx(0.5)


def test_without_offline_the_same_gap_is_idle(tmp_path):
    series = Series.from_store(_store(tmp_path, colocated=False), "sim")
    assert series.idle_fraction == pytest.approx(0.5)
    assert series.offline_fraction == 0.0
