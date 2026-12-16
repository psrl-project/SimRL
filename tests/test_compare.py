"""`srl-compare` summarises a run's occupancy, time-weighted."""

from __future__ import annotations

import pytest

from srl.cli.compare import Series
from srl.telemetry.offline import OfflineWindow, offline_timeline, overlap_s
from srl.telemetry.store import JsonlStore


def _store(tmp_path, colocated: bool):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    for t, running in ((0.0, 2), (4.0, 0), (10.0, 1), (12.0, 1)):
        store.write("instance/0", t=t, instance_id=0, num_running_reqs=running, num_waiting_reqs=0,
                    kv_cache_usage=0.5)
    if colocated:
        store.write(
            "lifecycle", t=4.0, resource="rollout:0", role="rollout", instance_id=0, state="sleeping",
        )
        store.write(
            "lifecycle", t=10.0, resource="rollout:0", role="rollout", instance_id=0, state="awake",
        )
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


def test_busy_averages_exclude_offline_seconds(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    for t, running, usage in (
        (0.0, 1, 0.5),
        (2.0, 4, 1.0),
        (4.0, 4, 1.0),
        (6.0, 4, 1.0),
        (8.0, 0, 0.0),
        (10.0, 2, 0.5),
        (12.0, 2, 0.5),
    ):
        store.write("instance/0", t=t, instance_id=0, num_running_reqs=running, num_waiting_reqs=0,
                    kv_cache_usage=usage)
    store.write(
        "lifecycle", t=3.0, resource="rollout:0", role="rollout", instance_id=0, state="sleeping",
    )
    store.write(
        "lifecycle", t=5.0, resource="rollout:0", role="rollout", instance_id=0, state="awake",
    )
    store.close()

    series = Series.from_store(JsonlStore(tmp_path / "logs"), "sim")
    # The offline [3, 5) covers a running-4 stretch, so neither integral may include it.
    assert series.mean_running_busy == 2.75
    assert series.mean_kv_busy == 0.75
    assert series.idle_fraction == 0.2
    assert series.offline_fraction == pytest.approx(1 / 6)


def test_offline_seconds_are_counted_once_per_instance(tmp_path):
    """The offline measure is instance-seconds, like idle and busy. A fleet-wide sum charged
    the same interval once per instance again, double counting it."""
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    for iid in (0, 1):
        for t in (0.0, 10.0):
            store.write(
                f"instance/{iid}", t=t, instance_id=iid, num_running_reqs=1, num_waiting_reqs=0,
                kv_cache_usage=0.5,
            )
        store.write(
            "lifecycle", t=4.0, resource=f"rollout:{iid}", role="rollout", instance_id=iid,
            state="sleeping",
        )
        store.write(
            "lifecycle", t=6.0, resource=f"rollout:{iid}", role="rollout", instance_id=iid,
            state="awake",
        )
    store.close()

    series = Series.from_store(JsonlStore(tmp_path / "logs"), "sim")
    # 2 instances x 2 offline seconds out of 2 instances x 10 seconds.
    assert series.offline_fraction == pytest.approx(0.2)


def _per_window_sum(t0, t1, windows):
    """The definition `overlap_s` must match, written independently of the timeline."""
    return sum(max(0.0, min(t1, w.end) - max(t0, w.start)) for w in windows)


def test_timeline_before_agrees_with_overlap_s():
    windows = [
        OfflineWindow(1, 0.5, 2.0),
        OfflineWindow(2, 3.0, 4.5),
        OfflineWindow(3, 4.0, 5.0),
    ]
    timeline = offline_timeline(windows)
    intervals = [
        (0.0, 0.0),
        (0.0, 0.5),
        (0.0, 6.0),
        (0.5, 2.0),
        (2.0, 3.0),
        (1.0, 4.2),
        (3.0, 5.0),
        (5.0, 5.0),
        (-1.0, 10.0),
    ]
    for t0, t1 in intervals:
        expected = _per_window_sum(t0, t1, windows)
        actual = timeline.before(t1) - timeline.before(t0)
        assert actual == pytest.approx(expected, abs=1e-12), (
            f"Timeline disagrees with the per-window sum on {t0!r}..{t1!r}."
        )
        assert overlap_s(t0, t1, windows) == pytest.approx(expected, abs=1e-12), (
            f"overlap_s disagrees with the per-window sum on {t0!r}..{t1!r}."
        )

    empty = offline_timeline([])
    assert empty.before(123.0) == 0.0
    assert empty.before(-5.0) == 0.0
    assert overlap_s(0.0, 10.0, []) == 0.0
