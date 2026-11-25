"""Training-step windows are cut from the train stream's own publish times, nothing else."""

import pytest

from srl.telemetry.brief.windows import TrainWindow, training_windows
from srl.telemetry.store import JsonlStore

pytestmark = pytest.mark.core


def _store(tmp_path, rows):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    for row in rows:
        store.write("train", **row)
    store.close()
    return JsonlStore(tmp_path / "logs")


def test_the_first_window_starts_at_zero_and_each_window_ends_at_its_own_publish(tmp_path):
    store = _store(
        tmp_path,
        [
            {"t": 10.0, "start": 2.0, "end": 10.0, "version": 1},
            {"t": 25.0, "start": 18.0, "end": 25.0, "version": 2},
        ],
    )
    windows = training_windows(store)
    assert windows == [
        TrainWindow(version=1, t0=0.0, t1=10.0, duration_s=10.0, wait_s=2.0, active_s=8.0),
        TrainWindow(version=2, t0=10.0, t1=25.0, duration_s=15.0, wait_s=8.0, active_s=7.0),
    ]


def test_training_rows_out_of_order_are_sorted_by_end_first(tmp_path):
    store = _store(
        tmp_path,
        [
            {"t": 25.0, "start": 18.0, "end": 25.0, "version": 2},
            {"t": 10.0, "start": 2.0, "end": 10.0, "version": 1},
        ],
    )
    assert [w.version for w in training_windows(store)] == [1, 2]


def test_no_train_stream_is_no_windows(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    store.close()
    assert training_windows(JsonlStore(tmp_path / "logs")) == []


def test_a_window_whose_training_started_before_the_previous_publish_still_has_a_nonnegative_wait(tmp_path):
    # Guards the subtraction `start - t0`: if a row's own `start` ever precedes the previous
    # window's `t1` (clock noise, not expected in a real run), wait_s must clamp to 0, not go negative.
    store = _store(
        tmp_path,
        [
            {"t": 10.0, "start": 2.0, "end": 10.0, "version": 1},
            {"t": 12.0, "start": 9.0, "end": 12.0, "version": 2},
        ],
    )
    windows = training_windows(store)
    assert windows[1].wait_s == 0.0
    assert windows[1].active_s == 3.0
