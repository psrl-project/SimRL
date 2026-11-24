"""The training brief section expresses one window's train row as fixed sub-phases."""

import pytest

from srl.telemetry.brief.sections.training import Training
from srl.telemetry.brief.windows import training_windows
from srl.telemetry.store import JsonlStore

pytestmark = pytest.mark.core


def _store(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    # recompute_time + train_time + sync_time must sum to exactly end - start (5.5 == 20.0 - 14.5).
    # sync_time is deliberately under 1.0s (the default min_segment_s), so this section's own
    # exemption from merging short segments has something to merge away if it were ever reverted.
    store.write("train", t=20.0, start=14.5, end=20.0, version=1, train_time=3.0, recompute_time=2.0,
                sync_time=0.5, total_tokens=4000, n_reqs=8)
    store.close()
    return JsonlStore(tmp_path / "logs")


def _colocated_store(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    # The handovers are inside the train row's own extent (7.0 == 20.0 - 13.0) but not inside its
    # recompute, train and sync fields, which sum to 5.5. Only the `offline` row carries them.
    store.write("train", t=20.0, start=13.0, end=20.0, dt=7.0, version=1, train_time=3.0,
                recompute_time=2.0, sync_time=0.5, total_tokens=4000, n_reqs=8)
    store.write("offline", t=20.0, start=13.0, end=20.0, version=1, rollout_to_train_time=1.0,
                train_to_rollout_time=0.5, n_interrupted=3, reprefill_tokens=900)
    store.close()
    return JsonlStore(tmp_path / "logs")


def test_the_four_sub_phases_sum_to_the_window_and_appear_in_order(tmp_path):
    store = _store(tmp_path)
    window = training_windows(store)[0]
    result = Training().read(store, window, {})
    phases = [seg["bands"][0] for seg in result["segments"]]
    assert phases == ["phase=wait", "phase=recompute", "phase=train", "phase=sync"]
    total = sum(seg["t1"] - seg["t0"] for seg in result["segments"])
    assert total == window.duration_s


def test_each_phase_duration_matches_the_train_row(tmp_path):
    store = _store(tmp_path)
    window = training_windows(store)[0]
    result = Training().read(store, window, {})
    by_phase = {seg["bands"][0]: seg["t1"] - seg["t0"] for seg in result["segments"]}
    assert by_phase["phase=wait"] == 14.5
    assert by_phase["phase=recompute"] == 2.0
    assert by_phase["phase=train"] == 3.0
    assert by_phase["phase=sync"] == 0.5


def test_a_disaggregated_step_keeps_only_the_train_phases(tmp_path):
    store = _store(tmp_path)
    window = training_windows(store)[0]
    result = Training().read(store, window, {})
    assert [seg["bands"][0] for seg in result["segments"]] == [
        "phase=wait",
        "phase=recompute",
        "phase=train",
        "phase=sync",
    ]


def test_a_colocated_step_splits_both_handovers_into_their_own_phases(tmp_path):
    store = _colocated_store(tmp_path)
    window = training_windows(store)[0]
    result = Training().read(store, window, {})
    phases = [seg["bands"][0] for seg in result["segments"]]
    assert phases == [
        "phase=wait",
        "phase=rollout_to_train",
        "phase=recompute",
        "phase=train",
        "phase=sync",
        "phase=train_to_rollout",
    ], "Both handovers must get their own phase rather than being left inside sync."
    by_phase = {seg["bands"][0]: seg["t1"] - seg["t0"] for seg in result["segments"]}
    assert by_phase["phase=wait"] == 13.0
    assert by_phase["phase=rollout_to_train"] == 1.0
    assert by_phase["phase=recompute"] == 2.0
    assert by_phase["phase=train"] == 3.0
    assert by_phase["phase=sync"] == 0.5
    assert by_phase["phase=train_to_rollout"] == 0.5
    assert sum(by_phase.values()) == pytest.approx(window.duration_s)
