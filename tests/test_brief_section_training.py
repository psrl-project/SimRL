"""The training brief section expresses one window's train row as four fixed sub-phases."""

from srl.telemetry.brief.sections.training import Training
from srl.telemetry.brief.windows import training_windows
from srl.telemetry.store import JsonlStore


def _store(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    # recompute_time + train_time + sync_time must sum to exactly end - start (5.5 == 20.0 - 14.5):
    # the sync segment's own width is "whatever is left before t1", not sync_time read back, so a
    # fixture whose phase durations don't add up to active_s would make this test self-contradictory.
    # sync_time is deliberately under 1.0s (the default min_segment_s), so Task 6's own mutation
    # check -- reverting to the default merge threshold -- actually has something to merge away.
    store.write("train", t=20.0, start=14.5, end=20.0, version=1, train_time=3.0, recompute_time=2.0,
                sync_time=0.5, total_tokens=4000, n_reqs=8)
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
