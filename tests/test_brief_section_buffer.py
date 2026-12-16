"""The buffer brief section pairs the buffer stream's reservations with the request stream's v_traj."""

import pytest

from srl.telemetry.brief.sections.buffer import Buffer
from srl.telemetry.brief.windows import training_windows
from srl.telemetry.store import JsonlStore

pytestmark = pytest.mark.core


def _store(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    store.write("request", t=0.0, event="admit", group_id=5, v_traj=0)
    store.write("buffer", t=0.0, train_version=0, rollout_version=0,
                buffers=[{"buffer_id": 2, "ready_num_entries": 0, "n_occupied": 0, "n_reserved": 1,
                          "reserved_group_ids": [5]}])
    store.write("buffer", t=5.0, train_version=0, rollout_version=0,
                buffers=[{"buffer_id": 2, "ready_num_entries": 1, "n_occupied": 0, "n_reserved": 0,
                          "reserved_group_ids": []}])
    store.write("train", t=10.0, start=0.0, end=10.0, version=1)
    store.close()
    return JsonlStore(tmp_path / "logs")


def test_ready_band_flips_once_a_reservation_becomes_ready(tmp_path):
    store = _store(tmp_path)
    window = training_windows(store)[0]
    result = Buffer().read(store, window, {})
    assert [seg["bands"][0] for seg in result["segments"]] == ["empty", "ready"]


def test_staleness_is_computed_from_the_reserved_groups_v_traj(tmp_path):
    store = _store(tmp_path)
    window = training_windows(store)[0]
    result = Buffer().read(store, window, {})
    first = result["segments"][0]
    # buffer_id=2, v_traj(group 5)=0, so staleness = 2.
    assert first["numbers"]["mean_staleness"] == 2.0
