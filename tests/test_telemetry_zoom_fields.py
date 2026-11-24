"""A manifest can say it is a zoom, and the first window of a zoom starts where the zoom did."""

from __future__ import annotations

import pytest

from srl.telemetry import JsonlStore
from srl.telemetry.brief.brief import build_brief
from srl.telemetry.brief.windows import training_windows
from srl.telemetry.manifest import read_manifest, write_manifest

pytestmark = pytest.mark.core


def _store(tmp_path, rows):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    for version, (start, end) in enumerate(rows, start=3):
        store.write("train", version=version, start=start, end=end, t=end)
    store.close()
    return JsonlStore(tmp_path / "logs")


def test_the_first_window_starts_at_the_given_instant_not_at_zero(tmp_path):
    store = _store(tmp_path, [(121.0, 140.0), (141.0, 152.0)])
    window = training_windows(store, t_start=120.4)[0]
    assert window.t0 == 120.4
    assert window.wait_s == 121.0 - 120.4
    assert window.active_s == 140.0 - 121.0


def test_without_a_start_the_first_window_still_starts_at_zero(tmp_path):
    store = _store(tmp_path, [(5.0, 9.0)])
    assert training_windows(store)[0].t0 == 0.0


def test_a_later_window_starts_at_the_previous_publish(tmp_path):
    store = _store(tmp_path, [(121.0, 140.0), (141.0, 152.0)])
    windows = training_windows(store, t_start=120.4)
    assert windows[1].t0 == windows[0].t1 == 140.0


def test_a_manifest_records_a_zoom_and_defaults_to_none(tmp_path):
    (tmp_path / "logs").mkdir()
    write_manifest(tmp_path, source="sim", level="full", config={"a": 1}, n_instances=1, span_s=9.0, gated=None)
    assert read_manifest(tmp_path)["zoom"] is None
    zoom = {"parent": "p", "t0": 1.0, "t1": 2.0}
    write_manifest(
        tmp_path, source="sim", level="full", config={"a": 1}, n_instances=1, span_s=9.0, gated=None, zoom=zoom
    )
    assert read_manifest(tmp_path)["zoom"] == zoom


def test_a_zoom_manifest_moves_the_briefs_first_window(tmp_path):
    store = _store(tmp_path, [(121.0, 140.0)])
    write_manifest(
        tmp_path, source="sim", level="full", config=None, n_instances=1, span_s=140.0, gated=None,
        zoom={"parent": "p", "t0": 120.4, "t1": 140.0},
    )
    brief = build_brief(store, manifest=read_manifest(tmp_path))
    assert brief["windows"][0]["t0"] == 120.4
    assert brief["windows"][0]["version"] == 3


def test_a_plain_manifest_leaves_the_brief_as_it_was(tmp_path):
    store = _store(tmp_path, [(5.0, 9.0)])
    write_manifest(tmp_path, source="sim", level="full", config=None, n_instances=1, span_s=9.0, gated=None)
    assert build_brief(store, manifest=read_manifest(tmp_path))["windows"][0]["t0"] == 0.0
