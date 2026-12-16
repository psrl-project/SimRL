"""`build_brief` assembles windows, every registered section, and the fleet summary into one dict."""

import json

import pytest
from diagnosis_fixtures import run_mixed

from srl.telemetry.brief.brief import DEFAULT_THRESHOLDS, SCHEMA, build_brief, read_brief, write_brief
from srl.telemetry.manifest import write_manifest

pytestmark = pytest.mark.core


def test_the_brief_has_one_entry_per_window_and_every_present_section(tmp_path):
    store = run_mixed(tmp_path)
    brief = build_brief(store)
    assert brief["schema"] == SCHEMA
    assert brief["thresholds"] == DEFAULT_THRESHOLDS
    # `run_mixed` writes exactly one `train` row per version, and its own `cfg.n_versions`
    # is 3, so `training_windows` must cut exactly 3 windows, not merely "at least one".
    assert len(brief["windows"]) == 3
    assert [w["version"] for w in brief["windows"]] == [1, 2, 3]
    for window in brief["windows"]:
        # `run_mixed` is a non-agentic `PSRLPolicy` run, so rollout/router/training/buffer are
        # always present. No trajectory registers with the agent proxy, so "agent" never is.
        assert set(window["sections"]) == {"rollout", "router", "training", "buffer"}
        # "agent" is skipped for the same reason it's never present: the run writes no such stream.
        assert set(window["skipped"]) == {"agent"} and "agent" in window["skipped"]["agent"]
    assert "fleet" in brief and set(brief["fleet"]["imbalance"]) == {"0"}
    assert "run" in brief and brief["run"]["source"] is None
    assert brief["run"]["n_instances"] == 1


def test_passing_a_manifest_fills_in_the_run_section(tmp_path):
    store = run_mixed(tmp_path)
    write_manifest(tmp_path, source="sim", level="full", config=None, n_instances=1, span_s=99.0, gated=None)
    from srl.telemetry.manifest import read_manifest

    manifest = read_manifest(tmp_path)
    brief = build_brief(store, manifest=manifest)
    assert brief["run"]["source"] == "sim" and brief["run"]["span_s"] == 99.0
    assert brief["run"]["level"] == "full" and brief["run"]["n_instances"] == 1


def test_write_then_read_round_trips_exactly(tmp_path):
    store = run_mixed(tmp_path)
    brief = build_brief(store)
    path = write_brief(tmp_path, brief)
    assert path.is_file()
    assert read_brief(tmp_path) == json.loads(json.dumps(brief))


def test_reading_a_directory_with_no_brief_names_it(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError, match=str(tmp_path)):
        read_brief(tmp_path)
