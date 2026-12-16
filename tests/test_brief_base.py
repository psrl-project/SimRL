"""One BriefSection per component, looked up by name, the same shape as a diagnosis reader."""

import pytest

from srl.telemetry.brief.base import (
    BRIEF_SECTION_REGISTRY,
    BriefSection,
    cached_events,
    register_brief_section,
    run_brief_sections,
    segment_to_dict,
)
from srl.telemetry.brief.segments import EventList, Segment
from srl.telemetry.brief.windows import TrainWindow
from srl.telemetry.store import JsonlStore

pytestmark = pytest.mark.core


def test_segment_to_dict_carries_every_field():
    seg = Segment(t0=1.0, t1=2.0, bands=("a", "b"), label="axb", numbers={"x": 1.0})
    assert segment_to_dict(seg) == {"t0": 1.0, "t1": 2.0, "bands": ["a", "b"], "label": "axb", "numbers": {"x": 1.0}}


def test_a_section_missing_its_stream_is_skipped_with_a_reason(tmp_path):
    @register_brief_section("needs_foo")
    class NeedsFoo(BriefSection):
        requires = ("foo",)

        def read(self, store, window, thresholds):
            return {"segments": [], "bins": []}

    try:
        store = JsonlStore(tmp_path / "logs", overwrite=True)
        store.close()
        store = JsonlStore(tmp_path / "logs")
        window = TrainWindow(version=1, t0=0.0, t1=1.0, duration_s=1.0, wait_s=0.0, active_s=1.0)
        sections, skipped = run_brief_sections(store, window, {}, ["needs_foo"])
        assert sections == {}
        assert "foo" in skipped["needs_foo"]
    finally:
        BRIEF_SECTION_REGISTRY.pop("needs_foo", None)


def test_a_present_section_runs_and_is_named_by_its_own_key(tmp_path):
    @register_brief_section("constant")
    class Constant(BriefSection):
        requires = ("train",)

        def read(self, store, window, thresholds):
            return {"segments": [], "bins": [], "note": "ok"}

    try:
        store = JsonlStore(tmp_path / "logs", overwrite=True)
        store.write("train", t=1.0, start=0.0, end=1.0, version=1)
        store.close()
        store = JsonlStore(tmp_path / "logs")
        window = TrainWindow(version=1, t0=0.0, t1=1.0, duration_s=1.0, wait_s=0.0, active_s=1.0)
        sections, skipped = run_brief_sections(store, window, {}, ["constant"])
        assert sections == {"constant": {"segments": [], "bins": [], "note": "ok"}}
        assert skipped == {}
    finally:
        BRIEF_SECTION_REGISTRY.pop("constant", None)


def test_registering_the_same_name_twice_is_refused():
    @register_brief_section("dup_a")
    class A(BriefSection):
        def read(self, store, window, thresholds):
            return {"segments": [], "bins": []}

    try:
        with pytest.raises(ValueError, match="already registered"):

            @register_brief_section("dup_a")
            class B(BriefSection):
                def read(self, store, window, thresholds):
                    return {"segments": [], "bins": []}
    finally:
        BRIEF_SECTION_REGISTRY.pop("dup_a", None)


def _store(tmp_path, name):
    store = JsonlStore(tmp_path / name, overwrite=True)
    store.close()
    return JsonlStore(tmp_path / name)


def test_cached_events_builds_once_per_store_and_key(tmp_path):
    """A section's `read()` runs once per training window, several windows per run. Several
    sections rebuild their whole event list from scratch on every call. `cached_events` is what
    turns that back into one build, reused by every later window."""
    store = _store(tmp_path, "logs")
    calls = []

    def build():
        calls.append(None)
        return [{"n": len(calls)}]

    first = cached_events(store, ("x",), build)
    second = cached_events(store, ("x",), build)
    assert first is second, "A second call with the same store and key should return the same list object."
    assert len(calls) == 1, f"build() ran {len(calls)} times, not once, for the same store and key."


def test_cached_events_holds_an_event_list(tmp_path):
    """Only an `EventList` carries its own sorted copy, so a section's cached events must be one."""
    store = _store(tmp_path, "logs")
    assert isinstance(cached_events(store, ("x",), lambda: [{"t": 0.0}]), EventList)


def test_cached_events_keys_are_independent_per_section_and_per_store(tmp_path):
    """The cache must key on both the store and the section's own key, not either alone, since
    two sections share one store and the same key can recur across different stores."""
    store1 = _store(tmp_path, "a")
    store2 = _store(tmp_path, "b")

    assert cached_events(store1, ("rollout", 0), lambda: ["A0"]) == ["A0"]
    assert cached_events(store1, ("rollout", 1), lambda: ["A1"]) == ["A1"]
    assert cached_events(store2, ("rollout", 0), lambda: ["B0"]) == ["B0"]
    # A build that would return something else must still be ignored: the first result for this
    # exact (store, key) is already cached.
    assert cached_events(store1, ("rollout", 0), lambda: ["WRONG"]) == ["A0"]
    assert cached_events(store2, ("rollout", 0), lambda: ["WRONG"]) == ["B0"]
