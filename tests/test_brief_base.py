"""One BriefSection per component, looked up by name, the same shape as a diagnosis reader."""

import pytest

from srl.telemetry.brief.base import (
    BRIEF_SECTION_REGISTRY,
    BriefSection,
    register_brief_section,
    run_brief_sections,
    segment_to_dict,
)
from srl.telemetry.brief.segments import Segment
from srl.telemetry.brief.windows import TrainWindow
from srl.telemetry.store import JsonlStore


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
