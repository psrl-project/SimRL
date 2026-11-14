"""brief_diff compares two briefs window by window, never assuming their boundaries agree."""

from diagnosis_fixtures import run_mixed

from srl.telemetry.brief.brief import build_brief
from srl.telemetry.brief.diff import brief_diff


def _sub_sections(section: dict):
    """A section's own comparison dict, or, one level deeper, each of `rollout`'s per-instance pairs."""
    if "band_time" in section:
        yield section
    else:
        yield from section.values()


def _assert_all_zero(windows: list[dict]) -> None:
    for window in windows:
        for section in window["sections"].values():
            for sub in _sub_sections(section):
                combined = {
                    **sub["band_time"],
                    **{
                        f"{label}.{key}": value
                        for label, fields in sub["band_numbers"].items()
                        for key, value in fields.items()
                    },
                }
                for entry in combined.values():
                    assert entry["relative"] in (0.0, None)


def test_a_brief_diffed_with_itself_is_all_zero(tmp_path):
    store = run_mixed(tmp_path)
    brief = build_brief(store)
    diff = brief_diff(brief, brief)
    assert diff["run"]["span_s"]["relative"] == 0.0
    _assert_all_zero(diff["windows"])


def test_the_run_level_relative_difference_is_signed(tmp_path):
    a = build_brief(run_mixed(tmp_path / "a"))
    # A hand-built brief whose span is exactly double a's, to pin the sign and magnitude.
    b = {**a, "run": {**a["run"], "span_s": a["run"]["span_s"] * 2}}
    diff = brief_diff(a, b)
    assert diff["run"]["span_s"]["relative"] == 1.0


def test_level_mismatch_is_flagged(tmp_path):
    a = build_brief(run_mixed(tmp_path / "a"))
    b = {**a, "run": {**a["run"], "level": "standard"}}
    a = {**a, "run": {**a["run"], "level": "full"}}
    assert brief_diff(a, b)["level_mismatch"] is True
    assert brief_diff(a, a)["level_mismatch"] is False


def test_band_numbers_is_a_duration_weighted_mean_per_band_not_just_a_duration(tmp_path):
    a = build_brief(run_mixed(tmp_path / "a"))
    window = a["windows"][0]
    router_segments = window["sections"]["router"]["segments"]
    assert router_segments, "the fixture must produce at least one router segment"
    # Keep the same band-time split (so band_time's own relative differences stay zero), but double
    # every numeric number in every segment, the kind of change band_time alone could never see.
    doubled = [{**seg, "numbers": {k: v * 2 for k, v in seg["numbers"].items()}} for seg in router_segments]
    b = {**a, "windows": [
        {**w, "sections": {**w["sections"], "router": {**w["sections"]["router"], "segments": doubled}}}
        if w is window else w
        for w in a["windows"]
    ]}
    diff = brief_diff(a, b)
    router_diff = diff["windows"][0]["sections"]["router"]
    assert router_diff["band_time"], "band_time must still be populated"
    for entry in router_diff["band_time"].values():
        assert entry["relative"] == 0.0
    assert router_diff["band_numbers"], "band_numbers must be populated"
    checked = 0
    for fields in router_diff["band_numbers"].values():
        for entry in fields.values():
            # `reroutes` is plausibly 0 throughout a single-instance fixture (no second instance to
            # reroute to), and 0 doubled is still 0, so a 0-valued field can't show the doubling.
            if entry["a"] == 0:
                continue
            assert entry["relative"] == 1.0
            checked += 1
    assert checked > 0, "every field happened to be zero, so the doubling was never actually checked"


def test_windows_pair_by_position_not_by_wall_clock(tmp_path):
    a = build_brief(run_mixed(tmp_path / "a"))
    b = {**a, "windows": [{**w, "t0": w["t0"] + 1000.0, "t1": w["t1"] + 1000.0} for w in a["windows"]]}
    diff = brief_diff(a, b)
    assert len(diff["windows"]) == len(a["windows"])
    _assert_all_zero(diff["windows"])
