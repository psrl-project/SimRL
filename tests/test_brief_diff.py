"""brief_diff compares two briefs window by window, never assuming their boundaries agree."""

import pytest
from diagnosis_fixtures import run_mixed

from srl.telemetry.brief.brief import build_brief
from srl.telemetry.brief.diff import brief_diff

pytestmark = pytest.mark.core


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


def _scaled_rollout_instance(rollout_section: dict, instance_id: str, scale: float) -> tuple[dict, dict]:
    """One `run_mixed` instance's segments/bins under a new id, with every `mean_running` scaled."""

    def scale_numbers(numbers: dict) -> dict:
        return {k: (v * scale if k == "mean_running" else v) for k, v in numbers.items()}

    source_iid = next(iter(rollout_section["segments"]))
    segments = [{**seg, "numbers": scale_numbers(seg["numbers"])} for seg in rollout_section["segments"][source_iid]]
    bins = [scale_numbers(bin_) for bin_ in rollout_section["bins"][source_iid]]
    return {instance_id: segments}, {instance_id: bins}


def _with_rollout_instances(brief: dict, window_index: int, by_id: dict[str, float]) -> dict:
    """Replace one window's rollout section with fabricated instances scaled per `by_id`."""
    window = brief["windows"][window_index]
    source = window["sections"]["rollout"]
    segments: dict[str, list] = {}
    bins: dict[str, list] = {}
    for instance_id, scale in by_id.items():
        seg, bin_ = _scaled_rollout_instance(source, instance_id, scale)
        segments.update(seg)
        bins.update(bin_)
    new_window = {**window, "sections": {**window["sections"], "rollout": {"segments": segments, "bins": bins}}}
    return {**brief, "windows": [new_window if i == window_index else w for i, w in enumerate(brief["windows"])]}


def test_mismatched_instance_ids_pair_by_rank_not_by_name(tmp_path):
    base = build_brief(run_mixed(tmp_path))
    assert base["windows"][0]["sections"]["rollout"]["segments"], "the fixture must have a rollout section"
    # a's rank order matches its sorted-id order ("1" is both the busier and the higher id), but
    # b's is inverted ("2" is busier than "5", the lower id): an implementation that paired by
    # sorted id instead of by rank would here produce a different, wrong set of pairs.
    a = _with_rollout_instances(base, 0, {"0": 1.0, "1": 5.0})
    b = _with_rollout_instances(base, 0, {"2": 9.0, "5": 2.0})
    diff = brief_diff(a, b)
    rollout_diff = diff["windows"][0]["sections"]["rollout"]
    # The busiest instance on each side (a's "1", b's "2") pairs with the other side's busiest.
    # Sorted-id pairing would instead give {"0~2", "1~5"}.
    assert set(rollout_diff) == {"1~2", "0~5"}
