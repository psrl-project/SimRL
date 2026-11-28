"""The rollout-instance section merges `instance/*` and `rollout_step` into one event list."""

import pytest
from diagnosis_fixtures import run_mixed

from srl.telemetry.brief.sections.rollout import Rollout
from srl.telemetry.brief.windows import training_windows

pytestmark = pytest.mark.core


def test_attributed_steps_matches_a_full_rescan_even_when_t_is_not_monotonic(tmp_path):
    """`_attributed_steps` used to rescan the whole `rollout_step` stream for every call, which
    was correct but, called once per segment and once per bin, made a brief with many rows cost
    that scan's length again for each call. Bisecting a cached, time-sorted index instead must
    still return the same rows in the same order as the full rescan, including when one
    instance's own rows are not strictly increasing in `t` (confirmed on a real run), which is
    where returning rows in `t` order instead of file order would silently differ."""
    from srl.telemetry.brief.sections.rollout import _attributed_steps
    from srl.telemetry.store import JsonlStore

    def write_step(store, t, dt, n_decode):
        store.write("rollout_step", t=t, instance_id=0, phase="decode", steps=1, n_prefill=0,
                    n_prefill_hit=0, n_prefill_computed=0, n_decode=n_decode, n_tokens=1, dt=dt,
                    dt_prefill=0.0, saturated=False, saturated_steps=0)

    store = JsonlStore(tmp_path / "logs", overwrite=True)
    # Committed in this order, but the third row's own t is slightly earlier than the second's,
    # the out-of-order case a real run hit.
    write_step(store, t=5.0, dt=5.0, n_decode=1)
    write_step(store, t=10.0, dt=5.0, n_decode=2)
    write_step(store, t=9.9, dt=4.9, n_decode=3)
    write_step(store, t=15.0, dt=5.1, n_decode=4)
    store.close()
    store = JsonlStore(tmp_path / "logs")

    def full_rescan(store, instance_id, t0, t1):
        return [r for r in store.iter("rollout_step") if r["instance_id"] == instance_id and t0 <= r["t"] < t1]

    for t0, t1 in [(0.0, 20.0), (0.0, 10.0), (9.0, 11.0), (9.95, 10.05), (0.0, 9.95)]:
        expected = full_rescan(store, 0, t0, t1)
        actual = _attributed_steps(store, 0, t0, t1)
        assert actual == expected, f"window ({t0}, {t1}): expected {expected}, got {actual}."


def test_build_events_runs_once_per_instance_across_many_windows(tmp_path, monkeypatch):
    """`run_brief_sections` builds a fresh `Rollout()` per call, once per training window, so
    per-instance caching cannot live on the section object itself. `_build_events` must still run
    once per (store, instance), no matter how many windows or fresh `Rollout()` instances read
    it, which is what made a first-time brief build on a run with many windows and instances cost
    their product in rebuilds rather than their sum."""
    import srl.telemetry.brief.sections.rollout as rollout_mod

    store = run_mixed(tmp_path)
    windows = training_windows(store)
    assert len(windows) > 1, "This regression needs more than one window to be meaningful."

    calls = []
    real_build = rollout_mod._build_events

    def counting_build(store, instance_id):
        calls.append(instance_id)
        return real_build(store, instance_id)

    monkeypatch.setattr(rollout_mod, "_build_events", counting_build)
    for window in windows:
        Rollout().read(store, window, {})

    import srl.telemetry.brief.sections.rollout as rollout_mod

    instance_ids = {int(i) for i in rollout_mod._instance_ids(store)}
    assert set(calls) == instance_ids
    assert len(calls) == len(instance_ids), (
        f"_build_events ran {len(calls)} times across {len(windows)} windows for "
        f"{len(instance_ids)} instances. Expected exactly one run per instance."
    )


def test_build_rollout_rows_runs_once_per_instance_across_many_windows(tmp_path, monkeypatch):
    """The same redundant-rebuild bug as `_build_events`, in `_attributed_steps`'s own backing
    data: `_build_rollout_rows` must run once per (store, instance), not once per segment or bin
    (many of each per window)."""
    import srl.telemetry.brief.sections.rollout as rollout_mod

    store = run_mixed(tmp_path)
    windows = training_windows(store)
    assert len(windows) > 1, "This regression needs more than one window to be meaningful."

    calls = []
    real_build = rollout_mod._build_rollout_rows

    def counting_build(store, instance_id):
        calls.append(instance_id)
        return real_build(store, instance_id)

    monkeypatch.setattr(rollout_mod, "_build_rollout_rows", counting_build)
    for window in windows:
        Rollout().read(store, window, {})

    import srl.telemetry.brief.sections.rollout as rollout_mod

    instance_ids = {int(i) for i in rollout_mod._instance_ids(store)}
    assert set(calls) == instance_ids
    assert len(calls) == len(instance_ids), (
        f"_build_rollout_rows ran {len(calls)} times across {len(windows)} windows for "
        f"{len(instance_ids)} instances. Expected exactly one run per instance."
    )


def _offline(store, instance_id: int, start: float, end: float) -> None:
    """Two lifecycle rows, the way the simulator records one instance's offline stretch."""
    resource = f"rollout:{instance_id}"
    store.write("lifecycle", t=start, resource=resource, role="rollout", instance_id=instance_id, state="sleeping")
    store.write("lifecycle", t=end, resource=resource, role="rollout", instance_id=instance_id, state="awake")


def _colocated_store(tmp_path):
    """Three colocated training steps, enough to catch a per-window rescan of the `offline` stream."""
    from srl.telemetry.store import JsonlStore

    store = JsonlStore(tmp_path / "logs", overwrite=True)
    for version in (1, 2, 3):
        start = 1.0 + 10.0 * (version - 1)
        end = start + 10.0
        store.write(
            "train", t=end, start=start, end=end, version=version, train_time=6.0,
            recompute_time=2.0, sync_time=1.0, total_tokens=100, n_reqs=2,
        )
        store.write(
            "transition", t=start - 0.5, version=version - 1, reason="training",
            to_sleep=[], to_wake=["training:0"], unchanged=["rollout:0"],
            ready={"training:0": start}, from_shape="", to_shape="",
            n_interrupted=0, reprefill_tokens=0, weight_load=[], weight_load_until=None,
        )
        store.write(
            "transition", t=end, version=version, reason="publish",
            to_sleep=["training:0"], to_wake=[], unchanged=["rollout:0"],
            ready={"training:0": end, "rollout:0": end + 0.5}, from_shape="", to_shape="",
            n_interrupted=0, reprefill_tokens=0, weight_load=[], weight_load_until=None,
        )
        _offline(store, 0, start - 0.5, end + 0.5)
        store.write(
            "instance/0", t=start, instance_id=0, num_running_reqs=1, num_waiting_reqs=0,
            kv_cache_usage=0.2,
        )
        store.write(
            "rollout_step", t=end, instance_id=0, phase="decode", steps=1, n_prefill=0,
            n_prefill_hit=0, n_prefill_computed=0, n_decode=10, n_tokens=10, dt=9.0,
            dt_prefill=0.0, saturated=False, saturated_steps=0,
        )
    store.close()
    return JsonlStore(tmp_path / "logs")


def test_offline_spans_are_read_once_per_instance_and_store(tmp_path, monkeypatch):
    """Both sections read their derived windows once per window they are handed, so without a
    shared cache a brief build on a run with many windows re-derives them every time. The cache
    must make it one read per (store, instance) and one per store for the training windows."""
    import srl.telemetry.brief.base as base_mod
    from srl.telemetry.brief.sections.training import Training

    store = _colocated_store(tmp_path)
    windows = training_windows(store)
    assert len(windows) > 1, "This regression needs more than one window to be meaningful."

    span_calls: list[int] = []
    real_spans = base_mod.instance_offline_spans

    def counting_spans(target, instance_id):
        span_calls.append(instance_id)
        return real_spans(target, instance_id)

    training_calls: list[object] = []
    real_training = base_mod.training_windows

    def counting_training(target):
        training_calls.append(target)
        return real_training(target)

    monkeypatch.setattr(base_mod, "instance_offline_spans", counting_spans)
    monkeypatch.setattr(base_mod, "training_windows", counting_training)
    for window in windows:
        Rollout().read(store, window, {})
        Training().read(store, window, {})

    import srl.telemetry.brief.sections.rollout as rollout_mod

    instance_ids = {int(i) for i in rollout_mod._instance_ids(store)}
    assert len(span_calls) == len(instance_ids), (
        f"instance_offline_spans ran {len(span_calls)} times across {len(windows)} windows. "
        "Expected exactly one run per instance."
    )
    assert len(training_calls) == 1, (
        f"training_windows ran {len(training_calls)} times across {len(windows)} windows. "
        "Expected exactly one run per store."
    )


def test_every_segment_of_every_instance_stays_inside_its_window(tmp_path):
    store = run_mixed(tmp_path)
    windows = training_windows(store)
    assert windows, "The fixture produced no training window."
    section = Rollout()
    for window in windows:
        result = section.read(store, window, {})
        for instance_id, segments in result["segments"].items():
            for seg in segments:
                assert window.t0 - 1e-9 <= seg["t0"] < seg["t1"] <= window.t1 + 1e-9, (
                    f"instance {instance_id} segment {seg} escapes window {window!r}."
                )


def test_kv_band_matches_the_configured_thresholds(tmp_path):
    store = run_mixed(tmp_path)
    windows = training_windows(store)
    section = Rollout()
    thresholds = {"kv_low": 0.5, "kv_high": 0.9}
    for window in windows:
        for segments in section.read(store, window, thresholds)["segments"].values():
            for seg in segments:
                kv_band = seg["bands"][0]
                assert kv_band in ("<0.5", "0.5-0.9", ">=0.9")


def test_segment_numbers_are_nonnegative_and_prefix_hit_rate_is_a_fraction(tmp_path):
    store = run_mixed(tmp_path)
    windows = training_windows(store)
    section = Rollout()
    for window in windows:
        for segments in section.read(store, window, {})["segments"].values():
            for seg in segments:
                n = seg["numbers"]
                assert n["duration_s"] >= 0.0
                assert n["mean_running"] >= 0.0 and n["peak_running"] >= n["mean_running"] - 1e-9
                assert 0.0 <= n["mean_kv"] <= 1.0 + 1e-9 and 0.0 <= n["peak_kv"] <= 1.0 + 1e-9
                assert 0.0 <= n["prefix_hit_rate"] <= 1.0
                assert 0.0 <= n["saturated_share"] <= 1.0
                assert n["preemptions"] >= 0


def test_fixed_bins_tile_each_window_into_ten_equal_slices_by_default(tmp_path):
    store = run_mixed(tmp_path)
    windows = training_windows(store)
    section = Rollout()
    for window in windows:
        result = section.read(store, window, {})
        for instance_id, bins in result["bins"].items():
            assert len(bins) == 10
            assert bins[0]["t0"] == window.t0
            assert bins[-1]["t1"] == window.t1
            expected_prefill = sum(
                r["n_prefill"]
                for r in store.iter("rollout_step")
                if r["instance_id"] == int(instance_id) and window.t0 <= r["t"] < window.t1
            )
            summed_prefill = sum(b["prefill_tok_s"] * (b["t1"] - b["t0"]) for b in bins)
            assert summed_prefill == pytest.approx(expected_prefill)


def test_a_rollout_step_landing_exactly_on_a_bin_boundary_is_never_split(tmp_path):
    from srl.telemetry.brief.windows import TrainWindow
    from srl.telemetry.store import JsonlStore

    store = JsonlStore(tmp_path / "logs", overwrite=True)
    store.write(
        "instance/0", t=0.0, instance_id=0, tp=1, num_running_reqs=1, num_waiting_reqs=0,
        kv_cache_usage=0.1, num_preemptions=0,
    )
    store.write(
        "rollout_step", t=5.0, instance_id=0, phase="decode", steps=1,
        n_prefill=0, n_prefill_hit=0, n_prefill_computed=0, n_decode=100, n_tokens=100,
        dt=1.0, dt_prefill=0.0, saturated=False, saturated_steps=0, n_running_after=1, n_waiting_after=0,
    )
    store.close()
    store = JsonlStore(tmp_path / "logs")
    window = TrainWindow(version=1, t0=0.0, t1=10.0, duration_s=10.0, wait_s=0.0, active_s=10.0)
    bins = Rollout().read(store, window, {"n_bins": 2})["bins"]["0"]
    assert len(bins) == 2
    assert bins[0]["decode_tok_s"] == 0.0, "The step at the boundary leaked into the bin before it."
    assert bins[1]["decode_tok_s"] == pytest.approx(100 / 5.0)


def test_a_run_with_no_instance_stream_is_unavailable(tmp_path):
    from srl.telemetry.store import JsonlStore

    store = JsonlStore(tmp_path / "logs", overwrite=True)
    store.write("train", t=1.0, start=0.0, end=1.0, version=1)
    store.close()
    store = JsonlStore(tmp_path / "logs")
    assert Rollout().unavailable_reason(store) is not None


def test_a_synthetic_boundary_carries_forward_the_most_recent_occupancy_sample(tmp_path):
    """A rollout_step boundary that lands between two instance/* samples must carry the later
    sample's state, not revert to an earlier one just because that boundary was synthesized
    before the later sample was considered."""
    from srl.telemetry.brief.sections.rollout import _events
    from srl.telemetry.store import JsonlStore

    store = JsonlStore(tmp_path / "logs", overwrite=True)
    store.write("instance/0", t=0.0, instance_id=0, tp=1, num_running_reqs=0, num_waiting_reqs=0,
                kv_cache_usage=0.0, num_preemptions=0)
    store.write("instance/0", t=10.0, instance_id=0, tp=1, num_running_reqs=5, num_waiting_reqs=2,
                kv_cache_usage=0.5, num_preemptions=0)
    store.write("instance/0", t=20.0, instance_id=0, tp=1, num_running_reqs=0, num_waiting_reqs=0,
                kv_cache_usage=0.0, num_preemptions=0)
    store.write("rollout_step", t=15.0, instance_id=0, phase="decode", steps=1, n_prefill=0,
                n_prefill_hit=0, n_prefill_computed=0, n_decode=10, n_tokens=10, dt=10.0,
                dt_prefill=0.0, saturated=False, saturated_steps=0)
    store.write("rollout_step", t=18.0, instance_id=0, phase="decode", steps=1, n_prefill=0,
                n_prefill_hit=0, n_prefill_computed=0, n_decode=1, n_tokens=1, dt=1.0,
                dt_prefill=0.0, saturated=False, saturated_steps=0)
    store.close()
    store = JsonlStore(tmp_path / "logs")
    events = {e["t"]: e for e in _events(store, 0)}
    assert (events[15.0]["running"], events[15.0]["waiting"], events[15.0]["kv"]) == (5, 2, 0.5)
    assert (events[17.0]["running"], events[17.0]["waiting"], events[17.0]["kv"]) == (5, 2, 0.5)
    assert (events[18.0]["running"], events[18.0]["waiting"], events[18.0]["kv"]) == (5, 2, 0.5)


def test_a_boundary_after_several_tied_occupancy_samples_carries_the_first_of_them(tmp_path):
    """Several `instance/*` samples can share one exact `t` (several things committed in one
    simulated instant). A later boundary must carry forward whichever of those tied samples a
    `max(prior, key=lambda e: e["t"])` over all of them resolves ties to, which is the FIRST one
    in write order, not the last. A real run (sky_swe_9b_sweep_kv/b16_thunder) hit this: three
    `instance/0` rows at one `t` with `num_waiting_reqs` 0, 1, 2 in that order."""
    from srl.telemetry.brief.sections.rollout import _events
    from srl.telemetry.store import JsonlStore

    store = JsonlStore(tmp_path / "logs", overwrite=True)
    store.write("instance/0", t=10.0, instance_id=0, tp=1, num_running_reqs=5, num_waiting_reqs=0,
                kv_cache_usage=0.1, num_preemptions=0)
    store.write("instance/0", t=10.0, instance_id=0, tp=1, num_running_reqs=5, num_waiting_reqs=1,
                kv_cache_usage=0.1, num_preemptions=0)
    store.write("instance/0", t=10.0, instance_id=0, tp=1, num_running_reqs=5, num_waiting_reqs=2,
                kv_cache_usage=0.1, num_preemptions=0)
    store.write("rollout_step", t=12.0, instance_id=0, phase="decode", steps=1, n_prefill=0,
                n_prefill_hit=0, n_prefill_computed=0, n_decode=1, n_tokens=1, dt=2.0,
                dt_prefill=0.0, saturated=False, saturated_steps=0)
    store.close()
    store = JsonlStore(tmp_path / "logs")
    events = {e["t"]: e for e in _events(store, 0)}
    assert events[12.0]["waiting"] == 0, (
        "The boundary after a tied group of occupancy samples should carry the FIRST of them, "
        "not the last."
    )


def test_phase_at_an_overlap_between_adjacent_intervals_keeps_the_earlier_starting_one(tmp_path):
    """Two `rollout_step` intervals for one instance can genuinely overlap by a sliver in real
    logs: one step's `dt` and the next step's start do not always land on the exact same float.
    The phase at a `t` inside such an overlap must be the EARLIER-starting interval's, the same
    answer a front-to-back scan gives, not the later-starting one a plain bisect on start times
    alone would pick. A real run (sky_swe_9b_sweep_kv/b16_thunder) hit this with a ~5 microsecond
    overlap. This uses a larger, deliberately obvious one."""
    from srl.telemetry.brief.sections.rollout import _events
    from srl.telemetry.store import JsonlStore

    store = JsonlStore(tmp_path / "logs", overwrite=True)
    store.write("instance/0", t=0.0, instance_id=0, tp=1, num_running_reqs=1, num_waiting_reqs=0,
                kv_cache_usage=0.1, num_preemptions=0)
    # Interval A: [0.0, 5.0), 'mixed'.
    store.write("rollout_step", t=5.0, instance_id=0, phase="mixed", steps=1, n_prefill=0,
                n_prefill_hit=0, n_prefill_computed=0, n_decode=1, n_tokens=1, dt=5.0,
                dt_prefill=0.0, saturated=False, saturated_steps=0)
    # Interval B: [4.999, 9.0), 'decode'. Starts 0.001 before A ends.
    store.write("rollout_step", t=9.0, instance_id=0, phase="decode", steps=1, n_prefill=0,
                n_prefill_hit=0, n_prefill_computed=0, n_decode=1, n_tokens=1, dt=4.001,
                dt_prefill=0.0, saturated=False, saturated_steps=0)
    store.close()
    store = JsonlStore(tmp_path / "logs")
    events = {e["t"]: e for e in _events(store, 0)}
    assert events[4.999]["phase"] == "mixed", (
        "A t inside the overlap between two adjacent intervals should resolve to the "
        "earlier-starting one, as a front-to-back scan would."
    )


def test_prefix_hit_rate_is_hits_over_hits_plus_computed(tmp_path):
    from srl.telemetry.brief.sections.rollout import _numbers_fn
    from srl.telemetry.store import JsonlStore

    store = JsonlStore(tmp_path / "logs", overwrite=True)
    store.write("rollout_step", t=1.0, instance_id=0, phase="mixed", steps=1, n_prefill=100,
                n_prefill_hit=300, n_prefill_computed=100, n_decode=4, n_tokens=104, dt=1.0,
                dt_prefill=0.5, saturated=False, saturated_steps=0)
    store.write("rollout_step", t=2.0, instance_id=1, phase="decode", steps=1, n_prefill=0,
                n_prefill_hit=0, n_prefill_computed=0, n_decode=4, n_tokens=4, dt=1.0,
                dt_prefill=0.0, saturated=False, saturated_steps=0)
    store.close()
    store = JsonlStore(tmp_path / "logs")
    event = {"t": 0.0, "running": 1, "waiting": 0, "kv": 0.5, "preemptions": 0}
    assert _numbers_fn(store, 0)([event], 0.0, 3.0)["prefix_hit_rate"] == pytest.approx(0.75)
    assert _numbers_fn(store, 1)([event], 0.0, 3.0)["prefix_hit_rate"] == 0.0


def test_colocated_training_is_offline_not_idle(tmp_path):
    from srl.telemetry.brief.windows import TrainWindow
    from srl.telemetry.store import JsonlStore

    store = JsonlStore(tmp_path / "logs", overwrite=True)
    store.write("instance/0", t=0.0, instance_id=0, num_running_reqs=2, num_waiting_reqs=0, kv_cache_usage=0.3)
    store.write("instance/0", t=5.0, instance_id=0, num_running_reqs=0, num_waiting_reqs=0, kv_cache_usage=0.0)
    store.write("instance/0", t=8.0, instance_id=0, num_running_reqs=0, num_waiting_reqs=0, kv_cache_usage=0.0)
    store.write("instance/0", t=15.0, instance_id=0, num_running_reqs=2, num_waiting_reqs=0, kv_cache_usage=0.3)
    for t in (1.0, 2.0, 3.0, 4.0, 5.0, 16.0, 17.0, 18.0, 19.0, 20.0):
        store.write("rollout_step", t=t, instance_id=0, phase="decode", steps=1, n_prefill=0, n_prefill_hit=0,
                    n_prefill_computed=0, n_decode=2, n_tokens=2, dt=1.0, dt_prefill=0.0, saturated=False,
                    saturated_steps=0)
    # A step whose interval reaches into the offline window: the offline label must win over the
    # phase even where a rollout step is active.
    store.write("rollout_step", t=9.0, instance_id=0, phase="decode", steps=1, n_prefill=0, n_prefill_hit=0,
                n_prefill_computed=0, n_decode=2, n_tokens=2, dt=1.0, dt_prefill=0.0, saturated=False,
                saturated_steps=0)
    _offline(store, 0, 8.0, 15.0)
    store.close()
    store = JsonlStore(tmp_path / "logs")

    window = TrainWindow(version=1, t0=0.0, t1=20.0, duration_s=20.0, wait_s=8.0, active_s=12.0)
    segments = Rollout().read(store, window, {"min_segment_s": 0.5})["segments"]["0"]
    by_band = {seg["bands"][2]: (seg["t0"], seg["t1"]) for seg in segments}
    assert by_band["offline"] == (8.0, 15.0)
    assert by_band["idle"] == (5.0, 8.0), "Idle time before the step is still idle."


def test_offline_window_edges_need_no_occupancy_sample_to_bound_the_band(tmp_path):
    from srl.telemetry.brief.windows import TrainWindow
    from srl.telemetry.store import JsonlStore

    store = JsonlStore(tmp_path / "logs", overwrite=True)
    store.write("instance/0", t=0.0, instance_id=0, num_running_reqs=2, num_waiting_reqs=0, kv_cache_usage=0.3)
    store.write("instance/0", t=30.0, instance_id=0, num_running_reqs=2, num_waiting_reqs=0, kv_cache_usage=0.3)
    _offline(store, 0, 10.0, 20.0)
    store.close()
    store = JsonlStore(tmp_path / "logs")

    window = TrainWindow(version=1, t0=0.0, t1=30.0, duration_s=30.0, wait_s=10.0, active_s=10.0)
    segments = Rollout().read(store, window, {"min_segment_s": 0.5})["segments"]["0"]
    by_band = {seg["bands"][2]: (seg["t0"], seg["t1"]) for seg in segments}
    assert by_band["offline"] == (10.0, 20.0), (
        "The offline band must be bounded by the window edges even when no occupancy sample sits on them."
    )


def _numbers_store(tmp_path):
    from srl.telemetry.store import JsonlStore

    store = JsonlStore(tmp_path / "logs", overwrite=True)
    store.write("rollout_step", t=9.0, instance_id=0, phase="decode", steps=1, n_prefill=0,
                n_prefill_hit=0, n_prefill_computed=0, n_decode=100, n_tokens=100, dt=1.0,
                dt_prefill=0.0, saturated=False, saturated_steps=0)
    store.close()
    return JsonlStore(tmp_path / "logs")


def test_a_segment_outside_an_offline_window_is_unchanged(tmp_path):
    from srl.telemetry.brief.sections.rollout import _numbers_fn

    store = _numbers_store(tmp_path)
    events = [
        {"t": 0.0, "running": 0, "waiting": 0, "kv": 0.0, "preemptions": 0},
        {"t": 6.0, "running": 8, "waiting": 2, "kv": 0.5, "preemptions": 1},
    ]
    base = _numbers_fn(store, 0)(events, 0.0, 10.0)
    elsewhere = _numbers_fn(store, 0, ((100.0, 110.0),))(events, 0.0, 10.0)
    assert elsewhere == base, "An offline window outside the segment must change nothing."


def test_a_segment_straddling_an_offline_window_reports_online_rates_and_means(tmp_path):
    from srl.telemetry.brief.sections.rollout import _numbers_fn

    store = _numbers_store(tmp_path)
    events = [
        {"t": 0.0, "running": 0, "waiting": 0, "kv": 0.0, "preemptions": 0},
        {"t": 6.0, "running": 8, "waiting": 2, "kv": 0.5, "preemptions": 1},
    ]
    base = _numbers_fn(store, 0)(events, 0.0, 10.0)
    online = _numbers_fn(store, 0, ((4.0, 6.0),))(events, 0.0, 10.0)

    assert base["decode_tok_s"] == pytest.approx(100 / 10.0)
    assert online["decode_tok_s"] == pytest.approx(100 / 8.0)
    assert base["mean_running"] == pytest.approx(8 * 4 / 10.0)
    assert online["mean_running"] == pytest.approx(8 * 4 / 8.0)
    assert online["mean_waiting"] == pytest.approx(2 * 4 / 8.0)
    assert online["mean_kv"] == pytest.approx(0.5 * 4 / 8.0)
    assert online["duration_s"] == 10.0, "The segment's own extent is still the full width."
    assert online["peak_running"] == base["peak_running"] == 8
