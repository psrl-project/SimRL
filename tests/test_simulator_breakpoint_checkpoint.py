"""A saved breakpoint loads in a fresh process and continues to the run it would have been."""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
from test_simulator_breakpoint_equivalence import (
    THUNDER_SHAPE,
    _boundaries,
    _event_times,
    _midpoints,
    _n_versions,
)
from test_simulator_breakpoint_telemetry import _assert_every_key_recorded, _keys
from test_telemetry_logging_neutral import PSRLPolicy, _sim

import srl
import srl.simulator.breakpoint.checkpoint as checkpoint
from srl.simulator.breakpoint import Pause, load_breakpoint, save_breakpoint, state_digest
from srl.telemetry import JsonlStore
from srl.telemetry.probe import HOOKS, Probe, attach_probes

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
SHAPE = {"n_instances": 2, "kv_blocks": 120}
KEYED = {**SHAPE, "policy": PSRLPolicy, "staleness": 2}
"""A shape whose policy exposes an inventory, so every duplicate-sample key is populated."""
SHAPES = [pytest.param(SHAPE, id="plain"), pytest.param(KEYED, id="keyed")]
PREEMPT_SHAPE = {"n_instances": 4, "kv_blocks": 90}
"""The shape stage 1's digest tests use to force eviction, where blocks are shared, freed and evicted."""
BACKENDS = ["native", "cpp"]


def _gated(res) -> list:
    return [res.sim_time, [[r.rid, r.admit_time, r.complete_time, r.generated, r.num_aborts] for r in res.consumed]]


def _streams(directory: Path) -> dict[str, str]:
    return {p.relative_to(directory).as_posix(): p.read_text() for p in sorted(directory.rglob("*.jsonl"))}


def _fresh_process(code: str, *, hashseed: str) -> dict:
    """Run `code` in a new interpreter and return the `out` it assigns, as JSON.

    The child must import `srl` from this checkout, or it would test other code.
    """
    prelude = f"import sys, json, math\nsys.path.insert(0, {str(TESTS)!r})\n"
    epilogue = "\nimport srl\nprint(json.dumps({'srl': srl.__file__, 'out': out}))\n"
    env = {
        **os.environ,
        "PYTHONHASHSEED": hashseed,
        "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
    }
    done = subprocess.run(
        [sys.executable, "-c", prelude + code + epilogue],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    reply = json.loads(done.stdout.strip().splitlines()[-1])
    assert Path(reply["srl"]).resolve().is_relative_to(ROOT), (
        f"The child imported srl from {reply['srl']}, not {ROOT}."
    )
    return reply["out"]


def _paused(backend, level="off", store=None, target=17.0, shape=SHAPE):
    sim = _sim(store, level=level, backend=backend, **shape)
    outcome = sim.run_until(target)
    assert isinstance(outcome, Pause), "The run finished before the target."
    return sim


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_fresh_process_continues_to_the_uninterrupted_result(tmp_path, backend):
    want = _gated(_sim(None, level="off", backend=backend, **SHAPE).run())
    sim = _paused(backend)
    save_breakpoint(sim, tmp_path / "bp")
    got = _fresh_process(
        f"""
from srl.simulator.breakpoint import load_breakpoint
sim = load_breakpoint({str(tmp_path / "bp")!r})
res = sim.run_until(math.inf)
out = [res.sim_time, [[r.rid, r.admit_time, r.complete_time, r.generated, r.num_aborts] for r in res.consumed]]
""",
        hashseed="777",
    )
    assert got == want, "A loaded breakpoint did not continue to the uninterrupted result."


@pytest.mark.parametrize("shape", SHAPES)
def test_a_fresh_process_writes_what_an_uninterrupted_run_writes(tmp_path, shape):
    plain = JsonlStore(tmp_path / "plain", overwrite=True)
    want = _gated(_sim(plain, level="full", **shape).run())
    plain.close()

    first = JsonlStore(tmp_path / "split", overwrite=True)
    sim = _paused("native", level="full", store=first, shape=shape)
    if shape is KEYED:
        _assert_every_key_recorded(_keys(sim))
    save_breakpoint(sim, tmp_path / "bp")
    first.close()
    before = _streams(tmp_path / "split")
    assert before.get("rollout_step.jsonl"), "Nothing was written before the pause, so the join is untested."

    got = _fresh_process(
        f"""
from srl.simulator.breakpoint import load_breakpoint
from srl.telemetry import JsonlStore
store = JsonlStore({str(tmp_path / "split")!r}, overwrite=False)
sim = load_breakpoint({str(tmp_path / "bp")!r}, store=store, level="full")
res = sim.run_until(math.inf)
store.close()
out = [res.sim_time, [[r.rid, r.admit_time, r.complete_time, r.generated, r.num_aborts] for r in res.consumed]]
""",
        hashseed="777",
    )
    assert got == want, "A loaded breakpoint did not continue to the uninterrupted result."
    after = _streams(tmp_path / "split")
    assert len(after["rollout_step.jsonl"]) > len(before["rollout_step.jsonl"]), "The child wrote no step rows."
    assert after == _streams(tmp_path / "plain"), "The two processes together did not write what one run writes."


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_dense_sweep_of_fresh_process_pauses_each_continues_to_the_uninterrupted_result(tmp_path, backend):
    """Four pause targets spread across a probe run's real round boundaries, each saved and loaded in
    its own fresh process, must each continue to the run's uninterrupted result.

    One pause point is thin: this picks four targets that land on different
    boundaries and asserts they stay distinct, so the sweep cannot silently
    collapse to testing the same pause four times.
    """
    boundaries = _boundaries(SHAPE, backend, "off")
    assert len(boundaries) >= 8, "Too few round boundaries to spread four targets across."
    midpoints = _midpoints(boundaries)
    n = len(midpoints)
    targets = [midpoints[i] for i in (0, n // 3, 2 * n // 3, n - 1)]
    want = _gated(_sim(None, level="off", backend=backend, **SHAPE).run())
    pause_times = []
    for i, target in enumerate(targets):
        sim = _sim(None, level="off", backend=backend, **SHAPE)
        outcome = sim.run_until(target)
        assert isinstance(outcome, Pause), f"Target {target} did not pause."
        assert sim.t > 0.0, f"Target {target} did not move the clock."
        pause_times.append(sim.t)
        save_breakpoint(sim, tmp_path / f"bp{i}")
        got = _fresh_process(
            f"""
from srl.simulator.breakpoint import load_breakpoint
sim = load_breakpoint({str(tmp_path / f"bp{i}")!r})
res = sim.run_until(math.inf)
out = [res.sim_time, [[r.rid, r.admit_time, r.complete_time, r.generated, r.num_aborts] for r in res.consumed]]
""",
            hashseed=str(900 + i),
        )
        assert got == want, f"Target {target} did not continue to the uninterrupted result."
    assert len(set(pause_times)) == 4, "The four targets collapsed to fewer than four distinct pause times."


def _normalised(value):
    """`value` as a JSON round trip returns it, so a digest built here compares with one built in a child."""
    return json.loads(json.dumps(value))


def _continue_in_a_fresh_process(directory: Path, *, hashseed: str) -> dict:
    """Load `directory` in a new interpreter and run it out, returning its gated values and final digest."""
    return _fresh_process(
        f"""
from srl.simulator.breakpoint import load_breakpoint, state_digest
sim = load_breakpoint({str(directory)!r})
res = sim.run_until(math.inf)
gated = [res.sim_time, [[r.rid, r.admit_time, r.complete_time, r.generated, r.num_aborts] for r in res.consumed]]
out = {{"gated": gated, "digest": state_digest(sim)}}
""",
        hashseed=hashseed,
    )


def _assert_a_pause_continues_unchanged(tmp_path, backend, shape, target, *, hashseed):
    """Pause exactly at `target`, save, continue in a fresh process, and compare with the uninterrupted run."""
    plain = _sim(None, level="off", backend=backend, **shape)
    want = _gated(plain.run())
    want_digest = _normalised(state_digest(plain))

    sim = _paused(backend, target=target, shape=shape)
    assert sim.t <= target, "An event after the target was committed."
    assert sim.train_version < _n_versions(shape, backend), "The pause came after the run's last publish."
    assert sim._resume is not None, "The pause left no resume record, so it was not inside a round."
    save_breakpoint(sim, tmp_path / "bp")
    got = _continue_in_a_fresh_process(tmp_path / "bp", hashseed=hashseed)
    assert got["gated"] == want, "A loaded exact pause did not continue to the uninterrupted result."
    assert got["digest"] == want_digest, "A loaded exact pause did not end in the uninterrupted state."


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_pause_inside_a_training_step_saves_and_continues_in_a_fresh_process(tmp_path, backend):
    probe = _sim(None, level="off", backend=backend, **SHAPE)
    started: list[tuple[float, float]] = []
    start_training = probe._start_training

    def record(batch):
        start_training(batch)
        started.append((probe.t, probe.training_system.step.deadline))

    probe._start_training = record
    probe.run()
    assert started, "The fixture never started a training step."
    begin, deadline = started[0]
    assert deadline > begin, "The training step was instantaneous, so there is no inside to target."
    target = (begin + deadline) / 2.0

    sim = _paused(backend, target=target)
    assert sim.train_version == 0, "The step published before the pause."
    assert sim._resume is not None, "The pause left no resume record."
    assert sim._paused_at == target, "The pause did not land on its target."
    _assert_a_pause_continues_unchanged(tmp_path, backend, SHAPE, target, hashseed="451")


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_pause_on_an_agentic_thunder_run_saves_and_continues_in_a_fresh_process(tmp_path, backend):
    times = _event_times(THUNDER_SHAPE, backend)
    assert len(times) > 20, "The fixture commits too few events to pick two from its middle."
    first, second = times[len(times) // 2], times[len(times) // 2 + 1]
    assert first < second, "The two event times coincide, so no target lies between them."
    target = (first + second) / 2.0

    sim = _paused(backend, target=target, shape=THUNDER_SHAPE)
    assert sim._paused_at == target, "The pause did not land on its target."
    _assert_a_pause_continues_unchanged(tmp_path, backend, THUNDER_SHAPE, target, hashseed="607")


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_preempting_shape_pauses_and_continues_in_a_fresh_process(tmp_path, backend):
    """KV pressure forces eviction before the pause, which is where a hand-written restore of a
    shared and partly freed pool is most likely to diverge from the run it is standing in for."""
    want = _gated(_sim(None, level="off", backend=backend, **PREEMPT_SHAPE).run())
    sim = _paused(backend, target=18.0, shape=PREEMPT_SHAPE)
    assert sum(inst.n_preemptions for inst in sim.instances) > 0, "The fixture preempted nothing before the pause."
    assert sum(inst.n_running for inst in sim.instances) > 0, (
        "No request was running and holding blocks at the pause, so the restore of held blocks is untested."
    )
    save_breakpoint(sim, tmp_path / "bp")
    got = _fresh_process(
        f"""
from srl.simulator.breakpoint import load_breakpoint
sim = load_breakpoint({str(tmp_path / "bp")!r})
res = sim.run_until(math.inf)
out = [res.sim_time, [[r.rid, r.admit_time, r.complete_time, r.generated, r.num_aborts] for r in res.consumed]]
""",
        hashseed="313",
    )
    assert got == want, "A loaded breakpoint from a preempting shape did not continue to the uninterrupted result."


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_loaded_state_digest_equals_the_saved_one(tmp_path, backend):
    sim = _paused(backend)
    saved = state_digest(sim)
    save_breakpoint(sim, tmp_path / "bp")
    assert state_digest(load_breakpoint(tmp_path / "bp")) == saved


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_both_phases_written_into_one_store_equal_an_uninterrupted_run(tmp_path, backend, shape):
    plain_dir = tmp_path / "plain"
    store = JsonlStore(plain_dir, overwrite=True)
    _sim(store, level="full", backend=backend, **shape).run()
    store.close()

    split_dir = tmp_path / "split"
    first = JsonlStore(split_dir, overwrite=True)
    sim = _paused(backend, level="full", store=first, shape=shape)
    if shape is KEYED:
        _assert_every_key_recorded(_keys(sim))
    save_breakpoint(sim, tmp_path / "bp")
    first.close()
    before = _streams(split_dir)
    assert before.get("rollout_step.jsonl"), "Nothing was written before the pause, so the join is untested."
    second = JsonlStore(split_dir, overwrite=False)
    loaded = load_breakpoint(tmp_path / "bp", store=second, level="full")
    loaded.run_until(math.inf)
    second.close()

    plain = _streams(plain_dir)
    split = _streams(split_dir)
    assert plain, "The uninterrupted run wrote no streams, so this proves nothing."
    assert len(split["rollout_step.jsonl"]) > len(before["rollout_step.jsonl"]), "The second phase wrote no step rows."
    assert split == plain, "The two phases together did not write what one run writes."


@pytest.mark.parametrize("backend", BACKENDS)
def test_both_phases_of_an_exact_pause_written_into_two_stores_concatenate_to_the_uninterrupted_streams(
    tmp_path, backend
):
    boundaries = _boundaries(SHAPE, backend, "full")
    target = (boundaries[1] + boundaries[2]) / 2.0 + 0.123
    plain_dir = tmp_path / "plain"
    store = JsonlStore(plain_dir, overwrite=True)
    _sim(store, level="full", backend=backend, **SHAPE).run()
    store.close()

    first = JsonlStore(tmp_path / "s1", overwrite=True)
    sim = _paused(backend, level="full", store=first, target=target)
    assert sim._paused_at == target, "The pause did not land on its target."
    assert sim._resume is not None, "The pause left no resume record, so it was not inside a round."
    save_breakpoint(sim, tmp_path / "bp")
    first.close()
    second = JsonlStore(tmp_path / "s2", overwrite=True)
    load_breakpoint(tmp_path / "bp", store=second, level="full").run_until(math.inf)
    second.close()

    plain = _streams(plain_dir)
    one = _streams(tmp_path / "s1")
    two = _streams(tmp_path / "s2")
    assert plain, "The uninterrupted run wrote no streams, so this proves nothing."
    assert one.get("rollout_step.jsonl") and two.get("rollout_step.jsonl"), "A phase wrote no step rows."
    assert set(one) | set(two) == set(plain), "The two stores together did not hold the uninterrupted run's streams."
    for name, rows in plain.items():
        assert one.get(name, "") + two.get(name, "") == rows, f"Stream {name} did not concatenate to the plain run's."


@pytest.mark.parametrize("backend", BACKENDS)
def test_switching_off_to_full_on_load_does_not_change_the_simulation(tmp_path, backend):
    off = _gated(_sim(None, level="off", backend=backend, **SHAPE).run())
    sim = _paused(backend, level="off")
    paused_at = sim.t
    assert all(inst.n_step_stats > 0 for inst in sim.instances), "No instance had made step rows before the pause."
    save_breakpoint(sim, tmp_path / "bp")
    store = JsonlStore(tmp_path / "s", overwrite=True)
    loaded = load_breakpoint(tmp_path / "bp", store=store, level="full")
    got = _gated(loaded.run_until(math.inf))
    store.close()
    assert got == off
    rows = list((tmp_path / "s").rglob("rollout_step.jsonl"))
    assert rows and rows[0].read_text(), "Nothing was written after loading at the full level."
    times = [json.loads(line)["t"] for line in rows[0].read_text().splitlines()]
    assert min(times) >= paused_at - 1e-9, "Step rows from before the pause were written after loading."


class _Noop(Probe):
    name = "noop_probe"
    events = ("publish_weights",)

    def sample(self, event, snapshot, emit):
        emit(version=snapshot.train_version)


def _probed(tmp_path):
    store = JsonlStore(tmp_path / "s", overwrite=True)
    sim = _sim(store, level="full", **SHAPE)
    attach_probes(sim, [_Noop()])
    assert isinstance(sim.run_until(17.0), Pause), "The run finished before the pause."
    return sim, store


def test_pickled_state_omits_every_probe_hook_and_the_bus(tmp_path):
    sim, store = _probed(tmp_path)
    store.close()
    assert "_probe_bus" in sim.__dict__ and "_publish_weights" in sim.__dict__, "The probe was not attached."
    state = sim.__getstate__()
    assert "_probe_bus" not in state, "The probe bus would be pickled."
    assert not set(HOOKS.values()) & set(state), "A probe hook would be pickled."
    assert "_probe_bus" in sim.__dict__ and "_publish_weights" in sim.__dict__, "Pickling detached the live probes."


def test_a_run_with_a_store_and_probes_saves_without_them(tmp_path):
    sim, store = _probed(tmp_path)
    assert sim._probe_bus is not None and "_publish_weights" in sim.__dict__, "The probe was not attached."
    save_breakpoint(sim, tmp_path / "bp")
    store.close()

    second = JsonlStore(tmp_path / "s2", overwrite=True)
    loaded = load_breakpoint(tmp_path / "bp", store=second, level="full")
    assert getattr(loaded, "_probe_bus", None) is None, "The probe bus came back with the state."
    assert "_publish_weights" not in loaded.__dict__, "A probe hook came back with the state."
    attach_probes(loaded, [_Noop()])
    loaded.run_until(math.inf)
    second.close()
    assert (tmp_path / "s2" / "probe" / "noop_probe.jsonl").is_file(), "The re-attached probe wrote nothing."


def test_the_metadata_is_readable_without_unpickling(tmp_path):
    sim = _paused("native")
    save_breakpoint(sim, tmp_path / "bp")
    meta = json.loads((tmp_path / "bp" / "breakpoint.json").read_text())
    assert meta["t"] == max(sim.t, sim._paused_at)
    assert meta["train_version"] == sim.train_version
    assert meta["n_versions"] == sim.cfg.n_versions
    assert meta["backend"] == "native"
    assert meta["level"] == "off"
    assert len(meta["digest_sha256"]) == 64
    assert meta["state_sha256"] == hashlib.sha256((tmp_path / "bp" / "state.pkl").read_bytes()).hexdigest()
    assert meta["srl_path"] == str(Path(srl.__file__).parent)


def test_the_metadata_t_is_the_pause_not_the_last_committed_event(tmp_path):
    """meta["t"] must be where the run paused, not sim.t, which `run_until` leaves behind at the
    last committed event for an in-engine pause. A target inside a training step is before the
    next round boundary, so sim.t stays behind while sim._paused_at holds the pause itself."""
    probe = _sim(None, level="off", backend="native", **SHAPE)
    started: list[tuple[float, float]] = []
    start_training = probe._start_training

    def record(batch):
        start_training(batch)
        started.append((probe.t, probe.training_system.step.deadline))

    probe._start_training = record
    probe.run()
    assert started, "The fixture never started a training step."
    begin, deadline = started[0]
    assert deadline > begin, "The training step was instantaneous, so there is no inside to target."
    target = (begin + deadline) / 2.0

    sim = _paused("native", target=target)
    assert sim._paused_at == target, "The pause did not land on its target."
    assert sim.t < sim._paused_at, "sim.t already equals the pause, so this does not exercise the bug."
    save_breakpoint(sim, tmp_path / "bp")
    meta = _meta(tmp_path / "bp")
    assert meta["t"] == target, "meta['t'] recorded the last committed event, not the pause itself."


def test_saving_a_simulator_that_is_not_settled_is_refused(tmp_path):
    sim = _sim(None, level="off", **SHAPE)
    sim._pause_target = 5.0
    with pytest.raises(ValueError, match="settled"):
        save_breakpoint(sim, tmp_path / "bp")
    assert not (tmp_path / "bp" / "breakpoint.json").exists(), "A refused save still wrote a breakpoint."


def test_saving_a_simulator_holding_a_speculation_is_refused(tmp_path):
    sim = _paused("native")
    assert sim._pause_target == math.inf, "The pause target should be reset, or this tests the other refusal."
    instance = next(inst for inst in sim.instances if inst.n_active)
    assert not instance.has_speculation, "A paused run should hold no speculation."
    assert instance.advance_one_event(sim.train_version) is not None
    assert instance.has_speculation, "The instance should now hold an undecided event."
    with pytest.raises(ValueError, match="speculation"):
        save_breakpoint(sim, tmp_path / "bp")
    assert not (tmp_path / "bp" / "breakpoint.json").exists(), "A refused save still wrote a breakpoint."


def test_an_exception_mid_round_leaves_the_simulator_unsettled_and_a_save_is_refused(tmp_path, monkeypatch):
    """`run_until`'s `finally` resets the pause target to the settled sentinel whether or not
    `_run_rounds` actually reached a `Pause`. A caller that catches an exception raised mid-round
    (a `KeyboardInterrupt`, a bug in policy code) and then calls `save_breakpoint` must be refused,
    since the round the exception interrupted was never finished."""
    sim = _sim(None, level="off", **SHAPE)
    assert sim._settled, "A freshly built simulator should start settled, or this proves nothing."

    reached = []

    def _boom(self, batch):
        reached.append(self.t)
        raise RuntimeError("boom mid round")

    monkeypatch.setattr(type(sim), "_start_training", _boom)
    with pytest.raises(RuntimeError, match="boom mid round"):
        sim.run_until(100.0)
    assert reached, "The patched method was never reached, so the exception did not happen mid-round."
    assert sim._pause_target == math.inf, (
        "The pause target was still reset by the finally clause, which is exactly why that "
        "check alone cannot see this failure."
    )
    assert not sim._settled, "An exception raised mid-round must leave the simulator unsettled."

    with pytest.raises(ValueError, match="settled"):
        save_breakpoint(sim, tmp_path / "bp")
    assert not (tmp_path / "bp" / "breakpoint.json").exists(), "A refused save still wrote a breakpoint."


def test_a_normal_pause_after_the_mid_round_fix_still_saves_and_loads(tmp_path):
    """The fix for the mid-round refusal above must not make every later save refuse: a
    simulator that reaches a real `Pause` through `run_until` must still save and reload."""
    want = _gated(_sim(None, level="off", **SHAPE).run())
    sim = _paused("native")
    assert sim._settled, "A simulator that genuinely paused should read as settled."
    save_breakpoint(sim, tmp_path / "bp")
    loaded = load_breakpoint(tmp_path / "bp")
    assert loaded._settled, "A loaded simulator should read as settled, since only a settled one can be saved."
    assert _gated(loaded.run_until(math.inf)) == want, "The reloaded run did not continue to the uninterrupted one."


def test_an_interrupted_save_is_refused_on_load(tmp_path):
    sim = _paused("native")
    save_breakpoint(sim, tmp_path / "bp")
    (tmp_path / "bp" / "breakpoint.json").unlink()
    assert (tmp_path / "bp" / "state.pkl").is_file(), "The state should be there, so only the JSON is missing."
    with pytest.raises(ValueError, match="interrupted"):
        load_breakpoint(tmp_path / "bp")


def test_saving_over_an_existing_breakpoint_is_refused(tmp_path):
    sim = _paused("native")
    save_breakpoint(sim, tmp_path / "bp")
    first = (tmp_path / "bp" / "state.pkl").read_bytes()
    with pytest.raises(FileExistsError):
        save_breakpoint(sim, tmp_path / "bp")
    assert (tmp_path / "bp" / "state.pkl").read_bytes() == first, "A refused save still rewrote the state."


def test_a_level_that_writes_needs_a_store(tmp_path):
    sim = _paused("native")
    save_breakpoint(sim, tmp_path / "bp")
    with pytest.raises(ValueError, match="needs a store"):
        load_breakpoint(tmp_path / "bp", level="full")


def test_a_saved_level_that_writes_is_the_default_and_needs_a_store(tmp_path):
    store = JsonlStore(tmp_path / "s", overwrite=True)
    sim = _paused("native", level="full", store=store)
    assert sim.cfg.telemetry_level == "full"
    save_breakpoint(sim, tmp_path / "bp")
    store.close()
    with pytest.raises(ValueError, match="needs a store"):
        load_breakpoint(tmp_path / "bp")
    again = JsonlStore(tmp_path / "s2", overwrite=True)
    assert load_breakpoint(tmp_path / "bp", store=again).cfg.telemetry_level == "full"
    again.close()


def test_a_digest_that_no_longer_matches_is_refused(tmp_path, monkeypatch):
    sim = _paused("native")
    save_breakpoint(sim, tmp_path / "bp")
    real = checkpoint.state_digest
    assert real(sim)["t"] != -1.0, "The patched digest would equal the real one, so nothing could be refused."
    monkeypatch.setattr(checkpoint, "state_digest", lambda s: {**real(s), "t": -1.0})
    with pytest.raises(ValueError, match="digest"):
        load_breakpoint(tmp_path / "bp")


def _saved(tmp_path, name="bp", **kwargs):
    sim = _paused("native", **kwargs)
    save_breakpoint(sim, tmp_path / name)
    return sim, tmp_path / name


def _meta(directory: Path) -> dict:
    return json.loads((directory / "breakpoint.json").read_text())


def _load_with_manifest(directory, monkeypatch, edit, **kwargs):
    """Load `directory` while the recomputed manifest is the real one passed through `edit`."""
    real = checkpoint._code_manifest()
    patched = edit(dict(real))
    assert patched != real, "The patched manifest equals the real one, so no drift could be seen."
    monkeypatch.setattr(checkpoint, "_code_manifest", lambda: patched)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_breakpoint(directory, **kwargs)
    return caught


def test_a_save_records_the_code_it_ran_under(tmp_path):
    _, bp = _saved(tmp_path)
    manifest = json.loads((bp / "code.json").read_text())
    root = Path(srl.__file__).parent
    assert "simulator/breakpoint/checkpoint.py" in manifest, "The manifest omits a source file."
    assert any(name.startswith("_engine_cpp") and name.endswith(".so") for name in manifest), (
        "The extension is missing."
    )
    assert len(manifest) == len(list(root.rglob("*.py"))) + len(list(root.glob("_engine_cpp*.so")))
    name = "simulator/breakpoint/checkpoint.py"
    assert manifest[name] == hashlib.sha256((root / name).read_bytes()).hexdigest()
    meta = _meta(bp)
    assert meta["code_sha256"] == checkpoint._manifest_sha256(manifest)
    assert len(meta["code_sha256"]) == 64
    assert meta["code_sha256"] != checkpoint._manifest_sha256({**manifest, name: "0" * 64}), (
        "The hash ignores content."
    )
    assert meta["srl_path"] == str(root)
    assert (bp / "code.json").stat().st_mtime_ns <= (bp / "breakpoint.json").stat().st_mtime_ns


def test_loading_the_same_code_warns_of_nothing(tmp_path):
    _, bp = _saved(tmp_path)
    saved = json.loads((bp / "code.json").read_text())
    assert "simulator/breakpoint/checkpoint.py" in saved, "The saved manifest is empty, so no drift could be seen."
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_breakpoint(bp)


def test_a_changed_source_file_warns_and_names_it(tmp_path, monkeypatch):
    _, bp = _saved(tmp_path)
    name = "simulator/breakpoint/checkpoint.py"
    caught = _load_with_manifest(bp, monkeypatch, lambda m: {**m, name: "0" * 64})
    assert len(caught) == 1, f"Expected one warning, got {[str(w.message) for w in caught]}."
    assert caught[0].category is UserWarning
    text = str(caught[0].message)
    assert name in text and "0 added, 0 removed, 1 changed" in text and "different code" in text
    assert caught[0].filename == __file__, "The warning points at the library, not at the caller."


def test_added_and_removed_files_are_counted_and_named(tmp_path, monkeypatch):
    _, bp = _saved(tmp_path)
    gone = "simulator/breakpoint/digest.py"
    assert gone in json.loads((bp / "code.json").read_text()), "The file to remove is not in the saved manifest."
    caught = _load_with_manifest(
        bp, monkeypatch, lambda m: {**{k: v for k, v in m.items() if k != gone}, "new_file.py": "1" * 64}
    )
    assert len(caught) == 1
    text = str(caught[0].message)
    assert "1 added, 1 removed, 0 changed" in text
    assert "Added: new_file.py." in text and f"Removed: {gone}." in text


def test_a_long_drift_lists_ten_files_and_counts_the_rest(tmp_path, monkeypatch):
    _, bp = _saved(tmp_path)
    saved = json.loads((bp / "code.json").read_text())
    assert len(saved) > 12, "Too few files to overflow the list."
    caught = _load_with_manifest(bp, monkeypatch, lambda m: {k: "0" * 64 for k in m})
    text = str(caught[0].message)
    assert f"{len(saved)} changed" in text
    listed = text.split("Changed: ", 1)[1].split(" and ", 1)[0].split(", ")
    assert len(listed) == 10
    assert f"and {len(saved) - 10} more" in text


def test_a_breakpoint_without_code_json_is_not_checked_for_code(tmp_path, monkeypatch):
    _, bp = _saved(tmp_path)
    (bp / "code.json").unlink()
    name = "simulator/breakpoint/checkpoint.py"
    caught = _load_with_manifest(bp, monkeypatch, lambda m: {**m, name: "0" * 64})
    assert caught == [], "A breakpoint with no manifest was compared against the code."


def test_a_path_that_does_not_exist_is_named_as_missing(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        load_breakpoint(tmp_path / "nowhere")


def test_a_path_that_is_a_file_is_named_as_not_a_directory(tmp_path):
    (tmp_path / "plain").write_text("x")
    assert (tmp_path / "plain").is_file()
    with pytest.raises(ValueError, match="not a directory"):
        load_breakpoint(tmp_path / "plain")


def test_a_directory_without_the_json_is_an_interrupted_save(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="interrupted save or not a breakpoint"):
        load_breakpoint(tmp_path / "empty")


def test_a_missing_state_file_is_named(tmp_path):
    _, bp = _saved(tmp_path)
    (bp / "state.pkl").unlink()
    assert (bp / "breakpoint.json").is_file()
    with pytest.raises(ValueError, match="no state.pkl"):
        load_breakpoint(bp)


def test_a_json_that_is_not_json_is_named(tmp_path):
    _, bp = _saved(tmp_path)
    (bp / "breakpoint.json").write_text("{ not json")
    with pytest.raises(ValueError, match="breakpoint.json is not valid JSON"):
        load_breakpoint(bp)


def _damage(blob: bytes, how: str) -> bytes:
    if how == "truncated":
        return blob[: len(blob) // 2]
    if how == "empty":
        return b""
    middle = len(blob) // 2
    return blob[:middle] + bytes([blob[middle] ^ 0xFF]) + blob[middle + 1 :]


@pytest.mark.parametrize("how", ["truncated", "empty", "flipped"])
def test_a_damaged_state_file_is_reported_as_corrupt(tmp_path, how):
    _, bp = _saved(tmp_path)
    blob = (bp / "state.pkl").read_bytes()
    damaged = _damage(blob, how)
    assert damaged != blob, "The damage changed nothing."
    (bp / "state.pkl").write_bytes(damaged)
    assert hashlib.sha256(damaged).hexdigest() != _meta(bp)["state_sha256"]
    with pytest.raises(ValueError, match="corrupt or truncated"):
        load_breakpoint(bp)


def test_an_unknown_level_is_reported_as_unknown(tmp_path):
    _, bp = _saved(tmp_path)
    assert _meta(bp)["level"] == "off"
    with pytest.raises(ValueError, match="Unknown telemetry level"):
        load_breakpoint(bp, level="verbose")
    full, bp_full = _saved(tmp_path, name="bp_full", level="full", store=JsonlStore(tmp_path / "s", overwrite=True))
    assert _meta(bp_full)["level"] == "full"
    with pytest.raises(ValueError, match="Unknown telemetry level"):
        load_breakpoint(bp_full, level="verbose")


def test_a_store_with_level_off_is_refused(tmp_path):
    _, bp = _saved(tmp_path)
    assert _meta(bp)["level"] == "off"
    store = JsonlStore(tmp_path / "s", overwrite=True)
    with pytest.raises(ValueError, match="would receive nothing"):
        load_breakpoint(bp, store=store, level="off")
    with pytest.raises(ValueError, match="would receive nothing"):
        load_breakpoint(bp, store=store)
    store.close()
    assert not list((tmp_path / "s").rglob("*.jsonl")), "The refused load wrote streams."


def test_the_arguments_are_checked_before_the_state_file_is_read(tmp_path):
    _, bp = _saved(tmp_path, level="full", store=JsonlStore(tmp_path / "s", overwrite=True))
    (bp / "state.pkl").write_bytes(b"")
    with pytest.raises(ValueError, match="needs a store"):
        load_breakpoint(bp)
    with pytest.raises(ValueError, match="Unknown telemetry level"):
        load_breakpoint(bp, level="verbose")
    with pytest.raises(ValueError, match="corrupt"):
        load_breakpoint(bp, level="off")


def test_the_needs_a_store_message_offers_level_off(tmp_path):
    store = JsonlStore(tmp_path / "s", overwrite=True)
    _, bp = _saved(tmp_path, level="full", store=store)
    with pytest.raises(ValueError, match="level='off'"):
        load_breakpoint(bp)
    assert load_breakpoint(bp, level="off").cfg.telemetry_level == "off"


UNPICKLABLE = (pickle.PicklingError, AttributeError, TypeError)
"""What pickling a lambda raises. Which of these depends on whether the lambda is a
module level or a local one, so the failing-save tests match the type and not the text."""


def test_a_failed_save_leaves_nothing_and_a_retry_succeeds(tmp_path, monkeypatch):
    sim = _paused("native")
    sim._ballast = bytes(1 << 20)
    sim._unpicklable = lambda: 0
    written = []
    real = checkpoint._HashingWriter.write
    monkeypatch.setattr(
        checkpoint._HashingWriter, "write", lambda self, data: written.append(len(data)) or real(self, data)
    )
    with pytest.raises(UNPICKLABLE):
        save_breakpoint(sim, tmp_path / "bp")
    assert sum(written) > 0, "Nothing reached the staging file before the failure, so cleanup was not exercised."
    assert not (tmp_path / "bp").exists(), "A failed save left its directory."
    del sim._unpicklable, sim._ballast
    save_breakpoint(sim, tmp_path / "bp")
    assert load_breakpoint(tmp_path / "bp").t == sim.t


def test_a_failed_save_into_an_existing_directory_keeps_the_directory(tmp_path):
    sim = _paused("native")
    sim._ballast = bytes(1 << 20)
    sim._unpicklable = lambda: 0
    (tmp_path / "bp").mkdir()
    (tmp_path / "bp" / "mine.txt").write_text("keep")
    with pytest.raises(UNPICKLABLE):
        save_breakpoint(sim, tmp_path / "bp")
    assert sorted(p.name for p in (tmp_path / "bp").iterdir()) == ["mine.txt"]


def test_a_save_taken_from_a_loaded_simulator_continues_to_the_uninterrupted_result(tmp_path):
    want = _gated(_sim(None, level="off", **SHAPE).run())
    sim = _paused("native", target=10.0)
    first_pause = max(sim.t, sim._paused_at)
    save_breakpoint(sim, tmp_path / "first")
    loaded = load_breakpoint(tmp_path / "first")
    assert loaded is not sim
    loaded._chain_marker = "from the loaded simulator"
    assert not hasattr(sim, "_chain_marker")
    first_t = loaded.t
    assert isinstance(loaded.run_until(25.0), Pause), "The run finished before the second pause."
    assert loaded.t > first_t, "The second pause is not later than the first."
    second_pause = max(loaded.t, loaded._paused_at)
    save_breakpoint(loaded, tmp_path / "second")
    meta1, meta2 = _meta(tmp_path / "first"), _meta(tmp_path / "second")
    assert meta1["t"] == first_pause and meta2["t"] == second_pause and meta2["t"] > meta1["t"]
    for name in ("state.pkl", "code.json", "breakpoint.json"):
        assert (tmp_path / "second" / name).is_file(), f"The second save did not write {name}."
    assert meta2["state_sha256"] == hashlib.sha256((tmp_path / "second" / "state.pkl").read_bytes()).hexdigest()
    assert meta2["state_sha256"] != meta1["state_sha256"]
    assert meta2["code_sha256"] == checkpoint._manifest_sha256(
        json.loads((tmp_path / "second" / "code.json").read_text())
    )
    again = load_breakpoint(tmp_path / "second")
    assert again._chain_marker == "from the loaded simulator", (
        "The second save did not come from the loaded simulator."
    )
    assert state_digest(again) == state_digest(loaded)
    assert _gated(again.run_until(math.inf)) == want, "The chained continuation differs from the uninterrupted run."


def test_the_public_fingerprint_equals_what_a_save_records(tmp_path):
    sim = _paused("native")
    save_breakpoint(sim, tmp_path / "bp")
    meta = json.loads((tmp_path / "bp" / "breakpoint.json").read_text())
    assert checkpoint.code_fingerprint() == meta["code_sha256"]


def test_the_fingerprint_moves_when_a_source_file_changes(monkeypatch):
    before = checkpoint.code_fingerprint()
    real = checkpoint._code_manifest
    monkeypatch.setattr(checkpoint, "_code_manifest", lambda: {**real(), "simulator/simulator.py": "0" * 64})
    assert checkpoint.code_fingerprint() != before


def test_code_fingerprint_accepts_an_already_computed_manifest():
    real = checkpoint._code_manifest()
    assert checkpoint.code_fingerprint(real) == checkpoint._manifest_sha256(real)
    other = {**real, "simulator/simulator.py": "0" * 64}
    assert checkpoint.code_fingerprint(other) != checkpoint.code_fingerprint(real)


def test_save_breakpoint_hashes_the_code_manifest_only_once(tmp_path, monkeypatch):
    """Before this fix, `save_breakpoint` computed the manifest once for `code.json` and then
    called `code_fingerprint()` with no argument for `code_sha256`, a second, independent pass
    over every source file. A file edited between the two passes could make `code.json` and
    `code_sha256` disagree even though they are meant to describe the same manifest. Patching
    `_code_manifest` to return a different value on every call reproduces that drift directly:
    only a fix that calls `_code_manifest` exactly once, and derives both `code.json` and
    `code_sha256` from that one call, can pass this."""
    real = checkpoint._code_manifest()
    calls = []

    def _counted():
        calls.append(None)
        # A different manifest on every call, so two calls could never agree with each other.
        return {**real, "simulator/simulator.py": hashlib.sha256(str(len(calls)).encode()).hexdigest()}

    monkeypatch.setattr(checkpoint, "_code_manifest", _counted)
    sim = _paused("native")
    save_breakpoint(sim, tmp_path / "bp")
    assert len(calls) == 1, f"_code_manifest was called {len(calls)} times, not once."
    manifest = json.loads((tmp_path / "bp" / "code.json").read_text())
    meta = json.loads((tmp_path / "bp" / "breakpoint.json").read_text())
    assert meta["code_sha256"] == checkpoint._manifest_sha256(manifest), (
        "code.json and breakpoint.json's code_sha256 describe different manifests."
    )
