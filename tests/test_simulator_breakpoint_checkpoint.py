"""A saved breakpoint loads in a fresh process and continues to the run it would have been."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_simulator_breakpoint_telemetry import _assert_every_key_recorded, _keys
from test_telemetry_logging_neutral import PSRLPolicy, _sim

from srl.simulator.breakpoint import Pause, load_breakpoint, save_breakpoint, state_digest
from srl.telemetry import JsonlStore
from srl.telemetry.probe import HOOKS, Probe, attach_probes

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
SHAPE = {"n_instances": 2, "kv_blocks": 120}
KEYED = {**SHAPE, "policy": PSRLPolicy, "staleness": 2}
"""A shape whose policy exposes an inventory, so every duplicate-sample key is populated."""
SHAPES = [pytest.param(SHAPE, id="plain"), pytest.param(KEYED, id="keyed")]
BACKENDS = ["native"]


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
    assert meta["t"] == sim.t
    assert meta["train_version"] == sim.train_version
    assert meta["n_versions"] == sim.cfg.n_versions
    assert meta["backend"] == "native"
    assert meta["level"] == "off"
    assert len(meta["digest_sha256"]) == 64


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
    with pytest.raises(ValueError, match="store"):
        load_breakpoint(tmp_path / "bp", level="full")


def test_a_saved_level_that_writes_is_the_default_and_needs_a_store(tmp_path):
    store = JsonlStore(tmp_path / "s", overwrite=True)
    sim = _paused("native", level="full", store=store)
    assert sim.cfg.telemetry_level == "full"
    save_breakpoint(sim, tmp_path / "bp")
    store.close()
    with pytest.raises(ValueError, match="store"):
        load_breakpoint(tmp_path / "bp")
    again = JsonlStore(tmp_path / "s2", overwrite=True)
    assert load_breakpoint(tmp_path / "bp", store=again).cfg.telemetry_level == "full"
    again.close()


def test_a_digest_that_no_longer_matches_is_refused(tmp_path, monkeypatch):
    import srl.simulator.breakpoint.checkpoint as checkpoint

    sim = _paused("native")
    save_breakpoint(sim, tmp_path / "bp")
    real = checkpoint.state_digest
    assert real(sim)["t"] != -1.0, "The patched digest would equal the real one, so nothing could be refused."
    monkeypatch.setattr(checkpoint, "state_digest", lambda s: {**real(s), "t": -1.0})
    with pytest.raises(ValueError, match="digest"):
        load_breakpoint(tmp_path / "bp")
