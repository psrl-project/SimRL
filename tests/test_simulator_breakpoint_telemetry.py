"""Attaching telemetry to a live simulator: the level, the batching flag, and the write position."""

from __future__ import annotations

import json
import math

import pytest
from test_telemetry_logging_neutral import PSRLPolicy, _batches, _sim

from srl.simulator.breakpoint import Pause
from srl.telemetry import JsonlStore

SHAPE = {"n_instances": 2, "kv_blocks": 120}
KEYED = {**SHAPE, "policy": PSRLPolicy, "staleness": 2}
"""A shape whose policy exposes an inventory, so every duplicate-sample key is populated."""


def _keys(sim) -> dict:
    # Agent rows are buffered until a flush, so their duplicate-sample key is recorded then.
    sim.telemetry.flush_agent(upto=sim._agent_future_floor())
    sink = sim.telemetry
    return {
        "instance": dict(sink._last_instance_key),
        "detail": dict(sink._last_detail_key),
        "gateway": sink._last_gateway_key,
        "inventory": sink._last_inventory_key,
        "agent": sink._last_agent_key,
    }


def _assert_every_key_recorded(keys: dict) -> None:
    for name, value in keys.items():
        assert value, f"The sink had recorded no {name} sample key, so this proves nothing."


def _paused(level: str, store=None, *, target: float = 17.0):
    sim = _sim(store, level=level, **SHAPE)
    outcome = sim.run_until(target)
    assert isinstance(outcome, Pause), "The run finished before the target, so nothing was paused."
    return sim


def test_attaching_a_level_recomputes_whether_instances_batch(tmp_path):
    sim = _paused("off")
    assert _batches(sim), "An off run should batch, or this test proves nothing."
    store = JsonlStore(tmp_path / "s", overwrite=True)
    sim.attach_telemetry(store, "full")
    assert not _batches(sim), "A full run with a store writes the instance stream, so it must not batch."
    assert sim.cfg.telemetry_level == "full"
    store.close()


def test_attaching_starts_the_write_position_at_the_rows_already_made(tmp_path):
    sim = _paused("off")
    assert all(inst.n_step_stats > 0 for inst in sim.instances), "No instance had made step rows yet."
    store = JsonlStore(tmp_path / "s", overwrite=True)
    sim.attach_telemetry(store, "full")
    for inst in sim.instances:
        assert sim.telemetry._stats_cursor[inst.instance_id] == inst.n_step_stats
    store.close()


def test_attaching_writes_nothing_from_before_the_pause(tmp_path):
    sim = _paused("off")
    paused_at = sim.t
    store = JsonlStore(tmp_path / "s", overwrite=True)
    sim.attach_telemetry(store, "full")
    sim.run_until(math.inf)
    store.close()
    path = tmp_path / "s" / "rollout_step.jsonl"
    assert path.is_file(), "No rollout_step stream was written after attaching."
    times = [json.loads(line)["t"] for line in path.read_text().splitlines()]
    assert times, "No rollout_step rows were written after attaching."
    assert min(times) >= paused_at - 1e-9, "Rows from before the pause were written."


def test_a_level_switch_does_not_change_the_simulation(tmp_path):
    def gated(res):
        return (res.sim_time, tuple((r.rid, r.complete_time, r.generated) for r in res.consumed))

    off = _sim(None, level="off", **SHAPE).run()
    sim = _paused("off")
    store = JsonlStore(tmp_path / "s", overwrite=True)
    sim.attach_telemetry(store, "full")
    switched = sim.run_until(math.inf)
    store.close()
    assert gated(switched) == gated(off), "Switching the level at a pause changed the simulation."


def test_an_unknown_level_is_refused_and_changes_nothing(tmp_path):
    sim = _paused("off")
    sink = sim.telemetry
    assert sink.store is None, "The paused run should have no store, or an unchanged store proves nothing."
    cursor = dict(sink._stats_cursor)
    store = JsonlStore(tmp_path / "s", overwrite=True)
    with pytest.raises(ValueError):
        sim.attach_telemetry(store, "verbose")
    store.close()
    assert sim.telemetry is sink and sim.telemetry.level == "off"
    assert sink.store is None, "A refused attach still bound the new store."
    assert sink._stats_cursor == cursor, "A refused attach still moved the write position."
    assert sim.cfg.telemetry_level == "off"


def test_rebinding_at_the_same_level_keeps_the_duplicate_sample_keys(tmp_path):
    store = JsonlStore(tmp_path / "s", overwrite=True)
    sim = _sim(store, level="full", **KEYED)
    assert isinstance(sim.run_until(17.0), Pause)
    keys = _keys(sim)
    _assert_every_key_recorded(keys)
    sim.attach_telemetry(store, "full")
    assert _keys(sim) == keys
    store.close()


def test_rebinding_to_a_new_level_clears_the_duplicate_sample_keys(tmp_path):
    store = JsonlStore(tmp_path / "s", overwrite=True)
    sim = _sim(store, level="full", **KEYED)
    assert isinstance(sim.run_until(17.0), Pause)
    _assert_every_key_recorded(_keys(sim))
    sim.attach_telemetry(store, "standard")
    assert _keys(sim) == {"instance": {}, "detail": {}, "gateway": None, "inventory": None, "agent": None}
    store.close()


def test_pickling_a_telemetry_sink_drops_the_store_and_keeps_the_write_position(tmp_path):
    import pickle

    store = JsonlStore(tmp_path / "s", overwrite=True)
    sim = _sim(store, level="full", **KEYED)
    assert isinstance(sim.run_until(17.0), Pause)
    _assert_every_key_recorded(_keys(sim))
    assert sim.telemetry._stats_cursor, "The sink had written no step rows, so its cursors are untested."
    clone = pickle.loads(pickle.dumps(sim.telemetry))
    assert clone.store is None
    assert clone.level == "full"
    assert clone._stats_cursor == sim.telemetry._stats_cursor
    assert dict(clone._last_instance_key) == dict(sim.telemetry._last_instance_key)
    assert dict(clone._last_detail_key) == dict(sim.telemetry._last_detail_key)
    assert clone._last_gateway_key == sim.telemetry._last_gateway_key
    assert clone._last_inventory_key == sim.telemetry._last_inventory_key
    assert clone._last_agent_key == sim.telemetry._last_agent_key
    store.close()


def test_rebinding_at_an_unchanged_level_leaves_the_write_position_where_it_was(tmp_path):
    store = JsonlStore(tmp_path / "s", overwrite=True)
    sim = _sim(store, level="full", **SHAPE)
    assert isinstance(sim.run_until(17.0), Pause)
    before = dict(sim.telemetry._stats_cursor)
    assert before and all(before[i.instance_id] == i.n_step_stats > 0 for i in sim.instances), (
        "At a settled boundary the sink should already have written every row, or this proves nothing."
    )
    sim.attach_telemetry(store, "full")
    assert dict(sim.telemetry._stats_cursor) == before
    store.close()


def _streams(root) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): p.read_text() for p in sorted(root.rglob("*.jsonl"))}


@pytest.mark.parametrize("shape", [SHAPE, KEYED], ids=["verl", "psrl"])
@pytest.mark.parametrize("level", ["full", "standard"])
def test_reattaching_at_the_same_level_writes_what_an_uninterrupted_run_writes(tmp_path, shape, level):
    plain = JsonlStore(tmp_path / "plain", overwrite=True)
    _sim(plain, level=level, **shape).run()
    plain.close()

    split = JsonlStore(tmp_path / "split", overwrite=True)
    sim = _sim(split, level=level, **shape)
    pauses = 0
    for target in (5.0, 17.0, 25.0, 33.0):
        if isinstance(sim.run_until(target), Pause):
            sim.attach_telemetry(split, level)
            pauses += 1
    sim.run_until(math.inf)
    split.close()

    assert pauses >= 3, "The run did not pause often enough to test repeated re-attaching."
    want, got = _streams(tmp_path / "plain"), _streams(tmp_path / "split")
    assert want, "The uninterrupted run wrote no streams."
    assert got == want, "Re-attaching to the same store changed what the run wrote."
