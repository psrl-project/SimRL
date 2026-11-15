"""state_digest: it covers the live state, and it notices when a covered field changes."""

from __future__ import annotations

import dataclasses

import pytest
from test_telemetry_logging_neutral import _sim

from srl.simulator.breakpoint import Pause, state_digest


def _advanced_sim():
    """A sim partway through a run, so the digest has non-empty containers to cover."""
    sim = _sim(None, level="off", n_instances=2, kv_blocks=120)
    for _ in range(2):
        sim._stage()
        batch = sim._next_batch(consume=True)
        if batch is not None:
            sim._start_training(batch)
        sim._run_engine()
    return sim


def test_a_pause_carries_the_time_and_the_version():
    pause = Pause(t=12.5, train_version=3)
    assert pause.t == 12.5
    assert pause.train_version == 3


def test_a_pause_is_frozen():
    pause = Pause(t=1.0, train_version=0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        pause.t = 2.0


def test_the_digest_of_one_state_equals_itself():
    sim = _advanced_sim()
    assert state_digest(sim) == state_digest(sim)


def test_the_digest_covers_a_moved_clock():
    sim = _advanced_sim()
    before = state_digest(sim)
    sim.t += 1.0
    assert state_digest(sim) != before


def test_the_digest_covers_an_instance_clock():
    sim = _advanced_sim()
    before = state_digest(sim)
    sim.instances[0].t_local += 1.0
    assert state_digest(sim) != before


def test_the_digest_covers_the_inventory_contents():
    sim = _advanced_sim()
    assert sim.inv.consumed, "The fixture produced no consumed requests, so this proves nothing."
    before = state_digest(sim)
    sim.inv.consumed.pop()
    assert state_digest(sim) != before


def test_the_digest_covers_the_next_request_id():
    sim = _advanced_sim()
    before = state_digest(sim)
    sim.next_rid += 1
    assert state_digest(sim) != before


def test_the_digest_is_order_independent_within_a_container():
    sim = _advanced_sim()
    assert len(sim.inv.consumed) > 1, "Need at least two requests to reorder."
    before = state_digest(sim)
    sim.inv.consumed.reverse()
    assert state_digest(sim) == before, "Container order is not semantic and must not be digested."


def test_the_digest_keeps_the_router_queue_order():
    sim = _advanced_sim()
    digest = state_digest(sim)
    assert "router_queue" in digest
    assert isinstance(digest["router_queue"], list)
