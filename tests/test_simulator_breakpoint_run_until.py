"""run_until: where it stops, what it returns, and that it can be resumed."""

from __future__ import annotations

import math

from test_telemetry_logging_neutral import _sim

from srl.simulator.breakpoint import Pause
from srl.simulator.config import SimResult


def test_a_target_past_the_end_finishes_the_run():
    sim = _sim(None, level="off", n_instances=2, kv_blocks=120)
    result = sim.run_until(math.inf)
    assert isinstance(result, SimResult)
    assert sim.train_version == sim.cfg.n_versions


def test_run_matches_run_until_infinity():
    plain = _sim(None, level="off", n_instances=2, kv_blocks=120).run()
    bounded = _sim(None, level="off", n_instances=2, kv_blocks=120).run_until(math.inf)
    assert isinstance(bounded, SimResult)
    assert plain.sim_time == bounded.sim_time
    assert [r.rid for r in plain.consumed] == [r.rid for r in bounded.consumed]


def test_an_early_target_pauses_rather_than_finishing():
    sim = _sim(None, level="off", n_instances=2, kv_blocks=120)
    paused = sim.run_until(0.5)
    assert isinstance(paused, Pause)
    assert paused.t >= 0.5
    assert paused.t == sim.t
    assert paused.train_version == sim.train_version
    assert sim.train_version < sim.cfg.n_versions, "The run finished, so nothing was paused."


def test_a_target_already_behind_the_clock_advances_nothing():
    sim = _sim(None, level="off", n_instances=2, kv_blocks=120)
    first = sim.run_until(0.5)
    assert isinstance(first, Pause)
    digest_fields = (sim.t, sim.train_version, sim.next_rid, len(sim.inv.consumed))
    again = sim.run_until(first.t - 0.1)
    assert isinstance(again, Pause)
    assert again.t == first.t
    assert (sim.t, sim.train_version, sim.next_rid, len(sim.inv.consumed)) == digest_fields


def test_successive_targets_do_not_move_the_clock_backwards():
    sim = _sim(None, level="off", n_instances=2, kv_blocks=120)
    times = []
    for target in (0.5, 1.0, 1.5, 2.0):
        outcome = sim.run_until(target)
        if isinstance(outcome, SimResult):
            break
        times.append(outcome.t)
    assert times == sorted(times)
    assert len(times) > 1, "The run finished too early to test more than one pause."


def test_a_paused_run_can_be_finished():
    sim = _sim(None, level="off", n_instances=2, kv_blocks=120)
    assert isinstance(sim.run_until(0.5), Pause)
    result = sim.run_until(math.inf)
    assert isinstance(result, SimResult)
    assert sim.train_version == sim.cfg.n_versions
