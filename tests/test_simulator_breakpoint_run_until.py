"""run_until: where it stops, what it returns, and that it can be resumed."""

from __future__ import annotations

import math

import pytest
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


def test_a_nan_target_is_refused_rather_than_run_to_completion():
    sim = _sim(None, level="off", n_instances=2, kv_blocks=120)
    with pytest.raises(ValueError, match="NaN"):
        sim.run_until(math.nan)
    assert sim.t == 0.0
    assert sim.train_version == 0


def test_a_finished_run_answers_every_target_with_its_result():
    sim = _sim(None, level="off", n_instances=2, kv_blocks=120)
    first = sim.run()
    end = sim.t
    assert sim.train_version == sim.cfg.n_versions
    for target in (0.0, 10.0, end - 1.0, end, end + 1.0, math.inf):
        again = sim.run_until(target)
        assert isinstance(again, SimResult), f"Target {target} reported a finished run as paused."
        assert again.sim_time == first.sim_time
        assert [r.rid for r in again.consumed] == [r.rid for r in first.consumed]
        assert not again.livelocked


def test_a_run_paused_on_its_final_step_answers_a_target_behind_it_with_the_result():
    sim = _sim(None, level="off", n_instances=2, kv_blocks=120)
    end = _sim(None, level="off", n_instances=2, kv_blocks=120).run().sim_time
    paused = sim.run_until(end - 1e-6)
    assert isinstance(paused, Pause)
    assert paused.train_version == sim.cfg.n_versions, "The pause was not on the final step."
    for target in (0.0, paused.t - 1.0, paused.t):
        assert isinstance(sim.run_until(target), SimResult)


def _livelocked():
    """A run that admits one group at a time and so can never fill a batch of two."""
    sim = _sim(None, level="off", n_instances=2, kv_blocks=120, ingress_window_groups=1)
    result = sim.run()
    assert result.livelocked, "The fixture did not livelock."
    assert sim.train_version < sim.cfg.n_versions
    return sim, result


def test_a_livelocked_run_answers_every_target_with_its_result():
    sim, first = _livelocked()
    for target in (0.0, sim.t - 1.0, sim.t, sim.t + 5.0, math.inf):
        again = sim.run_until(target)
        assert isinstance(again, SimResult), f"Target {target} reported a livelocked run as paused."
        assert again.livelocked
        assert again.sim_time == first.sim_time


def test_a_run_that_has_not_livelocked_still_pauses_behind_the_clock():
    sim = _sim(None, level="off", n_instances=2, kv_blocks=120)
    first = sim.run_until(0.5)
    assert isinstance(first, Pause)
    assert sim._idle_rounds == 0
    again = sim.run_until(first.t)
    assert isinstance(again, Pause)
    assert again.t == first.t, "A target behind the clock advanced the run."


def test_a_target_exactly_on_the_clock_advances_nothing():
    """The boundary case a window-shaped caller hits, where `t0` is a previous pause time."""
    sim = _sim(None, level="off", n_instances=2, kv_blocks=120)
    first = sim.run_until(0.5)
    assert isinstance(first, Pause)
    consumed = len(sim.inv.consumed)
    again = sim.run_until(first.t)
    assert isinstance(again, Pause)
    assert again.t == first.t, "An exactly-on-the-clock target advanced the run."
    assert len(sim.inv.consumed) == consumed, "An exactly-on-the-clock target did work."


def test_a_target_exactly_on_a_boundary_stops_on_that_boundary():
    """A target equal to a reachable boundary stops there rather than running past it."""
    probe = _sim(None, level="off", n_instances=2, kv_blocks=120)
    first = probe.run_until(0.5)
    assert isinstance(first, Pause)
    second = probe.run_until(first.t + 1e-9)
    assert isinstance(second, Pause)
    assert second.t > first.t, "The probe found only one boundary, so this proves nothing."

    sim = _sim(None, level="off", n_instances=2, kv_blocks=120)
    landed = sim.run_until(second.t)
    assert isinstance(landed, Pause)
    assert landed.t == second.t, "An exact boundary target overshot it."
