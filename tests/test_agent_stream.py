"""The agent proxy's own stream agrees with the per-turn rows it summarises."""

import math

import pytest
from test_agentic_session_scheduler import _agentic_sim
from test_diagnosis_agentic import _plan
from test_telemetry_logging_neutral import _sim

from srl.simulator.breakpoint import Pause
from srl.telemetry.store import JsonlStore
from srl.telemetry.writer import SimTelemetry

pytestmark = pytest.mark.core

_SHAPE = {"n_instances": 2, "kv_blocks": 120}


def _run(tmp_path, scheduler, level):
    store = JsonlStore(tmp_path / scheduler / level, overwrite=True)
    args = {"check_interval_in_ms": 40.0, "buffer_per_session": 20} if scheduler == "thunder_agent" else {}
    sim = _agentic_sim(
        [_plan(30 + 11 * i, 0.3 + 0.17 * i) for i in range(8)],
        n_instances=3, kv_blocks=60, store=store, telemetry_level=level,
        session_scheduler=scheduler, session_scheduler_args=args,
    )
    sim.run()
    store.close()
    return sim, JsonlStore(tmp_path / scheduler / level)


def _integral(rows, field):
    rows = sorted(rows, key=lambda r: r["t"])
    return sum(a[field] * (b["t"] - a["t"]) for a, b in zip(rows, rows[1:]))


def _waits(turns):
    """Summed tool wait, summed hold, and the number of tool calls that fired, from the turn rows."""
    in_tool = held = 0.0
    fired = 0
    parked, holding = {}, {}
    for row in sorted(turns, key=lambda r: r["t"]):
        rid, t = row["rid"], row["t"]
        if row["event"] == "park":
            parked[rid] = t
        elif row["event"] == "hold":
            in_tool += t - parked.pop(rid)
            fired += 1
            holding[rid] = t
        elif row["event"] == "resume":
            if rid in holding:
                held += t - holding.pop(rid)
            else:
                in_tool += t - parked.pop(rid)
                fired += 1
    return in_tool, held, fired


@pytest.mark.parametrize("scheduler", ["passthrough", "thunder_agent"])
def test_the_agent_stream_integrates_to_the_turn_rows(tmp_path, scheduler):
    sim, store = _run(tmp_path, scheduler, "full")
    rows = list(store.iter("agent"))
    turns = [r for r in store.iter("request") if r["event"] in ("park", "hold", "resume")]
    in_tool, held, fired = _waits(turns)
    assert rows and in_tool > 0
    assert _integral(rows, "n_in_tool") == pytest.approx(in_tool, rel=1e-6)
    assert _integral(rows, "n_held") == pytest.approx(held, rel=1e-6, abs=1e-9)
    last = max(rows, key=lambda r: (r["t"], r["returns"]))
    assert (last["hangs"], last["continues"]) == (sim._session_hangs, sim._session_continues)
    assert last["returns"] == sim._tool_returns == fired
    if scheduler == "thunder_agent":
        assert held > 0, "the fixture must make the scheduler hold a session, or n_held is untested"


@pytest.mark.parametrize("scheduler", ["passthrough", "thunder_agent"])
def test_the_agent_stream_is_non_decreasing_in_time(tmp_path, scheduler):
    _, store = _run(tmp_path, scheduler, "full")
    times = [row["t"] for row in store.iter("agent")]
    assert times, "The fixture must write agent rows."
    for i, (a, b) in enumerate(zip(times, times[1:])):
        assert a <= b, f"The agent stream steps back at row {i}: {a!r} then {b!r}."


def test_a_registration_retired_in_the_same_round_keeps_the_session_gauge_valid(tmp_path):
    store = JsonlStore(tmp_path / "s", overwrite=True)
    telemetry = SimTelemetry(store, "full")

    class _Proxy:
        def __init__(self, pending, sessions):
            self.pending = dict.fromkeys(range(pending))
            self.hung = {}
            self.sessions = dict.fromkeys(range(sessions))

    # A session registers at 1.0 and retires at 1.5, but the round's first emission
    # is a park at 2.0. Without a registration row the growth would be bundled into
    # that park and replayed after the retirement.
    telemetry.register_agent_sessions(1, 1.0)
    telemetry.emit_agent(2.0, _Proxy(1, 1), returns=0, continues=0, hangs=0)
    telemetry.emit_agent(1.5, _Proxy(1, 0), returns=0, continues=0, hangs=0)
    telemetry.emit_agent(3.0, _Proxy(0, 0), returns=1, continues=0, hangs=0)
    telemetry.flush_agent()
    telemetry.close()

    rows = list(JsonlStore(tmp_path / "s").iter("agent"))
    assert rows, "The fixture wrote no agent rows."
    times = [row["t"] for row in rows]
    assert times == sorted(times), "The rows are not in non-decreasing order."
    assert all(row["n_sessions"] >= 0 for row in rows), "A valid ordering produced a negative session count."
    # In tool from the park at 2.0 to the return at 3.0.
    integral = sum(a["n_in_tool"] * (b["t"] - a["t"]) for a, b in zip(rows, rows[1:]))
    assert integral == pytest.approx(1.0)


def test_a_pause_writes_the_agent_rows_it_has_produced(tmp_path):
    _sim(JsonlStore(tmp_path / "full", overwrite=True), level="full", **_SHAPE).run()
    full = list(JsonlStore(tmp_path / "full").iter("agent"))

    store = JsonlStore(tmp_path / "paused", overwrite=True)
    sim = _sim(store, level="full", **_SHAPE)
    outcome = sim.run_until(17.0)
    assert isinstance(outcome, Pause), "The target did not pause, so the flush is untested."
    rows = list(store.iter("agent"))
    assert rows, "A paused run must write the agent rows it has produced."
    times = [row["t"] for row in rows]
    assert times == sorted(times), "The paused flush wrote its rows out of order."
    want = [(row["t"], row["n_in_tool"]) for row in full if row["t"] <= outcome.t]
    got = [(row["t"], row["n_in_tool"]) for row in rows if row["t"] <= outcome.t]
    assert want, "The pause came before any agent row, so this proves nothing."
    assert got == want, "The paused agent stream is not complete up to the pause clock."


def test_the_pending_agent_buffer_does_not_grow_with_run_length(tmp_path, monkeypatch):
    peak = 0
    original = SimTelemetry.emit_agent

    def traced(self, *args, **kwargs):
        nonlocal peak
        original(self, *args, **kwargs)
        peak = max(peak, len(self._agent_rows))

    monkeypatch.setattr(SimTelemetry, "emit_agent", traced)

    def total_and_peak(versions):
        nonlocal peak
        peak = 0
        store = JsonlStore(tmp_path / f"s{versions}", overwrite=True)
        sim = _sim(store, level="full", **_SHAPE)
        sim.cfg.n_versions = versions
        sim.run()
        store.close()
        return len(list(JsonlStore(tmp_path / f"s{versions}").iter("agent"))), peak

    short_total, short_peak = total_and_peak(1)
    long_total, long_peak = total_and_peak(8)
    assert long_total > 2 * short_total, "The longer run did not produce more agent rows."
    assert long_peak <= max(short_peak, 64), (
        f"The pending buffer grew with run length: peak {long_peak} over {long_total} rows "
        f"against {short_peak} over {short_total}."
    )


def test_the_agent_stream_stays_monotonic_across_a_pause(tmp_path):
    store = JsonlStore(tmp_path / "s", overwrite=True)
    sim = _sim(store, level="full", **_SHAPE)
    pauses = 0
    for target in (5.0, 17.0, 25.0, 33.0):
        if isinstance(sim.run_until(target), Pause):
            pauses += 1
            # Read through the store the pause wrote to, with no later flush in between.
            times = [row["t"] for row in store.iter("agent")]
            assert times, "The pause must flush at least one agent row to the store."
            assert times == sorted(times), "The agent stream inverted at a pause."
    sim.run_until(math.inf)
    store.close()
    times = [row["t"] for row in store.iter("agent")]
    assert pauses >= 3, "The run paused too rarely to test a flush boundary."
    assert times == sorted(times), "The agent stream inverted across a pause and the resumed run."


def test_standard_writes_the_agent_stream_without_turn_rows(tmp_path):
    _, store = _run(tmp_path, "thunder_agent", "standard")
    assert list(store.iter("agent"))
    assert not [r for r in store.iter("request") if r["event"] in ("park", "hold", "resume")]


def test_a_run_without_tool_calls_writes_no_agent_rows(tmp_path):
    from srl.workload.agentic import AgenticTrajectory

    store = JsonlStore(tmp_path / "plain", overwrite=True)
    sim = _agentic_sim([AgenticTrajectory(first_gen_len=40, turns=())], store=store, telemetry_level="full")
    sim.run()
    store.close()
    assert not list(JsonlStore(tmp_path / "plain").iter("agent"))
