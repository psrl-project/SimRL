"""The agent proxy's own stream agrees with the per-turn rows it summarises."""

import pytest
from test_agentic_session_scheduler import _agentic_sim
from test_diagnosis_agentic import _plan

from srl.telemetry.store import JsonlStore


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
