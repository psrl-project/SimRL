"""The agent-proxy brief section null-propagates exactly what the agent stream itself does not know."""

import pytest
from test_agentic_session_scheduler import _agentic_sim
from test_diagnosis_agentic import _plan

from srl.telemetry.brief.sections.agent import Agent
from srl.telemetry.brief.windows import training_windows
from srl.telemetry.store import JsonlStore

pytestmark = pytest.mark.core


def _run(tmp_path, scheduler, level):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    args = {"check_interval_in_ms": 40.0, "buffer_per_session": 20} if scheduler == "thunder_agent" else {}
    sim = _agentic_sim(
        [_plan(30 + 11 * i, 0.3 + 0.17 * i) for i in range(8)],
        n_instances=3, kv_blocks=60, store=store, telemetry_level=level,
        session_scheduler=scheduler, session_scheduler_args=args,
    )
    sim.run()
    store.close()
    return JsonlStore(tmp_path / "logs")


def test_a_sim_run_with_holds_reports_real_held_numbers(tmp_path):
    store = _run(tmp_path, "thunder_agent", "full")
    agent = Agent()
    held_seen = False
    for window in training_windows(store):
        for seg in agent.read(store, window, {})["segments"]:
            assert seg["numbers"]["mean_in_tool"] >= 0.0
            if seg["numbers"]["mean_held"] is not None and seg["numbers"]["mean_held"] > 0:
                held_seen = True
    assert held_seen, "the fixture must exercise a real hold, or mean_held is untested"


def test_a_converted_run_still_has_the_in_tool_number_but_not_held(tmp_path):
    from srl.telemetry.store import JsonlStore as Store

    store = Store(tmp_path / "logs", overwrite=True)
    store.write("train", t=1.0, start=0.0, end=1.0, version=1)
    store.write("agent", t=0.0, n_in_tool=0, n_held=None, returns=0, continues=None, hangs=None)
    store.write("agent", t=0.4, n_in_tool=2, n_held=None, returns=1, continues=None, hangs=None)
    store.close()
    agent = Agent()
    reopened = Store(tmp_path / "logs")
    for window in training_windows(reopened):
        for seg in agent.read(reopened, window, {})["segments"]:
            assert seg["numbers"]["mean_in_tool"] >= 0.0
            assert seg["numbers"]["mean_held"] is None
            assert "held=unknown" in seg["bands"]
