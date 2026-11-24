"""The router brief section, read from the gateway stream alone."""

import pytest
from test_agentic_session_scheduler import _agentic_sim
from test_diagnosis_agentic import _plan

from srl.telemetry.brief.sections.router import Router
from srl.telemetry.brief.windows import training_windows
from srl.telemetry.store import JsonlStore

pytestmark = pytest.mark.core


def _run(tmp_path):
    store = JsonlStore(tmp_path / "logs", overwrite=True)
    sim = _agentic_sim(
        [_plan(30 + 11 * i, 0.3 + 0.17 * i) for i in range(8)],
        n_instances=3, kv_blocks=60, store=store, telemetry_level="full",
        session_scheduler="thunder_agent",
        session_scheduler_args={"check_interval_in_ms": 40.0, "buffer_per_session": 20},
    )
    sim.run()
    store.close()
    return JsonlStore(tmp_path / "logs")


def test_queue_band_is_zero_or_positive_and_numbers_are_sane(tmp_path):
    store = _run(tmp_path)
    router = Router()
    for window in training_windows(store):
        result = router.read(store, window, {})
        for seg in result["segments"]:
            assert seg["bands"][0] in ("queue=0", "queue>0")
            assert seg["numbers"]["mean_queue"] >= 0.0
            assert seg["numbers"]["peak_queue"] >= seg["numbers"]["mean_queue"] - 1e-9
            assert seg["numbers"]["dispatch_rate"] >= 0.0


def test_a_run_with_no_gateway_stream_is_unavailable(tmp_path):
    from srl.telemetry.store import JsonlStore as Store

    store = Store(tmp_path / "logs", overwrite=True)
    store.write("train", t=1.0, start=0.0, end=1.0, version=1)
    store.close()
    assert Router().unavailable_reason(Store(tmp_path / "logs")) is not None
