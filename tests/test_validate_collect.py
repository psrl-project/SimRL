"""The measurement the gates and the replay fidelity check both stand on must read a real run."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from test_telemetry_logging_neutral import _sim

from srl.simulator.measure import concurrency
from srl.telemetry import JsonlStore

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "workflow" / "validate" / "scripts" / "collect.py"
    spec = importlib.util.spec_from_file_location("collect", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["collect"] = module
    spec.loader.exec_module(module)
    return module


collect = _load()
N_INSTANCES = 2


@pytest.fixture(scope="module")
def finished():
    sim = _sim(None, log_telemetry=False, instance_detail=False, n_instances=N_INSTANCES, kv_blocks=200)
    return sim, sim.run()


def test_measure_reports_what_the_run_consumed(finished):
    sim, result = finished
    row = collect.measure(sim, result, N_INSTANCES)

    expected_tokens = sum(req.generated for req in result.consumed)
    expected_groups = len({req.group_id for req in result.consumed})
    assert row["consumed_tokens"] == expected_tokens, f"Tokens disagree with the result: {row!r}."
    assert row["consumed_groups"] == expected_groups, f"Groups disagree with the result: {row!r}."
    assert row["tokens_per_group"] == expected_tokens / expected_groups, f"Unexpected tokens per group: {row!r}."
    assert row["consumed_groups"] > 0 and row["consumed_tokens"] > 0, f"The run consumed nothing: {row!r}."
    assert row["span"] == result.sim_time, f"Span should be the simulated time: {row!r}."
    assert row["versions_done"] == result.versions_done, f"Unexpected versions done: {row!r}."


def test_concurrency_is_positive_and_peak_covers_the_mean(finished):
    sim, _ = finished
    mean, peak = concurrency(sim, N_INSTANCES)
    assert mean > 0, f"No request was ever concurrent: {mean!r}."
    assert peak >= mean, f"The fleet peak {peak!r} is below the mean {mean!r}."


@pytest.mark.parametrize(
    ("full_logging", "expected"),
    [
        (False, {"enabled": False, "instance_detail": False, "suppressed": True}),
        (True, {"enabled": True, "instance_detail": True, "suppressed": False}),
    ],
)
def test_the_row_records_how_the_run_logged(tmp_path, full_logging, expected):
    store = JsonlStore(tmp_path, overwrite=True) if full_logging else None
    sim = _sim(store, log_telemetry=full_logging, instance_detail=full_logging, n_instances=N_INSTANCES, kv_blocks=200)
    row = collect.measure(sim, sim.run(), N_INSTANCES)
    assert row["logging"] == expected, f"Unexpected logging record: {row['logging']!r}."
