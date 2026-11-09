"""The shared analysis harness must read the simulator through `Simulator.inv`, where its containers live."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_telemetry_logging_neutral import _sim


ROOT = Path(__file__).resolve().parents[1]
N_INSTANCES = 1
# Tight enough that requests are preempted, and the run ends with work still in flight.
KV_BLOCKS = 120


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


probe = _load("headroom_probe", ROOT / "examples" / "analysis" / "headroom_probe.py")
forecast = probe._load_forecast_accuracy()
isolation = _load("long_tail_isolation_probe", ROOT / "examples" / "analysis" / "long_tail_isolation_probe.py")
collect = _load("collect", ROOT / "workflow" / "validate" / "scripts" / "collect.py")


def _fresh():
    return _sim(None, log_telemetry=False, instance_detail=False, n_instances=N_INSTANCES, kv_blocks=KV_BLOCKS)


@pytest.fixture(scope="module")
def finished():
    sim = _fresh()
    return sim, sim.run()


def _preemptions_by_container(sim) -> tuple[int, int]:
    """Return the preemptions held by finished requests and by requests still unfinished."""
    inv = sim.inv
    finished_count = sum(r.num_preemptions for r in inv.consumed)
    unfinished = [*inv.inflight, *(r for g in inv.pending.values() for r in g)]
    unfinished += [r for g in inv.staged.values() for r in g]
    return finished_count, sum(r.num_preemptions for r in unfinished)


def test_total_preemptions_matches_the_containers_after_a_run(finished):
    sim, _ = finished
    assert sim.inv.inflight and sim.inv.pending, "The run left no work in flight, so this scenario proves too little."
    assert forecast._total_preemptions(sim) == sum(_preemptions_by_container(sim)), "The total missed a container."


def test_total_preemptions_matches_the_containers_at_every_engine_step():
    sim = _fresh()
    run_engine = sim._run_engine
    unfinished_seen: list[int] = []

    def sampled() -> None:
        done, unfinished = _preemptions_by_container(sim)
        assert forecast._total_preemptions(sim) == done + unfinished, "The total missed a container mid-run."
        unfinished_seen.append(unfinished)
        run_engine()

    sim._run_engine = sampled
    sim.run()
    assert len(unfinished_seen) > 1, "The engine loop was never sampled."
    assert max(unfinished_seen) > 0, "No unfinished request was ever preempted, so a skipped container goes unseen."


def test_the_probe_and_the_validate_unit_measure_concurrency_the_same_way(finished):
    sim, _ = finished
    point = SimpleNamespace(n_instances=N_INSTANCES)
    assert probe._concurrency(sim, point) == collect.concurrency(sim, N_INSTANCES), "The two measurements disagree."
    assert probe._concurrency(sim, point)[0] > 0, "No request was ever concurrent."


def test_the_isolation_probe_reads_the_consumed_set(finished):
    sim, result = finished
    groups = {r.source_group_id for r in result.consumed}
    is_long = {gid: gid == min(groups) for gid in groups}

    buffers = isolation._buffer_is_long(sim, is_long)
    assert buffers and any(buffers.values()), f"No buffer consumed the long group: {buffers!r}."
    rows = isolation._mechanism_rows(sim, is_long)
    assert rows, "The mechanism table was empty for a run that consumed a long group."
