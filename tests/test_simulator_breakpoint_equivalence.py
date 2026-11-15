"""A run that was paused and continued must be the run it would have been uninterrupted."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from test_telemetry_logging_neutral import _sim

from srl.simulator.breakpoint import Pause, state_digest
from srl.simulator.config import SimResult
from srl.telemetry import JsonlStore

BACKENDS = ["native", "cpp"]
SHAPE = {"n_instances": 2, "kv_blocks": 120}


def _gated(result: SimResult) -> tuple:
    """Everything a downstream gate reads, per consumed request, in consumption order."""
    return (
        result.sim_time,
        tuple((r.rid, r.admit_time, r.complete_time, r.generated, r.num_aborts) for r in result.consumed),
    )


def _streams(root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)): path.read_text() for path in sorted(root.rglob("*.jsonl"))}


def _uninterrupted(tmp_path: Path, backend: str) -> tuple[tuple, dict, dict[str, str]]:
    root = tmp_path / f"plain_{backend}"
    store = JsonlStore(root, overwrite=True)
    sim = _sim(store, level="full", backend=backend, **SHAPE)
    result = sim.run()
    store.close()
    return _gated(result), state_digest(sim), _streams(root)


def _paused(tmp_path: Path, backend: str, targets) -> tuple[tuple, dict, dict[str, str], list[Pause]]:
    """Pause at each target in turn, then run to the end.

    A pause can land on the round that publishes the final step, so a `Pause`
    does not promise that more rounds remain. The result is therefore taken from
    whichever call finishes the run, and the run is never asked to finish twice.
    """
    root = tmp_path / f"paused_{backend}"
    store = JsonlStore(root, overwrite=True)
    sim = _sim(store, level="full", backend=backend, **SHAPE)
    pauses: list[Pause] = []
    result = None
    for target in targets:
        outcome = sim.run_until(target)
        if isinstance(outcome, SimResult):
            result = outcome
            break
        assert isinstance(outcome, Pause)
        pauses.append(outcome)
    if result is None:
        result = sim.run_until(math.inf)
    store.close()
    assert isinstance(result, SimResult), "The run did not finish."
    assert pauses, "No pause happened, so this proves nothing."
    return _gated(result), state_digest(sim), _streams(root), pauses


@pytest.mark.parametrize("backend", BACKENDS)
def test_one_pause_changes_nothing(tmp_path, backend):
    want_gated, want_digest, want_streams = _uninterrupted(tmp_path, backend)
    got_gated, got_digest, got_streams, _ = _paused(tmp_path, backend, [1.0])
    assert got_gated == want_gated, "Pausing changed the simulation."
    assert got_digest == want_digest, "Pausing changed the final state."
    assert got_streams == want_streams, "Pausing changed what was logged."


@pytest.mark.parametrize("backend", BACKENDS)
def test_many_pauses_change_nothing(tmp_path, backend):
    want_gated, want_digest, want_streams = _uninterrupted(tmp_path, backend)
    targets = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    got_gated, got_digest, got_streams, _ = _paused(tmp_path, backend, targets)
    assert got_gated == want_gated, "Repeated pausing changed the simulation."
    assert got_digest == want_digest, "Repeated pausing changed the final state."
    assert got_streams == want_streams, "Repeated pausing changed what was logged."


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_target_inside_a_training_step_changes_nothing(tmp_path, backend):
    """A target that falls while a step is in flight, so the pause lands on the round that published it."""
    probe = _sim(None, level="off", backend=backend, **SHAPE)
    started: list[tuple[float, float]] = []
    start_training = probe._start_training

    def record(batch):
        start_training(batch)
        started.append((probe.t, probe.training_system.step.deadline))

    probe._start_training = record
    probe.run()
    assert started, "The fixture never started a training step."
    begin, deadline = started[0]
    assert deadline > begin, "The training step was instantaneous, so there is no inside to target."
    target = (begin + deadline) / 2.0

    want_gated, want_digest, want_streams = _uninterrupted(tmp_path, backend)
    got_gated, got_digest, got_streams, _ = _paused(tmp_path, backend, [target])
    assert got_gated == want_gated, "A target inside a step changed the simulation."
    assert got_digest == want_digest, "A target inside a step changed the final state."
    assert got_streams == want_streams, "A target inside a step changed what was logged."


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_dense_sweep_of_targets_changes_nothing(tmp_path, backend):
    """Targets across the whole run, so pauses land before, between and after training steps."""
    want_gated, want_digest, want_streams = _uninterrupted(tmp_path, backend)
    targets = [0.5 * i for i in range(1, 100)]
    got_gated, got_digest, got_streams, pauses = _paused(tmp_path, backend, targets)
    assert len({pause.t for pause in pauses}) > 1, "The pauses all landed on one time."
    assert {pause.train_version for pause in pauses} > {0}, "No pause landed after a step published."
    assert got_gated == want_gated, "A dense sweep of pauses changed the simulation."
    assert got_digest == want_digest, "A dense sweep of pauses changed the final state."
    assert got_streams == want_streams, "A dense sweep of pauses changed what was logged."
