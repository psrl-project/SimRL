"""A run that was paused and continued must be the run it would have been uninterrupted."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pytest
from test_telemetry_logging_neutral import _batches, _sim

from srl.policy.slime import SlimePolicy
from srl.simulator.breakpoint import Pause, state_digest
from srl.simulator.config import SimResult
from srl.telemetry import JsonlStore

pytestmark = pytest.mark.core

BACKENDS = ["native", "cpp"]
SHAPE = {"n_instances": 2, "kv_blocks": 120}
BACKLOG_SHAPE = {
    **SHAPE,
    "policy": SlimePolicy,
    "staleness": 3,
    "training_latency": 20.0,
}
"""Generation outpaces training. slime takes `ready_groups[:batch_size]` in list
order, the staleness widens the ingress window past one batch, and a slow step
lets finished groups pile up, so at a pause boundary the order of the list
decides which groups train."""

THUNDER_SHAPE = {
    **SHAPE,
    "session_scheduler": "thunder_agent",
    "session_scheduler_args": {"check_interval_in_ms": 500.0, "buffer_per_session": 0},
}
"""An agentic run whose session scheduler hangs and continues sessions on a tick, so pauses land
between ticks, tool returns and completions, not only between rounds."""


@dataclass(frozen=True)
class Replay:
    """One run, reduced to what the comparison and the guards read.

    Attributes:
        gated: Everything a downstream gate reads, per consumed request.
        digest: The canonical live state at the end.
        streams: Every written jsonl stream by relative path, empty if nothing was written.
        advanced: The pauses whose reported time is later than the previous pause's reported time.
        advanced_targets: The target each advanced pause answered.
        committed: The pauses during which `sim.t` moved, so at least one event was committed.
        backlog: `len(ready_groups)` at each advanced pause.
        idle: The livelock counter at each advanced pause.
        batched: How many speculations committed a run of iterations on their own.
        batches: Whether the engine was allowed to commit such runs at all.
    """

    gated: tuple
    digest: dict
    streams: dict[str, str]
    advanced: list[Pause]
    advanced_targets: list[float]
    committed: list[Pause]
    backlog: list[int]
    idle: list[int]
    batched: int
    batches: bool


def _gated(result: SimResult) -> tuple:
    return (
        result.sim_time,
        tuple((r.rid, r.admit_time, r.complete_time, r.generated, r.num_aborts) for r in result.consumed),
    )


def _streams(root: Path | None) -> dict[str, str]:
    if root is None:
        return {}
    return {str(path.relative_to(root)): path.read_text() for path in sorted(root.rglob("*.jsonl"))}


def _count_batched(sim) -> list[int]:
    """Count the speculations that committed iterations on their own, the batched path's footprint."""
    count = [0]
    for component in sim._rollout_components:
        speculate = component.speculate

        def counted(*args, _speculate=speculate, _component=component, **kwargs):
            event = _speculate(*args, **kwargs)
            if _component.batched_through is not None:
                count[0] += 1
            return event

        component.speculate = counted
    return count


def _boundaries(shape: dict, backend: str, level: str) -> list[float]:
    """The times at which a round ends, read from the engine and not from `run_until`.

    Every one of them is a place `run_until` can stop, so a target between two
    consecutive ones stops at the later.
    """
    probe = _sim(None, level=level, backend=backend, **shape)
    times: list[float] = []
    run_engine = probe._run_engine

    def record(*args, **kwargs):
        paused = run_engine(*args, **kwargs)
        times.append(probe.t)
        return paused

    probe._run_engine = record
    probe.run()
    return sorted(set(times))


def _n_versions(shape: dict, backend: str) -> int:
    """How many training steps the fixture runs, so a pause below it is before the run's last publish."""
    return _sim(None, level="off", backend=backend, **shape).cfg.n_versions


def _midpoints(boundaries: list[float]) -> list[float]:
    """One target per boundary, each falling strictly inside the gap before it."""
    return [(earlier + later) / 2.0 for earlier, later in zip([0.0, *boundaries], boundaries)]


def _event_times(shape: dict, backend: str) -> list[float]:
    """Every distinct time an event was committed at, read off the uninterrupted run's rollout steps."""
    probe = _sim(None, level="off", backend=backend, **shape)
    times: list[float] = []
    for component in probe._rollout_components:
        commit = component.commit

        def record(_commit=commit):
            times.append(probe.t)
            return _commit()

        component.commit = record
    probe.run()
    return sorted(set(times))


def _replay(root: Path | None, shape: dict, backend: str, level: str, targets: list[float] | None) -> Replay:
    """Run once, pausing at each target in turn, or straight through if there are none.

    A pause can land on the round that publishes the final step, so a `Pause`
    does not promise that more rounds remain. The result is therefore taken from
    whichever call finishes the run, and the run is never asked to finish twice.
    """
    store = JsonlStore(root, overwrite=True) if root is not None else None
    sim = _sim(store, level=level, backend=backend, **shape)
    batched = _count_batched(sim)
    advanced: list[Pause] = []
    advanced_targets: list[float] = []
    committed: list[Pause] = []
    backlog: list[int] = []
    idle: list[int] = []
    result = None
    last = 0.0
    for target in targets or []:
        clock = sim.t
        outcome = sim.run_until(target)
        if isinstance(outcome, SimResult):
            result = outcome
            break
        assert isinstance(outcome, Pause)
        assert sim.t <= outcome.t, "A pause left an event committed past its own time."
        if sim.t > clock:
            committed.append(outcome)
        before, last = last, outcome.t
        if outcome.t > before:
            advanced.append(outcome)
            advanced_targets.append(target)
            backlog.append(len(sim.inv.ready_groups))
            idle.append(sim._idle_rounds)
    if result is None:
        result = sim.run_until(math.inf)
    if store is not None:
        store.close()
    assert isinstance(result, SimResult), "The run did not finish."
    return Replay(
        _gated(result),
        state_digest(sim),
        _streams(root),
        advanced,
        advanced_targets,
        committed,
        backlog,
        idle,
        batched[0],
        _batches(sim),
    )


def _assert_same(got: Replay, want: Replay, what: str, *, streams: bool = True) -> None:
    assert got.gated == want.gated, f"{what} changed the simulation."
    assert got.digest == want.digest, f"{what} changed the final state."
    if streams:
        assert got.streams == want.streams, f"{what} changed what was logged."


@pytest.mark.parametrize("backend", BACKENDS)
def test_one_pause_changes_nothing(tmp_path, backend):
    want = _replay(tmp_path / "plain", SHAPE, backend, "full", None)
    got = _replay(tmp_path / "paused", SHAPE, backend, "full", [1.0])
    assert [pause.t for pause in got.advanced] == [1.0], "The single target did not produce a pause at its time."
    assert len(got.committed) == 1, "The pause committed nothing, so it paused before the run began."
    _assert_same(got, want, "Pausing")


@pytest.mark.parametrize("backend", BACKENDS)
def test_many_pauses_change_nothing(tmp_path, backend):
    """One target inside the gap before every round boundary, so each target is its own pause."""
    boundaries = _boundaries(SHAPE, backend, "full")
    assert len(boundaries) > 3, "The fixture has too few round boundaries to be called many."
    want = _replay(tmp_path / "plain", SHAPE, backend, "full", None)
    got = _replay(tmp_path / "paused", SHAPE, backend, "full", _midpoints(boundaries))
    targets = _midpoints(boundaries)
    assert [pause.t for pause in got.advanced] == targets, "Some targets did not produce a pause at their time."
    _assert_same(got, want, "Repeated pausing")


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_target_inside_a_training_step_changes_nothing(tmp_path, backend):
    """A target that falls while a step is in flight. The pause lands on the target, before the step publishes."""
    probe = _sim(None, level="off", backend=backend, **SHAPE)
    started: list[tuple[float, float]] = []
    begin_training = probe._begin_training_step

    def record():
        begin_training()
        started.append((probe.t, probe.training_system.step.deadline))

    probe._begin_training_step = record
    probe.run()
    assert started, "The fixture never started a training step."
    begin, deadline = started[0]
    assert deadline > begin, "The training step was instantaneous, so there is no inside to target."
    target = (begin + deadline) / 2.0

    want = _replay(tmp_path / "plain", SHAPE, backend, "full", None)
    got = _replay(tmp_path / "paused", SHAPE, backend, "full", [target])
    assert len(got.advanced) == 1
    assert got.advanced[0].t == target, "The pause did not land inside the step."
    assert got.advanced[0].train_version == 0, "The step published before the pause."
    _assert_same(got, want, "A target inside a step")


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_pause_lands_exactly_on_a_target_between_rounds(tmp_path, backend):
    """A target strictly between two round boundaries pauses at that time, not at either boundary."""
    boundaries = _boundaries(SHAPE, backend, "full")
    target = (boundaries[1] + boundaries[2]) / 2.0 + 0.123
    want = _replay(tmp_path / "plain", SHAPE, backend, "full", None)
    got = _replay(tmp_path / "paused", SHAPE, backend, "full", [target])
    assert [pause.t for pause in got.advanced] == [target], "The pause did not land on its target."
    _assert_same(got, want, "Pausing between rounds")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shape", [SHAPE, BACKLOG_SHAPE, THUNDER_SHAPE], ids=["default", "backlog", "thunder"])
def test_pausing_just_after_every_event_changes_nothing(tmp_path, backend, shape):
    """A target a hair after each committed event time, and one between each pair, so a pause lands
    next to every event the run has."""
    times = _event_times(shape, backend)
    assert len(times) > 20, "The fixture commits too few events for this to be a sweep."
    picked = times[:: max(1, len(times) // 60)]
    targets = sorted({*(t + 1e-9 for t in picked), *((a + b) / 2.0 for a, b in zip(picked, picked[1:]))})
    want = _replay(tmp_path / "plain", shape, backend, "full", None)
    got = _replay(tmp_path / "paused", shape, backend, "full", targets)
    assert len(got.advanced) > len(targets) // 2, "Most targets did not produce a real pause."
    n_versions = _n_versions(shape, backend)
    # A pause may land past its target when the event it commits aligns the fleet to an instance already ahead.
    previous = 0.0
    for target, pause in zip(got.advanced_targets, got.advanced):
        if pause.train_version >= n_versions:
            continue
        assert previous <= target <= pause.t, (
            f"A pause before the run's end did not land at the first committed instant at or after its target, "
            f"got target {target!r}, previous pause {previous!r} and pause {pause.t!r}."
        )
        previous = pause.t
    _assert_same(got, want, "Pausing next to every event")


def test_the_thunder_fixture_hangs_sessions():
    """Guards THUNDER_SHAPE: without hangs it would not exercise the session scheduler at all."""
    sim = _sim(None, level="off", backend="native", **THUNDER_SHAPE)
    sim.run()
    assert sim._session_hangs > 0, "The thunder fixture never hung a session. Tighten kv_blocks."


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shape", [SHAPE, BACKLOG_SHAPE, THUNDER_SHAPE], ids=["default", "backlog", "thunder"])
def test_pausing_on_the_batched_iteration_path_lands_exactly(backend, shape):
    """At level off iterations are batched, and a run of them must stop at the target, not run past it."""
    boundaries = _boundaries(shape, backend, "off")
    targets = [(a + b) / 2.0 + 0.0371 for a, b in zip([0.0, *boundaries], boundaries)]
    want = _replay(None, shape, backend, "off", None)
    got = _replay(None, shape, backend, "off", targets)
    assert got.batched > 0, "No speculation committed a run of iterations."
    n_versions = _n_versions(shape, backend)
    events = _event_times(shape, backend)
    # A batched run commits nothing past its target. A pause can still report a
    # later time through `run_until`'s documented rule: a committing event
    # aligns the fleet, and `advance_to` runs an instance's next step even when
    # it carries past the alignment target rather than skipping the work. The
    # clock then widens to that instance's committed event time.
    for target, pause in zip(got.advanced_targets, got.advanced):
        if pause.train_version >= n_versions:
            continue
        if pause.t == target:
            continue
        first_after = min(t for t in events if t >= target)
        assert pause.t == first_after, (
            f"A pause reported {pause.t!r} for target {target!r}, neither the "
            f"target nor the first committed event at or after it ({first_after!r})."
        )
    _assert_same(got, want, "Pausing on the batched path", streams=False)


def _count_calls(sim) -> dict[str, int]:
    """Count every call that aligns the fleet, stages, dispatches or syncs telemetry for the whole fleet."""
    counts = {"align": 0, "stage": 0, "dispatch": 0, "sync_all": 0}

    def counted(owner, name, key):
        original = getattr(owner, name)

        def wrapper(*args, **kwargs):
            counts[key] += 1
            return original(*args, **kwargs)

        setattr(owner, name, wrapper)

    counted(sim, "_align_rollout_instances", "align")
    counted(sim, "_stage", "stage")
    counted(sim, "_dispatch_router", "dispatch")
    counted(sim.telemetry, "sync_all", "sync_all")
    return counts


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shape", [SHAPE, THUNDER_SHAPE], ids=["default", "thunder"])
def test_a_pause_and_a_resume_align_stage_dispatch_and_sync_nothing(backend, shape):
    """An alignment, a staging, a dispatch or a sync at a pause would be invisible to the final
    state on these fixtures, so the calls themselves are counted against the uninterrupted run."""
    times = _event_times(shape, backend)
    targets = [t + 1e-9 for t in times[:: max(1, len(times) // 40)]]
    plain = _sim(None, level="off", backend=backend, **shape)
    want = _count_calls(plain)
    plain.run()
    paused = _sim(None, level="off", backend=backend, **shape)
    got = _count_calls(paused)
    pauses = 0
    for target in targets:
        outcome = paused.run_until(target)
        if isinstance(outcome, SimResult):
            break
        pauses += outcome.t == target
    paused.run_until(math.inf)
    assert pauses > 10, "Too few targets produced a pause inside the engine loop."
    assert got == want, "Pausing or resuming changed how often the engine aligned, staged, dispatched or synced."


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shape", [SHAPE, THUNDER_SHAPE], ids=["default", "thunder"])
def test_a_target_exactly_on_an_event_commits_that_event(backend, shape):
    """Every event at or before the target is committed, so a target equal to an event's time includes it."""
    times = _event_times(shape, backend)
    sim = _sim(None, level="off", backend=backend, **shape)
    checked = 0
    for target in times[:: max(1, len(times) // 40)]:
        outcome = sim.run_until(target)
        if isinstance(outcome, SimResult):
            break
        assert sim.t >= target, f"The event at {target} was left uncommitted by a pause on it."
        checked += 1
    assert checked > 10, "Too few targets were checked."


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_dense_sweep_of_targets_changes_nothing(tmp_path, backend):
    """Targets across the whole run, so pauses land before, between and after training steps."""
    want = _replay(tmp_path / "plain", SHAPE, backend, "full", None)
    targets = [0.5 * i for i in range(1, 100)]
    got = _replay(tmp_path / "paused", SHAPE, backend, "full", targets)
    assert len(got.advanced) > 1, "Fewer than two pauses moved the clock."
    assert {pause.train_version for pause in got.advanced} > {0}, "No pause landed after a step published."
    _assert_same(got, want, "A dense sweep of pauses")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shape", [SHAPE, BACKLOG_SHAPE], ids=["default", "backlog"])
def test_pausing_on_the_batched_iteration_path_changes_nothing(backend, shape):
    """The path that commits runs of iterations, which only a run that writes no instance stream takes.

    With the instance stream off nothing is written, so this compares the gated
    values and the final digest and cannot compare streams.
    """
    boundaries = _boundaries(shape, backend, "off")
    want = _replay(None, shape, backend, "off", None)
    got = _replay(None, shape, backend, "off", _midpoints(boundaries))
    assert want.batches and got.batches, "This run does not batch iterations."
    assert want.batched > 0 and got.batched > 0, "No speculation committed a run of iterations."
    assert [pause.t for pause in got.advanced] == _midpoints(boundaries), "Some targets did not pause at their time."
    assert len(boundaries) > 3, "The fixture has too few round boundaries to be called many."
    _assert_same(got, want, "Pausing on the batched path", streams=False)


@pytest.mark.parametrize("backend", BACKENDS)
def test_pausing_while_generation_outpaces_training_changes_nothing(tmp_path, backend):
    """Pauses at boundaries where more groups are ready than a batch takes, so their order decides.

    The policy takes the first `batch_size` of `ready_groups` in list order. A
    pause that reordered the list would train different groups, which shows in
    the gated values, and one that only reordered the digest would show there.
    """
    boundaries = _boundaries(BACKLOG_SHAPE, backend, "full")
    want = _replay(tmp_path / "plain", BACKLOG_SHAPE, backend, "full", None)
    got = _replay(tmp_path / "paused", BACKLOG_SHAPE, backend, "full", _midpoints(boundaries))
    batch_size = 2
    assert [pause.t for pause in got.advanced] == _midpoints(boundaries), "Some targets did not pause at their time."
    assert len(boundaries) > 3, "The fixture has too few round boundaries to be called many."
    assert max(got.backlog) > batch_size, "No pause saw more ready groups than a batch takes."
    _assert_same(got, want, "Pausing under a backlog")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shape", [SHAPE, BACKLOG_SHAPE], ids=["default", "backlog"])
def test_the_livelock_counter_is_zero_at_every_pause(backend, shape):
    """Observe that no pause in these shapes leaves the livelock counter raised.

    This records the observation, it does not prove it. The counter is zero
    everywhere in these runs, not only at pauses, so a search for a healthy
    shape that raises it and recovers found none. A pause inside the engine
    loop leaves the counter as the round head set it, and both livelock
    checks return a result before the engine runs, so the counter never
    exceeds its limit at a pause.
    """
    boundaries = _boundaries(shape, backend, "off")
    targets = sorted({*_midpoints(boundaries), *(0.5 * i for i in range(1, 400))})
    want = _replay(None, shape, backend, "off", None)
    got = _replay(None, shape, backend, "off", targets)
    assert len(boundaries) > 3, "The fixture has too few round boundaries to be called many."
    assert [pause.t for pause in got.advanced] == [t for t in targets if t < want.gated[0]], (
        "Not every target before the run's end paused at its time."
    )
    assert set(got.idle) == {0}, "A pause left the livelock counter raised."
