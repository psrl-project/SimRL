"""Unit tests for `TrainingSystem` in isolation.

The central property under test: once `start()` fixes a deadline, `speculate()`
always returns that same answer, `has_speculation` stays False because no other
component can revise it, and `rollback` -- which would only ever be called if
something could -- asserts instead of silently no-opping. `advance_to` does not
exist at all, for the reason the class docstring gives.
"""

from __future__ import annotations

import pytest

from srl.component.base import Component
from srl.component.rollout.engine import ComponentKind, Request
from srl.component.training import TrainEvent, TrainingStep, TrainingSystem
from srl.cost.training import TrainingCostEstimate, TrainingWorkload

NO_VERSION = 0
"""`speculate`'s `version` argument. Meaningless here: this component generates
no tokens, so it has nothing to tag with a weight version."""


def _step(deadline: float) -> TrainingStep:
    """A priced step. Only `deadline` matters to this component -- the rest is
    carried for `Simulator._finish_training` to report when the step fires, and
    is what lets the training event do its own work instead of breaking out of
    the loop to reach the driver's locals."""
    return TrainingStep(
        batch=[Request(rid=0, prompt_len=4, target_len=8, v_traj=0)],
        deadline=deadline,
        started_at=0.0,
        dropped_before=0,
        estimate=TrainingCostEstimate(latency_s=1.0, peak_memory_bytes=0, diagnostics={}),
        workload=TrainingWorkload(sequence_lengths=(8,), micro_batch_size=1),
        train_time=1.0,
        sync_time=0.0,
        recompute_time=0.0,
        total_tokens=8,
        rollout_to_train_time=0.0,
        train_to_rollout_time=0.0,
        n_interrupted=0,
        interrupted_reprefill_tokens=0,
    )


class TestIsAComponent:
    def test_identifies_itself_for_a_queue_entry(self):
        ts = TrainingSystem()
        assert isinstance(ts, Component)
        assert ts.kind is ComponentKind.TRAINING_SYSTEM
        assert ts.cid == 0


class TestIdle:
    def test_speculate_is_none_before_start(self):
        assert TrainingSystem().speculate(NO_VERSION) is None


class TestStartAndFire:
    def test_speculate_returns_the_fixed_deadline(self):
        ts = TrainingSystem()
        ts.start(_step(5.0))
        assert ts.speculate(NO_VERSION) == TrainEvent(t=5.0)

    def test_repeated_speculate_calls_return_the_identical_answer(self):
        """Nothing in the simulation can change a training step's duration
        once it starts -- re-asking must be a stable no-op, not a
        recomputation."""
        ts = TrainingSystem()
        ts.start(_step(5.0))
        assert ts.speculate(NO_VERSION) == ts.speculate(NO_VERSION) == TrainEvent(t=5.0)

    def test_commit_returns_to_idle(self):
        ts = TrainingSystem()
        ts.start(_step(5.0))
        ts.commit()
        assert ts.speculate(NO_VERSION) is None

    def test_commit_hands_nothing_back_to_the_router(self):
        """Only the agent proxy returns a request from `commit`: a finished
        training step puts no work back in play."""
        ts = TrainingSystem()
        ts.start(_step(5.0))
        assert ts.commit() is None

    def test_start_can_be_called_again_once_idle(self):
        ts = TrainingSystem()
        ts.start(_step(5.0))
        ts.commit()
        ts.start(_step(12.0))
        assert ts.speculate(NO_VERSION) == TrainEvent(t=12.0)

    def test_start_while_already_training_asserts(self):
        ts = TrainingSystem()
        ts.start(_step(5.0))
        with pytest.raises(AssertionError):
            ts.start(_step(6.0))


class TestHoldsTheStepNotJustTheDeadline:
    """The component carries the whole in-progress step. That is what lets the
    engine loop's training branch publish and report it when the event fires,
    instead of breaking out to reach `Simulator`'s locals -- which is why the
    event used to look like it was not being used."""

    def test_idle_means_no_step(self):
        ts = TrainingSystem()
        assert ts.is_idle
        assert ts.step is None
        ts.start(_step(5.0))
        assert not ts.is_idle
        assert ts.step is not None

    def test_the_step_survives_until_commit_clears_it(self):
        ts = TrainingSystem()
        step = _step(5.0)
        ts.start(step)
        assert ts.step is step, "the same object, so the reporter sees what was priced"
        ts.commit()
        assert ts.step is None
        assert ts.is_idle

    def test_the_deadline_the_queue_sees_is_the_step_s_own(self):
        """`_run_engine` asserts the popped entry's time equals
        `step.deadline`, so these two must not be able to disagree."""
        ts = TrainingSystem()
        ts.start(_step(7.25))
        event = ts.speculate(NO_VERSION)
        assert event is not None
        assert event.t == ts.step.deadline == 7.25


class TestNeverUndoneOrSkipped:
    def test_has_speculation_is_false_even_while_training(self):
        """A scheduled deadline is a known fact, not a guess. An invalidation
        loop keyed on `has_speculation` therefore skips this component without
        needing a rule that says to."""
        ts = TrainingSystem()
        assert not ts.has_speculation
        ts.start(_step(5.0))
        assert not ts.has_speculation

    def test_rollback_asserts(self):
        ts = TrainingSystem()
        ts.start(_step(5.0))
        with pytest.raises(AssertionError):
            ts.rollback()

    def test_rollback_asserts_even_when_idle(self):
        with pytest.raises(AssertionError):
            TrainingSystem().rollback()

    def test_has_no_advance_to(self):
        """Alignment is a rollout-instance operation. This component has no clock
        to fast-forward, so the method does not exist rather than existing to
        refuse."""
        assert not hasattr(TrainingSystem(), "advance_to")
