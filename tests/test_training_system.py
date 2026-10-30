"""Unit tests for `TrainingSystem` in isolation.

The central property under test: once `start()` fixes a deadline,
`advance_one_event()` always returns that same answer, and `undo_last_event`/
`advance_to` -- which would only ever be called if something else could
invalidate that fixed answer -- assert instead of silently no-op.
"""

from __future__ import annotations

import pytest

from srl.component.training import TrainEvent, TrainingSystem


class TestIdle:
    def test_advance_one_event_is_none_before_start(self):
        assert TrainingSystem().advance_one_event() is None


class TestStartAndFire:
    def test_advance_one_event_returns_the_fixed_deadline(self):
        ts = TrainingSystem()
        ts.start(deadline=5.0)
        assert ts.advance_one_event() == TrainEvent(t=5.0)

    def test_repeated_advance_calls_return_the_identical_answer(self):
        """Nothing in the simulation can change a training step's duration
        once it starts -- re-asking must be a stable no-op, not a
        recomputation."""
        ts = TrainingSystem()
        ts.start(deadline=5.0)
        assert ts.advance_one_event() == ts.advance_one_event() == TrainEvent(t=5.0)

    def test_commit_returns_to_idle(self):
        ts = TrainingSystem()
        ts.start(deadline=5.0)
        ts.commit_last_event()
        assert ts.advance_one_event() is None

    def test_start_can_be_called_again_once_idle(self):
        ts = TrainingSystem()
        ts.start(deadline=5.0)
        ts.commit_last_event()
        ts.start(deadline=12.0)
        assert ts.advance_one_event() == TrainEvent(t=12.0)

    def test_start_while_already_training_asserts(self):
        ts = TrainingSystem()
        ts.start(deadline=5.0)
        with pytest.raises(AssertionError):
            ts.start(deadline=6.0)


class TestNeverUndoneOrSkipped:
    def test_undo_last_event_asserts(self):
        ts = TrainingSystem()
        ts.start(deadline=5.0)
        with pytest.raises(AssertionError):
            ts.undo_last_event()

    def test_undo_last_event_asserts_even_when_idle(self):
        with pytest.raises(AssertionError):
            TrainingSystem().undo_last_event()

    def test_advance_to_asserts(self):
        ts = TrainingSystem()
        ts.start(deadline=5.0)
        with pytest.raises(AssertionError):
            ts.advance_to(1.0)

    def test_advance_to_asserts_even_when_idle(self):
        with pytest.raises(AssertionError):
            TrainingSystem().advance_to(1.0)
