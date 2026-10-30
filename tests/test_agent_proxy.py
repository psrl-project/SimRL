"""Unit tests for `AgentProxy` in isolation -- no Simulator, no engine queue involved.

Exercises exactly the "targeted undo" contract the plan depends on: advancing
is pure (no snapshot needed), a competing commit elsewhere only ever needs
`undo_last_event` + a fresh `advance_one_event` on this one component, never
anything from a `RolloutInstance`.
"""

from __future__ import annotations

import pytest

from srl.component.agent import AgentEvent, AgentProxy, Trajectory
from srl.component.rollout.engine import Request
from srl.workload.agentic import ToolTurn


def _traj(rid: int, tool_tokens: int, tool_latency: float, next_gen_len: int) -> Trajectory:
    req = Request(rid=rid, prompt_len=4, target_len=4, v_traj=0)
    return Trajectory(
        request=req,
        pending_turns=[ToolTurn(tool_tokens=tool_tokens, tool_latency=tool_latency, next_gen_len=next_gen_len)],
    )


class TestAddCall:
    def test_parks_and_registers_in_pending(self):
        proxy = AgentProxy()
        traj = _traj(rid=1, tool_tokens=2, tool_latency=0.1, next_gen_len=6)
        assert proxy.add_call(traj, now=0.0) is True
        assert proxy.pending == {1: traj}

    def test_a_trajectory_with_no_more_turns_is_not_registered(self):
        proxy = AgentProxy()
        req = Request(rid=1, prompt_len=4, target_len=4, v_traj=0)
        traj = Trajectory(request=req)  # no pending_turns
        assert proxy.add_call(traj, now=0.0) is False
        assert proxy.pending == {}


class TestAdvanceOneEvent:
    def test_empty_pending_returns_none(self):
        assert AgentProxy().advance_one_event() is None

    def test_returns_the_earliest_of_several_pending_calls(self):
        proxy = AgentProxy()
        a = _traj(rid=1, tool_tokens=1, tool_latency=0.10, next_gen_len=1)
        b = _traj(rid=2, tool_tokens=1, tool_latency=0.05, next_gen_len=1)
        proxy.add_call(a, now=0.0)
        proxy.add_call(b, now=0.0)
        event = proxy.advance_one_event()
        assert event == AgentEvent(t=0.05, tid=2)


class TestTargetedUndo:
    """The exact scenario the plan's undo-scope table calls out: a competing
    event elsewhere means this component's speculation gets undone and
    re-advanced -- nothing more is needed, no RolloutInstance is involved."""

    def test_undo_then_readvance_picks_up_a_newly_added_sooner_call(self):
        proxy = AgentProxy()
        proxy.add_call(_traj(rid=1, tool_tokens=1, tool_latency=0.10, next_gen_len=1), now=0.0)
        first = proxy.advance_one_event()
        assert first.tid == 1

        # A park happens elsewhere in the fleet, adding a sooner call.
        proxy.undo_last_event()
        proxy.add_call(_traj(rid=2, tool_tokens=1, tool_latency=0.01, next_gen_len=1), now=0.0)
        second = proxy.advance_one_event()
        assert second == AgentEvent(t=0.01, tid=2)

    def test_undo_without_a_prior_advance_is_a_harmless_noop(self):
        AgentProxy().undo_last_event()  # must not raise


class TestCommitLastEvent:
    def test_resumes_the_advanced_trajectory_and_removes_it_from_pending(self):
        proxy = AgentProxy()
        traj = _traj(rid=1, tool_tokens=2, tool_latency=0.1, next_gen_len=6)
        proxy.add_call(traj, now=0.0)
        proxy.advance_one_event()

        resumed = proxy.commit_last_event()

        assert resumed is traj.request
        assert resumed.generated == 2
        assert resumed.target_len == 4 + 2 + 6
        assert proxy.pending == {}

    def test_only_commits_the_one_that_was_actually_advanced(self):
        proxy = AgentProxy()
        a = _traj(rid=1, tool_tokens=1, tool_latency=0.10, next_gen_len=1)
        b = _traj(rid=2, tool_tokens=1, tool_latency=0.05, next_gen_len=1)
        proxy.add_call(a, now=0.0)
        proxy.add_call(b, now=0.0)
        proxy.advance_one_event()  # picks b (earlier)

        resumed = proxy.commit_last_event()

        assert resumed.rid == 2
        assert proxy.pending == {1: a}

    def test_commit_without_a_prior_advance_asserts(self):
        with pytest.raises(AssertionError):
            AgentProxy().commit_last_event()


class TestAdvanceTo:
    def test_passes_when_nothing_pending_fires_before_t(self):
        proxy = AgentProxy()
        proxy.add_call(_traj(rid=1, tool_tokens=1, tool_latency=0.10, next_gen_len=1), now=0.0)
        proxy.advance_to(0.05)  # must not raise

    def test_asserts_when_it_would_skip_a_pending_call(self):
        proxy = AgentProxy()
        proxy.add_call(_traj(rid=1, tool_tokens=1, tool_latency=0.10, next_gen_len=1), now=0.0)
        with pytest.raises(AssertionError):
            proxy.advance_to(0.20)

    def test_passes_trivially_when_nothing_is_pending(self):
        AgentProxy().advance_to(100.0)  # must not raise
