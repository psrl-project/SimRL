"""Unit tests for `AgentProxy` in isolation -- no Simulator, no engine queue involved.

Exercises exactly the "targeted undo" contract the plan depends on: speculating
is pure (no undo log needed), a competing commit elsewhere only ever needs
`rollback` + a fresh `speculate` on this one component, never anything from a
`RolloutInstance`.
"""

from __future__ import annotations

import pytest

from srl.component.agent import AgentEvent, AgentProxy, Trajectory
from srl.component.base import Component
from srl.component.rollout.engine import ComponentKind, Request
from srl.workload.agentic import ToolTurn

NO_VERSION = 0
"""`speculate`'s `version` argument. Meaningless here: this component generates
no tokens, so it has nothing to tag with a weight version."""


def _traj(rid: int, tool_tokens: int, tool_latency: float, next_gen_len: int) -> Trajectory:
    req = Request(rid=rid, prompt_len=4, target_len=4, v_traj=0)
    return Trajectory(
        request=req,
        pending_turns=[ToolTurn(tool_tokens=tool_tokens, tool_latency=tool_latency, next_gen_len=next_gen_len)],
    )


def _park(proxy: AgentProxy, traj: Trajectory, now: float = 0.0) -> Trajectory:
    """Start the call and hand it over, which is what `_park_for_tool_call` does.

    Two steps rather than one on purpose: whether the turn ending is a handoff
    is the trajectory's question (`has_next_turn`), so the proxy's `accept` is
    unconditional and takes a call that already exists.
    """
    assert traj.has_next_turn
    traj.begin_tool_call(now)
    proxy.accept(traj)
    return traj


class TestIsAComponent:
    def test_identifies_itself_for_a_queue_entry(self):
        proxy = AgentProxy()
        assert isinstance(proxy, Component)
        assert proxy.kind is ComponentKind.AGENT_PROXY
        assert proxy.cid == 0


class TestAccept:
    def test_registers_a_started_call(self):
        proxy = AgentProxy()
        traj = _traj(rid=1, tool_tokens=2, tool_latency=0.1, next_gen_len=6)
        _park(proxy, traj, now=0.0)
        assert proxy.pending == {1: traj}

    def test_accepting_a_trajectory_with_no_started_call_asserts(self):
        """`accept` is unconditional, which is only safe because the caller has
        already started the call. Skipping that step should fail here, saying
        so, rather than inside `speculate` on a missing `fire_time`."""
        proxy = AgentProxy()
        traj = Trajectory(request=Request(rid=1, prompt_len=4, target_len=4, v_traj=0))
        assert not traj.has_next_turn
        with pytest.raises(AssertionError, match="begin_tool_call"):
            proxy.accept(traj)
        assert proxy.pending == {}


class TestDiscard:
    """A written-off rid must stop being waited on. Without this the call still
    fires and `commit` hands its request back to the router, which places it and
    generates tokens for a response the simulator has already dropped."""

    def test_removes_the_parked_trajectory(self):
        proxy = AgentProxy()
        _park(proxy, _traj(rid=1, tool_tokens=1, tool_latency=0.1, next_gen_len=1))
        proxy.discard(1)
        assert proxy.pending == {}
        assert proxy.speculate(NO_VERSION) is None

    def test_discarding_the_speculated_one_clears_the_speculation(self):
        proxy = AgentProxy()
        _park(proxy, _traj(rid=1, tool_tokens=1, tool_latency=0.1, next_gen_len=1))
        proxy.speculate(NO_VERSION)
        assert proxy.has_speculation
        proxy.discard(1)
        assert not proxy.has_speculation

    def test_discarding_another_one_leaves_the_speculation_alone(self):
        proxy = AgentProxy()
        _park(proxy, _traj(rid=1, tool_tokens=1, tool_latency=0.05, next_gen_len=1))
        _park(proxy, _traj(rid=2, tool_tokens=1, tool_latency=0.50, next_gen_len=1))
        event = proxy.speculate(NO_VERSION)
        assert event.tid == 1

        proxy.discard(2)

        assert proxy.has_speculation
        assert proxy.speculate(NO_VERSION) == event

    def test_discarding_an_unknown_rid_is_a_harmless_noop(self):
        """`_discard` widens to whole prompt groups, so most members it names
        were never parked at all."""
        proxy = AgentProxy()
        _park(proxy, _traj(rid=1, tool_tokens=1, tool_latency=0.1, next_gen_len=1))
        proxy.discard(99)
        assert set(proxy.pending) == {1}


class TestSpeculate:
    def test_empty_pending_returns_none(self):
        assert AgentProxy().speculate(NO_VERSION) is None

    def test_returns_the_earliest_of_several_pending_calls(self):
        proxy = AgentProxy()
        a = _traj(rid=1, tool_tokens=1, tool_latency=0.10, next_gen_len=1)
        b = _traj(rid=2, tool_tokens=1, tool_latency=0.05, next_gen_len=1)
        _park(proxy, a, now=0.0)
        _park(proxy, b, now=0.0)
        event = proxy.speculate(NO_VERSION)
        assert event == AgentEvent(t=0.05, tid=2)

    def test_re_asking_an_unchanged_proxy_returns_the_same_call(self):
        """The idempotence `Component` requires: a loop that did not invalidate
        this component may re-ask it and must get its outstanding answer back."""
        proxy = AgentProxy()
        _park(proxy, _traj(rid=1, tool_tokens=1, tool_latency=0.10, next_gen_len=1), now=0.0)
        assert proxy.speculate(NO_VERSION) == proxy.speculate(NO_VERSION)


class TestHasSpeculation:
    def test_false_until_something_is_speculated_and_false_again_after_commit(self):
        proxy = AgentProxy()
        assert not proxy.has_speculation
        _park(proxy, _traj(rid=1, tool_tokens=2, tool_latency=0.1, next_gen_len=6), now=0.0)
        assert not proxy.has_speculation, "parking alone hands nothing to the queue"
        proxy.speculate(NO_VERSION)
        assert proxy.has_speculation
        proxy.commit()
        assert not proxy.has_speculation

    def test_false_again_after_rollback(self):
        proxy = AgentProxy()
        _park(proxy, _traj(rid=1, tool_tokens=2, tool_latency=0.1, next_gen_len=6), now=0.0)
        proxy.speculate(NO_VERSION)
        proxy.rollback()
        assert not proxy.has_speculation
        assert proxy.pending, "rollback drops the pointer, never the parked call itself"


class TestTargetedUndo:
    """The exact scenario the plan's undo-scope table calls out: a competing
    event elsewhere means this component's speculation gets rolled back and
    re-speculated -- nothing more is needed, no RolloutInstance is involved."""

    def test_rollback_then_respeculate_picks_up_a_newly_added_sooner_call(self):
        proxy = AgentProxy()
        _park(proxy, _traj(rid=1, tool_tokens=1, tool_latency=0.10, next_gen_len=1), now=0.0)
        first = proxy.speculate(NO_VERSION)
        assert first.tid == 1

        # A park happens elsewhere in the fleet, adding a sooner call.
        proxy.rollback()
        _park(proxy, _traj(rid=2, tool_tokens=1, tool_latency=0.01, next_gen_len=1), now=0.0)
        second = proxy.speculate(NO_VERSION)
        assert second == AgentEvent(t=0.01, tid=2)

    def test_rollback_without_a_prior_speculate_is_a_harmless_noop(self):
        AgentProxy().rollback()  # must not raise


class TestCommit:
    def test_resumes_the_speculated_trajectory_and_removes_it_from_pending(self):
        proxy = AgentProxy()
        traj = _traj(rid=1, tool_tokens=2, tool_latency=0.1, next_gen_len=6)
        _park(proxy, traj, now=0.0)
        proxy.speculate(NO_VERSION)

        resumed = proxy.commit()

        assert resumed is traj.request
        assert resumed.generated == 2
        assert resumed.target_len == 4 + 2 + 6
        assert proxy.pending == {}

    def test_only_commits_the_one_that_was_actually_speculated(self):
        proxy = AgentProxy()
        a = _traj(rid=1, tool_tokens=1, tool_latency=0.10, next_gen_len=1)
        b = _traj(rid=2, tool_tokens=1, tool_latency=0.05, next_gen_len=1)
        _park(proxy, a, now=0.0)
        _park(proxy, b, now=0.0)
        proxy.speculate(NO_VERSION)  # picks b (earlier)

        resumed = proxy.commit()

        assert resumed.rid == 2
        assert proxy.pending == {1: a}

    def test_commit_without_a_prior_speculate_asserts(self):
        with pytest.raises(AssertionError):
            AgentProxy().commit()


class TestHasNoAdvanceTo:
    def test_the_method_does_not_exist(self):
        """Every pending call stores an absolute `fire_time`, so nothing here
        accumulates with time and there is no clock to fast-forward. Aligning the
        fleet is a rollout-instance operation. The invariant a fast-forward would
        have checked is already guaranteed by the shared queue's ordering."""
        assert not hasattr(AgentProxy(), "advance_to")
