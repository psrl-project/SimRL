"""Unit tests for `AgentProxy`'s session-router surface: `register_session`,
`end_session`, `apply_hang`, `apply_continue`, and `commit`'s hung diversion.
No `Simulator`, no engine, same isolation as `test_agent_proxy.py`.
"""

from __future__ import annotations

import pytest

from srl.component.agent import AgentProxy, Trajectory
from srl.component.agent.session import SESSION_HUNG, SESSION_RUNNING, STATUS_ENV
from srl.component.rollout.engine import Request
from srl.workload.agentic import ToolTurn

NO_VERSION = 0


def _traj(rid: int, tool_tokens: int = 1, tool_latency: float = 0.1, next_gen_len: int = 1) -> Trajectory:
    req = Request(rid=rid, prompt_len=4, target_len=4, v_traj=0)
    return Trajectory(
        request=req,
        pending_turns=[ToolTurn(tool_tokens=tool_tokens, tool_latency=tool_latency, next_gen_len=next_gen_len)],
    )


def _park(proxy: AgentProxy, traj: Trajectory, now: float = 0.0) -> Trajectory:
    assert traj.has_next_turn
    traj.begin_tool_call(now)
    proxy.accept(traj)
    return traj


class TestRegisterAndEndSession:
    def test_register_then_end_leaves_no_trace(self):
        proxy = AgentProxy()
        proxy.register_session(1)
        assert 1 in proxy.sessions
        proxy.end_session(1)
        assert 1 not in proxy.sessions

    def test_register_is_idempotent(self):
        proxy = AgentProxy()
        proxy.register_session(1)
        proxy.register_session(1)
        assert len(proxy.sessions) == 1

    def test_ending_an_unknown_session_is_a_harmless_noop(self):
        AgentProxy().end_session(99)  # must not raise


class TestHeldSessionInfos:
    def test_a_parked_trajectory_is_env_status_and_running(self):
        proxy = AgentProxy()
        _park(proxy, _traj(rid=1, tool_tokens=3))
        infos = proxy.held_session_infos()
        assert len(infos) == 1
        assert infos[0].session_id == 1
        assert infos[0].status == STATUS_ENV
        assert infos[0].hang_state == SESSION_RUNNING
        assert infos[0].total_tokens == 4  # prompt_len + generated, at park time

    def test_a_hung_trajectory_reports_hung(self):
        proxy = AgentProxy()
        _park(proxy, _traj(rid=1))
        proxy.apply_hang([1])
        proxy.speculate(NO_VERSION)
        proxy.commit()
        infos = proxy.held_session_infos()
        assert infos[0].session_id == 1
        assert infos[0].hang_state == SESSION_HUNG
        assert 1 in proxy.hung
        assert 1 not in proxy.pending


class TestApplyHang:
    def test_hanging_a_parked_session_takes_effect_immediately(self):
        proxy = AgentProxy()
        _park(proxy, _traj(rid=1))
        result = proxy.apply_hang([1])
        assert result.hung == [1]
        assert proxy.sessions[1].hang_state == SESSION_HUNG

    def test_hanging_a_session_never_registered_is_missing(self):
        proxy = AgentProxy()
        result = proxy.apply_hang([99])
        assert result.missing == [99]

    def test_hanging_a_still_generating_session_is_deferred(self):
        """Not yet in `pending` or `hung`: its turn is still running on an
        instance, so it can only be marked, matching PSRL's `inflight > 0`
        branch of `control_hang`."""
        proxy = AgentProxy()
        proxy.register_session(1)
        result = proxy.apply_hang([1])
        assert result.deferred == [1]
        assert proxy.sessions[1].marked_for_hang is True

    def test_a_deferred_mark_converts_to_hung_when_the_turn_parks(self):
        proxy = AgentProxy()
        proxy.register_session(1)
        proxy.apply_hang([1])
        _park(proxy, _traj(rid=1))
        assert proxy.sessions[1].hang_state == SESSION_HUNG
        assert proxy.sessions[1].marked_for_hang is False

    def test_hanging_an_already_hung_session_is_idempotent(self):
        proxy = AgentProxy()
        _park(proxy, _traj(rid=1))
        proxy.apply_hang([1])
        result = proxy.apply_hang([1])
        assert result.hung == [1]


class TestApplyContinue:
    def test_continuing_a_hung_session_returns_its_resumed_request(self):
        proxy = AgentProxy()
        traj = _park(proxy, _traj(rid=1, tool_tokens=2, next_gen_len=6))
        proxy.apply_hang([1])
        proxy.speculate(NO_VERSION)
        proxy.commit()
        assert 1 in proxy.hung

        resumed = proxy.apply_continue([(1, 7)])

        assert resumed == [traj.request]
        assert resumed[0].generated == 2
        assert resumed[0].instance_id == 7
        assert proxy.sessions[1].hang_state == SESSION_RUNNING
        assert 1 not in proxy.hung

    def test_continuing_an_unknown_or_not_hung_session_is_skipped(self):
        proxy = AgentProxy()
        assert proxy.apply_continue([(99, 0)]) == []


class TestCommitDivertsAHungSession:
    def test_commit_returns_none_and_moves_the_trajectory_to_hung(self):
        proxy = AgentProxy()
        traj = _park(proxy, _traj(rid=1, tool_tokens=2, next_gen_len=6))
        proxy.apply_hang([1])

        proxy.speculate(NO_VERSION)
        resumed = proxy.commit()

        assert resumed is None
        assert proxy.pending == {}
        assert proxy.hung == {1: traj}
        # `resume()` still ran: the tool call physically returned, only the
        # request's trip back to the router is withheld.
        assert traj.request.generated == 2

    def test_commit_of_a_running_session_is_unaffected(self):
        proxy = AgentProxy()
        traj = _park(proxy, _traj(rid=1))
        proxy.speculate(NO_VERSION)
        resumed = proxy.commit()
        assert resumed is traj.request
        assert proxy.hung == {}


class TestDiscardAlsoForgetsTheSession:
    def test_discarding_a_hung_trajectory_removes_it_and_its_session(self):
        proxy = AgentProxy()
        _park(proxy, _traj(rid=1))
        proxy.apply_hang([1])
        proxy.speculate(NO_VERSION)
        proxy.commit()
        assert 1 in proxy.hung

        proxy.discard(1)

        assert proxy.hung == {}
        assert 1 not in proxy.sessions


class TestSessionTickEvent:
    def test_speculate_reports_an_armed_tick_when_nothing_is_parked(self):
        from srl.component.agent import AgentEventKind

        proxy = AgentProxy()
        proxy.arm_tick(5.0)
        event = proxy.speculate(NO_VERSION)
        assert event.kind is AgentEventKind.SESSION_TICK
        assert event.t == 5.0
        assert event.tid == -1

    def test_a_tool_return_sorts_ahead_of_a_tick_at_the_same_instant(self):
        from srl.component.agent import AgentEventKind

        proxy = AgentProxy()
        proxy.arm_tick(0.1)
        _park(proxy, _traj(rid=1, tool_latency=0.1))
        event = proxy.speculate(NO_VERSION)
        assert event.kind is AgentEventKind.TOOL_RETURN
        assert event.tid == 1

    def test_commit_asserts_when_the_outstanding_event_is_a_tick(self):
        proxy = AgentProxy()
        proxy.arm_tick(1.0)
        proxy.speculate(NO_VERSION)
        with pytest.raises(AssertionError, match="tool return"):
            proxy.commit()
