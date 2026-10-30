"""Unit tests for `Trajectory`/`PendingToolCall` in isolation, no Simulator involved."""

from __future__ import annotations

import pytest

from srl.component.agent import PendingToolCall, Trajectory
from srl.component.rollout.engine import ReqStatus, Request
from srl.workload.agentic import ToolTurn


def _req(rid: int = 0, prompt_len: int = 4, target_len: int = 4) -> Request:
    return Request(rid=rid, prompt_len=prompt_len, target_len=target_len, v_traj=0)


def _finish(req: Request) -> None:
    """Mirror what `_retire` does to a request's status fields on completion."""
    req.status = ReqStatus.DONE
    req.complete_time = 1.0
    req.prefilled = req.generated


class TestTid:
    def test_tid_is_the_wrapped_requests_rid(self):
        req = _req(rid=7)
        traj = Trajectory(request=req)
        assert traj.tid == 7

    def test_tid_tracks_the_request_not_a_copy(self):
        """No independent id is ever allocated -- it's a live alias."""
        req = _req(rid=3)
        traj = Trajectory(request=req)
        req.rid = 9  # pathological, but proves there's no cached/duplicated value
        assert traj.tid == 9


class TestParkForNextTurn:
    def test_no_pending_turns_returns_false_and_touches_nothing(self):
        req = _req()
        req.generated = 4
        _finish(req)
        traj = Trajectory(request=req)
        assert traj.park_for_next_turn(now=1.0) is False
        assert traj.tool_wait is None
        assert req.status is ReqStatus.DONE  # untouched

    def test_one_pending_turn_parks_and_sets_wait_state(self):
        req = _req()
        req.generated = 4
        _finish(req)
        turn = ToolTurn(tool_tokens=2, tool_latency=0.04, next_gen_len=6)
        traj = Trajectory(request=req, pending_turns=[turn])

        parked = traj.park_for_next_turn(now=0.5)

        assert parked is True
        assert req.status is ReqStatus.WAITING
        assert req.complete_time is None
        assert req.prefilled == 0
        assert traj.tool_wait == PendingToolCall(fire_time=0.54, tool_tokens=2, next_gen_len=6)
        assert traj.pending_turns == []

    def test_pops_turns_in_order_and_runs_out_on_the_last_one(self):
        req = _req()
        turns = [
            ToolTurn(tool_tokens=1, tool_latency=0.01, next_gen_len=1),
            ToolTurn(tool_tokens=2, tool_latency=0.02, next_gen_len=2),
        ]
        traj = Trajectory(request=req, pending_turns=list(turns))

        assert traj.park_for_next_turn(now=0.0) is True
        assert traj.tool_wait.tool_tokens == 1
        assert traj.pending_turns == [turns[1]]

        traj.tool_wait = None  # as _run_engine would, once this turn's resume() ran
        assert traj.park_for_next_turn(now=0.0) is True
        assert traj.tool_wait.tool_tokens == 2
        assert traj.pending_turns == []

        traj.tool_wait = None
        assert traj.park_for_next_turn(now=0.0) is False


class TestResume:
    def test_folds_tool_tokens_and_next_turn_budget_into_the_request(self):
        req = _req(prompt_len=4, target_len=4)
        req.generated = 4
        traj = Trajectory(request=req)
        traj.tool_wait = PendingToolCall(fire_time=0.54, tool_tokens=2, next_gen_len=6)

        traj.resume()

        assert req.generated == 6  # +tool_tokens only; next_gen_len is budget, not generated yet
        assert req.target_len == 12  # 4 (original) + 2 (tool) + 6 (next turn)
        assert traj.tool_wait is None

    def test_resume_without_a_pending_call_asserts(self):
        traj = Trajectory(request=_req())
        with pytest.raises(AssertionError):
            traj.resume()
