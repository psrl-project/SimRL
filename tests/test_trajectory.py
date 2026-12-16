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


class TestHasNextTurn:
    """The query half. It must answer without changing anything, since the
    caller uses it to tell a handoff from a real completion."""

    def test_false_with_no_pending_turns(self):
        req = _req()
        req.generated = 4
        _finish(req)
        traj = Trajectory(request=req)
        assert traj.has_next_turn is False
        assert traj.tool_wait is None
        assert req.status is ReqStatus.DONE  # untouched

    def test_true_with_a_pending_turn_and_asking_twice_changes_nothing(self):
        turn = ToolTurn(tool_tokens=2, tool_latency=0.04, next_gen_len=6)
        traj = Trajectory(request=_req(), pending_turns=[turn])
        assert traj.has_next_turn is True
        assert traj.has_next_turn is True
        assert traj.pending_turns == [turn]
        assert traj.tool_wait is None


class TestBeginToolCall:
    def test_parks_and_sets_wait_state(self):
        req = _req()
        req.generated = 4
        _finish(req)
        turn = ToolTurn(tool_tokens=2, tool_latency=0.04, next_gen_len=6)
        traj = Trajectory(request=req, pending_turns=[turn])

        traj.begin_tool_call(now=0.5)

        assert req.status is ReqStatus.WAITING
        assert req.complete_time is None
        assert req.prefilled == 0
        assert traj.tool_wait == PendingToolCall(fire_time=0.54, tool_tokens=2, next_gen_len=6)
        assert traj.pending_turns == []

    def test_resets_prefilled_even_when_the_turn_left_it_nonzero(self):
        """`_retire`, unlike `_release`, leaves `prefilled` at its
        pre-completion value, and a non-zero `prefilled` makes the next
        `add_request` skip the prefix-hit lookup entirely. Pinned on its own
        because it is a silent loss of cross-turn KV reuse, not a crash."""
        req = _req()
        req.generated = 4
        _finish(req)
        req.prefilled = 37
        traj = Trajectory(
            request=req,
            pending_turns=[ToolTurn(tool_tokens=1, tool_latency=0.01, next_gen_len=1)],
        )

        traj.begin_tool_call(now=0.0)

        assert req.prefilled == 0

    def test_pops_turns_in_order_and_runs_out_on_the_last_one(self):
        req = _req()
        turns = [
            ToolTurn(tool_tokens=1, tool_latency=0.01, next_gen_len=1),
            ToolTurn(tool_tokens=2, tool_latency=0.02, next_gen_len=2),
        ]
        traj = Trajectory(request=req, pending_turns=list(turns))

        assert traj.has_next_turn is True
        traj.begin_tool_call(now=0.0)
        assert traj.tool_wait.tool_tokens == 1
        assert traj.pending_turns == [turns[1]]

        traj.tool_wait = None  # as _run_engine would, once this turn's resume() ran
        assert traj.has_next_turn is True
        traj.begin_tool_call(now=0.0)
        assert traj.tool_wait.tool_tokens == 2
        assert traj.pending_turns == []

        traj.tool_wait = None
        assert traj.has_next_turn is False

    def test_beginning_a_call_with_no_turn_left_asserts(self):
        """Splitting the query from the mutation means a caller can skip the
        query. It should fail here and say so, not later and somewhere else."""
        traj = Trajectory(request=_req())
        with pytest.raises(AssertionError, match="has_next_turn"):
            traj.begin_tool_call(now=0.0)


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
