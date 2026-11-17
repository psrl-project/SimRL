"""Session schedulers, tested on synthetic `InstanceCapacity`/`SessionInfo`
snapshots. A scheduler is a pure function of those two lists, so none of this
needs an engine or a `Simulator`.
"""

from __future__ import annotations

import pytest

from srl.component.agent.session import (
    SESSION_HUNG,
    SESSION_RUNNING,
    SESSION_SCHEDULER_REGISTRY,
    STATUS_ENV,
    STATUS_GENERATE,
    InstanceCapacity,
    PassthroughScheduler,
    SessionInfo,
    ThunderAgentOriginalScheduler,
    ThunderAgentScheduler,
    build_session_scheduler,
)


def _cap(instance_id: int, total: int, used: int) -> InstanceCapacity:
    return InstanceCapacity(instance_id=instance_id, total_kv_tokens=total, used_tokens=used)


def _session(
    sid: int,
    instance_id: int | None,
    total_tokens: int,
    status: str = STATUS_ENV,
    hang_state: str = SESSION_RUNNING,
) -> SessionInfo:
    return SessionInfo(
        session_id=sid,
        instance_id=instance_id,
        status=status,
        hang_state=hang_state,
        total_tokens=total_tokens,
    )


class TestRegistry:
    def test_every_built_in_scheduler_is_registered(self):
        assert set(SESSION_SCHEDULER_REGISTRY) == {
            "passthrough",
            "thunder_agent",
            "thunder_agent_original",
        }

    def test_build_by_name(self):
        assert isinstance(build_session_scheduler("passthrough"), PassthroughScheduler)
        assert isinstance(build_session_scheduler("thunder_agent"), ThunderAgentScheduler)
        assert isinstance(
            build_session_scheduler("thunder_agent_original"),
            ThunderAgentOriginalScheduler,
        )

    def test_unknown_name_raises_listing_available(self):
        with pytest.raises(KeyError, match="passthrough"):
            build_session_scheduler("made_up")


class TestPassthrough:
    def test_never_hangs_or_continues_anything(self):
        scheduler = PassthroughScheduler()
        instances = [_cap(0, total=1000, used=900)]
        sessions = [_session(1, 0, total_tokens=500, status=STATUS_GENERATE)]
        assert scheduler.decide(instances, sessions) == ([], [])

    def test_check_interval_is_zero(self):
        assert PassthroughScheduler().check_interval_in_ms == 0.0


class TestThunderAgentHang:
    def test_no_hang_when_capacity_is_not_exceeded(self):
        scheduler = ThunderAgentScheduler(buffer_per_session=0)
        instances = [_cap(0, total=1000, used=900)]
        sessions = [_session(1, 0, total_tokens=500, status=STATUS_GENERATE)]
        to_hang, to_continue = scheduler.decide(instances, sessions)
        assert to_hang == []
        assert to_continue == []

    def test_hangs_the_smallest_env_session_first(self):
        """Env status before generate status, smallest `total_tokens` first in
        each, PSRL's `_hang_order`. `used_tokens` matches the one generating
        session's own footprint, so the shared-prefix credit is zero and does
        not mask the overflow."""
        scheduler = ThunderAgentScheduler(buffer_per_session=0, env_token_weight=1.0)
        instances = [_cap(0, total=100, used=80)]
        sessions = [
            _session(1, 0, total_tokens=80, status=STATUS_GENERATE),
            _session(2, 0, total_tokens=10, status=STATUS_ENV),
            _session(3, 0, total_tokens=50, status=STATUS_ENV),
        ]
        to_hang, _ = scheduler.decide(instances, sessions)
        # used = 80 (generate) + 10 + 50 (env) = 140 > 100: hang env sessions,
        # smallest first, until remaining >= 0.
        assert to_hang == [2, 3]

    def test_hangs_generate_status_only_after_env_status_is_exhausted(self):
        scheduler = ThunderAgentScheduler(buffer_per_session=0, env_token_weight=1.0)
        instances = [_cap(0, total=50, used=80)]
        sessions = [
            _session(1, 0, total_tokens=80, status=STATUS_GENERATE),
            _session(2, 0, total_tokens=10, status=STATUS_ENV),
        ]
        to_hang, _ = scheduler.decide(instances, sessions)
        assert to_hang == [2, 1]

    def test_shared_prefix_credit_reduces_what_must_be_hung(self):
        """`shared = max(0, generate_tokens_full - used_tokens)` is subtracted
        from `active`, so a run with real KV reuse needs fewer sessions hung
        than the naive token sum would suggest."""
        scheduler = ThunderAgentScheduler(buffer_per_session=0)
        # generate_tokens_full=100, used_tokens=60 -> shared=40, so `used`
        # (100 - 40 + 0 buffer) == 60 <= total_kv_tokens=60: nothing to hang.
        instances = [_cap(0, total=60, used=60)]
        sessions = [_session(1, 0, total_tokens=100, status=STATUS_GENERATE)]
        to_hang, _ = scheduler.decide(instances, sessions)
        assert to_hang == []

    def test_already_hung_sessions_are_not_hung_again(self):
        scheduler = ThunderAgentScheduler(buffer_per_session=0)
        instances = [_cap(0, total=100, used=0)]
        sessions = [_session(1, 0, total_tokens=500, status=STATUS_ENV, hang_state=SESSION_HUNG)]
        to_hang, _ = scheduler.decide(instances, sessions)
        assert to_hang == []

    def test_invalid_continue_scope_raises(self):
        with pytest.raises(ValueError, match="bucketed or global"):
            ThunderAgentScheduler(continue_scope="made_up")

    def test_invalid_hang_generate_mode_raises(self):
        with pytest.raises(ValueError, match="deferred or abort"):
            ThunderAgentScheduler(hang_generate_mode="made_up")


class TestThunderAgentContinueBucketed:
    def test_readmits_a_hung_session_with_room_on_its_own_instance(self):
        scheduler = ThunderAgentScheduler(buffer_per_session=10, continue_scope="bucketed")
        instances = [_cap(0, total=1000, used=0)]
        sessions = [_session(1, 0, total_tokens=50, status=STATUS_ENV, hang_state=SESSION_HUNG)]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == [(1, 0)]

    def test_does_not_readmit_past_capacity(self):
        """A still-generating sibling session is what actually occupies the
        instance's capacity here: a hung session itself holds no KV, so it
        contributes nothing to `remaining` on its own. Capacity is exactly
        exhausted by the generating session alone, leaving no room to
        readmit the hung one."""
        scheduler = ThunderAgentScheduler(buffer_per_session=10, continue_scope="bucketed")
        instances = [_cap(0, total=100, used=90)]
        sessions = [
            _session(2, 0, total_tokens=90, status=STATUS_GENERATE),
            _session(1, 0, total_tokens=50, status=STATUS_ENV, hang_state=SESSION_HUNG),
        ]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == []

    def test_stays_on_the_sessions_own_instance(self):
        scheduler = ThunderAgentScheduler(buffer_per_session=0, continue_scope="bucketed")
        instances = [_cap(0, total=1000, used=500), _cap(1, total=1000, used=0)]
        sessions = [_session(1, 0, total_tokens=50, status=STATUS_ENV, hang_state=SESSION_HUNG)]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == [(1, 0)]


class TestThunderAgentContinueGlobal:
    def test_places_the_largest_selected_session_on_the_emptiest_instance(self):
        """Instance 0 is crowded by a generating sibling (10 tokens left),
        instance 1 is empty (100 tokens left): the larger hung candidate (90)
        goes to the emptier instance, and the smaller one (20) no longer fits
        anywhere once it has."""
        scheduler = ThunderAgentScheduler(buffer_per_session=0, continue_scope="global")
        instances = [_cap(0, total=100, used=90), _cap(1, total=100, used=0)]
        sessions = [
            _session(10, 0, total_tokens=90, status=STATUS_GENERATE),
            _session(1, 0, total_tokens=20, status=STATUS_ENV, hang_state=SESSION_HUNG),
            _session(2, 1, total_tokens=90, status=STATUS_ENV, hang_state=SESSION_HUNG),
        ]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == [(2, 1)]

    def test_nothing_to_continue_when_every_instance_is_at_capacity(self):
        scheduler = ThunderAgentScheduler(buffer_per_session=0, continue_scope="global")
        instances = [_cap(0, total=100, used=100)]
        sessions = [
            _session(10, 0, total_tokens=100, status=STATUS_GENERATE),
            _session(1, 0, total_tokens=50, status=STATUS_ENV, hang_state=SESSION_HUNG),
        ]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == []


class TestThunderAgentOriginal:
    def test_defaults_to_the_papers_tick_interval(self):
        assert ThunderAgentOriginalScheduler().check_interval_in_ms == 5000.0

    def test_continue_scope_is_not_a_knob(self):
        with pytest.raises(TypeError):
            ThunderAgentOriginalScheduler(continue_scope="bucketed")

    def test_hang_generate_mode_is_not_a_knob(self):
        with pytest.raises(TypeError):
            ThunderAgentOriginalScheduler(hang_generate_mode="abort")

    def test_an_unplaced_session_always_wants_a_tick(self):
        """Nothing is hung and no instance is over its reservation, so the
        inherited filter says no. An unplaced session would then never be
        decided, and the hard-pin strategy would never place it."""
        scheduler = ThunderAgentOriginalScheduler(buffer_per_session=0)
        instances = [_cap(0, total=1000, used=0)]
        sessions = [_session(1, None, total_tokens=100, status=STATUS_GENERATE)]
        assert scheduler.peek_wants_tick(instances, sessions) is True

    def test_new_trajectories_outrank_hung_ones_for_the_shared_capacity(self):
        """The original's candidate order is new_program_group before
        acting_group. One instance with room for only one of them, so the
        order decides which one is admitted."""
        scheduler = ThunderAgentOriginalScheduler(buffer_per_session=0)
        instances = [_cap(0, total=100, used=0)]
        sessions = [
            _session(1, None, total_tokens=80, status=STATUS_GENERATE),
            _session(2, 0, total_tokens=50, status=STATUS_ENV, hang_state=SESSION_HUNG),
        ]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == [(1, 0)]

    def test_hang_order_is_inherited(self):
        scheduler = ThunderAgentOriginalScheduler(buffer_per_session=0, env_token_weight=1.0)
        instances = [_cap(0, total=100, used=80)]
        sessions = [
            _session(1, 0, total_tokens=80, status=STATUS_GENERATE),
            _session(2, 0, total_tokens=10, status=STATUS_ENV),
            _session(3, 0, total_tokens=50, status=STATUS_ENV),
        ]
        to_hang, _ = scheduler.decide(instances, sessions)
        assert to_hang == [2, 3]

    def test_a_hung_session_still_resumes_on_the_emptiest_instance(self):
        """Global BFD is inherited, origin ignored."""
        scheduler = ThunderAgentOriginalScheduler(buffer_per_session=0)
        instances = [_cap(0, total=100, used=90), _cap(1, total=100, used=0)]
        sessions = [
            _session(10, 0, total_tokens=90, status=STATUS_GENERATE),
            _session(1, 0, total_tokens=20, status=STATUS_ENV, hang_state=SESSION_HUNG),
            _session(2, 1, total_tokens=90, status=STATUS_ENV, hang_state=SESSION_HUNG),
        ]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == [(2, 1)]
