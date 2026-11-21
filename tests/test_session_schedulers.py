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
    ShadowLengthAgentScheduler,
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
    *,
    tool_returned: bool = True,
    has_run: bool = True,
    remaining_gen: int = 0,
) -> SessionInfo:
    return SessionInfo(
        session_id=sid,
        instance_id=instance_id,
        status=status,
        hang_state=hang_state,
        total_tokens=total_tokens,
        tool_returned=tool_returned,
        has_run=has_run,
        remaining_gen=remaining_gen,
    )


class TestRegistry:
    def test_every_built_in_scheduler_is_registered(self):
        assert set(SESSION_SCHEDULER_REGISTRY) == {
            "passthrough",
            "shadow_length_agent",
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
        assert isinstance(
            build_session_scheduler("shadow_length_agent"),
            ShadowLengthAgentScheduler,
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


class TestThunderAgentSplitBuffer:
    def test_defaults_fall_back_to_the_single_buffer(self):
        scheduler = ThunderAgentScheduler(buffer_per_session=100)
        assert scheduler.buffer_per_generate == 100
        assert scheduler.buffer_per_env == 100

    def test_split_reserves_count_per_status(self):
        """The same run that fits with no buffer overflows once a 10-token
        generate reserve and a 100-token parked reserve are counted per
        status. The parked session is the one hung."""
        single = ThunderAgentScheduler(buffer_per_session=0, env_token_weight=1.0)
        split = ThunderAgentScheduler(
            buffer_per_session=0,
            buffer_per_generate=10,
            buffer_per_env=100,
            env_token_weight=1.0,
        )
        instances = [_cap(0, total=200, used=50)]
        sessions = [
            _session(1, 0, total_tokens=50, status=STATUS_GENERATE),
            _session(2, 0, total_tokens=50, status=STATUS_ENV),
        ]
        assert single.decide(instances, sessions)[0] == []
        assert split.decide(instances, sessions)[0] == [2]

    def test_split_env_reserve_blocks_a_continue(self):
        """A 150-token parked session fits a 200-token instance with no
        reserve, but not with the 100-token parked reserve."""
        single = ThunderAgentScheduler(
            buffer_per_session=0, continue_scope="bucketed"
        )
        split = ThunderAgentScheduler(
            buffer_per_session=0,
            buffer_per_generate=0,
            buffer_per_env=100,
            continue_scope="bucketed",
        )
        instances = [_cap(0, total=200, used=0)]
        sessions = [
            _session(1, 0, total_tokens=150, status=STATUS_ENV, hang_state=SESSION_HUNG)
        ]
        assert single.decide(instances, sessions)[1] == [(1, 0)]
        assert split.decide(instances, sessions)[1] == []

    def test_original_accepts_the_split_knobs(self):
        scheduler = ThunderAgentOriginalScheduler(
            buffer_per_session=100,
            buffer_per_generate=10,
            buffer_per_env=200,
        )
        assert scheduler.buffer_per_generate == 10
        assert scheduler.buffer_per_env == 200


class TestContinueModes:
    def test_invalid_priority_raises(self):
        with pytest.raises(ValueError, match="upstream or legacy"):
            ThunderAgentScheduler(continue_priority="made_up")

    def test_legacy_priority_puts_new_before_ready_hung(self):
        """The pre-fix order: every unplaced session before every hung one."""
        scheduler = ThunderAgentOriginalScheduler(
            buffer_per_session=0,
            continue_priority="legacy",
            continue_on_miss=False,
            filter_pending_hung=False,
        )
        instances = [_cap(0, total=100, used=0)]
        sessions = [
            _session(1, None, total_tokens=80, status=STATUS_GENERATE, has_run=False),
            _session(2, 0, total_tokens=50, status=STATUS_ENV, hang_state=SESSION_HUNG),
        ]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == [(1, 0)]

    def test_continue_on_miss_false_stops_at_the_first_miss(self):
        scheduler = ThunderAgentOriginalScheduler(
            buffer_per_session=0,
            continue_on_miss=False,
        )
        instances = [_cap(0, total=8000, used=0)]
        sessions = [
            _session(1, 0, total_tokens=9000, status=STATUS_ENV, hang_state=SESSION_HUNG),
            _session(2, None, total_tokens=1000, status=STATUS_GENERATE, has_run=False),
        ]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == []

    def test_filter_pending_hung_off_includes_it(self):
        scheduler = ThunderAgentScheduler(
            buffer_per_session=0,
            continue_scope="global",
            continue_priority="legacy",
            filter_pending_hung=False,
        )
        instances = [_cap(0, total=1000, used=0)]
        sessions = [
            _session(
                1,
                0,
                total_tokens=50,
                status=STATUS_ENV,
                hang_state=SESSION_HUNG,
                tool_returned=False,
            )
        ]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == [(1, 0)]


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

    def test_does_not_resume_a_pending_hung_session(self):
        """The tool has not returned, so there is no request to enqueue yet."""
        scheduler = ThunderAgentScheduler(buffer_per_session=0, continue_scope="bucketed")
        instances = [_cap(0, total=1000, used=0)]
        sessions = [
            _session(
                1,
                0,
                total_tokens=50,
                status=STATUS_ENV,
                hang_state=SESSION_HUNG,
                tool_returned=False,
            )
        ]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == []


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

    def test_ready_hung_outranks_pending_hung(self):
        """A tool-returned hung session is resumable; one still waiting for its
        tool is not, so it must not take the only slot."""
        scheduler = ThunderAgentScheduler(buffer_per_session=0, continue_scope="global")
        instances = [_cap(0, total=100, used=0)]
        sessions = [
            _session(1, 0, total_tokens=50, status=STATUS_ENV, hang_state=SESSION_HUNG),
            _session(
                2,
                0,
                total_tokens=10,
                status=STATUS_ENV,
                hang_state=SESSION_HUNG,
                tool_returned=False,
            ),
        ]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == [(1, 0)]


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

    def test_ready_hung_outranks_a_brand_new_trajectory(self):
        """A tool-returned hung session has cache and can run now; a brand-new
        unplaced one has neither. One slot, so the ready one wins."""
        scheduler = ThunderAgentOriginalScheduler(buffer_per_session=0)
        instances = [_cap(0, total=100, used=0)]
        sessions = [
            _session(1, None, total_tokens=80, status=STATUS_GENERATE, has_run=False),
            _session(2, 0, total_tokens=50, status=STATUS_ENV, hang_state=SESSION_HUNG),
        ]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == [(2, 0)]

    def test_pending_hung_is_not_a_continue_candidate(self):
        """Its tool has not returned, so `apply_continue` would drop it; it
        must not consume the BFD budget either."""
        scheduler = ThunderAgentOriginalScheduler(buffer_per_session=0)
        instances = [_cap(0, total=1000, used=0)]
        sessions = [
            _session(
                1,
                0,
                total_tokens=50,
                status=STATUS_ENV,
                hang_state=SESSION_HUNG,
                tool_returned=False,
            )
        ]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == []

    def test_global_continue_skips_a_large_ready_candidate(self):
        """A 9k ready-hung session does not fit an 8k instance, but a 1k new
        session does. `continue` must reach the lower tier instead of stopping
        at the first miss (the old `break`)."""
        scheduler = ThunderAgentOriginalScheduler(buffer_per_session=0)
        instances = [_cap(0, total=8000, used=0)]
        sessions = [
            _session(1, 0, total_tokens=9000, status=STATUS_ENV, hang_state=SESSION_HUNG),
            _session(2, None, total_tokens=1000, status=STATUS_GENERATE, has_run=False),
        ]
        _, to_continue = scheduler.decide(instances, sessions)
        assert to_continue == [(2, 0)]

    def test_preempted_unplaced_is_in_the_ready_tier(self):
        """A preempted request has cache; a never-run one does not. With room
        for only the preempted one, it wins."""
        scheduler = ThunderAgentOriginalScheduler(buffer_per_session=0)
        instances = [_cap(0, total=60, used=0)]
        sessions = [
            _session(1, None, total_tokens=60, status=STATUS_GENERATE, has_run=True),
            _session(2, None, total_tokens=10, status=STATUS_GENERATE, has_run=False),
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


class TestShadowLengthAgent:
    """The shadow scheduler, against the arm it exists to be compared with."""

    @staticmethod
    def _battery():
        """Snapshots on which the reserve, not the tier order, decides.

        A complete equivalence is not the claim -- the two schedulers differ in
        `_budget` and `_order_key` by construction. The claim is that with the
        shadow switched off and the watermark open, nothing else moved.
        """
        return [
            (
                [_cap(0, total=10_000, used=0)],
                [
                    _session(1, 0, 1000, status=STATUS_GENERATE, remaining_gen=700),
                    _session(2, 0, 2000, status=STATUS_ENV, hang_state=SESSION_HUNG),
                    _session(3, None, 0, status=STATUS_GENERATE, has_run=False),
                ],
            ),
            (
                [_cap(0, total=5_000, used=4900), _cap(1, total=5_000, used=100)],
                [
                    _session(4, 0, 4900, status=STATUS_GENERATE, remaining_gen=40),
                    _session(5, 0, 800, status=STATUS_ENV, hang_state=SESSION_HUNG),
                    _session(6, 1, 900, status=STATUS_ENV, hang_state=SESSION_HUNG),
                    _session(7, 1, 0, status=STATUS_GENERATE, has_run=False),
                ],
            ),
            (
                [_cap(0, total=2_000, used=1_000)],
                [
                    _session(8, 0, 600, status=STATUS_ENV, hang_state=SESSION_HUNG),
                    _session(9, 0, 500, status=STATUS_ENV, tool_returned=False),
                ],
            ),
        ]

    def test_the_equivalence_battery_is_not_vacuous(self):
        """A battery of snapshots on which nothing happens would make the
        identity below pass while proving nothing."""
        for instances, sessions in self._battery():
            to_hang, to_continue = ThunderAgentOriginalScheduler(
                buffer_per_session=3000
            ).decide(instances, sessions)
            assert to_hang or to_continue

    def test_is_the_original_decision_for_decision_at_watermark_one_and_no_shadow(self):
        original = ThunderAgentOriginalScheduler(buffer_per_session=3000)
        shadow = ShadowLengthAgentScheduler(
            buffer_per_session=3000,
            watermark=1.0,
            shadow_weight=0.0,
            order_by="tokens",
        )
        for instances, sessions in self._battery():
            assert shadow.decide(instances, sessions) == original.decide(instances, sessions)

    def test_the_watermark_is_the_level_and_closes_independently_of_the_reserve(self):
        instances = [_cap(0, total=1000, used=0)]
        sessions = [
            _session(1, 0, 600, status=STATUS_ENV, hang_state=SESSION_HUNG),
        ]
        open_pool = ShadowLengthAgentScheduler(buffer_per_session=0, watermark=1.0)
        half_pool = ShadowLengthAgentScheduler(buffer_per_session=0, watermark=0.5)
        assert open_pool.decide(instances, sessions)[1] == [(1, 0)]
        assert half_pool.decide(instances, sessions)[1] == []

    def test_an_exact_shadow_prices_a_finishing_session_below_a_starting_one(self):
        scheduler = ShadowLengthAgentScheduler(buffer_per_session=0, shadow_weight=1.0)
        finishing = _session(1, 0, total_tokens=9000, remaining_gen=10)
        starting = _session(2, 0, total_tokens=9000, remaining_gen=5000)
        assert scheduler._reserve_for(finishing) == 10
        assert scheduler._reserve_for(starting) == 5000

    def test_the_tool_allowance_is_only_charged_where_a_tool_is_unseen(self):
        """A generating session and a hung one have nothing unknown left: the
        tool output either lands after the turn retires or is already in
        `total_tokens`. Only a session parked with its tool still out is
        charged the allowance."""
        scheduler = ShadowLengthAgentScheduler(tool_allowance=1000, shadow_weight=1.0)
        generating = _session(1, 0, 500, status=STATUS_GENERATE, remaining_gen=200)
        hung = _session(2, 0, 500, status=STATUS_ENV, remaining_gen=200, tool_returned=True)
        waiting = _session(3, 0, 500, status=STATUS_ENV, remaining_gen=200, tool_returned=False)
        assert scheduler._reserve_for(generating) == 200
        assert scheduler._reserve_for(hung) == 200
        assert scheduler._reserve_for(waiting) == 1200

    def test_with_no_allowance_the_reserve_is_exactly_the_plan(self):
        scheduler = ShadowLengthAgentScheduler(shadow_weight=1.0)
        for status in (STATUS_GENERATE, STATUS_ENV):
            for returned in (True, False):
                session = _session(
                    1, 0, 500, status=status, remaining_gen=777, tool_returned=returned
                )
                assert scheduler._reserve_for(session) == 777

    def test_footprint_order_admits_the_cheap_future_first(self):
        """The one thing a flat reserve cannot do.

        Under a constant reserve the order key is current size shifted by a
        constant, so the session that is small now but about to grow eight-fold
        wins the slot over the one that is nearly finished.
        """
        instances = [_cap(0, total=1000, used=0)]
        sessions = [
            # 100 now, 1000 by the end of the turn.
            _session(1, 0, 100, status=STATUS_ENV, hang_state=SESSION_HUNG, remaining_gen=900),
            # 400 now, 410 by the end.
            _session(2, 0, 400, status=STATUS_ENV, hang_state=SESSION_HUNG, remaining_gen=10),
        ]
        by_footprint = ShadowLengthAgentScheduler(
            buffer_per_session=0, shadow_weight=1.0, order_by="footprint"
        )
        by_tokens = ShadowLengthAgentScheduler(
            buffer_per_session=0, shadow_weight=1.0, order_by="tokens"
        )
        assert by_footprint.decide(instances, sessions)[1] == [(2, 0)]
        assert by_tokens.decide(instances, sessions)[1] == [(1, 0)]

    def test_the_return_gate_holds_a_session_whose_footprint_does_not_fit(self):
        scheduler = ShadowLengthAgentScheduler(
            buffer_per_session=0, shadow_weight=1.0, return_gate=True
        )
        instances = [_cap(0, total=1000, used=900)]
        returning = _session(9, 0, total_tokens=300, remaining_gen=50)
        crowded = [_session(1, 0, 900, status=STATUS_GENERATE)]
        roomy = [_session(1, 0, 100, status=STATUS_GENERATE)]
        assert scheduler.admit_at_return(instances, crowded, returning) is False
        assert scheduler.admit_at_return(instances, roomy, returning) is True

    def test_the_return_gate_is_off_by_default(self):
        """It measured 0.59x span against this scheduler without it, on the 9B
        point, so it must not be what a caller gets for free."""
        assert ShadowLengthAgentScheduler().return_gate is False
        assert ShadowLengthAgentScheduler().admit_at_return([], [], _session(1, 0, 1)) is True

    def test_the_return_gate_can_be_switched_off(self):
        scheduler = ShadowLengthAgentScheduler(buffer_per_session=0, return_gate=False)
        instances = [_cap(0, total=1000, used=900)]
        returning = _session(9, 0, total_tokens=300, remaining_gen=50)
        crowded = [_session(1, 0, 900, status=STATUS_GENERATE)]
        assert scheduler.admit_at_return(instances, crowded, returning) is True

    def test_invalid_knobs_raise(self):
        with pytest.raises(ValueError, match="watermark"):
            ShadowLengthAgentScheduler(watermark=1.5)
        with pytest.raises(ValueError, match="shadow_weight"):
            ShadowLengthAgentScheduler(shadow_weight=0.5)
        with pytest.raises(ValueError, match="footprint or tokens"):
            ShadowLengthAgentScheduler(order_by="made_up")
