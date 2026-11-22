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
    """The two-threshold controller, under the information a stack really has.

    Occupancy here is the demand-side sum the incumbent uses -- every session
    attached to the instance at its full context, plus the shadow of the turns
    now running, less the prefix credit. `used_tokens` is only the measure the
    credit is computed from: on its own it counts held blocks and so omits every
    parked session that is going to come back.
    """

    @staticmethod
    def _resident(sid, total, *, shadow=0, status=STATUS_GENERATE, **kwargs):
        return _session(sid, 0, total, status=status, remaining_gen=shadow, **kwargs)

    def scheduler_order(self, sessions, hang_order):
        scheduler = ShadowLengthAgentScheduler(
            admit_below=0.6, hang_above=0.9, hang_order=hang_order
        )
        return scheduler.decide([_cap(0, total=1000, used=800)], sessions)[0]

    def test_admits_below_the_low_threshold_and_not_above_it(self):
        scheduler = ShadowLengthAgentScheduler(admit_below=0.6, hang_above=0.9)
        waiting = [_session(1, None, total_tokens=100, status=STATUS_GENERATE, has_run=False)]
        # Demand 800 of 1000 leaves no room under 0.6; demand 400 leaves 200.
        crowded = [_cap(0, total=1000, used=800)]
        crowded_sessions = [self._resident(9, 800)]
        roomy = [_cap(0, total=1000, used=400)]
        roomy_sessions = [self._resident(9, 400)]
        assert scheduler.decide(crowded, crowded_sessions + waiting)[1] == []
        assert scheduler.decide(roomy, roomy_sessions + waiting)[1] == [(1, 0)]

    def test_hangs_once_the_running_shadows_push_the_forecast_over(self):
        """Occupancy alone is under 0.9; occupancy plus what the running turns
        will add is not. This is the only decision the estimate changes."""
        scheduler = ShadowLengthAgentScheduler(admit_below=0.6, hang_above=0.9)
        instances = [_cap(0, total=1000, used=800)]
        calm = [self._resident(1, 800, shadow=10)]
        growing = [self._resident(1, 800, shadow=200)]
        assert scheduler.decide(instances, calm)[0] == []
        assert scheduler.decide(instances, growing)[0] == [1]

    def test_physical_occupancy_ignores_parked_sessions_committed_counts_them(self):
        """The two readings differ by exactly what a parked session is: free
        list, or demand that has not come back yet. Neither is wrong; they are
        different questions, which is why the knob exists."""
        instances = [_cap(0, total=1000, used=0)]
        parked_alone = [self._resident(1, 950, status=STATUS_ENV)]
        physical = ShadowLengthAgentScheduler(admit_below=0.6, hang_above=0.9)
        committed = ShadowLengthAgentScheduler(
            admit_below=0.6, hang_above=0.9, occupancy="committed"
        )
        assert physical.decide(instances, parked_alone)[0] == []
        assert committed.decide(instances, parked_alone)[0] == [1]

    def test_the_estimate_of_a_parked_session_is_not_trusted_by_default(self):
        """Its next turn has not started, so its length is not yet known."""
        scheduler = ShadowLengthAgentScheduler(admit_below=0.6, hang_above=0.9)
        instances = [_cap(0, total=1000, used=900)]
        parked = [self._resident(1, 900, shadow=900, status=STATUS_ENV)]
        assert scheduler.decide(instances, parked)[0] == []
        oracle = ShadowLengthAgentScheduler(
            admit_below=0.6, hang_above=0.9, trust_parked_shadow=True
        )
        assert oracle.decide(instances, parked)[0] == [1]

    def test_the_session_that_will_grow_most_is_held_first(self):
        """A running session's hold is deferred, so nothing is subtracted and
        the pass goes on to mark every candidate. What the estimate changes is
        the order, which is the whole of its contribution to the hang side."""
        instances = [_cap(0, total=1000, used=800)]
        sessions = [self._resident(1, 500, shadow=10), self._resident(2, 300, shadow=400)]
        assert self.scheduler_order(sessions, "shadow") == [2, 1]
        assert self.scheduler_order(sessions, "context") == [1, 2]

    def test_a_resumed_session_is_priced_by_its_context_under_the_hang_threshold(self):
        """A return is gated by `hang_above`, not `admit_below`: its context is
        exact, so the uncertainty that pushes new work to the low threshold does
        not apply to it."""
        scheduler = ShadowLengthAgentScheduler(admit_below=0.6, hang_above=0.9, gate_returns=True)
        returning = _session(9, 0, total_tokens=100, status=STATUS_ENV)
        roomy = [_cap(0, total=1000, used=400)]
        nearly_full = [_cap(0, total=1000, used=850)]
        assert scheduler.admit_at_return(roomy, [self._resident(1, 400)], returning) is True
        assert scheduler.admit_at_return(nearly_full, [self._resident(1, 850)], returning) is False

    def test_tool_returns_are_not_gated_unless_asked(self):
        """An active program returning to its own backend is the upstream rule,
        and gating it is what made an earlier version 0.59x."""
        scheduler = ShadowLengthAgentScheduler(gate_returns=False)
        nearly_full = [_cap(0, total=1000, used=999)]
        returning = _session(9, 0, total_tokens=100, status=STATUS_ENV)
        assert scheduler.admit_at_return(nearly_full, [self._resident(1, 999)], returning) is True

    def test_an_unplaced_session_always_wants_a_tick(self):
        scheduler = ShadowLengthAgentScheduler()
        instances = [_cap(0, total=1000, used=0)]
        sessions = [_session(1, None, total_tokens=100, status=STATUS_GENERATE, has_run=False)]
        assert scheduler.peek_wants_tick(instances, sessions) is True

    def test_the_thresholds_are_ordered_and_bounded(self):
        with pytest.raises(ValueError, match="admit_below"):
            ShadowLengthAgentScheduler(admit_below=0.95, hang_above=0.9)
        with pytest.raises(ValueError, match="admit_below"):
            ShadowLengthAgentScheduler(admit_below=0.0)
        with pytest.raises(ValueError, match="hang_above"):
            ShadowLengthAgentScheduler(hang_above=1.5)
        with pytest.raises(ValueError, match="shadow or context"):
            ShadowLengthAgentScheduler(hang_order="made_up")
