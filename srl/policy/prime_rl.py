"""prime-rl staleness policy: dispatch-lag admission, L2 cancel on publish, L3 checked live at batch assembly."""

from __future__ import annotations

from ..component.rollout.engine import Request
from .base import Cancel, CancelAction, CompleteAction, PauseMode, PolicyContext, SimState, StalenessPolicy
from .rules import FIFO, CancelBelowVersion, VersionWindow

TURNOVER_GROWTH_MAX = 1.2
"""Cap growth per full pool turnover, matching real prime-rl's
`ConcurrencyController.TURNOVER_GROWTH_MAX`. Real growth also tapers with
observed GPU-KV usage down to this ceiling at zero pressure; `SimState`
carries no KV/queue/preemption signal for any policy in this simulator, so
this is the one point on that curve reproducible here, applied unconditionally."""


class PrimeRLPolicy(StalenessPolicy):
    """
    prime-rl's continuous rollout loop: an inflight cap and a ship-lag gate
    bound admission, independent of the staleness window itself. Generation
    is never interrupted by a weight publish except for groups the staleness
    window actually cancels, matching prime-rl's design goal of decoupling
    generation from training syncs.

    The inflight cap itself ramps rather than snapping to `max_inflight`
    immediately, matching real prime-rl's `ConcurrencyController`: real
    `max_inflight` is a ceiling on an adaptive cap that starts at the
    KV-derived bound `total KV tokens / max_model_len` (or at
    `initial_inflight` when the caller states one) and grows multiplicatively,
    at most `TURNOVER_GROWTH_MAX` per full pool turnover. The cap counts
    episodes, not groups, so `admit_quota` converts it to whole groups. A
    policy that instead grants the full ceiling at t=0 admits a synchronized
    wave of same-version groups that has no analog in the real system, which
    never reaches that scale before its own staleness or dispatch-lag gate
    would have already throttled it. Set `min_inflight = max_inflight` to
    recover the old flat-cap behavior, the same escape hatch
    `ConcurrencyConfig` itself documents.

    `_ship_index` is this policy's own analog of real prime-rl's
    `progress.step - 1`: the count of batches actually shipped to training,
    advanced in `take_batch` only when a batch is cut -- the same point real
    prime-rl increments `progress.step` in `finalize_train_batch`, after
    `TrainSink.take_batch()` has swept staleness and assembled the batch.
    A group completing does not advance it, and neither does a group L3
    later drops: completed-but-unshipped groups sit in the ready pool
    exactly as traces sit in real prime-rl's `pending_batch` until a batch
    is cut. `admit_quota` gates on this counter's lead over `train_version`,
    matching real prime-rl's `update_dispatch_gate`
    (`lead = (progress.step - 1) - policy.version`): waiting work does not
    close the gate, only work actually shipped does.

    `max_inflight` bounds concurrent generation, not buffer residency: a
    slot frees the moment a task finishes generating, whatever its eventual
    staleness verdict ("有空位才继续准入，生成完成后再释放"), so new work is
    admitted without waiting on training to consume this one.

    prime-rl has two genuinely separate staleness mechanisms, not one, and
    both key on `_ship_index` rather than `train_version`, matching real
    `on_version_pending` and `TrainSink._drop_stale`, which both compute
    `min_fresh_version(progress.step, max_off_policy_steps)`.
    `on_version_pending` cancels still-generating groups too far behind the
    live ship index (L2, kept here in `on_publish`). `_drop_stale`
    re-checks the ready pool immediately before it assembles a training
    batch (L3, `TrainSink.take_batch()` calls it right before selecting) --
    not on a publish timer decoupled from consumption. `on_batch_attempt`
    mirrors that: called live, right before every batch-assembly attempt.

    `action` defaults to `"replace"`, not `"drop"`: the ready-pool sweep
    (`VersionWindow(refill=True)`) already backfills every group it expires,
    and the runtime cancel matches it, so a cancelled straggler is replaced
    rather than permanently shrinking the dataset pool relative to the
    sweep's own behavior.
    """

    name = "prime_rl"

    def __init__(
        self,
        max_off_policy_steps: int = 8,
        max_inflight: int = 1024,
        min_inflight: int = 1,
        initial_inflight: int | None = None,
        target_lag: int = 1,
        action: str = "replace",
    ):
        assert max_off_policy_steps >= 0, "max_off_policy_steps must be >= 0."
        assert max_inflight > 0, "max_inflight must be > 0."
        assert min_inflight > 0, "min_inflight must be > 0."
        assert min_inflight <= max_inflight, "min_inflight must not exceed max_inflight."
        if initial_inflight is not None:
            assert initial_inflight > 0, "initial_inflight must be > 0."
        assert target_lag >= 0, "target_lag must be >= 0."
        self.max_off_policy_steps = max_off_policy_steps
        self.max_inflight = max_inflight
        self.min_inflight = min_inflight
        self.initial_inflight = initial_inflight
        self.target_lag = target_lag
        try:
            cancel_action = CancelAction[action.upper()]
        except KeyError:
            raise ValueError(
                f"Unknown action {action!r}, expected one of {[a.name.lower() for a in CancelAction]}."
            ) from None
        self._runtime_cancel = CancelBelowVersion(horizon=max_off_policy_steps, action=cancel_action)
        self._window = VersionWindow(threshold=max_off_policy_steps, refill=True)

        self._ship_index = 0
        self._inflight_groups = 0
        self._ramp_cap_episodes = (
            self._clamp_cap(float(initial_inflight))
            if initial_inflight is not None
            else float(min_inflight)
        )
        self._bootstrapped = initial_inflight is not None
        self.gc_dropped = 0

    def _clamp_cap(self, cap: float) -> float:
        return min(max(cap, float(self.min_inflight)), float(self.max_inflight))

    def _bootstrap_cap(self, st: SimState) -> None:
        """Seed the adaptive cap the way prime-rl's controller does.

        Real prime-rl starts from `initial_inflight` when configured, else
        from ``total KV tokens / max_model_len`` on the first engine poll.
        Both are episode counts. The simulator admits whole groups, so the
        episode cap is floored to a group cap in `admit_quota`.
        """
        if self._bootstrapped:
            return
        if st.kv_capacity_tokens <= 0 or st.max_model_len <= 0:
            return
        cap = (
            float(self.initial_inflight)
            if self.initial_inflight is not None
            else st.kv_capacity_tokens / st.max_model_len
        )
        self._ramp_cap_episodes = self._clamp_cap(cap)
        self._bootstrapped = True

    def admit_quota(self, st: SimState) -> int:
        self._bootstrap_cap(st)
        group_size = max(1, st.group_size)
        cap_groups = max(1, int(self._ramp_cap_episodes) // group_size)
        if self._inflight_groups >= cap_groups:
            return 0
        if self._ship_index - st.train_version > self.target_lag:
            return 0
        room = cap_groups - self._inflight_groups
        return max(0, room) * group_size

    def on_admit(self, group: list[Request], st: SimState) -> None:
        self._inflight_groups += 1

    def on_group_complete(self, group: list[Request], st: SimState) -> CompleteAction:
        # Generation concurrency frees the instant a task finishes, whatever
        # its eventual staleness verdict -- same timing fix as TRL and
        # verl_v1's admission bookkeeping. Staleness itself is checked later,
        # live, by `on_batch_attempt`.
        self._inflight_groups -= 1
        if self._ramp_cap_episodes < self.max_inflight:
            # Real `record_episode`: the dispatcher already released this
            # permit before the hook fires, so add it back -- the binding
            # check (there, `inflight >= 0.9 * cap`; here, the ramp simply
            # keeps climbing until it hits `max_inflight`) needs the
            # completing unit counted.
            fraction = 1 / (self._inflight_groups + 1)
            self._ramp_cap_episodes = min(
                self.max_inflight,
                self._ramp_cap_episodes * TURNOVER_GROWTH_MAX**fraction,
            )
        # A completion frees its generation slot but does not ship anything:
        # real prime-rl's `progress.step` advances only when `take_batch`
        # cuts a batch for the trainer, not when an episode lands.
        return CompleteAction.KEEP

    def peek_batch(self, st: SimState) -> list[Request] | None:
        return FIFO().select(st.ready_groups, st.batch_size)

    def take_batch(self, st: SimState) -> list[Request] | None:
        # No `_inflight_groups` decrement here: every batch member already
        # freed its slot at its own `on_group_complete`, well before this
        # consumption.
        batch = self.peek_batch(st)
        if batch is not None:
            # Only a shipped batch advances the counter `admit_quota`, L2 and
            # L3 all read. Real prime-rl increments `progress.step` in
            # `finalize_train_batch`, after `_drop_stale` and `process_batch`
            # have cut this batch; a dropped or merely completed group never
            # moves it.
            self._ship_index += 1
        return batch

    def on_publish(self, new_version: int, st: SimState) -> list[Cancel]:
        # L2 only: cancel still-generating groups too far behind the live
        # ship index. L3 (the ready-pool sweep) now runs live, in
        # `on_batch_attempt`, not here.
        ctx = PolicyContext(state=st)
        cancels = self._runtime_cancel.on_publish(ctx, self._ship_index)
        # A done group already freed its slot at its own `on_group_complete`;
        # only a still-generating group cancelled here needs it freed now.
        # `CancelBelowVersion` has no status filter of its own, so this guard
        # still matters even though L3's own done-group sweep moved out.
        status_by_id = {g.group_id: g.status for g in st.groups}
        for cancel in cancels:
            if status_by_id.get(cancel.group_id) != "done":
                self._inflight_groups -= 1
        self.gc_dropped += len(cancels)
        return cancels

    def on_batch_attempt(self, st: SimState) -> list[Cancel]:
        cancels = self._window.on_publish(PolicyContext(state=st), self._ship_index)
        self.gc_dropped += len(cancels)
        return cancels

    def pause_mode(self, st: SimState) -> PauseMode:
        return "in_place"
