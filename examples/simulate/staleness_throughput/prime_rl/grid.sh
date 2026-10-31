# prime-rl: `max_off_policy_steps` is one lower bound shared by the L2 cancel and
# the L3 sweep, so a change moves both at once.
#
# No pins. `max_inflight`/`min_inflight`/`target_lag` are all left at
# `PrimeRLPolicy`'s real defaults (1024 / 1 / 1), matching
# `ConcurrencyConfig` and `TARGET_LAG` in actual prime-rl. The concurrency
# cap ramps from `min_inflight` rather than being granted in full at t=0
# (`PrimeRLPolicy`'s own docstring and `TestPrimeRLConcurrencyRamp` cover the
# mechanism), so the real `max_inflight=1024` ceiling is never the thing
# that binds admission early on -- unlike the earlier bisected pins this
# preset used before that ramp existed.
#
# 0 excluded from the sweep: `min_fresh_version(step, 0) = step - 1` makes
# the very first ever shipped window already one step stale by the time it
# is checked, for any max_inflight -- not a usable configuration (see
# `TestPrimeRLIntegration`'s own docstring), so it consumes zero
# trajectories and has nothing to plot rather than a degenerate-but-plottable
# point.
PRESET=prime_rl
PRIMARY_KNOB=policy.max_off_policy_steps
PRIMARY_VALUES=(1 2 3 4 5)
PRIMARY_LABEL="prime-rl max_off_policy_steps"
PINS=()
