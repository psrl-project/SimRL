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
# 0 is a valid on-policy setting under the corrected ship-index semantics:
# `_ship_index` advances only when a batch is actually shipped, so the L3
# floor at `max_off_policy_steps=0` is the current training version and the
# run completes. This grid starts at 1 to match the study's smallest positive
# budget; the on-policy extreme is outside its range.
PRESET=prime_rl
PRIMARY_KNOB=policy.max_off_policy_steps
PRIMARY_VALUES=(1 2 3 4 5)
PRIMARY_LABEL="prime-rl max_off_policy_steps"
PINS=()
