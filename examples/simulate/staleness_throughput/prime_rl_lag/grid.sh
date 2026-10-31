# prime-rl: `target_lag` gates how far dispatch can run ahead of training,
# independent of `max_off_policy_steps`. At the default target_lag=1 (see
# prime_rl/grid.sh), the regime never lets staleness develop at all, masking
# whether max_off_policy_steps's bound actually holds once it has something
# to catch -- and whether the completion-time check closes the same
# publish-only-sweep race TRL and verl_v1's drop strategy had.
#
# `max_off_policy_steps` is pinned at 1, its tightest setting, rather than
# paneled: this is the setting most likely to actually bind once target_lag
# lets staleness develop, which is the thing this sweep exists to check.
# (Used to panel {1, 3} side by side; collapsed to a single sweep on request
# -- a two-value comparison here wasn't worth the extra panel.)
#
# `max_inflight`/`min_inflight` are left at the real defaults (1024/1): the
# concurrency ramp (`PrimeRLPolicy`, see its docstring) now starts admission
# near the floor and grows it gradually, so the ceiling itself no longer
# needs bisecting per preset to avoid a livelock.
PRESET=prime_rl
PRIMARY_KNOB=policy.target_lag
PRIMARY_VALUES=(1 2 3 4 5)
PRIMARY_LABEL="prime-rl target_lag"
PINS=(policy.max_off_policy_steps=1)
