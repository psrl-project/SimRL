# prime-rl: `target_lag` gates how far dispatch can run ahead of training,
# independent of `max_off_policy_steps`. `_ship_index` advances only when a
# batch is actually shipped, and this simulator keeps at most one training
# step in flight, so `lead = _ship_index - train_version` is at most 1:
# every `target_lag >= 1` admits the same work. `target_lag=0` is the only
# value that binds, closing the dispatcher for the duration of each training
# step. The sweep therefore includes 0 and a few larger values, covering the
# one binding setting and the non-binding plateau.
#
# `max_off_policy_steps` is pinned at 1: the bound stays fixed while the
# admission lookahead moves.
#
# `max_inflight`/`min_inflight` are left at the real defaults (1024/1): the
# concurrency ramp starts admission near the floor and grows it gradually, so
# the ceiling itself is not the binding term.
PRESET=prime_rl
PRIMARY_KNOB=policy.target_lag
PRIMARY_VALUES=(0 1 2 3 4)
PRIMARY_LABEL="prime-rl target_lag"
PINS=(policy.max_off_policy_steps=1)
