# verl_v1 `wait`, with a fractional warmup.
#
# verl_v1_wait/ sweeps integer `num_warmup_batches` and produces a clean-looking
# rule: the points that exceed are exactly those with threshold <= warmup. That
# rule is an artifact of the integer grid. Admission grants
# `floor(W * B) + B` group credits up front and `+B` per version thereafter, so
# the oldest group in that first stamp is consumed `ceil(W)` versions later.
# `ceil(W)` is what bounds the achieved staleness, and on integer W it equals W.
#
# `num_warmup_batches` is a float in real verl, so this grid takes it to the
# halves. The two points that break the apparent rule are (W=1.5, T=2) and
# (W=2.5, T=3): threshold is above warmup and the cap is still exceeded.
#
# The simulator models only warmup as a path that puts more than B prompts on
# one stamp. Real verl also has DAPO-filter refill and resume re-stamping, both
# unmodelled here, so this grid is a lower bound on the real overshoot.
PRESET=verl_v1
PRIMARY_KNOB=policy.num_warmup_batches
PRIMARY_VALUES=(1 1.5 2 2.5)
PRIMARY_LABEL="verl num_warmup_batches (wait)"
SECONDARY_KNOB=policy.max_off_policy_threshold
SECONDARY_VALUES=(1 2 3 4)
PINS=(policy.max_off_policy_strategy=wait)
