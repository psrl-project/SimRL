# OpenRLHF: a permit pool counted in whole batch lumps, not per-sample age.
# partial_rollout_enable must be on or the policy asserts for any queue size
# above 1. It changes when the permit releases, not how a publish treats KV:
# the pause mode stays abort because the backend's cache reset is left at its
# default.
PRESET=openrlhf
PRIMARY_KNOB=policy.async_queue_size
PRIMARY_VALUES=(1 2 3 4 5)
PRIMARY_LABEL="OpenRLHF async_queue_size"
PINS=(policy.partial_rollout_enable=true)
