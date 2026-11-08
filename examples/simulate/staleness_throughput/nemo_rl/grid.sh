# NeMo-RL: `sampler` must be pinned to windowed. Under the default in_order,
# horizon reads max_lookahead_versions instead and the L2 cancel never runs, so
# sweeping max_staleness_versions would move nothing.
#
# `windowed` is the one sampler whose rollout pump never gates on the trainer
# version: it over-samples and lets selection and eviction enforce the window.
# Its admission is therefore bounded by the buffer, pinned to the upstream
# default (`max_buffered_rollouts=64` groups). The inflight cap keeps the
# shared regime's value. 0 is the synchronous point.
PRESET=nemo_rl
PRIMARY_KNOB=policy.max_staleness_versions
PRIMARY_VALUES=(0 1 2 3 4 5)
PRIMARY_LABEL="NeMo-RL (windowed) max_staleness_versions"
PINS=(policy.sampler=windowed "policy.max_inflight_prompts=$((BATCH_SIZE * 6))" "policy.max_buffered_rollouts=64")

# SECONDARY_KNOB=policy.sample_freshest_first
# SECONDARY_VALUES=(false true)
