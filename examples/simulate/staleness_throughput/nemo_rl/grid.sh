# NeMo-RL: `sampler` must be pinned to windowed. Under the default in_order,
# horizon reads max_lookahead_versions instead and the L2 cancel never runs, so
# sweeping max_staleness_versions would move nothing.
#
# `windowed` is the one sampler whose rollout pump never gates on the trainer
# version: it over-samples and lets selection and eviction enforce the window.
# Its admission is therefore bounded by the buffer, which has to hold every
# batch the swept window can have in flight: at 16 groups per batch and a
# window out to 5 that is 16 * 6 = 96, the same capacity the other three
# samplers pin. The upstream default of 64 fails the real system's capacity
# validator past a window of 3. The inflight cap keeps the shared regime's
# value. 0 is the synchronous point.
PRESET=nemo_rl
PRIMARY_KNOB=policy.max_staleness_versions
PRIMARY_VALUES=(0 1 2 3 4 5)
PRIMARY_LABEL="NeMo-RL (windowed) max_staleness_versions"
PINS=(policy.sampler=windowed "policy.max_inflight_prompts=$((BATCH_SIZE * 6))" "policy.max_buffered_rollouts=$((BATCH_SIZE * 6))")

# SECONDARY_KNOB=policy.sample_freshest_first
# SECONDARY_VALUES=(false true)
