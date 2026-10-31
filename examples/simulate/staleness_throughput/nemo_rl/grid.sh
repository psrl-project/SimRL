# NeMo-RL: `sampler` must be pinned to windowed. Under the default in_order,
# horizon reads max_lookahead_versions instead and the L2 cancel never runs, so
# sweeping max_staleness_versions would move nothing.
# 0 is excluded: the windowed gate never opens at that value, livelocking the run.
#
# max_inflight_prompts and max_buffered_rollouts are pinned to scale with
# BATCH_SIZE rather than left at their class defaults.
# NeMoRLPolicyConfig.ingress_window_groups shows the effective admission window
# is min(max_inflight_prompts, max_buffered_rollouts, gate_window * BATCH_SIZE),
# so an absolute constant becomes the binding term at some BATCH_SIZE and
# silently flattens the figure to the synchronous floor at every swept value.
# *6 clears the widest swept window (5) at any BATCH_SIZE.
PRESET=nemo_rl
PRIMARY_KNOB=policy.max_staleness_versions
PRIMARY_VALUES=(1 2 3 4 5)
PRIMARY_LABEL="NeMo-RL (windowed) max_staleness_versions"
PINS=(policy.sampler=windowed "policy.max_inflight_prompts=$((BATCH_SIZE * 6))" "policy.max_buffered_rollouts=$((BATCH_SIZE * 6))")

# SECONDARY_KNOB=policy.sample_freshest_first
# SECONDARY_VALUES=(false true)
