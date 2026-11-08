# NeMo-RL: the in_order sampler, exact-match admission reserved per step.
# Uses max_lookahead_versions instead of max_staleness_versions -- windowed's
# own knob does nothing here (see nemo_rl/grid.sh). 0 is the synchronous point:
# the gate still admits the live batch, and select takes the cohort stamped 0.
#
# Both pool pins scale with BATCH_SIZE for the reason nemo_rl/grid.sh gives.
# The real source's InOrderSampler.required_buffer_capacity wants
# groups_per_step * (lookahead + 1) and its validator refuses a config that
# under-provisions it, so *6 reproduces a configuration the real system would
# actually start.
PRESET=nemo_rl
PRIMARY_KNOB=policy.max_lookahead_versions
PRIMARY_VALUES=(0 1 2 3 4 5)
PRIMARY_LABEL="NeMo-RL (in_order) max_lookahead_versions"
PINS=(policy.sampler=in_order "policy.max_buffered_rollouts=$((BATCH_SIZE * 6))" "policy.max_inflight_prompts=$((BATCH_SIZE * 6))")
