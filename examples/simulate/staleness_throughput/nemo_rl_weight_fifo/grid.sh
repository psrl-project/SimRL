# NeMo-RL: the weight_fifo sampler, the ladder's middle rung.
# `_gate_window()` returns max_staleness_versions for every sampler except
# in_order, so this preset's L1 is identical to nemo_rl/ (windowed) and to
# nemo_rl_ready_first/. It drains the oldest in-window version alone and waits
# for that version to fill a batch (L3), and at publish evicts only ready
# groups below the floor (L2). The difference from ready_first is therefore
# L3 plus that eviction.
#
# windowed differs from weight_fifo in both layers: it takes any ready group
# inside the window rather than one version, and it also cancels running
# groups below the floor. Neither grid sets sample_freshest_first.
#
# Both pool pins scale with BATCH_SIZE for the reason nemo_rl/grid.sh gives.
# 0 is excluded on the same gate-never-opens floor as the rest of the ladder.
PRESET=nemo_rl
PRIMARY_KNOB=policy.max_staleness_versions
PRIMARY_VALUES=(1 2 3 4 5)
PRIMARY_LABEL="NeMo-RL (weight_fifo) max_staleness_versions"
PINS=(policy.sampler=weight_fifo "policy.max_inflight_prompts=$((BATCH_SIZE * 6))" "policy.max_buffered_rollouts=$((BATCH_SIZE * 6))")
