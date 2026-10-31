# NeMo-RL: the weight_fifo sampler, the ladder's middle rung.
# `_gate_window()` returns max_staleness_versions for every sampler except
# in_order, so this preset's L1 is identical to nemo_rl/ (windowed) and to
# nemo_rl_ready_first/. It filters by earliest generation version at sampling
# (L3) but runs no cancel at publish (no L2), so the difference from
# ready_first isolates L3 and the difference from windowed isolates L2.
#
# weight_fifo takes the oldest eligible version first and waits rather than
# backfilling from a newer one, so it cannot mix versions the way windowed can.
#
# Both pool pins scale with BATCH_SIZE for the reason nemo_rl/grid.sh gives.
# 0 is excluded on the same gate-never-opens floor as the rest of the ladder.
PRESET=nemo_rl
PRIMARY_KNOB=policy.max_staleness_versions
PRIMARY_VALUES=(1 2 3 4 5)
PRIMARY_LABEL="NeMo-RL (weight_fifo) max_staleness_versions"
PINS=(policy.sampler=weight_fifo "policy.max_inflight_prompts=$((BATCH_SIZE * 6))" "policy.max_buffered_rollouts=$((BATCH_SIZE * 6))")
