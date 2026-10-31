# NeMo-RL: the weight_fifo sampler, the ladder's middle rung.
# `_gate_window()` returns max_staleness_versions for every sampler except
# in_order, so this preset's L1 is identical to nemo_rl/ (windowed) and to
# nemo_rl_ready_first/. It filters by admit_version at sampling (L3) but runs
# no cancel at publish (no L2), so the difference from ready_first isolates L3.
#
# weight_fifo and windowed run identical code in peek_batch unless
# sample_freshest_first is set, and neither grid sets it. Both build the same
# eligible list against the same floor, wait until batch_size groups are
# eligible, and sort by admit_version. The only difference from windowed is
# therefore on_publish's L2 cancel, which is windowed-only, so that difference
# isolates L2.
#
# Both pool pins scale with BATCH_SIZE for the reason nemo_rl/grid.sh gives.
# 0 is excluded on the same gate-never-opens floor as the rest of the ladder.
PRESET=nemo_rl
PRIMARY_KNOB=policy.max_staleness_versions
PRIMARY_VALUES=(1 2 3 4 5)
PRIMARY_LABEL="NeMo-RL (weight_fifo) max_staleness_versions"
PINS=(policy.sampler=weight_fifo "policy.max_inflight_prompts=$((BATCH_SIZE * 6))" "policy.max_buffered_rollouts=$((BATCH_SIZE * 6))")
