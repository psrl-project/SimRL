# NeMo-RL: the ready_first sampler, the ladder's bottom rung -- L1 only.
# Same L1 as nemo_rl/ and nemo_rl_weight_fifo/ (see those grids), but
# peek_batch is a plain FIFO over whatever finished: no version filter at
# sampling, no cancel at publish. max_staleness_versions therefore acts
# purely as an admission quota here, and staleness_sweep.py checks it against
# the achieved staleness so the figure marks the overshoot, as it does for the
# other L1-only axes.
#
# 0 is the synchronous point: the gate admits the live batch and nothing else.
#
# This is the rung that shows what an L1-only bound does, inside a system
# whose other samplers add L3 and L2 on top of exactly this admission code.
PRESET=nemo_rl
PRIMARY_KNOB=policy.max_staleness_versions
PRIMARY_VALUES=(0 1 2 3 4 5)
PRIMARY_LABEL="NeMo-RL (ready_first) max_staleness_versions"
PINS=(policy.sampler=ready_first "policy.max_inflight_prompts=$((BATCH_SIZE * 6))" "policy.max_buffered_rollouts=$((BATCH_SIZE * 6))")
