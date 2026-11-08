# slime, sweep (a): the L1 group threshold is the only knob that moves a
# trajectory's age. `server_concurrency` is fixed per engine and the prefetch
# factor scales the group pool on top of it, which is the product the worker
# actually gates admission on.
#
# The engine's sample concurrency is left at the shared regime's value. What
# bounds concurrently running samples here is the KV pool, not the prefetch
# factor, so extra groups queue instead of generating, which is what the
# per-sample semaphore does in the worker.
#
# The shared regime's version count, so this axis is comparable with every
# other preset's: a longer run would let the top of the axis measure the run's
# own length instead of the prefetch factor.
PRESET=slime
PRIMARY_KNOB=policy.group_prefetch_factor
PRIMARY_VALUES=(1 2 3 4 5)
PRIMARY_LABEL="slime group_prefetch_factor"
# server_concurrency is a formula, not a bare constant: threshold_groups()
# computes per_engine = max(1, server_concurrency * N_INSTANCES // GROUP_SIZE),
# so this choice of server_concurrency makes per_engine land exactly on
# BATCH_SIZE regardless of the shared regime's own values, instead of a
# number calibrated against one past BATCH_SIZE that silently stops clearing
# `slime.validate()`'s own `threshold >= batch_size` assertion at another.
PINS=("policy.server_concurrency=$((BATCH_SIZE * GROUP_SIZE / N_INSTANCES))" "policy.flush_cache_interval=1")

# Threshold formula: max(1, server_concurrency * N_INSTANCES // GROUP_SIZE) * factor
# = BATCH_SIZE * factor groups, against a batch of BATCH_SIZE. The factor is
# therefore a prefetch depth counted in whole training batches, which is the
# same unit as a version lag, so `staleness_sweep`'s cap rule checks the
# achieved staleness against the factor itself. Consecutive values rather than
# powers of two: the point of the axis is that relation, and a doubling grid
# cannot show whether the overshoot grows with the factor or jumps.
