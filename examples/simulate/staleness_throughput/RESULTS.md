# Staleness-throughput sweep results

150 points across 18 presets, one figure per preset (two for `slime`) under
`<preset>/figures/staleness_throughput.png`. All 150 points finished; no point
livelocked. The two `prime_rl` presets were re-run from `bb1cd77` plus the
`_ship_index` fix described under "Sweep execution". The `trl`, `dressage` and
`openrlhf` grids were re-swept on 2026-11-11 from the working tree at
`e1558ad`, after those three presets' pause defaults were corrected to match
the real frameworks' cache reset. Every other point is from the original
`bb1cd77` sweep. The `nemo_rl` (windowed) points were re-swept on 2026-11-14
from `33ed0fb` with `max_buffered_rollouts` raised from the upstream default 64
to `BATCH_SIZE * 6`, the capacity the widest swept window needs (64 fails the
real system's capacity validator past a window of 3); the `length_bias` and
`matched_throughput` figures that read these points were redrawn then.
Design: `/apdcephfs_zwfy/share_303760348/lhy/SimRL/docs/superpowers/specs/2026-10-23-staleness-throughput-sweep-design.md`.

Every batch-dependent grid pin is expressed as a formula of `BATCH_SIZE`,
`GROUP_SIZE` and `N_INSTANCES` rather than a constant, so moving the regime
does not silently turn a pin into the binding term: `slime_l1`/`slime_flush`
pin `server_concurrency=$((BATCH_SIZE * GROUP_SIZE / N_INSTANCES))`, and the
`nemo_rl` family pins `max_inflight_prompts` and `max_buffered_rollouts` at
`BATCH_SIZE * 6`.

## Regime

Pinned identically for every preset, from `blog_part2.env` and `common.sh`:

```
backend      cpp (SIMRL_BACKEND), pinned rather than auto so every point comes from one engine
trace        outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl
             1024 groups x 8, cap 38912, mean 10660 tok, median 8673, p95 25251,
             truncated_fraction 0.0045
model        Qwen3-8B
rollout      2 instances x TP1          (2 GPUs)
training     hydraulis TP2 / PP3 / DP1  (6 GPUs)
batch_size   16 groups      group_size 8      n_versions 10
rollout cost composed, kernel table outputs/profile/qwen3_8b/kernel_tp1/kernel
train cost   outputs/cost/qwen3_8b_tp2_pp3_thd/training_hydraulis.json
```

Caveat on the training side. At cap 38912 a single unsplittable microbatch can
reach 38912 tokens, which sits outside the training cost model's fitted domain
on four features; the worst case is `sum_squared_tokens`, at 8.27x its fitted
bound. The training-span numbers in this file are therefore extrapolated and
indicative only. Task 11's cap-10240 arm is the answer to that: it reruns the
comparison inside the fitted domain. Rollout behaviour and the staleness
composition are what these figures claim.

`slime_l1` and `slime_flush` additionally override `N_VERSIONS=32` (their own
grids): their knob range tops out at `group_prefetch_factor` /
`flush_cache_interval` = 8, and 10 versions would report the run's own length
rather than the mechanism.

## Sweep execution

`REUSE=false bash examples/simulate/staleness_throughput/run_all.sh`, run from
a worktree pinned at `bb1cd77` after sourcing `blog_part2.env`, swept all 18
presets. That sweep reported 17 `ok` and `prime_rl FAILED`: `prime_rl` points
1 and 2 livelocked after 2 versions / 256 trajectories and 7 versions / 896
trajectories, and `prime_rl_lag` visibly stopped early at 2 versions even
though its own uniform-consumption gate called it `ok`. Both runs exposed a
SimRL implementation bug, not a prime-rl property. `_ship_index` advanced when
a batch of groups completed, rather than when a batch was actually shipped to
training, so the L3 floor could outrun the available data and admission would
close. Real prime-rl advances `progress.step` only in
`finalize_train_batch()`, after the batch has been shipped. The policy now
advances the counter in `take_batch`; both presets were re-run from `bb1cd77`
plus that one fix. All ten points finish 10 versions and 1280 trajectories.
`prime_rl_lag` now sweeps `target_lag` 0-4: `target_lag >= 1` leaves the
dispatch gate non-binding, so the axis checks the saturation at the top rather
than five identical points. Point 1 is the same configuration as `prime_rl`
point 1 and matches it.

Every other point finished. Every point in those presets consumed exactly 1280
trajectories (`BATCH_SIZE * GROUP_SIZE * N_VERSIONS = 16*8*10`), except
`slime_l1`/`slime_flush`, whose own `N_VERSIONS=32` gives 4096 (`16*8*32`);
both counts are uniform within each preset, satisfying the gate. In particular
`nemo_rl`, `nemo_rl_in_order`, `nemo_rl_ready_first` and `nemo_rl_weight_fifo`
all report 1280 at every point; the earlier batch-8 `nemo_rl` runs (640
trajectories) were replaced.

## Per-point table

`span` is seconds, `tok/s` is generated tokens over span, `maxS` is the highest
`staleness_true` any consumed trajectory reached, `waste%` is discarded tokens
over total generated tokens, and the spread is consumed tokens by staleness
level. Two-knob presets (`verl_v1`, `verl_v1_wait`) name points
`t<max_off_policy_threshold>_w<num_warmup_batches>`.

```
preset              point       span  tok/s maxS  waste%  spread
psrl                0           9829   1370    0     0.0  S0:13.5M
psrl                1           7227   1863    1     0.0  S0:1.0M S1:12.5M
psrl                2           6620   1991    2     0.0  S0:1.4M S1:6.2M S2:5.6M
psrl                3           6680   1975    3     0.0  S0:1.6M S1:6.2M S2:4.7M S3:0.7M
psrl                4           6680   1975    3     0.0  S0:1.6M S1:6.2M S2:4.7M S3:0.7M
psrl                5           6680   1975    3     0.0  S0:1.6M S1:6.2M S2:4.7M S3:0.7M
verl_v1             t1_w1      11635   2142    0    61.6  S0:9.6M
verl_v1             t1_w2      16837   2120    0    74.6  S0:9.1M
verl_v1             t1_w3      22772   2124    0    82.1  S0:8.7M
verl_v1             t1_w4      27952   2163    0    85.0  S0:9.1M
verl_v1             t1_w5      34050   2153    0    86.9  S0:9.6M
verl_v1             t2_w1       7732   1959    1    26.0  S0:3.0M S1:8.2M
verl_v1             t2_w2       9959   1960    1    49.8  S0:1.6M S1:8.2M
verl_v1             t2_w3      11917   2053    1    61.1  S0:2.1M S1:7.5M
verl_v1             t2_w4      14488   2066    1    67.9  S0:2.3M S1:7.3M
verl_v1             t2_w5      16787   2096    1    71.6  S0:3.0M S1:7.0M
verl_v1             t3_w1       6913   1931    2     7.1  S0:2.3M S1:6.7M S2:3.4M
verl_v1             t3_w2       7702   1921    2    22.0  S0:0.9M S1:4.0M S2:6.7M
verl_v1             t3_w3       9360   1932    2    40.5  S0:0.8M S1:3.3M S2:6.7M
verl_v1             t3_w4      10978   1966    2    48.8  S0:0.8M S1:3.6M S2:6.6M
verl_v1             t3_w5      12327   2030    2    59.1  S0:1.8M S1:3.0M S2:5.4M
verl_v1             t4_w1       6741   1945    3     0.0  S0:1.9M S1:7.3M S2:3.2M S3:0.8M
verl_v1             t4_w2       7409   1839    3     9.2  S0:0.8M S1:3.4M S2:5.2M S3:3.0M
verl_v1             t4_w3       7719   1871    3    19.5  S0:0.8M S1:1.7M S2:5.2M S3:3.9M
verl_v1             t4_w4       8974   1866    3    32.7  S0:0.7M S1:1.4M S2:4.4M S3:4.7M
verl_v1             t4_w5      10137   1905    3    43.6  S0:1.7M S1:2.3M S2:4.0M S3:2.9M
verl_v1             t5_w1       6741   1945    3     0.0  S0:1.9M S1:7.3M S2:3.2M S3:0.8M
verl_v1             t5_w2       7141   1808    4     0.0  S0:0.7M S1:3.1M S2:5.3M S3:2.8M S4:1.1M
verl_v1             t5_w3       7371   1830    4     6.2  S0:0.7M S1:1.4M S2:4.0M S3:4.1M S4:2.4M
verl_v1             t5_w4       7801   1845    4    16.4  S0:0.7M S1:1.2M S2:2.4M S3:4.7M S4:3.1M
verl_v1             t5_w5       8485   1859    4    23.6  S0:0.7M S1:2.1M S2:2.9M S3:3.3M S4:3.0M
verl_v1_wait        t1_w1      10371   1298    1     0.0  S0:0.8M S1:12.7M
verl_v1_wait        t1_w2      11386   1182    2     0.0  S0:0.7M S1:1.1M S2:11.6M
verl_v1_wait        t1_w3      12129   1110    3     0.0  S0:0.7M S1:1.1M S2:1.5M S3:10.1M
verl_v1_wait        t1_w4      12715   1059    4     0.0  S0:0.7M S1:1.1M S2:1.5M S3:1.1M S4:9.0M
verl_v1_wait        t1_w5      13300   1012    5     0.0  S0:0.7M S1:1.1M S2:1.5M S3:1.1M S4:1.7M S5:7.4M
verl_v1_wait        t2_w1       7378   1825    1     0.0  S0:0.8M S1:12.7M
verl_v1_wait        t2_w2       8800   1530    2     0.0  S0:0.7M S1:1.1M S2:11.6M
verl_v1_wait        t2_w3       9507   1416    3     0.0  S0:0.7M S1:1.1M S2:1.5M S3:10.1M
verl_v1_wait        t2_w4       9604   1402    4     0.0  S0:0.7M S1:1.1M S2:1.5M S3:1.1M S4:9.0M
verl_v1_wait        t2_w5      10364   1299    5     0.0  S0:0.7M S1:1.1M S2:1.5M S3:1.1M S4:1.7M S5:7.4M
verl_v1_wait        t3_w1       7119   1864    2     0.0  S0:1.6M S1:8.2M S2:3.5M
verl_v1_wait        t3_w2       7701   1748    2     0.0  S0:0.7M S1:1.1M S2:11.6M
verl_v1_wait        t3_w3       7561   1781    3     0.0  S0:0.7M S1:1.1M S2:2.8M S3:8.8M
verl_v1_wait        t3_w4       9344   1441    4     0.0  S0:0.7M S1:1.1M S2:1.5M S3:2.8M S4:7.3M
verl_v1_wait        t3_w5      10248   1314    5     0.0  S0:0.7M S1:1.1M S2:1.5M S3:1.1M S4:2.7M S5:6.3M
verl_v1_wait        t4_w1       6741   1945    3     0.0  S0:1.9M S1:7.3M S2:3.2M S3:0.8M
verl_v1_wait        t4_w2       7119   1855    3     0.0  S0:0.7M S1:2.2M S2:6.6M S3:3.6M
verl_v1_wait        t4_w3       7649   1760    3     0.0  S0:0.7M S1:1.1M S2:2.8M S3:8.8M
verl_v1_wait        t4_w4       8276   1627    4     0.0  S0:0.7M S1:1.1M S2:1.5M S3:2.8M S4:7.3M
verl_v1_wait        t4_w5       9424   1429    5     0.0  S0:0.7M S1:1.1M S2:1.5M S3:2.1M S4:3.2M S5:4.8M
verl_v1_wait        t5_w1       6741   1945    3     0.0  S0:1.9M S1:7.3M S2:3.2M S3:0.8M
verl_v1_wait        t5_w2       7141   1808    4     0.0  S0:0.7M S1:3.1M S2:5.3M S3:2.8M S4:1.1M
verl_v1_wait        t5_w3       7253   1819    4     0.0  S0:0.7M S1:1.4M S2:3.2M S3:4.9M S4:2.9M
verl_v1_wait        t5_w4       7634   1764    4     0.0  S0:0.7M S1:1.1M S2:1.5M S3:3.6M S4:6.5M
verl_v1_wait        t5_w5       8226   1637    5     0.0  S0:0.7M S1:1.1M S2:2.5M S3:2.6M S4:3.2M S5:3.3M
verl                0           9595   1403    0     0.0  S0:13.5M
verl                1           6741   1945    3     0.0  S0:1.9M S1:7.3M S2:3.2M S3:0.8M
verl                2           7141   1808    4     0.0  S0:0.7M S1:3.1M S2:5.3M S3:2.8M S4:1.1M
verl                3           7164   1812    6     0.0  S0:0.7M S1:1.4M S2:3.8M S3:4.1M S4:2.0M S5:0.7M S6:0.3M
verl                4           7083   1833    6     0.0  S0:0.7M S1:1.1M S2:2.0M S3:3.2M S4:3.5M S5:2.0M S6:0.4M
verl                5           7121   1823    8     0.0  S0:0.7M S1:1.3M S2:2.7M S3:2.3M S4:2.8M S5:2.2M S6:0.2M S7:0.4M S8:0.3M
areal               0           9595   1403    0     0.0  S0:13.5M
areal               1           6810   1916    3     0.0  S0:2.0M S1:7.1M S2:3.2M S3:0.8M
areal               2           7024   1848    4     0.0  S0:0.7M S1:3.1M S2:5.0M S3:3.0M S4:1.1M
areal               3           7359   1795    6     0.0  S0:0.7M S1:1.4M S2:3.6M S3:4.2M S4:2.3M S5:0.7M S6:0.3M
areal               4           7093   1831    6     0.0  S0:0.7M S1:1.1M S2:2.0M S3:3.3M S4:3.5M S5:2.0M S6:0.3M
areal               5           7341   1787    8     0.0  S0:0.7M S1:1.3M S2:2.6M S3:2.2M S4:2.8M S5:2.6M S6:0.2M S7:0.4M S8:0.3M
roll                0           9595   1403    0     0.0  S0:13.5M
roll                1           7362   2139    1    29.7  S0:3.1M S1:8.0M
roll                2           7671   2012    2    24.9  S0:0.8M S1:4.5M S2:6.3M
roll                3           7272   2069    3    23.0  S0:0.8M S1:1.7M S2:5.5M S3:3.6M
roll                4           7221   2033    4    19.2  S0:0.8M S1:1.2M S2:2.4M S3:4.4M S4:3.0M
roll                5           7385   1912    5    14.2  S0:0.7M S1:1.3M S2:2.6M S3:3.0M S4:2.7M S5:1.8M
slime_l1            1          19940   2134    4     0.0  S0:2.0M S1:16.4M S2:17.4M S3:6.1M S4:0.6M
slime_l1            2          21115   2007    6     0.0  S0:0.9M S1:5.0M S2:15.6M S3:13.7M S4:5.4M S5:1.1M S6:0.6M
slime_l1            4          21649   1957    7     0.0  S0:0.7M S1:1.4M S2:3.9M S3:10.5M S4:12.6M S5:8.5M S6:4.2M S7:0.6M
slime_l1            8          21694   1952   12     0.0  S0:0.7M S1:1.2M S2:2.0M S3:2.8M S4:4.8M S5:7.0M S6:8.0M S7:8.0M S8:5.0M S9:2.2M S10:0.4M S12:0.2M
slime_flush         0          19065   2222    6     0.0  S0:0.8M S1:4.8M S2:14.2M S3:14.9M S4:5.7M S5:1.5M S6:0.4M
slime_flush         1          21115   2007    6     0.0  S0:0.9M S1:5.0M S2:15.6M S3:13.7M S4:5.4M S5:1.1M S6:0.6M
slime_flush         2          20113   2104    6     0.0  S0:0.9M S1:5.1M S2:15.0M S3:12.9M S4:6.2M S5:1.8M S6:0.4M
slime_flush         4          19572   2160    5     0.0  S0:0.8M S1:5.5M S2:15.0M S3:12.5M S4:6.9M S5:1.7M
slime_flush         8          19239   2205    6     0.0  S0:0.9M S1:5.3M S2:15.0M S3:12.8M S4:6.2M S5:1.9M S6:0.3M
skyrl               0           9595   1403    0     0.0  S0:13.5M
skyrl               1           6320   2080    3     0.0  S0:1.9M S1:7.2M S2:3.3M S3:0.8M
skyrl               2           6386   2048    4     0.0  S0:0.7M S1:3.1M S2:5.2M S3:2.9M S4:1.2M
skyrl               3           6524   1992    6     0.0  S0:0.7M S1:1.5M S2:3.8M S3:4.1M S4:2.0M S5:0.7M S6:0.3M
skyrl               4           6524   1992    6     0.0  S0:0.7M S1:1.1M S2:2.0M S3:3.3M S4:3.5M S5:1.9M S6:0.4M
skyrl               5           6554   1998    8     0.0  S0:0.7M S1:1.3M S2:2.7M S3:2.1M S4:2.8M S5:2.4M S6:0.2M S7:0.4M S8:0.3M
openrlhf            1           9592   1404    0     0.0  S0:13.5M
openrlhf            2           6690   1951    3     0.0  S0:2.0M S1:7.1M S2:3.2M S3:0.8M
openrlhf            3           7095   1832    4     0.0  S0:0.8M S1:2.8M S2:5.4M S3:2.8M S4:1.2M
openrlhf            4           7102   1828    6     0.0  S0:0.7M S1:1.4M S2:3.8M S3:4.1M S4:2.0M S5:0.7M S6:0.3M
openrlhf            5           7003   1854    6     0.0  S0:0.7M S1:1.1M S2:2.2M S3:3.3M S4:3.2M S5:2.0M S6:0.4M
dressage            1           9200   2082    3    31.1  S0:2.5M S1:9.3M S2:1.1M S3:0.2M
dressage            2           6557   2012    3     0.0  S0:1.2M S1:5.7M S2:4.6M S3:1.8M
dressage            3           6557   2012    3     0.0  S0:1.2M S1:5.7M S2:4.6M S3:1.8M
dressage            4           6557   2012    3     0.0  S0:1.2M S1:5.7M S2:4.6M S3:1.8M
dressage            5           6557   2012    3     0.0  S0:1.2M S1:5.7M S2:4.6M S3:1.8M
nemo_rl             1           9595   1403    0     0.0  S0:13.5M
nemo_rl             2           6848   1954    2     5.6  S0:2.4M S1:7.4M S2:2.8M
nemo_rl             3           7280   1866    3     7.7  S0:0.8M S1:3.7M S2:5.1M S3:2.9M
nemo_rl             4           7358   1842    4     6.7  S0:0.8M S1:1.5M S2:4.1M S3:4.0M S4:2.3M
nemo_rl             5           7311   1839    5     5.9  S0:0.7M S1:1.1M S2:2.1M S3:3.3M S4:3.5M S5:1.9M
nemo_rl_in_order    1           9595   1403    0     0.0  S0:13.5M
nemo_rl_in_order    2           7738   1740    1     0.0  S0:1.1M S1:12.4M
nemo_rl_in_order    3           7604   1771    2     0.0  S0:1.1M S1:1.3M S2:11.1M
nemo_rl_in_order    4           7562   1780    3     0.0  S0:1.1M S1:1.3M S2:2.6M S3:8.5M
nemo_rl_in_order    5           7720   1744    4     0.0  S0:1.1M S1:1.3M S2:1.5M S3:1.2M S4:8.4M
nemo_rl_ready_first 1           9595   1403    0     0.0  S0:13.5M
nemo_rl_ready_first 2           6741   1945    3     0.0  S0:1.9M S1:7.3M S2:3.2M S3:0.8M
nemo_rl_ready_first 3           7141   1808    4     0.0  S0:0.7M S1:3.1M S2:5.3M S3:2.8M S4:1.1M
nemo_rl_ready_first 4           7164   1812    6     0.0  S0:0.7M S1:1.4M S2:3.8M S3:4.1M S4:2.0M S5:0.7M S6:0.3M
nemo_rl_ready_first 5           7083   1833    6     0.0  S0:0.7M S1:1.1M S2:2.0M S3:3.2M S4:3.5M S5:2.0M S6:0.4M
nemo_rl_weight_fifo 1           9595   1403    0     0.0  S0:13.5M
nemo_rl_weight_fifo 2           7378   1825    1     0.0  S0:0.8M S1:12.7M
nemo_rl_weight_fifo 3           7701   1748    2     0.0  S0:0.7M S1:1.1M S2:11.6M
nemo_rl_weight_fifo 4           7649   1760    3     0.0  S0:0.7M S1:1.1M S2:2.8M S3:8.8M
nemo_rl_weight_fifo 5           7634   1764    4     0.0  S0:0.7M S1:1.1M S2:1.5M S3:3.6M S4:6.5M
trl                 0          11434   2189    0    59.8  S0:10.1M
trl                 1           7133   2071    1    22.2  S0:2.9M S1:8.6M
trl                 2           7668   1964    2    23.0  S0:0.9M S1:4.7M S2:6.0M
trl                 3           7664   1892    3    20.1  S0:0.7M S1:2.1M S2:5.5M S3:3.2M
trl                 4           7644   1883    4    17.0  S0:0.7M S1:1.6M S2:3.4M S3:4.5M S4:1.7M
trl                 5           7597   1869    5    14.8  S0:0.7M S1:1.1M S2:1.8M S3:2.8M S4:4.0M S5:1.7M
prime_rl            1           8498   2056    1    33.9  S0:2.7M S1:8.8M
prime_rl            2           7544   1864    2    12.5  S0:2.3M S1:6.1M S2:3.9M
prime_rl            3           7348   1795    3     1.4  S0:2.3M S1:5.7M S2:3.8M S3:1.2M
prime_rl            4           7348   1769    3     0.0  S0:2.3M S1:5.7M S2:3.8M S3:1.2M
prime_rl            5           7348   1769    3     0.0  S0:2.3M S1:5.7M S2:3.8M S3:1.2M
prime_rl_lag        0           7840   2081    1    31.2  S0:3.7M S1:7.5M
prime_rl_lag        1           8498   2056    1    33.9  S0:2.7M S1:8.8M
prime_rl_lag        2           8498   2056    1    33.9  S0:2.7M S1:8.8M
prime_rl_lag        3           8467   2089    1    35.5  S0:2.8M S1:8.6M
prime_rl_lag        4           8467   2089    1    35.5  S0:2.8M S1:8.6M
```

## Per-preset findings

Each paragraph describes that preset's knob against itself. The cross-preset
comparison belongs to the matched-staleness arm (Task 11), not here.

**psrl.** `staleness` 0 is the synchronous point (span 9829s, `maxS=0`).
Opening it to 1 drops span to 7227s and to 2 to 6620s. Past 2 the knob stops
mattering: 3, 4 and 5 are byte-identical (span 6680s, `maxS=3`), so admission
never builds a lead beyond S3 in this regime. `maxS` never exceeds the knob and
waste is 0.0% at every point.

**verl_v1.** Drop strategy, 25 points. `maxS` equals `max_off_policy_threshold - 1`
for thresholds 1-4 at every warmup, and for threshold 5 at every warmup but 1
(3 rather than 4); no point exceeds its cap. The cost of that bound is waste.
At `warmup=1` it falls from 61.6% (threshold 1, span 11635s) through 26.0%,
7.1% to 0.0% at threshold 4 and 5 (span 6741s). At `warmup=5` it stays high:
86.9% at threshold 1 (span 34050s) down to 23.6% at threshold 5 (span 8485s).
At a fixed threshold, more warmup batches always means more waste and a longer span.

**verl_v1_wait.** Wait strategy, 25 points. Waste is 0.0% at every point: the
strategy never discards. The bound is not enforced: the cap marker fires at
15 of 25 points, exactly the points where `threshold <= warmup`. `maxS`
follows `num_warmup_batches` rather than the threshold (at `warmup=5` it is 5
at every threshold). The price is time rather than waste: at `threshold=1`, span
grows from 10371s at `warmup=1` to 13300s at `warmup=5`, and tok/s falls from 1298 to 1012.
The best span (6741s) is `warmup=1` with threshold 4 or 5.

**verl (legacy).** `staleness_threshold` is a sample-overage ratio, not a
version count, so it has no cap rule. Waste is 0.0% at every point. Span falls
from 9595s at 0 to 6741s at 1 and then sits at 7083-7164s for 2-5, while `maxS`
keeps growing with the knob (3, 4, 6, 6, 8 at knobs 1-5).

**areal.** `max_head_offpolicyness` is not an age bound. `maxS` overshoots the
knob at every nonzero setting (knob 1-5 give `maxS` 3, 4, 6, 6, 8) with 0.0%
waste throughout, so nothing discards what overshoots; the cap marker fires at
all 5. Span falls from 9595s at 0 to 6810s at 1 and then wanders between 7024s and 7359s.

**roll.** The only one of the simple version-count knobs where `maxS` tracks the
knob exactly (0 through 5, no overshoot, no cap marker) and it does so by
paying for it in discards: waste is 29.7% at knob 1 and falls monotonically to
14.2% at knob 5 as the window loosens. Span goes 9595s at 0, 7362s at 1, 7671s
at 2, and 7221-7385s for 3-5.

**slime.** `slime_l1` sweeps `group_prefetch_factor` 1, 2, 4, 8 (admission
thresholds of 16, 32, 64, 128 groups against a batch of 16). `maxS` runs 4, 6,
7, 12 and span grows from 19940s to 21694s while tok/s falls from 2134 to
1952, so a deeper prefetch costs throughput here. Waste is 0.0% throughout
since `slime` never discards. `slime_flush` sweeps `flush_cache_interval` 0, 1,
2, 4, 8 at prefetch factor 2: `maxS` is 5-6 throughout, while span moves from
19065s (never flush, the fastest) to 21115s (flush at every publication, the
slowest) and back to 19239s at 8, so the knob changes re-prefill cost, not
staleness. `slime_flush` point 1 and `slime_l1` point 2 are the same
configuration and agree (21115s). Neither axis has a cap rule.

**skyrl.** `max_staleness_steps` is an admission quota and a violation counter,
never a filter. `maxS` overshoots the knob at every nonzero setting (knob 1-5
give 3, 4, 6, 6, 8) with 0.0% waste; the cap marker fires at all 5. Span falls
from 9595s at 0 to 6320s at 1 and sits at 6386-6554s for 2-5.

**openrlhf.** `async_queue_size` counts whole-batch lumps rather than
per-sample age. It limits outstanding work and never claims to bound a
trajectory's age, so no ceiling is drawn for it and the cap marker cannot fire.
Knob 1 is the synchronous floor (9592s, `maxS=0`). Knob 2-5 give `maxS` 3, 4,
6, 6 with 0.0% waste. Span is 6690s at knob 2 and 7003-7102s for 3-5. A
weight publish aborts in-flight work here, so overlap bought with knobs 2-5
also pays a re-prefill at every publish.

**dressage.** `keep_versions=1` is its own point: span 9200s, `maxS=3`, 31.1%
waste. Knob 2 through 5 are byte-identical (span 6557s, `maxS=3`, 0.0% waste),
a plateau past `keep_versions=2`. The cap marker fires at knob 1 (achieved 3
against a cap of 1) and knob 2 (achieved 3 against 2); knob 3-5 stay inside it.

**nemo_rl (windowed).** `max_staleness_versions` 0 is the synchronous floor
(10199s, `maxS=0`), and it already pays 16.4% waste: the rollout pump has no
version gate, so even a zero window leaves the 96-slot buffer over-sampling.
The five nonzero knobs give `maxS` 1, 2, 3, 4, 5, equal to the knob with no
cap-marker fire. Waste runs 24.0%, 30.1%, 27.6%, 23.5%, 13.2%: it peaks at
knob 3 and falls as the window approaches the buffer's depth of six batches.
Span is 8132s at knob 2 and 7370-8174s for 3-6.

**nemo_rl_in_order.** `max_lookahead_versions` 1-5 give `maxS` 1, 2, 3, 4, 5,
equal to the knob, 0.0% waste, no overshoot. Span is 7738s at knob 1 and
7562-7720s for 2-5.

**nemo_rl_ready_first.** `max_staleness_versions` never filters by version, so
the knob is checked against the achieved staleness. Knob 1 is the synchronous
floor (9595s); knobs 2-6 give `maxS` 3, 4, 6, 6, 8, exceeding the knob at every
one of them (cap marker 5/5), with 0.0% waste. Span is 6741s at knob 2 and
7083-7164s for 3-6.

**nemo_rl_weight_fifo.** The sampler selects a single generation version
(`target_version = min(in_window)`, counting groups that are still running) and
waits until that version fills a batch. It never backfills from a newer version.
Ready groups that fall below the window floor are evicted, but running groups
are never cancelled. `max_staleness_versions` 0 is the synchronous floor
(9595s). Knobs 2-6 give `maxS` 1, 2, 3, 4, 5, equal to the knob and inside it
with no cap-marker fire. Waste is 0.0% at every point because the eviction path
never fires in this regime: there are zero `drop` rows at every knob, so the
zero is a property of this workload, not of the design. Span is 7378s at knob 2
and 7572-7701s for 3-6.

## The NeMo-RL sampler ladder

`nemo_rl_ready_first`, `nemo_rl_weight_fifo` and `nemo_rl` (windowed) share one
admission implementation, so the three can be read as a ladder: `ready_first`
is L1 only, `weight_fifo` adds L3, `windowed` adds L2 and L3. Each consumed
1280 trajectories over 10 versions. S is the achieved maximum staleness, eff is
effective throughput (consumed tokens over span, tok/s), and the waste in
brackets is the `windowed` figure (the other two are 0.0% at every knob).

| knob | `ready_first` S / eff | `weight_fifo` S / eff | `windowed` S / eff | L3 (wf / rf) | L2 (w / wf) |
|---|---|---|---|---|---|
| 1 | 0 / 1403 | 0 / 1403 | 0 / 1322 (16.4%) | 1.000 | 0.942 |
| 2 | 3 / 1945 | 1 / 1825 | 1 / 1547 (24.0%) | 0.938 | 0.847 |
| 3 | 4 / 1808 | 2 / 1748 | 2 / 1453 (30.1%) | 0.967 | 0.831 |
| 4 | 6 / 1812 | 3 / 1760 | 3 / 1459 (27.6%) | 0.971 | 0.829 |
| 5 | 6 / 1833 | 4 / 1764 | 4 / 1462 (23.5%) | 0.962 | 0.829 |
| 6 | 8 / 1823 | 5 / 1778 | 5 / 1651 (13.2%) | 0.978 | 0.928 |

- **L3 is cleanly attributable.** `weight_fifo` differs from `ready_first` by
  the version filter and nothing else that fires here. Adding it moves achieved
  staleness from 3, 4, 6, 6, 8 down to 1, 2, 3, 4, 5, two to three versions,
  for 2 to 6 percent of effective throughput.
- **L2 does not pay for itself here.** At every knob the two reach the same
  achieved staleness, and on that equal footing `windowed` wastes 24.0 to 30.1
  percent of its generated tokens and lands 7 to 17 percent behind
  `weight_fifo` in effective throughput (1825 / 1547 at S=1, 1748 / 1453 at S=2,
  1760 / 1459 at S=3, 1764 / 1462 at S=4, 1778 / 1651 at S=5). That is not an
  L2 measurement anyway: the two samplers differ in selection discipline
  (backfill across versions versus wait for one) and in cancel scope (running
  plus ready groups versus ready only), and `windowed` additionally fills its
  buffer with work it later evicts. The L2 column is that confounded ratio, not
  an L2 effect. Separating them needs a hybrid arm (one selection discipline
  under each cancel scope), which this sweep does not run.
- `weight_fifo`'s eviction is modelled but inert here: zero `drop` rows at every
  knob. Its 0.0% waste therefore says nothing about whether the design discards.
- Exceedance counts are unchanged. `weight_fifo` is still 0 of 5 and now sits
  below its own cap at every knob.

**trl.** The most direct and the only strictly costly bound: `maxS` equals the
knob at every point (0 through 5) and waste is never 0. At knob 0 the strict S0
bound discards 59.8% of generated tokens (span 11434s, higher than the 9592s
synchronous floor the other presets share, because `trl` discards even at its
tightest setting rather than simply declining to admit ahead). From knob 1 waste
falls (non-increasing) from 22.2% to 14.8%, with span 7133s at knob 1 and 7597-7668s for 2-5.

**prime_rl.** All five points finish 10 versions and 1280 trajectories.
`max_off_policy_steps` 1 and 2 achieve `maxS` 1 and 2: span 8498s and 7544s,
waste 33.9% and 12.5%. Knobs 3-5 all reach `maxS=3`; knob 3 still discards
1.4% (all L3), while knobs 4 and 5 report identical numbers (span 7348s, 0.0%
waste). Effective throughput rises from 1358 to 1632 to 1769 tokens/s and
saturates at knob 3. The achieved bound follows the knob at the tight end and
stops at 3 because this workload has no older data to offer. The original
`bb1cd77` run livelocked at knobs 1 and 2; that was the ship-index bug
described under "Sweep execution", not a property of prime-rl.

**prime_rl_lag.** With `max_off_policy_steps` pinned at 1, all five
`target_lag` values (0-4) finish 10 versions, 1280 trajectories, `maxS=1`.
At `target_lag=0` the dispatcher closes for the duration of each training
step: span 7840s, 31.2% waste. Values 1 and 2 report identical numbers (span
8498s, 33.9% waste); 3 and 4 report identical numbers to each other (span
8467s, 35.5%). The dispatch gate itself is non-binding for `target_lag >= 1`
because at most one training step is in flight; the small difference at 3-4
comes from the preset's derived staging window (`ingress_window_groups` grows
with `target_lag`), not from the staleness bound. `target_lag` therefore does
not move the achieved upper bound in this regime.

## The cap marker, checked against this run

`srl/visualizer/staleness_sweep.py` draws a point whose achieved `maxS` exceeds
its designed ceiling (per `_CAP_RULES`) as a red `x` on the staleness line,
distinct from the orange circle used for in-bound points. Evaluated on this
run's data it fires at: all 5 of `areal`'s and 5 of `skyrl`'s nonzero points
(both non-bounds), 4 of `nemo_rl_ready_first`'s 5, 2 of
`dressage`'s 5 (`keep_versions` 1 and 2), and 15 of `verl_v1_wait`'s 25 (every
point with `threshold <= warmup`, by design of the wait strategy). It does not
fire for `psrl`, `roll`, `trl`, `nemo_rl`, `nemo_rl_in_order`,
`nemo_rl_weight_fifo`, `prime_rl` or `verl_v1`'s drop grid,
which holds its bound at all 25 points. It cannot fire for `verl`, `slime` or
`openrlhf`, whose axes carry no ceiling because they limit outstanding work,
KV lifetime or sample overage rather than a trajectory's age.
`prime_rl_lag` reaches `maxS=1` at every point, within the pinned
`max_off_policy_steps=1`, so it does not exceed its cap either.
