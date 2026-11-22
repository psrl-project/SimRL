# Single-batch (staleness-0) rollout span with ThunderAgent OFF: baseline placement vs ThunderAgent, Qwen3.5-9B SkyRL-293 SWE-Gym

> **Correction (2026-11-23): the headline gap in this report is substantially an artifact, and its
> "baseline" arm is not the baseline this repo defines.** Two things were wrong at run time:
> (1) `enable_trajectory_sticky` still defaulted to `True`, so this arm is *baseline + a blanket
> router pin*, not `request_num_balance` as the recorded baselines run it (they all carry
> `enable_trajectory_sticky: false`). It now defaults to `False` (commit `76b467b`).
> (2) The converted trace lists each group's 16 siblings in completion order, and that order
> correlates with length (`corr = +0.834`). `request_num_balance` dispatches in list order and is
> effectively round-robin, so it systematically gave one instance the longest 4 siblings of every
> group — measured per-instance generated tokens were 1.073M / 1.25M / 1.33M / 1.456M, a 1.36x
> skew matching the trace's own per-slot length ratio exactly. ThunderAgent's placement happens to
> scramble that order, so part of the "ThunderAgent is faster" gap here measures the trace's
> recording order rather than scheduling. `read_agentic_trace` now orders by a sampler id instead
> (commit `c3dd2da`). A corrected re-run on the id-ordered trace with sticky explicitly off is in
> progress; treat this report's gap as an upper bound until it lands.

## 1. Question and knob values

Same 12-point single-batch grid as `2026-11-22-sky-swe-9b-single-batch.md` (`tp in {1,2}` x rollout
GPU budget in `{4,8}` with `n_instances = budget // tp` x `batch_size in {16,32,64}`; same trace,
model, kernel tables, per-TP KV blocks, training mesh, `n_versions=1`, `num_warmup_batches=0.01`),
re-run with ThunderAgent turned off. Question: at single-batch scale, with no cross-version
pipelining for either arm, what does ThunderAgent placement buy over the plain baseline placement,
and does the TP1-vs-TP2 picture change under baseline placement?

| Knob | ThunderAgent arm (previous run, untouched) | Baseline arm (this run) |
|---|---|---|
| `routing_strategy` | `session_pinned` | **`request_num_balance`** |
| `session_scheduler` | `thunder_agent_original` | **`passthrough`** |

Nothing else differs. Checked, not assumed:

- **Provenance of the pairing**: `outputs/simulate/sky_swe_9b_sweep_kv/b32_baseline/manifest.json`
  has `rollout.router.strategy = "request_num_balance"` (line 54) and
  `rollout.session_scheduler = "passthrough"` (line 45).
- **Registered names**: `@register_session_scheduler("passthrough")` at
  `srl/component/agent/session/passthrough.py:8`; `@register_strategy("request_num_balance")` at
  `srl/component/rollout/router/strategies/request_num_balance.py:9`. `SimConfig` accepted the pair
  and all 12 runs completed.
- **Only those two fields changed between arms**: I dumped every `SimConfig` field plus the
  `VerlV1Policy` state for all 12 points, for the thunder placement before editing the driver, for
  the thunder placement after, and for the baseline. Thunder-before == thunder-after for all 12
  points (object addresses normalised), and thunder vs baseline differ in exactly
  `routing_strategy` and `session_scheduler` and nothing else.
- **`session_pinned`'s gate caveat does not apply to the baseline**: the three `AdmissionGate` caps
  stay at their disabled defaults in both arms (as before), and `max_concurrency=None`,
  `max_active_trajectories=0` are unchanged. Note the sibling sweep's manifest also has
  `max_concurrency=256`, `max_active_trajectories=1280` and `kv_blocks=259967`; per the brief those
  were NOT copied. Only the router/scheduler pairing was taken from it.

## 2. Session

- git head `c30deb0`. `preflight.py` reported `blocking: []`, no dirty `srl/` files, one warning
  (`SIMRL_KV_CACHE` unset, irrelevant: `kv_blocks` is set explicitly per TP). The previous
  thunder-arm run was at `c527086`; `git diff c527086 c30deb0 -- srl` is empty (docs only), so both
  arms ran the same `srl/`. Code fingerprint on every baseline row:
  `747ff6cca042cd7919261e4b8064285e50a268d9`, one value across all 12.
- Telemetry level: **`full`** for all 12 points (JsonlStore per point), as in the thunder arm.
- **Caveat, unchanged: these telemetry-on spans are NOT comparable to the telemetry-off 10-version
  sweep** (`outputs/simulate/sky_swe_9b_tp_sweep/summary.json`). `workflow/_shared/lessons.md`
  2026-11-06 records that `log_telemetry=false` changes the simulation itself (it batches rollout
  iterations). Both arms here ran telemetry-on, so the thunder-vs-baseline comparison below is
  internally fair; absolute spans should not be read against the 10-version numbers.
- Output tree: `outputs/simulate/sky_swe_9b_single_batch_baseline/<point>/{logs,plots}` plus
  `summary.json` (new). `outputs/simulate/sky_swe_9b_single_batch/summary.json` was not touched: md5
  `3ae681ea923b6148729049a09c6b1127` and mtime `2026-11-22 23:49:59` are identical before and after
  this run, and no file under that tree is newer than the previous report.
- Driver: `workflow/validate/experiments/sky_swe_9b_tp_sweep.py` (gitignored), extended in place
  with `--single-batch --placement {baseline,thunder}` (default `baseline`) and a `PLACEMENTS` table.
  The driver refuses `--placement thunder` for single-batch and `_write_summary_single` refuses to
  write the thunder arm's summary, so the thunder tree cannot be rewritten by accident. Baseline
  rows carry `row_id`, `rerun` (whose spec includes `mode` and `placement`, so `build(spec,
  output_dir)` rebuilds the row) and `code`; the thunder rows from the previous run do not (that
  run predates this), and I did not rewrite them.
- Parallel grid via `parallel.run_grid`, run under `workspace run root` once. Deterministic; one
  run per point, no seed variation.

## 3. Baseline arm, 12 rows

All times in seconds. `rollout_makespan_s` is `train_timestamps[0][0]`, `train_s` is that step's
duration; `span == rollout_makespan_s + train_s` (difference exactly 0.0 on all 12 rows).

| point | tp | n_inst | budget | batch | span | rollout_makespan_s | train_s | consumed_groups | dropped | max_staleness | prefill_share | hit_rate | preemptions |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tp1_n4_b16 | 1 | 4 | 4 | 16 | 1453.2 | 1143.0 | 310.2 | 16 | 0 | 0 | 0.0636 | 0.9677 | 0 |
| tp1_n4_b32 | 1 | 4 | 4 | 32 | 3100.4 | 2400.0 | 700.4 | 32 | 0 | 0 | 0.0759 | 0.9699 | 0 |
| tp1_n4_b64 | 1 | 4 | 4 | 64 | 13056.3 | 11628.4 | 1427.9 | 64 | 0 | 0 | 0.6450 | 0.3514 | 611 |
| tp1_n8_b16 | 1 | 8 | 8 | 16 | 1197.2 | 887.0 | 310.2 | 16 | 0 | 0 | 0.0542 | 0.9648 | 0 |
| tp1_n8_b32 | 1 | 8 | 8 | 32 | 2537.0 | 1836.6 | 700.4 | 32 | 0 | 0 | 0.0744 | 0.9672 | 0 |
| tp1_n8_b64 | 1 | 8 | 8 | 64 | 6894.6 | 5466.7 | 1427.9 | 64 | 0 | 0 | 0.2175 | 0.8613 | 135 |
| tp2_n2_b16 | 2 | 2 | 4 | 16 | 1427.6 | 1117.4 | 310.2 | 16 | 0 | 0 | 0.0548 | 0.9693 | 0 |
| tp2_n2_b32 | 2 | 2 | 4 | 32 | 2982.3 | 2281.9 | 700.4 | 32 | 0 | 0 | 0.0697 | 0.9709 | 0 |
| tp2_n2_b64 | 2 | 2 | 4 | 64 | 10856.4 | 9428.5 | 1427.9 | 64 | 0 | 0 | 0.5849 | 0.4957 | 250 |
| tp2_n4_b16 | 2 | 4 | 8 | 16 | 1131.8 | 821.5 | 310.2 | 16 | 0 | 0 | 0.0377 | 0.9677 | 0 |
| tp2_n4_b32 | 2 | 4 | 8 | 32 | 2217.3 | 1516.9 | 700.4 | 32 | 0 | 0 | 0.0581 | 0.9699 | 0 |
| tp2_n4_b64 | 2 | 4 | 8 | 64 | 4046.8 | 2618.9 | 1427.9 | 64 | 0 | 0 | 0.0676 | 0.9711 | 0 |

### Verification (read from each finished run's own `SimResult`/`StalenessReport`, not config)

All 12 points pass every check; nothing is dropped or failed.

- `consumed_groups == batch_size` on 12/12 (16/32/64).
- `dropped == 0` on 12/12.
- `max_staleness == 0` (`result.max_staleness_true`) on 12/12; `max_staleness_reported == 0` and
  `staleness_strict == True` on 12/12.
- `versions_done == 1`, `n_train_steps == 1`, `livelocked == False` on 12/12.
- `span == rollout_makespan_s + train_s`: difference 0.0 on 12/12.
- Same consumed work as the thunder arm (gate 3 of the validate skill): `tokens_per_group` ratio
  baseline/thunder is 1.00000 to 5 decimals at all 12 points, and `consumed_tokens` is equal at all
  12. `train_s` agrees between arms to within 2e-12 s (float summation order), as expected since
  the training mesh and the consumed batch are the same.
- Every `instance_load.png` exists and is 0.43 MB to 1.2 MB.
- Not byte-identical to the thunder arm (rule 4): every one of the 12 rollout makespans differs, so
  the switch took effect. Config diff between arms is exactly the two fields in Section 1.

## 4. ThunderAgent vs baseline, all 12 points

**Sign convention: `% = (baseline / thunder - 1) * 100`. Positive means the baseline is SLOWER
(larger time) and ThunderAgent is faster.** All 12 values are positive, i.e. ThunderAgent is faster
at every point, on both span and rollout makespan.

| point | thunder span | baseline span | span % | thunder rollout | baseline rollout | rollout % | hit_rate T / B | prefill_share T / B | preempt T / B |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| tp1_n4_b16 | 1339.7 | 1453.2 | +8.5% | 1029.4 | 1143.0 | +11.0% | 0.9682 / 0.9677 | 0.0610 / 0.0636 | 0 / 0 |
| tp1_n4_b32 | 2675.9 | 3100.4 | +15.9% | 1975.5 | 2400.0 | +21.5% | 0.9701 / 0.9699 | 0.0726 / 0.0759 | 0 / 0 |
| tp1_n4_b64 | 9676.6 | 13056.3 | +34.9% | 8248.7 | 11628.4 | +41.0% | 0.4860 / 0.3514 | 0.5848 / 0.6450 | 464 / 611 |
| tp1_n8_b16 | 1156.4 | 1197.2 | +3.5% | 846.2 | 887.0 | +4.8% | 0.9659 / 0.9648 | 0.0509 / 0.0542 | 0 / 0 |
| tp1_n8_b32 | 2081.9 | 2537.0 | +21.9% | 1381.5 | 1836.6 | +32.9% | 0.9681 / 0.9672 | 0.0668 / 0.0744 | 0 / 0 |
| tp1_n8_b64 | 4240.0 | 6894.6 | +62.6% | 2812.1 | 5466.7 | +94.4% | 0.9576 / 0.8613 | 0.0933 / 0.2175 | 18 / 135 |
| tp2_n2_b16 | 1391.5 | 1427.6 | +2.6% | 1081.3 | 1117.4 | +3.3% | 0.9694 / 0.9693 | 0.0540 / 0.0548 | 0 / 0 |
| tp2_n2_b32 | 2889.3 | 2982.3 | +3.2% | 2188.9 | 2281.9 | +4.2% | 0.9710 / 0.9709 | 0.0687 / 0.0697 | 0 / 0 |
| tp2_n2_b64 | 8841.1 | 10856.4 | +22.8% | 7413.2 | 9428.5 | +27.2% | 0.6476 / 0.4957 | 0.4948 / 0.5849 | 156 / 250 |
| tp2_n4_b16 | 1043.9 | 1131.8 | +8.4% | 733.6 | 821.5 | +12.0% | 0.9683 / 0.9677 | 0.0361 / 0.0377 | 0 / 0 |
| tp2_n4_b32 | 2016.4 | 2217.3 | +10.0% | 1316.0 | 1516.9 | +15.3% | 0.9701 / 0.9699 | 0.0562 / 0.0581 | 0 / 0 |
| tp2_n4_b64 | 3704.8 | 4046.8 | +9.2% | 2276.9 | 2618.9 | +15.0% | 0.9714 / 0.9711 | 0.0655 / 0.0676 | 0 / 0 |

Why two percentages: `train_s` is identical across arms at a given batch size (310.2 / 700.4 /
1427.9 s), so it dilutes the span difference. The `rollout %` column is the placement effect itself;
the absolute seconds saved are the same in both columns (span difference equals rollout difference
to 1e-12 s).

Summaries (geometric mean over the 12 points): span +15.9%, rollout makespan +21.6% (baseline
slower). By batch size, rollout %: b16 `[+11.0, +4.8, +3.3, +12.0]`, b32 `[+21.5, +32.9, +4.2,
+15.3]`, b64 `[+41.0, +94.4, +27.2, +15.0]` (point order tp1_n4, tp1_n8, tp2_n2, tp2_n4).

Noise discipline. The ~21.5% band from the previous reports is the `generation_attention` TP1-vs-TP2
fit asymmetry and applies to cross-TP comparisons. Both arms here share the same cost model, the
same TP and the same kernel tables at each point, so that fit bias is common-mode; I did not measure
an arm-vs-arm noise floor, and the simulator is deterministic with no seed variation, so no
confidence interval exists. What I can say: the sign is the same on 12/12 points; the three smallest
gaps (+2.6%, +3.2%, +3.5% on span; all at b16/b32 with budget 4 or TP1/n8/b16) are small enough
that I do not claim them individually as real effects. The large gaps are at b64 and at
`tp1_n8_b32`.

What the telemetry shows, and what it does not. At b64 the baseline has more preemptions (611 vs
464, 135 vs 18, 250 vs 156) and a lower hit rate (0.35 vs 0.49, 0.86 vs 0.96, 0.50 vs 0.65) at
every point where preemptions occur, which is consistent with the larger gaps there. At b16/b32 the
hit rate matches to three decimals and preemptions are 0 in both arms, so cache affinity does not
explain those gaps (including `tp1_n8_b32` at +32.9% rollout). I did not diagnose where that time
goes (not looked at: per-instance load imbalance or tail placement); see Not established.

## 5. TP1 vs TP2 within the baseline arm

Same discipline as before: matched GPU budget and batch; a gap under the ~21.5% band is not read
as a real effect. `TP2 vs TP1 = (TP2 / TP1 - 1) * 100`, negative means TP2 faster. Thunder-arm
numbers from the previous report in the last column for reference.

| budget | batch | TP1 span | TP2 span | TP2 vs TP1 (span) | TP2 vs TP1 (rollout) | verdict | thunder arm span gap |
|---|---|---:|---:|---:|---:|---|---:|
| 4 | 16 | 1453.2 | 1427.6 | -1.8% | -2.2% | within noise band | +3.9% |
| 4 | 32 | 3100.4 | 2982.3 | -3.8% | -4.9% | within noise band | +8.0% |
| 4 | 64 | 13056.3 | 10856.4 | -16.8% | -18.9% | within noise band (close) | -8.6% |
| 8 | 16 | 1197.2 | 1131.8 | -5.5% | -7.4% | within noise band | -9.7% |
| 8 | 32 | 2537.0 | 2217.3 | -12.6% | -17.4% | within noise band | -3.1% |
| 8 | 64 | 6894.6 | 4046.8 | **-41.3%** | **-52.1%** | **exceeds noise band** | -12.6% |

5 of 6 baseline points are inside the band. Under baseline placement TP2 is faster at all 6 points
(sign no longer alternates, unlike the thunder arm where it flipped between +3.9/+8.0 and the
negatives), but five of those gaps are sub-noise, so "TP2 always faster" is not established from
those five; the consistent sign is a hint, not a finding.

The one point beyond the band is `budget 8 / batch 64`: TP1/n8 has 135 preemptions and hit rate
0.8613, TP2/n4 has 0 preemptions and hit rate 0.9711. That is a KV-capacity regime difference
visible in the run's own telemetry (TP1 has 102553 blocks per instance against TP2's 261875), not
only a kernel-fit residual, and the gap is about twice the band. It appears only under baseline
placement; with ThunderAgent the same pair gives -12.6% with 18 vs 0 preemptions. I therefore treat
it as a real effect of this simulator at this point, conditional on baseline placement and on the
`composed` model, and do not generalise it beyond that point.

## 6. Does single-batch change the picture relative to the 10-version finding?

The sibling 10-version sweep (`outputs/simulate/sky_swe_9b_sweep_kv/`, TP2/n4/b32) printed
`26048s` for the baseline and `17697s` for ThunderAgent (read from the two `*.log` files' "busy ...
of the Ns span" lines; telemetry level `standard`). That is baseline +47.2% slower.

Single-batch at the same shape (`tp2_n4_b32`): baseline +10.0% span, +15.3% rollout makespan.

- **Direction is the same**: ThunderAgent wins in both regimes, and at every one of the 12
  single-batch points.
- **Magnitude is not the same**: the single-batch gap at the matching point is about a fifth of the
  10-version gap (+10.0% vs +47.2% on span). So at single-batch scale the ThunderAgent advantage at
  TP2/n4/b32 is real in sign but much smaller than the 10-version headline. This is a real
  difference in regime, not a contradiction to be explained away: one batch has no cross-version
  pipelining, no warmup prefetch and no second batch for either arm, so whatever ThunderAgent gains
  from interacting with those (carried-over sessions, refill, KV reuse across batches) is simply
  absent here, and the 10-version number includes it for both arms.
- The advantage is not uniform inside single-batch either: it is small at b16 and at budget 4/TP2,
  and large exactly where there is KV pressure (b64), up to +94% on rollout at `tp1_n8_b64`.
- **The two numbers are not a clean like-for-like pair, so the ratio of the gaps should not be
  over-read.** The sibling's thunder arm uses `router.strategy = "thunder_agent_original"` (a
  router strategy), not this driver's `session_pinned`; it also has `max_concurrency=256`,
  `max_active_trajectories=1280`, `kv_blocks=259967` (vs 261875 here) and telemetry level
  `standard`. I did not re-run the 10-version sweep with this driver's config, so I cannot say how
  much of the 47.2% vs 10.0% is regime (batches) and how much is configuration.

## 7. Instance-load plots (baseline arm)

Rendered by `python -m srl.cli.plot <point_dir> --only instance_load`, all 12 non-empty:

- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch_baseline/tp1_n4_b16/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch_baseline/tp1_n4_b32/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch_baseline/tp1_n4_b64/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch_baseline/tp1_n8_b16/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch_baseline/tp1_n8_b32/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch_baseline/tp1_n8_b64/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch_baseline/tp2_n2_b16/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch_baseline/tp2_n2_b32/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch_baseline/tp2_n2_b64/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch_baseline/tp2_n4_b16/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch_baseline/tp2_n4_b32/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch_baseline/tp2_n4_b64/plots/instance_load.png`

The 12 matching ThunderAgent-arm plots already exist at the same relative path under
`/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch/<point>/plots/instance_load.png`
(same point names) for side-by-side viewing. I generated the baseline plots but did not inspect
them visually.

## Where the mechanism differed from the brief

1. The brief suggested `--single-batch --arm baseline`. I named the flag `--placement` (an `--arm`
   would be confused with the row-level `arm` field the rerun spec already uses); values
   `baseline` (default) and `thunder`, and `thunder` is refused for single-batch on purpose.
2. First launch crashed on all points with `num_warmup_batches=2.0 floors to 64`: my new
   `spec["mode"]` override was applied after `build()` had already chosen `n_versions` and
   `num_warmup_batches` from the keyword `mode`. No point had started; I moved the override above
   that branch, deleted the partial output tree, re-checked the config dumps (thunder unchanged,
   baseline differs in exactly two fields) and relaunched. The reported run is the relaunch.
3. Row `arm` for baseline rows is `composed_rollout_baseline` (thunder rows keep
   `composed_rollout`), with extra `placement`, `routing_strategy`, `session_scheduler` columns, so
   the two arms cannot be merged by `row_id` by mistake.
4. Everything else (pairing, registered names, per-point telemetry, plots) matched the brief.

## Not established

- **Why ThunderAgent is faster at b16/b32.** Hit rate and preemptions are equal in both arms there,
  so the KV/cache mechanism that plausibly explains b64 does not explain, for instance, +32.9%
  rollout at `tp1_n8_b32`. I did not diagnose it (load imbalance or placement tail are candidates,
  untested). The b64 link to preemptions and hit rate is a correlation in the telemetry, not a
  demonstrated cause.
- **Any noise floor for arm-vs-arm differences.** Deterministic runs, no seed variation; the 21.5%
  band is a cross-TP fit-asymmetry band and I only argued, did not measure, that it cancels within
  a TP. The +2.6%, +3.2%, +3.5% span gaps are not claimed as individually real; only the consistent
  sign across 12 points and the large b64/KV-pressure gaps carry weight.
- **That single-batch is a fifth of the 10-version gap in general.** One matching shape
  (`tp2_n4_b32`), and the sibling's configuration differs from this driver's in the ways listed in
  Section 6; I did not re-run the 10-version baseline/thunder pair under this driver. I also did not
  re-read 26048/17697 from a summary file (the sibling sweep has none); they come from its logs.
- **TP2-faster-everywhere under baseline.** Only `budget 8 / batch 64` is beyond the band, and it
  is conditional on baseline placement; the other five gaps are sub-noise.
- **Ground truth.** Same `composed`-model caveat as before: attention/collective/elementwise/gemm/
  gdn_decode fits are above the project's 5% gate for Qwen3.5-9B, so every span is directional.
- **Telemetry-on spans are not comparable to the telemetry-off 10-version sweep.**
- **The plots were generated but not visually inspected by me.**
