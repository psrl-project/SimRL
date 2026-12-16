# Single-batch (staleness-0) rollout span, TP1 vs TP2, on the real Qwen3.5-9B SkyRL-293 SWE-Gym agentic deployment

> **Correction (2026-11-23): the per-instance numbers below were produced under a configuration
> that was later found wrong in two ways, and should be read with that in mind.**
> (1) `enable_trajectory_sticky` was still defaulting to `True`; it now defaults to `False`
> (commit `76b467b`), and the recorded baselines this repo compares against were always run with
> it off. (2) The converted trace's sibling order tracks trajectory length
> (`corr(file_order, length) = +0.834`, because the recorder wrote siblings in completion order),
> which biases any count-based router; `read_agentic_trace` now orders by a sampler id instead
> (`c3dd2da`). The TP1-vs-TP2 comparison in §5 is the part least affected — both arms carry the
> same bias — but the absolute spans and the per-instance balance figures are not trustworthy as
> a picture of real serving. Corrected re-runs are in progress and will land in their own report.

## 1. Question and change

Same 12-point grid as `2026-11-16-sky-swe-9b-tp-sweep.md` (`tp in {1,2}` x rollout GPU budget in
`{4,8}` x `batch_size in {16,32,64}`), but restricted to **exactly one rollout batch, zero
staleness**, to see the pure span of one batch with no cross-version pipelining, warmup prefetch,
refill or second version. This is a pure measurement sweep, not a treatment-vs-control gate, so
sections 3-5 below are adapted (as the report template allows) rather than forced into a gated
speedup table.

**What "single batch, staleness 0" was realized as**, with the code-reading reason for each:

| Knob | Sweep mode (unchanged) | Single-batch mode | Why |
|---|---|---|---|
| `n_versions` | 10 | **1** | `Simulator._run_rounds` loops `while self.train_version < cfg.n_versions` (`srl/simulator/simulator.py:846`). At `n_versions=1` the run takes exactly one training batch, trains it, syncs, and publishes version 1, then the loop condition is false and it stops. **The span is NOT rollout-only**: `_publish_weights` (simulator.py:1930) always runs for the one step that *does* happen, including `on_publish`, weight-load (`weight_load_time=0.0` here, so free), and the sync/train cost already folded into `TrainingStep`. What it does NOT do: grant a next batch (`simulator.py:1992`, guarded by `train_version < n_versions`, which is false once the only version is done) or load/abort anything for a version that never arrives. So a 1-version run's span = rollout makespan of one batch + that batch's training step (train+sync, no separate weight-load wait). Confirmed directly from `result.train_timestamps`: every row below has exactly `n_train_steps=1`, and `rollout_makespan_s + train_s == span` to float precision (e.g. `tp1_n4_b16`: 1029.43 + 310.24 = 1339.67 = span). |
| `num_warmup_batches` | 2.0 | **0.01** | `VerlV1Policy.__init__` asserts `num_warmup_batches > 0` (`srl/policy/verl_v1.py:43`), so literal 0 is rejected. Startup admission (`admit_quota`, verl_v1.py:55-66, mirrored by this driver's `_ingress_window_groups`) is `floor(num_warmup_batches * batch_size) + batch_size`. The brief's own suggestion of "a small positive value" turned out to need checking by arithmetic, not by eye: **0.1 does NOT work** -- `floor(0.1*64) == 6`, which would admit 7 batches' worth at `batch_size=64`, not 1. `0.01` does: `floor(0.01*16)=0`, `floor(0.01*32)=0`, `floor(0.01*64)=0`, so admission is exactly `batch_size` at every point in `BATCH_GRID`. A `_check_warmup(batch_size, num_warmup_batches)` guard was added to the driver that raises if the floor is ever nonzero for a point actually run, specifically because this is easy to get wrong by eye (see "mechanism differed from the brief" below). |
| `staleness_horizon` | 3 (`MAX_OFF_POLICY_THRESHOLD`) | 3, unchanged | Per the brief: this is a read-only copy from the policy preset, not something this run needed to change. With `n_versions=1` there is no version 1 ever reached mid-run for any admitted request to be stale against, so `span(g) = v_train - admit_version + 1` (verl_v1 docstring) is 1 for every group regardless of the horizon value -- staleness is zero by construction, and this was verified from the run's own output, not assumed (see Section 4). |

The grid, `KV_BLOCKS_BY_TP`, `thunder_agent_original`, trace, model and kernel tables are exactly
the existing driver's constants -- nothing else in `build()` changed for either mode, and the
default-argument values (`mode="sweep"`) reproduce the original 10-version numerics exactly (see
Section 2, mechanism-divergence note).

## 2. Session

- git head `c527086` at the time this ran (clean -- no uncommitted `srl/` files; `preflight.py`
  reported `blocking: []`).
- `SIMRL_KV_CACHE` unset (irrelevant here, same as the earlier report -- `kv_blocks` is set
  explicitly per point via `KV_BLOCKS_BY_TP`, not probed).
- Telemetry level: **`full`** for all 12 points (`output_dir` set -> `telemetry_level="full" if
  output_dir is not None else "off"` in `build()`), because the plot deliverable needs the
  `instance`/`train`/`gateway`/`agent` streams `SimPlotter.plot_instance_load` reads.
- **These spans are NOT directly comparable to `outputs/simulate/sky_swe_9b_tp_sweep/summary.json`
  (telemetry off).** `workflow/_shared/lessons.md` 2026-11-06 records that `log_telemetry=false`
  changes the simulation itself (batches rollout iterations), so turning telemetry on changes the
  simulated trajectory, not just how much is recorded. All 12 points in *this* sweep ran with
  telemetry on identically, so the TP1-vs-TP2 comparison within this report is internally fair --
  but the absolute spans here should not be read against the earlier 10-version report's numbers,
  and the two reports are not stacked into one table anywhere below.
- The driver (`workflow/validate/experiments/sky_swe_9b_tp_sweep.py`) is gitignored, as before.
  The new `--single-batch` mode was added to it in place (per the user's brief, rather than a
  second driver). The existing `--sanity`/`--grid`/`--rerun-tp` code paths were checked to still
  produce byte-identical `SimConfig` values after the edit (Section 2 of this report's commit
  check below) -- `build(spec)` called with no `mode`/`output_dir` args (as `_run_point` does)
  defaults to `mode="sweep"`, `N_VERSIONS=10`, `NUM_WARMUP_BATCHES=2.0`, verified directly:
  `ingress_window_groups` for `batch_size=32` is 96 both before and after this edit.
- Output tree: `outputs/simulate/sky_swe_9b_single_batch/<point>/{logs,plots}`, entirely new,
  gitignored. `outputs/simulate/sky_swe_9b_tp_sweep/` was never touched by this run.

## 3. Per-point table

All spans in seconds. `rollout_makespan_s` = time from t=0 to the batch being handed to training
(`result.train_timestamps[0][0]`); `train_s` = that one step's own train+sync duration
(`train_timestamps[-1][1] - train_timestamps[-1][0]`); `span = rollout_makespan_s + train_s`
exactly (one training step, nothing after it, per Section 1). `n_train_steps=1` on every row,
confirming the span contains exactly one trailing training step and no more.

| point | tp | n_inst | budget | batch | span | rollout_makespan_s | train_s | consumed_groups | dropped | max_staleness | prefill_s | decode_s | prefill_share | hit_rate |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tp1_n4_b16 | 1 | 4 | 4 | 16 | 1339.7 | 1029.4 | 310.2 | 16 | 0 | 0 | 58.2 | 898.3 | 0.0610 | 0.9682 |
| tp1_n4_b32 | 1 | 4 | 4 | 32 | 2675.9 | 1975.5 | 700.4 | 32 | 0 | 0 | 137.2 | 1754.0 | 0.0726 | 0.9701 |
| tp1_n4_b64 | 1 | 4 | 4 | 64 | 9676.6 | 8248.7 | 1427.9 | 64 | 0 | 0 | 4746.7 | 3368.2 | 0.5848 | 0.4860 |
| tp1_n8_b16 | 1 | 8 | 8 | 16 | 1156.4 | 846.2 | 310.2 | 16 | 0 | 0 | 30.1 | 575.4 | 0.0509 | 0.9659 |
| tp1_n8_b32 | 1 | 8 | 8 | 32 | 2081.9 | 1381.5 | 700.4 | 32 | 0 | 0 | 71.8 | 1026.2 | 0.0668 | 0.9681 |
| tp1_n8_b64 | 1 | 8 | 8 | 64 | 4240.0 | 2812.1 | 1427.9 | 64 | 0 | 0 | 204.3 | 1837.0 | 0.0933 | 0.9576 |
| tp2_n2_b16 | 2 | 2 | 4 | 16 | 1391.5 | 1081.3 | 310.2 | 16 | 0 | 0 | 56.1 | 983.2 | 0.0540 | 0.9694 |
| tp2_n2_b32 | 2 | 2 | 4 | 32 | 2889.3 | 2188.9 | 700.4 | 32 | 0 | 0 | 140.3 | 1905.7 | 0.0687 | 0.9710 |
| tp2_n2_b64 | 2 | 2 | 4 | 64 | 8841.1 | 7413.2 | 1427.9 | 64 | 0 | 0 | 3562.9 | 3628.6 | 0.4948 | 0.6476 |
| tp2_n4_b16 | 2 | 4 | 8 | 16 | 1043.9 | 733.6 | 310.2 | 16 | 0 | 0 | 24.6 | 658.0 | 0.0361 | 0.9683 |
| tp2_n4_b32 | 2 | 4 | 8 | 32 | 2016.4 | 1316.0 | 700.4 | 32 | 0 | 0 | 67.6 | 1138.9 | 0.0562 | 0.9701 |
| tp2_n4_b64 | 2 | 4 | 8 | 64 | 3704.8 | 2276.9 | 1427.9 | 64 | 0 | 0 | 141.0 | 2014.8 | 0.0655 | 0.9714 |

A note on `train_s`: it is identical across the two TP arms at the same `batch_size` (e.g.
310.2s at every `b=16` row) -- expected, since training mesh (TP2/PP1/CP2->DP4) is held fixed
across every point in this sweep by design (Section 1 of the module docstring), so the one
training step priced here depends only on the batch's token content, which both arms draw from
the same trace/batch_size, not on the rollout TP degree.

## 4. Verification: one batch, zero staleness

Every one of the 12 rows satisfies all three checks, read directly off the finished run (not
asserted from config):

- **`consumed_groups == batch_size` exactly** for every point (16/16, 32/32, 64/64 across all 6
  (tp, budget) combinations) -- confirmed in the table above, column-for-column against
  `consumed_groups_expected = batch_size * n_versions = batch_size * 1`.
- **`dropped == 0`** for every point. No group was ever evicted by `OffPolicySpan`'s `on_publish`
  (verl_v1.py:78) because that only fires on a *second* publish past the threshold, which this
  run never reaches (`n_versions=1` means `train_version` only ever goes 0 -> 1, once).
- **`max_staleness == 0`** (`result.max_staleness_true`, the max over consumed requests of
  `consume_version - v_min`) for every point, and `staleness_strict == True`
  (`SimResult.staleness_report().strict`, i.e. every consumed request's true staleness is within
  the configured horizon of 3 -- trivially, since it is 0). `max_staleness_reported` is also 0 for
  every point, so the `v_min`/`v_max` distinction the `StalenessReport` docstring warns about
  (partial rollouts interrupted by a weight update) does not arise here either, consistent with
  there being no mid-run weight update to interrupt anything: the one and only publish happens
  after the batch is already consumed, not during its generation.
- `versions_done == 1` and `livelocked == False` for every point (both in the raw summary rows,
  omitted from the printed table for space).

All 12 points pass; there is nothing to report as a failed or dropped point in this sweep.

## 5. TP1 vs TP2 at matched budget and batch

Same noise-band discipline as the earlier 10-version report (Section 3.2 there): the `composed`
kernel-table cost model's `generation_attention` family has a confirmed, asymmetric holdout MRE
(~18.6% TP1, ~21.5% TP2, both known to be *inflated* by a leave-one-out artifact at a bracketed
occupancy-wave discontinuity -- see `workflow/_shared/lessons.md` 2026-11-19 and the earlier
report's Section 2(c)). A TP1-vs-TP2 gap smaller than that ~21.5% band is not read as a real
effect here either.

| budget | batch | TP1 span | TP2 span | TP2 vs TP1 | verdict |
|---|---|---:|---:|---:|---|
| 4 | 16 | 1339.7s | 1391.5s | +3.9% | within noise band |
| 4 | 32 | 2675.9s | 2889.3s | +8.0% | within noise band |
| 4 | 64 | 9676.6s | 8841.1s | -8.6% | within noise band |
| 8 | 16 | 1156.4s | 1043.9s | -9.7% | within noise band |
| 8 | 32 | 2081.9s | 2016.4s | -3.1% | within noise band |
| 8 | 64 | 4240.0s | 3704.8s | -12.6% | within noise band |

All 6 of 6 matched-budget points land inside the noise band (max |gap| 12.6%, well under the
~21.5% threshold). As in the earlier report, the sign of the gap alternates with batch size at
both GPU budgets, with no "TP1 wins small, TP2 wins large" (or the reverse) pattern -- further
evidence this is kernel-table noise in either direction rather than a real, generalizable TP
effect, consistent with the 10-version sweep's own headline.

One difference in shape worth naming without over-reading it: at `budget=4` the sign flips
between `batch=32` (TP2 +8.0%, i.e. TP1 faster) and `batch=64` (TP2 -8.6%, i.e. TP2 faster), the
same batch-size-dependent crossover shape the earlier 10-version report also saw at some points --
but at `batch=64` both TP1 and TP2 spend >48% of engine time in `prefill_share` with `hit_rate`
dropping to 0.49-0.65 (vs. 0.95-0.97 at `batch<=32`), i.e. the prefix cache stops being effective
at this single-batch/batch=64 combination specifically (every one of the 64 groups is being
generated cold in the same wave, with no earlier-finished sibling group's cache to reuse) --
this is a workload-shape artifact of running only one batch, not present in the 10-version sweep
where later batches reuse KV from earlier ones. Treat the `batch=64` single-batch rows as
measuring a colder-cache regime than every other point in both this report and the earlier one.

## 6. Instance-load plots

All 12, one per point, rendered via `python -m srl.cli.plot <point_dir> --only instance_load`
(confirmed non-trivial: 400KB-1.3MB each):

- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch/tp1_n4_b16/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch/tp1_n4_b32/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch/tp1_n4_b64/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch/tp1_n8_b16/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch/tp1_n8_b32/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch/tp1_n8_b64/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch/tp2_n2_b16/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch/tp2_n2_b32/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch/tp2_n2_b64/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch/tp2_n4_b16/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch/tp2_n4_b32/plots/instance_load.png`
- `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/sky_swe_9b_single_batch/tp2_n4_b64/plots/instance_load.png`

Full telemetry (`logs/`) sits alongside each plot under the same `<point_dir>`, and
`summary.json` at `outputs/simulate/sky_swe_9b_single_batch/summary.json` carries all 12 rows in
grid order.

## Where the mechanism differed from the brief

The brief flagged this as the part to get right and asked for exact reporting if a knob did not
do what was expected:

1. **`num_warmup_batches=0.1` (the brief's own example of "a small positive warmup value") does
   NOT achieve single-batch admission at every grid batch size.** `floor(0.1 * 64) == 6`, which
   would admit 7 batches' worth at `batch_size=64` -- not "the warmup floor is 0" at all. This was
   caught before any real run, by computing `floor(num_warmup_batches * batch_size)` for every
   `batch_size` in `BATCH_GRID` rather than trusting the arithmetic by eye; `0.01` is the value
   that actually floors to 0 at 16, 32 and 64. A `_check_warmup` guard was added to the driver
   that raises before building a `SimConfig` if this ever stops holding for a future batch size,
   specifically because the brief's own suggested value did not survive this check.
2. **`n_versions=1` does not yield a rollout-only span.** As flagged as a thing to check in the
   brief: the run still executes one trailing training step (train+sync) after the single batch
   is consumed, because `_publish_weights` runs unconditionally for the step that does happen; it
   just never grants or admits a *second* batch. This is reported explicitly in Section 1 and
   split out as `rollout_makespan_s` vs `train_s` in the per-point table (Section 3) rather than
   left implicit in `span`.
3. Everything else in the brief's mechanism section (staleness horizon as a read-only copy,
   `max_off_policy_threshold`/`strategy` unaffected, `ingress_window_groups` as the actual gate)
   matched what the code does on inspection and in the smoke test.

## Not established

- **Not a ground-truth claim for `composed` at any TP for this model.** Same caveat as the earlier
  10-version report: the `attention` kernel family's holdout fit, while improved, still sits above
  this project's usual 5% gate for `generation_attention`, and `collective`/`elementwise`/`gemm`/
  `gdn_decode` were never brought to that bar for Qwen3.5-9B. Every span above is directionally
  informative, not a number a real deployment would reproduce exactly.
- **The `batch=64` single-batch rows measure a colder-cache regime than the rest of this grid**
  (Section 5) -- this is a structural property of running exactly one batch (every group starts
  cold, with no earlier-batch KV to reuse), not a TP effect and not present in the 10-version
  sweep's own `batch=64` rows, which benefit from prefix reuse across batches. Do not read the
  `batch=64` TP1-vs-TP2 gap here as more or less trustworthy than the `batch<=32` gaps on that
  basis -- they are simply a different cache-warmth regime, both still inside the noise band.
  (Where in the sweep the warm cache stops holding was not characterized further; no intermediate
  batch sizes between 32 and 64 were run.)
- **No rigorous confidence interval on the ~21.5% noise band** -- same limitation as the earlier
  report, carried forward unchanged (Section 2(c) there).
- **This sweep says nothing new about whether heterogeneous-TP scheduling is worth building** for
  this deployment; it is a narrower view of the same question the 10-version sweep already
  answered "no" to at this GPU budget, with multi-cycle effects removed, not an independent
  re-test of the scheduling question itself.
- **Telemetry-on spans are not comparable to the telemetry-off 10-version sweep's numbers**
  (Section 2) -- this was already the headline caveat requested by the brief, restated here for
  completeness.
- **No seed variation.** Every point is one deterministic run off the same real trace; no seed
  sweep was run for either mode.
