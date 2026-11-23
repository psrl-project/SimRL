# Trace-order artifact and the trajectory-sticky confound, Qwen3.5-9B SkyRL-293 SWE-Gym single-batch

## 0. What changed mid-task, and exactly what this report measures

This task started as "re-run the 4 KV-pressure/low-pressure configs on a pre-shuffled trace" and
was corrected twice while runs were in flight, both before any real simulate call had been made:

1. **The shuffle was superseded by a principled fix.** The caller replaced the ad hoc
   per-group shuffle (`outputs/workload/sky_swe_9b_agentic_shuffled.jsonl`, seed 0) with a
   trace-format-level fix: each trajectory in `outputs/workload/sky_swe_9b_agentic_byid.jsonl`
   carries a `trajectory_id = "<uid>#<session_id:02d>"`, where `session_id` is the sampler's own
   length-independent sample index (0..15), recovered from the raw telemetry. **I never ran
   anything against the shuffled file** -- it still exists, untouched, and is not part of any
   number below.
2. **`enable_trajectory_sticky` was flagged as a second, independent confound** that must be set
   explicitly to `False` for both arms, because the field's existing default (`True` in this
   checkout at the time) was silently giving every pre-existing report its own high-affinity
   routing on top of whatever `routing_strategy` the arm named.
3. A transient `psrl` editable-install pointer issue was reported and then reported fixed; I never
   hit it in this session (`import psrl.workers.ps.staleness` and `import srl.cli.main` both
   resolved cleanly throughout, confirmed before and not needed again).

**I had produced zero real simulate rows before either correction landed** (only read-only
verification of the trace file's statistics). Every row in this report is the corrected
combination: `outputs/workload/sky_swe_9b_agentic_byid.jsonl`, siblings sorted by
`trajectory_id`, `enable_trajectory_sticky=False` set explicitly on both arms. Nothing from the
shuffled file or from an implicit `sticky=True` default is mixed in below.

**This bundles two independent knobs in one set of runs** (trace order and the sticky default),
per the caller's own explicit ask for a 4-cell table of exactly `(old trace, sticky=True)` vs
`(byid trace, sticky=False)`, not a full 2x2 factorial. Section 5 below separates how much of the
observed change is attributable to each knob using evidence internal to the runs (ThunderAgent's
own hit rate as a control channel), but no `(byid, sticky=True)` or `(old trace, sticky=False)`
cell was run -- that is named explicitly in "Not established."

## 1. How the fix was implemented without touching `srl/`

The `validate` subagent may not edit anything under `srl/`. By the time runs were launched, the
real fix (`read_agentic_trace` sorting siblings by `trajectory_id`, and the `enable_trajectory_sticky`
default flip) had in fact landed as three commits in the main checkout during this session
(`c3dd2da`, `76b467b`, `c9c63ff` -- confirmed by `git log`, see Section 6), but my own runs were
launched in an isolated dev workspace pinned to `c30deb0`, one commit before any of those, and a
dev workspace is deliberately not resynced to a moving main checkout mid-comparison. So the fix
needed replicating at the driver level, not importing from `srl/`:

- **Trace order.** Added `_read_agentic_trace_sorted_by_trajectory_id(path, n_groups=0)` to
  `experiments/sky_swe_9b_tp_sweep.py`. It reads the same raw JSONL via the existing
  `srl.workload.trace_io.iter_trace_records`, sorts each group's raw trajectory dicts by their own
  `trajectory_id` string when every member carries one, and builds `AgenticGroup`/
  `AgenticTrajectory`/`ToolTurn` with the exact field mapping `srl.workload.agentic.trace.
  group_from_dict`/`trajectory_from_dict` already uses (read, not imported, so a future edit to
  that private helper can't silently desync this copy). The result feeds
  `AgenticWorkload.from_groups(...)`, a public constructor `srl/workload/agentic/source.py` already
  exposes for exactly this. No line under `srl/` changed.
- **Verified equivalent to the landed patch before trusting it**, against the caller's own reported
  numbers: `corr(index, length) = -0.0108` here vs their reported `-0.011`/`-0.014`; per-slot mean
  lengths for a 4-way round robin `14685.4 / 14604.3 / 14657.4 / 14669.2` here vs their reported
  `14,685 / 14,604 / 14,657 / 14,669` -- matches to the token.
- **`enable_trajectory_sticky`.** The field already existed in this checkout's `SimConfig`
  (default `True`, pre-flip) and was already threaded into `Simulator`/`Router`. Added it as a
  `build()` keyword (default `True`, so every pre-existing call site -- the 10-version sweep, the
  original single-batch grid -- keeps its old implicit behavior unchanged) and passed it through
  `SimConfig(..., enable_trajectory_sticky=enable_trajectory_sticky, ...)`. The new runs pass
  `False` explicitly via the CLI's `--trajectory-sticky false`. No field needed adding; only an
  explicit override of an existing one.
- Both are spec-overridable (`"sort_by_trajectory_id"`, `"enable_trajectory_sticky"` keys), so every
  row's stored `rerun.spec` reproduces it exactly, and `--trace`/`--out-suffix`/`--points` were added
  to the CLI so the original `TRACE_PATH` stays the default for every other use of this driver.

## 2. Session

- Ran in a dev workspace (`workflow/_shared/scripts/workspace new sky-swe-9b-shuffled --from root`),
  not `root`, because this is an 8-run comparison and `preflight.py` on `root` showed 5 dirty
  `srl/` files at the time (the in-flight trace-order and sticky-default patches, since committed --
  see Section 6). The workspace forked from the last clean commit, `c30deb0`.
- `preflight.py` inside the workspace: `blocking: []`, `dirty_srl_files: []`, fingerprint
  `747ff6cca042cd7919261e4b8064285e50a268d9`. **This is the same fingerprint the original
  unshuffled thunder/baseline reports ran on** (`2026-11-22-sky-swe-9b-single-batch.md`,
  `2026-11-23-sky-swe-9b-single-batch-baseline.md`), confirmed directly off both old summary files'
  own `code.fingerprint` -- so every `srl/` behavior difference between old and new rows below is
  exactly the two knobs in Section 0, nothing else in the simulator changed.
  `SIMRL_ENV_HOME=/apdcephfs_zwfy/share_303760348/lhy` (one level above the repo, per the existing
  shared lesson).
- `outputs/` under the dev workspace is a symlink to the main checkout's `outputs/` (confirmed via
  `stat`/`readlink`), so no copy step was needed: results already live at
  `outputs/simulate/sky_swe_9b_single_batch_byid/` and
  `outputs/simulate/sky_swe_9b_single_batch_baseline_byid/` in the main checkout. Neither existing
  tree (`sky_swe_9b_single_batch/`, `sky_swe_9b_single_batch_baseline/`) was touched -- confirmed by
  re-reading both `summary.json` files' own content after the new runs finished; both still show
  the original fingerprint and rows.
- Smoke: one point (`tp1_n4_b16`, thunder) run alone first, wall clock 34s, before launching the
  full 8. Then both arms (4 points each) launched as two background `workspace run` processes
  (`--points tp1_n4_b16,tp1_n4_b32,tp1_n8_b32,tp1_n4_b64`), each going through
  `parallel.run_grid` internally. Total wall clock: thunder arm ~8 min, baseline arm ~10 min.
- Telemetry level: `full` for all 8 points (as in both earlier single-batch reports), with
  `instance_load.png` rendered for every point (confirmed non-empty, 750KB-1.4MB each).
- `tier_check.py check` after the run flagged 4 files as tier-2 ("not editable by this unit"):
  `docs/pipeline/simulation/routing.md`, `docs/reference/configuration.md`, and the two
  pre-existing validate reports from 2026-11-22/23. **None of these were touched by me.** `git
  status --short` on all four is clean (no uncommitted diff) and `git log` shows three new commits
  landed in the main checkout during this session (`c3dd2da` trace-order fix, `76b467b` sticky
  default flip, `c9c63ff` a docs commit touching exactly those report files) -- all after my
  workspace's fork point and all from the concurrent session that sent the mid-task corrections.
  I did not revert anything.

## 3. Per-point table, byid trace + `enable_trajectory_sticky=False`, both arms

All times in seconds. `rollout_makespan_s = train_timestamps[0][0]`, `train_s` is that step's own
duration, `span == rollout_makespan_s + train_s` (one trailing training step, as in every prior
single-batch report).

| point | arm | tp | n_inst | batch | span | rollout_makespan_s | train_s | consumed_groups | dropped | max_staleness | prefill_share | hit_rate | preemptions |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tp1_n4_b16 | thunder | 1 | 4 | 16 | 1385.6 | 1075.3 | 310.2 | 16 | 0 | 0 | 0.0625 | 0.9679 | 0 |
| tp1_n4_b32 | thunder | 1 | 4 | 32 | 2723.3 | 2022.9 | 700.4 | 32 | 0 | 0 | 0.0728 | 0.9701 | 0 |
| tp1_n8_b32 | thunder | 1 | 8 | 32 | 1924.5 | 1224.1 | 700.4 | 32 | 0 | 0 | 0.0649 | 0.9683 | 0 |
| tp1_n4_b64 | thunder | 1 | 4 | 64 | 9784.4 | 8356.5 | 1427.9 | 64 | 0 | 0 | 0.5897 | 0.4767 | 443 |
| tp1_n4_b16 | baseline | 1 | 4 | 16 | 1595.8 | 1285.5 | 310.2 | 16 | 0 | 0 | 0.2877 | 0.7941 | 0 |
| tp1_n4_b32 | baseline | 1 | 4 | 32 | 4013.9 | 3313.5 | 700.4 | 32 | 0 | 0 | 0.4546 | 0.6688 | 0 |
| tp1_n8_b32 | baseline | 1 | 8 | 32 | 2739.6 | 2039.1 | 700.4 | 32 | 0 | 0 | 0.4539 | 0.6105 | 0 |
| tp1_n4_b64 | baseline | 1 | 4 | 64 | 11475.0 | 10047.1 | 1427.9 | 64 | 0 | 0 | 0.6689 | 0.2734 | 575 |

**Verification (one batch, zero staleness), all 8 rows**: `consumed_groups == batch_size` exactly
(16/32/32/64 x2 arms); `dropped == 0` on 8/8; `max_staleness == 0` and `staleness_strict == True`
on 8/8; `versions_done == 1`, `n_train_steps == 1`, `livelocked == False` on 8/8;
`span == rollout_makespan_s + train_s` to float precision on 8/8. **Same consumed work as the old
(unshuffled, sticky=True) rows**: `tokens_per_group` is identical to 1 decimal at every point
between old and new (`319213.5` / `362139.1` / `362139.1` / `373501.8`) -- same underlying 16
trajectories per group, same batch content, only sibling order and the sticky flag differ.
Fingerprint on all 8 new rows: `747ff6cca042cd7919261e4b8064285e50a268d9`, matching the old rows.

## 4. Per-instance generated tokens and last `complete_time`, all 8 points

Read directly from each run's own `request.jsonl` (`complete` events), summed/maxed per
`instance_id`. `complete_time` of the slowest instance is what sets `rollout_makespan_s` in
Section 3 (checked: equal to 1e-3s on every row below).

**Thunder, byid + sticky=False:**

| point | instance 0 | instance 1 | instance 2 | instance 3 | instance 4 | instance 5 | instance 6 | instance 7 | max/min ratio |
|---|---|---|---|---|---|---|---|---|---:|
| tp1_n4_b16 | 1,307,005 / 1025.7s | 1,305,908 / 959.1s | 1,370,213 / 1075.3s | 1,124,290 / 748.3s | - | - | - | - | 1.219 |
| tp1_n4_b32 | 2,894,079 / 1828.2s | 2,928,012 / 2022.9s | 2,880,245 / 1765.4s | 2,886,114 / 1974.1s | - | - | - | - | 1.017 |
| tp1_n8_b32 | 1,475,803 / 1093.8s | 1,485,436 / 1088.2s | 1,469,890 / 1224.1s | 1,512,992 / 1142.4s | 1,284,925 / 947.8s | 1,488,830 / 1095.6s | 1,388,769 / 1158.5s | 1,481,805 / 1178.4s | 1.177 |
| tp1_n4_b64 | 6,254,250 / 8138.0s | 5,680,629 / 7903.8s | 6,163,949 / 8356.5s | 5,805,290 / 8307.8s | - | - | - | - | 1.101 |

**Baseline, byid + sticky=False:**

| point | instance 0 | instance 1 | instance 2 | instance 3 | instance 4 | instance 5 | instance 6 | instance 7 | max/min ratio |
|---|---|---|---|---|---|---|---|---|---:|
| tp1_n4_b16 | 1,466,216 / 1285.5s | 1,211,217 / 1276.7s | 1,178,107 / 1200.2s | 1,251,876 / 1261.1s | - | - | - | - | 1.244 |
| tp1_n4_b32 | 2,921,792 / 3313.5s | 3,008,325 / 3147.9s | 3,014,759 / 3176.3s | 2,643,574 / 3137.5s | - | - | - | - | 1.140 |
| tp1_n8_b32 | 1,818,173 / 2039.1s | 1,460,053 / 1877.8s | 1,494,776 / 1865.9s | 1,542,587 / 1857.8s | 1,594,582 / 1818.7s | 995,867 / 1837.4s | 1,232,140 / 1862.6s | 1,450,272 / 1793.0s | 1.826 |
| tp1_n4_b64 | 6,219,952 / 10047.1s | 6,235,859 / 9959.5s | 6,196,119 / 9928.4s | 5,252,188 / 9937.9s | - | - | - | - | 1.187 |

**The systematic bias is gone; residual spread is sampling noise, not a trend.** Under the OLD
trace (unshuffled, sticky=True; reproduced here from the already-committed
`outputs/simulate/sky_swe_9b_single_batch{,_baseline}/*/logs/request.jsonl`, same read-only
method), baseline's `tp1_n4_b16` instance totals were **monotonically increasing with instance
index** -- 1,073,472 / 1,250,021 / 1,327,765 / 1,456,158, ratio 1.356, instance 3 both generates the
most tokens and finishes last (`complete_time` 696.8 / 895.5 / 1010.8 / 1143.0s, also monotonic) --
exactly the "instance 3 gets the longest 4 siblings every time" artifact this task set out to fix.
Under the byid trace the new baseline `tp1_n4_b16` row has **no monotonic trend**: the heaviest
instance is now instance 0 (1,466,216), and the ordering by load is 0 > 3 > 1 > 2, not 3 > 2 > 1 > 0
or any other index-correlated pattern. The remaining ~1.2-1.8x spread is ordinary small-sample
variance over 4 (or 8) draws per instance from a workload whose per-trajectory length still varies
a lot -- not a return of the systematic bias. `tp1_n8_b32` baseline's 1.826 ratio is the largest of
the 8 and is not obviously index-correlated either (heaviest is instance 0, lightest is instance 5);
I did not chase why that one point's variance is largest, see "Not established."

## 5. Does the thunder advantage survive? The four-cell comparison

Sign convention unchanged from the earlier reports: `% = (baseline / thunder - 1) * 100`. Positive
means ThunderAgent is faster. "Old" = `outputs/simulate/sky_swe_9b_single_batch{,_baseline}/`
(unshuffled trace, `enable_trajectory_sticky=True`, the field's then-default, never set
explicitly by that driver version). "New" = this report's 8 rows (byid trace,
`enable_trajectory_sticky=False`, set explicitly).

| point | old T span | old B span | old gap (span) | old gap (rollout) | new T span | new B span | new gap (span) | new gap (rollout) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tp1_n4_b16 | 1339.7 | 1453.2 | +8.5% | +11.0% | 1385.6 | 1595.8 | +15.2% | **+19.5%** |
| tp1_n4_b32 | 2675.9 | 3100.4 | +15.9% | +21.5% | 2723.3 | 4013.9 | +47.4% | **+63.8%** |
| tp1_n8_b32 | 2081.9 | 2537.0 | +21.9% | +32.9% | 1924.5 | 2739.6 | +42.4% | **+66.6%** |
| tp1_n4_b64 | 9676.6 | 13056.3 | +34.9% | +41.0% | 9784.4 | 11475.0 | +17.3% | **+20.2%** |

**The thunder advantage does not collapse at low pressure. It grows there, and only shrinks at
`tp1_n4_b64`, the KV-pressure point** -- the opposite split from what the original trace-order-only
hypothesis predicted (collapse at b16/b32, survive at b64). The reason is visible directly in
hit rate, Section 3: ThunderAgent's own `hit_rate` barely moves between old and new
(`0.9682->0.9679`, `0.9701->0.9701`, `0.9681->0.9683` at b16/b32/n8_b32) -- it carries its own
ACTIVE-return affinity, unaffected by the blanket `enable_trajectory_sticky` flag. **Baseline's
hit rate collapses** at the same three points (`0.9677->0.7941`, `0.9699->0.6688`,
`0.9672->0.6105`), because `request_num_balance` has no cache-affinity logic of its own -- its high
hit rate in every pre-existing report was entirely borrowed from the blanket sticky pin that is
now off by default. Losing that pin is a real, and large, regression for baseline specifically,
and it is what drives the widened gap at b16/b32/n8_b32 -- not the trace reorder, which this
session's own control (thunder's flat hit rate) shows has at most a second-order effect on cache
behavior. At `tp1_n4_b64`, both arms were already KV-pressured and preemption-dominated before
this round (hit rate 0.49/0.35); losing sticky costs both arms a similar few points there
(0.4860->0.4767, 0.3514->0.2734) rather than being asymmetric, which is why the gap moves only
modestly and in the opposite direction from b16/b32. Preemption counts also fell slightly for
both arms at b64 (thunder 464->443, baseline 611->575), consistent with the trace fix removing
some of the instance-level load imbalance that drove extra evictions.

**This is not a clean separation of the two knobs.** Only two of the four possible
(trace, sticky) cells were run: `(old, True)` and `(byid, False)`. The hit-rate evidence above is a
strong, internally-consistent argument that the sticky flip is the dominant driver of the *change*
in the gap, with the trace fix's own effect bounded above by ThunderAgent's near-zero hit-rate
shift -- but an actual `(byid, True)` or `(old, False)` cell was not run, and is named explicitly in
"Not established" below.

## 6. Where the mechanism differed from the brief, and provenance notes

1. **The original "fix the trace order, see if the thunder advantage collapses" question was
   answered more sharply than asked**: the advantage does not collapse anywhere, it changes sign of
   direction between regimes, and the dominant cause of the change is a second knob (sticky) the
   caller folded in mid-task, not the trace order itself.
2. **The real patches landed in the main checkout during this session** (`c3dd2da`, `76b467b`,
   `c9c63ff`, confirmed via `git log` after the fact), but every run in this report used this
   session's own driver-level replica in an isolated workspace pinned to `c30deb0`, one commit
   before any of them -- not the landed code. Section 1 gives the exact verification that the
   replica reproduces the landed sort's own reported statistics; the `enable_trajectory_sticky`
   override is a plain existing-field kwarg, not a replica of anything. I did not re-run against
   the landed commit to confirm byte-for-byte equivalence end to end; see "Not established."
3. The `psrl` editable-install blocker the caller flagged twice (pointing at a stale/wrong tree,
   then reported fixed) never actually manifested in this session's own import checks, run before
   and not re-needed after the "fixed" message -- nothing here depended on it.
4. `--trace`, `--out-suffix`, `--sort-by-trajectory-id`, `--trajectory-sticky` and `--points` are
   new CLI flags on `experiments/sky_swe_9b_tp_sweep.py`; `TRACE_PATH` itself, and every default
   value of the new `build()` keywords, are unchanged, so the 10-version sweep, the original
   12-point single-batch grid, and `--sanity`/`--grid`/`--rerun-tp` are byte-for-byte unaffected
   (not independently re-verified by rerunning them in this session, since neither arm's `build()`
   call site changed its own default arguments; the `spec.pop(..., default)` pattern was checked by
   reading, not by a fresh rerun of those paths).
5. `_single_batch_output_root`/`_write_summary_single`/`_run_single_batch` were generalized from a
   placement-keyed, trace-keyed pair of special cases to a generic `suffix` parameter: the ONLY
   combination refused as a write target is `placement="thunder"` with `suffix=None` (the exact
   original finished tree); every other combination, including `thunder` on a non-default trace,
   now writes to its own sibling tree. This is a behavior change from the prior report's version
   of the driver (which refused `--placement thunder` unconditionally for `--single-batch`) --
   intentional, since this task explicitly needed a `thunder` arm on a new trace.

## Not established

- **The trace-order fix's own effect in isolation.** No `(byid trace, sticky=True)` cell was run.
  The hit-rate control argument in Section 5 bounds it as small at b16/b32/n8_b32 (ThunderAgent's
  hit rate barely moves) but does not measure it directly, and says nothing about whether the
  trace fix alone would show any effect at b64, where both arms' hit rate is already
  pressure-dominated.
- **The sticky flip's effect on the old trace.** No `(old trace, sticky=False)` cell was run
  either. I inferred the sticky flip is the dominant driver of the gap change from baseline's hit
  rate collapsing while thunder's does not, which is strong but not a direct ablation.
- **Byte-for-byte equivalence between this session's driver-level trace-sort replica and the now-
  landed `read_agentic_trace` patch** (commit `c3dd2da`). Verified only on reported summary
  statistics (corr, per-slot means), not row-for-row against a real run through the landed code.
- **`tp1_n8_b32` baseline's 1.826 max/min per-instance token ratio**, the largest of the 8 points
  and not obviously index-correlated -- not diagnosed further.
- Every pre-existing ground-truth caveat from the earlier reports still applies unchanged: the
  `composed` kernel-table model's attention/collective/elementwise/gemm/gdn_decode fits are above
  this project's 5% holdout gate for Qwen3.5-9B at both TP degrees, so every span here is
  directional, not a number a real deployment would reproduce exactly.
- No seed variation; every run is one deterministic simulation.

## 7. TP2 counterparts (added later the same day)

Same corrected configuration as Sections 0-3, TP2 points, both arms, 8 runs. Differences from the TP1
rows, stated up front:

- **Code.** Run from the main checkout at HEAD `759218d` plus the uncommitted `srl/cost/rollout/composed.py`
  diff (the `parallelism` attribute), via `workspace run root`. Fingerprint `b9d8b5f255311bed0d79149c02c5aa6bfbac5635`
  on all 8 new rows; the 8 TP1 rows keep `747ff6cc...` (workspace at `c30deb0`). So the TP1 and TP2 rows sit in one
  `summary.json` but were produced by different `srl/` code. The only `srl/` difference that touches these runs
  is meant to be the instance `tp` label plus the two landed commits (`c3dd2da`, `76b467b`), which the driver
  already replicated or overrode; I did not run TP1 on this code, so "TP1 unchanged on current HEAD" is not shown.
- **Driver.** The main checkout's gitignored driver lacked the byid/placement support, so the workspace
  copy of `sky_swe_9b_tp_sweep.py` was ported over it (the old copy is kept at `/tmp/main_driver_before_port.py`).
  One addition: `_write_summary_single` now merges into an existing `summary.json` (a point this call ran
  replaces its own row; other rows are kept; grid order), which is how the TP2 rows were added beside the TP1 rows.
  Backups: `summary.json.bak_pre_tp2` in each tree; the 4 TP1 rows were diffed field by field against them, 0 differences.
- **Environment.** `import psrl.workers.ps.staleness` failed twice (the editable `build/` tree incomplete); the
  runs set `PYTHONPATH=/apdcephfs_zwfy10_303541817/share_303541817/lhy/psrl`. Two earlier launches died at import
  and wrote nothing.
- Same trace (`sky_swe_9b_agentic_byid.jsonl`, sorted by `trajectory_id`), `enable_trajectory_sticky=False`
  on both arms, `num_warmup_batches=0.01`, `n_versions=1`, `KV_BLOCKS_BY_TP[2]=261875`, TP2 kernel tables, training mesh TP2/PP1/CP2/DP4, full telemetry.

### 7.1 Per-point table

| point | arm | logged tp | span | rollout_makespan_s | train_s | consumed_groups | dropped | max_staleness | prefill_share | hit_rate | preemptions |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tp2_n2_b16 | thunder | 2 | 1387.4 | 1077.2 | 310.2 | 16 | 0 | 0 | 0.0538 | 0.9694 | 0 |
| tp2_n2_b32 | thunder | 2 | 2826.3 | 2125.9 | 700.4 | 32 | 0 | 0 | 0.0686 | 0.9710 | 0 |
| tp2_n4_b32 | thunder | 2 | 2002.3 | 1301.9 | 700.4 | 32 | 0 | 0 | 0.0565 | 0.9701 | 0 |
| tp2_n2_b64 | thunder | 2 | 8494.2 | 7066.3 | 1427.9 | 64 | 0 | 0 | 0.4836 | 0.6612 | 132 |
| tp2_n2_b16 | baseline | 2 | 1469.0 | 1158.8 | 310.2 | 16 | 0 | 0 | 0.1488 | 0.9079 | 0 |
| tp2_n2_b32 | baseline | 2 | 3209.7 | 2509.3 | 700.4 | 32 | 0 | 0 | 0.2282 | 0.8815 | 0 |
| tp2_n4_b32 | baseline | 2 | 2393.9 | 1693.5 | 700.4 | 32 | 0 | 0 | 0.2987 | 0.7948 | 0 |
| tp2_n2_b64 | baseline | 2 | 10761.8 | 9333.9 | 1427.9 | 64 | 0 | 0 | 0.6133 | 0.4258 | 247 |

Invariants, all 8 rows: `consumed_groups == batch_size`; `dropped == 0`; `max_staleness == 0`,
`staleness_strict == True`; `versions_done == n_train_steps == 1`; `livelocked == False`;
`span == rollout_makespan_s + train_s` (1e-6); `tokens_per_group` identical between arms and to the TP1 rows
(319213.5 / 362139.1 / 362139.1 / 373501.8), so the consumed work matches. Logged `tp` is 2 in the first row of every
`logs/instance/*.jsonl` of every TP2 point (the TP1 points still log 1). The older `sky_swe_9b_single_batch{,_baseline}/tp2_*` trees still log `tp=1`.

### 7.2 Thunder-vs-baseline gap, `baseline/thunder - 1` on rollout_makespan

| config (GPU budget) | TP1 point | TP1 gap | TP2 point | TP2 gap |
|---|---|---:|---|---:|
| b16, 4 GPUs | tp1_n4_b16 | +19.5% | tp2_n2_b16 | +7.6% |
| b32, 4 GPUs | tp1_n4_b32 | +63.8% | tp2_n2_b32 | +18.0% |
| b32, 8 GPUs | tp1_n8_b32 | +66.6% | tp2_n4_b32 | +30.1% |
| b64, 4 GPUs | tp1_n4_b64 | +20.2% | tp2_n2_b64 | +32.1% |

Span-level gaps for TP2: +5.9% / +13.6% / +19.6% / +26.7%. The TP2 advantage is smaller than TP1 at the three
low-pressure points and larger at b64. In line with Section 5, baseline hit rate is lower than thunder's at every
TP2 point, but at the low-pressure points it stays higher than at TP1 (0.79-0.91 vs 0.61-0.79). Both arms
preempt at `tp2_n2_b64` (132 vs 247); TP2 has more KV per instance and fewer, larger instances. I have not
isolated why the b64 direction differs from the low-pressure points.

### 7.3 Per-instance generated tokens (from `request.jsonl` `complete` events) and last `complete_time`

| point | arm | tokens per instance (0, 1, ...) | max/min |
|---|---|---|---:|
| tp2_n2_b16 | thunder | 2,508,618 / 2,598,798 | 1.036 |
| tp2_n2_b32 | thunder | 5,741,076 / 5,847,374 | 1.019 |
| tp2_n4_b32 | thunder | 2,889,429 / 2,762,737 / 3,084,683 / 2,851,601 | 1.117 |
| tp2_n2_b64 | thunder | 12,475,044 / 11,429,074 | 1.092 |
| tp2_n2_b16 | baseline | 2,651,629 / 2,455,787 | 1.080 |
| tp2_n2_b32 | baseline | 5,862,634 / 5,725,816 | 1.024 |
| tp2_n4_b32 | baseline | 2,610,774 / 2,794,487 / 3,095,448 / 3,087,741 | 1.186 |
| tp2_n2_b64 | baseline | 12,570,746 / 11,333,372 | 1.109 |

For comparison, the OLD-trace TP2 `tp2_n4_b32` baseline (same method) is 2,547,852 / 2,859,412 / 2,911,730 / 3,269,456
(ratio 1.283, strictly increasing with instance index); `tp2_n2_b16` old baseline is 2,401,237 / 2,706,179 (1.127).
Only `tp2_n4_b32` has more than two instances, so only it can show a trend. Thunder there: no monotonic trend
(Spearman 0.0). Baseline there: 2.61 / 2.79 / 3.10 / 3.09M, ordering 0 < 1 < 2 ~ 3, which is
weakly increasing (Spearman 0.8 on 4 points, not significant). That is the one TP2 row that does not clearly rule the
index-correlated pattern out; the spread (1.186) is smaller than the old 1.283 and instance 3 is no longer the
heaviest (instance 2 is), but I would not call it gone for that point from one run. The 2-instance points cannot show a trend at all.
Slowest instance `complete_time` equals `rollout_makespan_s` on every row.

### 7.4 Plots

`<point>/plots/instance_load.png` was regenerated for all 8 new points (rendered by the driver after each run).
I opened `sky_swe_9b_single_batch_byid/tp2_n4_b32` and `sky_swe_9b_single_batch_baseline_byid/tp2_n2_b64`:
every instance panel reads "instance N: TP2 (2 GPUs)". The other six were not opened; their titles come from
the same logged `tp=2`, which I checked on every instance file.

### 7.5 Not established / housekeeping

- TP1 rows were not re-run on the current HEAD, so TP1 and TP2 rows differ in code fingerprint (Section 7 header).
- `tier_check.py check` blocks on `workflow/proposal/SKILL.md` (modified 10:49, after my snapshot). I did not
  touch it; it is another session's edit and I left it alone.
- The main checkout's `srl/cost/rollout/composed.py` was uncommitted when these ran, so the fingerprint names that dirty tree.
- No seed variation; deterministic.
