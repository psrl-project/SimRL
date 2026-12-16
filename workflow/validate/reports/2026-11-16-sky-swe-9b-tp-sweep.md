# Rollout TP1 vs TP2 on the real Qwen3.5-9B SkyRL-SWE agentic deployment

## 1. Question and change

Does rollout TP2 beat TP1 on the real Qwen3.5-9B SkyRL-293 SWE-Gym agentic deployment, and does
the gap move with rollout GPU budget or batch size -- a pure measurement sweep (`tp`, `n_instances`,
`job.batch_size` swept; everything else, training mesh included, held at the deployment's real
values), done *before* any heterogeneous-TP scheduling algorithm, to establish whether there is a
gap worth scheduling around at all. This is not a treatment-vs-control speedup validation, so
the usual gated-speedup table does not apply; sections 3-5 are adapted accordingly and that
deviation is stated here rather than silently forced into the template.

**Headline: no.** Once three real methodology bugs (Section 2) are fixed, all 6 matched
`(GPU budget, batch size)` points land inside the kernel-cost-model's own noise floor -- including
the one point that briefly looked like an exception in an earlier round, which shrank once the
kernel tables improved (Section 3.3). This is consistent with, and strengthens, the earlier
DAPO-workload finding that concentrating GPUs into fewer/bigger-TP instances only pays off below
a demand crossover this deployment's GPU budget never reaches
(`memory/tp-concentration-helps-only-below-the-crossover-total-demand.md`).

## 2. Session

- git head `cf01888` (shared, concurrently-edited checkout -- `git status --short` carries a long
  pre-existing pile of staged/unstaged changes from other sessions throughout this investigation;
  confirmed at every step that only this sweep's own files were touched: the driver
  `workflow/validate/experiments/sky_swe_9b_tp_sweep.py` and its gitignored output tree).
- `SIMRL_KV_CACHE`: unset (irrelevant here -- `rollout.kv_blocks` is set explicitly per point, not
  probed at simulate time).
- No preflight-blocking warnings for this unit's own files at any point.

Two real bugs, found and fixed before any number below could be trusted:

**(a) `composed` (kernel-table) rollout cost model had never been exercised for this model.**
`outputs/cost/qwen35_9b/rollout_psrl.json` (the fitted, trusted cost model used by the real
deployment) has exactly one entry, `tp=2` -- no TP1 rollout-cost source exists at all except the
kernel-table `composed` model. Wiring it up surfaced a real, symmetric gap: the vLLM-backend
`attention` kernel family had never been profiled for Qwen3.5-9B on H20, at either TP
(`KernelCoverageError`). Profiled it at both TP1 and TP2 (`attention`/`vllm`/`flashinfer`
backends). The resulting holdout fit quality, evaluated honestly at `--fraction 1.0`, is well
above this project's usual 5% MRE gate and asymmetric between the two arms being compared:

| metric | TP1 | TP2 |
|---|---:|---:|
| `context_attention[vllm]` MRE | 5.36% | 7.18% |
| `generation_attention[vllm]` MRE | 7.50% | **16.23%** |

This reproduced almost exactly on a second, genuinely idle node (ruling out GPU contention) and
with the stale-editable-install problem independently fixed (ruling out stale code) -- it is a
real fit-quality limitation of this model's kernel tables, not a measurement artifact (confirmed
and fixed in (c) below). Several other pre-existing kernel families for this model (collective
ops, elementwise, `gdn_decode`, `gemm`) also fail the same honest gate (collective ops up to
16-39% MRE) and remain unaddressed -- `composed` has never been brought to this project's full
quality bar for Qwen3.5-9B at any TP, only its `attention` family. Every comparison below treats
a TP1-vs-TP2 span gap smaller than the worse arm's current `generation_attention` holdout MRE
(~21.5%, post-(c) -- see the caveat in (c) about why this number itself overstates the real
uncertainty) as **not distinguishable from kernel-table noise**.

**(b) `kv_blocks` was shared across TP degrees it does not apply to.** The sweep's first pass set
`rollout.kv_blocks` to one constant for every point, taken from a real measurement of the TP2
deployment's actual capacity (2 GPUs/instance). Applied unchanged to TP1 (1 GPU/instance), this
overcredited TP1 with **2.53x** too much KV capacity (measured, not estimated: a real
`examples/profile/kv/kv_capacity.sh` probe at TP1 gives `capacity_tokens=1,640,852` vs TP2's
`4,159,474`). Per-GPU, TP2 actually has **27% more** KV capacity than TP1 for this hybrid model
(weight sharding leaves more per-GPU headroom), the opposite direction from what the bug implied.
Fixed with a per-TP `kv_blocks` mapping (`{1: 102553, 2: 261875}` at `block_size=16`) and the 6
TP1 points re-run. This is the dominant cause of the reversal in Section 3.

**(c) The attention kernel tables' fit-quality gap from (a) had a real, diagnosed cause --
and fixing it surfaced a second-order problem in the holdout tool itself.** Decode attention
(FA3) runs `batch_size x num_key_value_heads` CTAs; H20 has 78 SMs, so occupancy steps to a new
wave every time that product crosses a multiple of 78. The original coarse grid
(`batch_sizes: [1,2,4,8,16,32,48,64]`) straddled every such boundary in range without ever
landing a point on either side, so the interpolator blended across a hard discontinuity it had
no way to see. Confirmed by a CUDA kernel trace (not just arithmetic): per-replay event timing
at `batch=32/39` clusters tightly around 26.5-26.9us and at `batch=40/48` clusters tightly around
40.4-40.5us, zero overlap, CV 0.04-0.065 throughout (tight, not noisy) -- the main `FlashAttnFwd`
kernel's own per-call duration roughly doubles exactly at the predicted `batch=39->40` crossing,
with no new kernel appearing. Both TP configs' `attention.batch_sizes` grids were densified to
bracket every predicted wave boundary in `[1,128]` and re-profiled/re-fitted/re-validated.

`context_attention[vllm]` holdout MRE improved cleanly and now passes the project's 5% gate at
both TPs (TP1 5.36%->2.17%, TP2 7.18%->4.09%). `generation_attention[vllm]`'s holdout number got
*worse* on paper (TP1 7.50%->18.64%, TP2 16.23%->21.46%) -- but this is a confirmed blind spot in
the holdout tool itself, not a real accuracy regression: holding out either of two points
deliberately placed immediately adjacent in log2 space to bracket a step leaves the other one as
its only close neighbor, and that neighbor sits on the wrong side of the real discontinuity --
the leave-one-out test is adversarial specifically for this case. Verified directly (not via
`evaluate_holdout`): querying the real utility surface at off-grid integers near each boundary on
both sides resolves cleanly to the correct regime on both TPs, with zero cross-contamination
(e.g. TP1 `batch=18` predicts within 1% of the `batch=16` cluster, `batch=21` predicts within 1%
of the `batch=32` cluster -- see `workflow/_shared/lessons.md` 2026-11-19 and
`srl/cost/kernel/holdout.py`'s own updated docstring). The grids and tables as they now stand are
the ones used for the final numbers in Section 3.

## 3. Results

### 3.1 All 12 points (final round, post-(c) kernel-table fix)

`outputs/simulate/sky_swe_9b_tp_sweep/summary.json` (gitignored; driver also gitignored per
`.gitignore:281-282`, same as `cadence_lanes.py`; two earlier rounds preserved as
`summary.json.bak`/`.bak2` alongside it). Every row: `versions_done=10`, `livelocked=False`,
`consumed_groups == batch_size*10` exactly, `prefill_share`/`hit_rate` both in `[0,1]` -- no
structurally broken row. Every row's `code.commit` is `77de7592d5...` (this investigation's
final commit at run time).

| point | tp | n_inst | budget | batch | span (s) | prefill_s | decode_s | prefill_share | hit_rate |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| tp1_n4_b16 | 1 | 4 | 4 | 16 | 14326.8 | 3990.7 | 10336.2 | 0.2785 | 0.8676 |
| tp2_n2_b16 | 2 | 2 | 4 | 16 | 13201.5 | 1894.5 | 11285.0 | 0.1437 | 0.9427 |
| tp1_n4_b32 | 1 | 4 | 4 | 32 | 65984.4 | 46172.5 | 20273.7 | 0.6949 | 0.2709 |
| tp2_n2_b32 | 2 | 2 | 4 | 32 | 59254.4 | 38294.5 | 21265.2 | 0.6430 | 0.4247 |
| tp1_n4_b64 | 1 | 4 | 4 | 64 | 146147.4 | 106723.5 | 40371.0 | 0.7255 | 0.1479 |
| tp2_n2_b64 | 2 | 2 | 4 | 64 | 155453.3 | 112394.3 | 44109.5 | 0.7182 | 0.1867 |
| tp1_n8_b16 | 1 | 8 | 8 | 16 | 7123.5 | 818.9 | 6232.1 | 0.1161 | 0.9454 |
| tp2_n4_b16 | 2 | 4 | 8 | 16 | 8045.3 | 839.8 | 7146.7 | 0.1052 | 0.9451 |
| tp1_n8_b32 | 1 | 8 | 8 | 32 | 14956.2 | 4343.1 | 10518.2 | 0.2922 | 0.8495 |
| tp2_n4_b32 | 2 | 4 | 8 | 32 | 13563.4 | 1978.6 | 11487.6 | 0.1469 | 0.9382 |
| tp1_n8_b64 | 1 | 8 | 8 | 64 | 64559.3 | 45799.5 | 19121.0 | 0.7055 | 0.2243 |
| tp2_n4_b64 | 2 | 4 | 8 | 64 | 55742.1 | 33339.4 | 22362.8 | 0.5985 | 0.5009 |

### 3.2 TP1 vs TP2 at matched GPU budget and batch

| budget | batch | TP1 span | TP2 span | TP2 vs TP1 | verdict |
|---|---|---:|---:|---:|---|
| 4 | 16 | 14326.8s | 13201.5s | -7.9% | within noise band |
| 4 | 32 | 65984.4s | 59254.4s | -10.2% | within noise band |
| 4 | 64 | 146147.4s | 155453.3s | +6.4% | within noise band |
| 8 | 16 | 7123.5s | 8045.3s | +12.9% | within noise band |
| 8 | 32 | 14956.2s | 13563.4s | -9.3% | within noise band |
| 8 | 64 | 64559.3s | 55742.1s | -13.7% | within noise band |

**All 6 of 6 points now land inside the noise band** (max |gap| 13.7%, vs. the ~21.5% threshold
from Section 2(a)/(c) -- and this threshold is itself the *more conservative*, methodology-
inflated number; the real noise floor for genuine queries is smaller still, per (c)). No clean
"TP1 wins at small batch" or "TP2 wins at large batch" pattern either: the sign of the gap
alternates with batch at both GPU budgets, which is itself evidence against reading any of this
as a real, generalizable effect rather than kernel-table noise in either direction.

### 3.3 The previously-flagged outlier point is no longer one

An earlier round of this sweep (pre-(c), stale kernel tables) flagged `budget=8/batch=16` as the
one point outside a 16% noise band, at TP1 +17.6%. Replaying both arms with full telemetry at the
time found a real, named mechanism for part of that gap (TP2's decode-step all-reduce
communication tax, documented in `srl/cost/rollout/composed.py`'s own docstring as validated only
above batch 32, with a separately-documented small-batch over-prediction bias in the same
direction) -- but flagged that the cost model's own bias meant the 17.6% magnitude was not
trustworthy as a design number.

After the (c) kernel-table fix, this same point measures **+12.9%** (TP1 7123.5s vs TP2 8045.3s)
-- inside the noise band under either the old 16% threshold or the new, more conservative ~21.5%
one. The gap shrinking by roughly a third once the underlying kernel tables improved is
consistent with the earlier mechanism analysis's own prediction that cost-model bias was
inflating it, though the two effects (kernel-fit error and real per-step communication tax) were
never cleanly separated -- there is no longer a results-level anomaly at this point to separate
them for.

## 4. Failed gates

No formal pass/fail gates were applied -- this is a pure measurement sweep, not a treatment vs.
control validation (Section 1). The equivalent of "failed gates" here is Section 2's two
methodology bugs (both fixed before this report's numbers were accepted) and the fit-quality
caveat carried through every comparison in Section 3.

## 5. Not established

- **No real-engine ground truth for `composed` on this model at any TP.** Every number in this
  report rests on a kernel-table cost model that has never itself been validated against a real
  vLLM deployment for Qwen3.5-9B -- unlike the `psrl`-fitted TP2 numbers used elsewhere in this
  project, which are. The `attention` family's fit was substantially improved in this
  investigation (Section 2(c)); `collective`/`elementwise`/`gemm`/`gdn_decode` were not, and
  remain below this project's usual quality bar for this model. Treat every span above as
  directionally informative, not as a number a real deployment would reproduce.
- **No rigorous confidence interval on the noise band.** The ~21.5% threshold used in Section 3
  is a holdout MRE, itself now known to be inflated by the leave-one-out methodology artifact in
  Section 2(c) -- it is conservative (the real noise floor for genuine, non-adjacent-to-a-step
  queries is smaller), not a statistical bound. A real `tp=2` vLLM baseline at small request
  counts (which per `srl/cost/rollout/composed.py`'s own docstring does not exist yet) would be
  needed for a tighter number.
- **Heterogeneous-TP scheduling itself was not attempted.** This sweep only asks whether a gap
  exists to schedule around; given the answer is "not reliably, at this GPU budget," building a
  mixed-TP placement algorithm for this specific deployment is not motivated by this result.
- **Training mesh was not swept.** Held fixed at the real deployment's TP2/PP1/CP2/DP4 throughout,
  deliberately, to avoid stacking a second unrelated extrapolation risk (the fitted Hydraulis
  training artifact already extrapolates for `cp=2`) on top of the rollout-TP question.
- **No synthetic length/tool-call extension.** The real captured trace (347 groups) was used
  as-is; no tool exists in this repo to synthesize a longer or more tool-call-heavy agentic
  workload, and none was built for this phase.
- **Router strategy was not varied.** Fixed at `thunder_agent_original` for every point per the
  user's instruction; a sibling sweep (`outputs/simulate/sky_swe_9b_sweep_kv/`, fixed at TP2) owns
  the router-strategy comparison question.

## Process notes

- The sweep ran all 12 points serially in one process, three full rounds in total across this
  investigation (~2 hours for the original grid, ~84 minutes for a 6-point KV-fix re-run,
  another full 12-point pass for the kernel-table fix) -- this host has 384 cores and was never
  more than lightly loaded. `workflow/validate/scripts/parallel.py` (added alongside this work)
  provides a conservative-by-default parallel grid runner for future sweeps of this shape; not
  retrofitted into this driver.
- Lessons recorded: `workflow/_shared/lessons.md` (KV capacity is per-TP, not a model constant;
  serial grids waste idle cores; a holdout grid that deliberately brackets a known discontinuity
  can report a worse leave-one-out MRE without a real accuracy regression) and
  `workflow/analysis/memory/lessons.md` (a `build_brief` performance bug on large full-telemetry
  runs, a `diagnose.write()` gating gap, and a root cause for `reprefill_present` cross-source
  check failures seen in earlier sessions). `srl/cost/kernel/holdout.py`'s own module docstring
  now documents the leave-one-out-across-a-bracketed-step blind spot directly.
