# Rollout TP1 vs TP2 on the real Qwen3.5-9B SkyRL-SWE agentic deployment

## 1. Question and change

Does rollout TP2 beat TP1 on the real Qwen3.5-9B SkyRL-293 SWE-Gym agentic deployment, and does
the gap move with rollout GPU budget or batch size -- a pure measurement sweep (`tp`, `n_instances`,
`job.batch_size` swept; everything else, training mesh included, held at the deployment's real
values), done *before* any heterogeneous-TP scheduling algorithm, to establish whether there is a
gap worth scheduling around at all. This is not a treatment-vs-control speedup validation, so
the usual gated-speedup table does not apply; sections 3-5 are adapted accordingly and that
deviation is stated here rather than silently forced into the template.

**Headline: no.** Once two real methodology bugs (Section 2) are fixed, 5 of 6 matched
`(GPU budget, batch size)` points land inside the kernel-cost-model's own ~16% noise floor, and
the one point outside it is better explained by a documented small-batch bias in the same cost
model than by a real TP1-vs-TP2 architecture effect (Section 3.3). This is consistent with, and
strengthens, the earlier DAPO-workload finding that concentrating GPUs into fewer/bigger-TP
instances only pays off below a demand crossover this deployment's GPU budget never reaches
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
real fit-quality limitation of this model's kernel tables, not a measurement artifact. Several
other pre-existing kernel families for this model (collective ops, elementwise, `gdn_decode`,
`gemm`) also fail the same honest gate (collective ops up to 16-39% MRE): `composed` has never
been brought to this project's quality bar for Qwen3.5-9B at any TP. The user explicitly decided
to proceed anyway, with the instruction that any TP1-vs-TP2 span gap under the worse arm's
`generation_attention` MRE (~16%) is **not distinguishable from kernel-table noise**.

**(b) `kv_blocks` was shared across TP degrees it does not apply to.** The sweep's first pass set
`rollout.kv_blocks` to one constant for every point, taken from a real measurement of the TP2
deployment's actual capacity (2 GPUs/instance). Applied unchanged to TP1 (1 GPU/instance), this
overcredited TP1 with **2.53x** too much KV capacity (measured, not estimated: a real
`examples/profile/kv/kv_capacity.sh` probe at TP1 gives `capacity_tokens=1,640,852` vs TP2's
`4,159,474`). Per-GPU, TP2 actually has **27% more** KV capacity than TP1 for this hybrid model
(weight sharding leaves more per-GPU headroom), the opposite direction from what the bug implied.
Fixed with a per-TP `kv_blocks` mapping (`{1: 102553, 2: 261875}` at `block_size=16`) and the 6
TP1 points re-run. This is the dominant cause of the reversal in Section 3.

## 3. Results

### 3.1 All 12 points

`outputs/simulate/sky_swe_9b_tp_sweep/summary.json` (gitignored; driver also gitignored per
`.gitignore:281-282`, same as `cadence_lanes.py`). Every row: `versions_done=10`,
`livelocked=False`, `consumed_groups == batch_size*10` exactly, `prefill_share`/`hit_rate` both in
`[0,1]` -- no structurally broken row.

| point | tp | n_inst | budget | batch | span (s) | prefill_s | decode_s | prefill_share | hit_rate |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| tp1_n4_b16 | 1 | 4 | 4 | 16 | 14720.8 | 4210.3 | 10484.3 | 0.2865 | 0.8575 |
| tp2_n2_b16 | 2 | 2 | 4 | 16 | 13107.0 | 1908.6 | 11176.4 | 0.1459 | 0.9417 |
| tp1_n4_b32 | 1 | 4 | 4 | 32 | 68060.4 | 47128.6 | 21422.4 | 0.6875 | 0.2513 |
| tp2_n2_b32 | 2 | 2 | 4 | 32 | 61022.3 | 39480.8 | 21852.7 | 0.6437 | 0.4181 |
| tp1_n4_b64 | 1 | 4 | 4 | 64 | 149616.5 | 107131.0 | 43443.7 | 0.7115 | 0.1478 |
| tp2_n2_b64 | 2 | 2 | 4 | 64 | 153573.3 | 110946.2 | 43667.8 | 0.7176 | 0.1849 |
| tp1_n8_b16 | 1 | 8 | 8 | 16 | 6823.2 | 804.6 | 5931.8 | 0.1195 | 0.9459 |
| tp2_n4_b16 | 2 | 4 | 8 | 16 | 8026.2 | 811.9 | 7193.4 | 0.1014 | 0.9469 |
| tp1_n8_b32 | 1 | 8 | 8 | 32 | 15443.6 | 4526.7 | 10731.8 | 0.2966 | 0.8416 |
| tp2_n4_b32 | 2 | 4 | 8 | 32 | 13758.9 | 1930.9 | 11645.7 | 0.1421 | 0.9394 |
| tp1_n8_b64 | 1 | 8 | 8 | 64 | 67499.0 | 47294.5 | 20575.4 | 0.6968 | 0.2086 |
| tp2_n4_b64 | 2 | 4 | 8 | 64 | 58111.8 | 36051.5 | 22236.7 | 0.6185 | 0.4588 |

### 3.2 TP1 vs TP2 at matched GPU budget and batch

| budget | batch | TP1 span | TP2 span | TP2 vs TP1 | verdict |
|---|---|---:|---:|---:|---|
| 4 | 16 | 14721s | 13107s | -11.0% | within noise band |
| 4 | 32 | 68060s | 61022s | -10.3% | within noise band |
| 4 | 64 | 149617s | 153573s | +2.6% | within noise band |
| 8 | 16 | 6823s | 8026s | **+17.6%** | outside noise band (Section 3.3) |
| 8 | 32 | 15444s | 13759s | -10.9% | within noise band |
| 8 | 64 | 67499s | 58112s | -13.9% | within noise band |

No reliable winner at 5 of 6 points. Where TP2 nominally leads it is by less than its own
`generation_attention` fit noise; the one point outside the band favors TP1, not TP2 -- there is
no clean "TP1 wins at small batch" or "TP2 wins at large batch" pattern across the grid, which is
itself evidence against reading any of this as a real, generalizable effect.

### 3.3 The one point outside the noise band: mechanism-checked, not confirmed

`tp1_n8_b16` (6823.2s) vs `tp2_n4_b16` (8026.2s), both replayed with full telemetry and
independently fidelity-checked bit-for-bit against the sweep rows. Ruled out directly, not
assumed: fleet imbalance (TP2 is *more* evenly loaded than TP1), KV pressure (`seconds_kv_at_least_0.9
= 0` on every instance, both arms), resume/cache behavior (favors TP2, if anything), and workload
difference (both arms consumed the same 160 groups within ~1% of total tokens).

The real driver is decode throughput: prefill is flat between arms (804.6s vs 811.9s, +0.9%), but
TP2's per-instance decode throughput is only 1.66x TP1's despite carrying ~2.0x the load (expected
breakeven is 2.0x since TP2 has half as many instances) -- a genuine ~17-21% per-token decode cost
increase under TP2 at this concurrency, not a load-sizing artifact (`mean_concurrency` confirms the
load ratio is 1.97x, matching the instance-count ratio).

This has a named, documented cause: `srl/cost/rollout/composed.py`'s own module docstring
(lines 64-83) states TP2's collective (all-reduce) decode cost is validated above batch 32, and at
the smaller buckets this sweep's `batch=16` point sits in, the model's own holdout explicitly
documents a small-batch TP2-decode *over-prediction*, "worsened from 1.1312 to 1.3009" at the
smallest bucket, plus a separately-flagged contaminated baseline at the next bucket up. Both
documented biases point the same direction as the 17.6% gap measured here. **Verdict: the
mechanism (TP2 pays a fixed per-step communication tax that a decode step's cheap per-token work
cannot amortize at low concurrency, while TP1 pays none of it) is real and architecturally
grounded, but the model's own documentation says this exact regime over-predicts TP2's decode
cost -- so some non-trivial fraction of 17.6% is very likely cost-model bias stacked on a smaller
real effect, not a number to design a scheduler around as-is.**

## 4. Failed gates

No formal pass/fail gates were applied -- this is a pure measurement sweep, not a treatment vs.
control validation (Section 1). The equivalent of "failed gates" here is Section 2's two
methodology bugs (both fixed before this report's numbers were accepted) and the fit-quality
caveat carried through every comparison in Section 3.

## 5. Not established

- **No real-engine ground truth for `composed` on this model at any TP.** Every number in this
  report rests on a kernel-table cost model that has never itself been validated against a real
  vLLM deployment for Qwen3.5-9B -- unlike the `psrl`-fitted TP2 numbers used elsewhere in this
  project, which are. Treat every span above as directionally informative, not as a number a real
  deployment would reproduce.
- **No rigorous confidence interval on the 16% noise band or the 17.6% outlier.** Both are
  informal signals (one kernel family's holdout MRE; one cost-model docstring's documented bias),
  not a statistical bound. A real `tp=2` vLLM baseline at request counts in the 1-16 range (which
  per the cost model's own docstring does not exist yet) would be needed to settle Section 3.3
  properly.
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

- The sweep ran all 12 points serially in one process (~2 hours wall clock for the original grid
  plus ~84 minutes for the 6-point TP1 re-run) -- this host has 384 cores and was never more than
  lightly loaded. `workflow/validate/scripts/parallel.py` (new, added alongside this work but not
  retrofitted into this already-run driver) provides a conservative-by-default parallel grid
  runner for future sweeps of this shape.
- Lessons recorded: `workflow/_shared/lessons.md` (KV capacity is per-TP, not a model constant;
  serial grids waste idle cores) and `workflow/analysis/memory/lessons.md` (a `build_brief`
  performance bug on large full-telemetry runs, a `diagnose.write()` gating gap, and a root cause
  for `reprefill_present` cross-source check failures seen in earlier sessions).
