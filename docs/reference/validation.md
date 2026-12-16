# Validation

This page does two things. It describes how accuracy is measured and gated in the code, and it
lists the figures that can be reproduced today from the pinned tests and the local fit artifacts.
Anything that cannot be reproduced from those is not quoted here.

---

## What kind of evidence each number is

In-sample
: The error of a fit on the records it was fitted to. It shows the functional form can represent
  the data and says little about unseen queries. An artifact entry marks it with
  `validation_metrics.n_samples == 0`, or `validation_is_in_sample: true` for the training models.

Held-out split
: `srl-regress --validation-fraction F` reserves a fraction of the records before fitting.
  Records are split by run, not by row, so repeats of one candidate stay on the same side. The
  reserved records populate `validation_metrics`. Small cells reserve very few points, so
  report the count next to every held-out figure.

Leave-one-out holdout
: `srl-profile kernels holdout` removes one measured kernel shape at a time, rebuilds the
  utility surface from the rest and predicts the removed shape. It scores interpolation of a
  single kernel, not a whole engine iteration.

End to end
: `srl-profile kernels validate` sums the kernel tables into `ComposedRollout` predictions and
  scores them against iterations a real vLLM server recorded. Neither the tables nor the dispatch
  floors were fitted to that baseline, so this is the closest thing to an independent test.

Every figure below says which of these it is, the sample count, and where it comes from.

---

## The gates in the code

### Kernel holdout (`srl/cost/kernel/holdout.py`)

- A shape is scored only if it is bracketed: after removing it, the remaining points still span it
  on every axis. A shape outside the span would be a frontier hold, which is designed to be
  conservative and would be scored for the wrong reason.
- A slice needs at least four interpolable points, and a row with a zero coordinate cannot be
  placed in log2 space, so it is excluded from scoring and kept only in the utility range.
- `--fraction` defaults to 1.0, which scores every bracketed shape. A smaller fraction samples a
  subset and the CLI warns that the result understates the error.
- `HoldoutResult.passes(gate)` is true only if at least one point was scored and the mean relative
  error is below the gate. The CLI default gate is 5.0 percent, and the command exits non-zero
  if any `(op, backend)` row fails. A row with no scorable points is reported as a coverage
  problem and not as an accuracy one.
- The dispatch floor used for each op comes from `floors.json`, which `fit-floor` chooses by
  minimising this same holdout error over a candidate list.

### Composed rollout validation (`srl/cost/kernel/validate.py`)

- A baseline holds tens of thousands of near-repeating iterations, so they are bucketed by phase,
  request count, mean context and token count. Context is rounded to a linear multiple (256),
  never to a power of two, and each bucket's latency is the median of its iterations.
- Phases are scored separately because their regimes differ. A single blended figure would hide
  a systematic error in one of them.
- The default `--min-samples 20` drops thinly populated buckets, which can remove prefill and
  mixed phases from a decode-dominated baseline. The CLI warns when that happens. Use
  `--min-samples 1` to score them, and treat a phase with few buckets as indicative.
- The default gate is 6.0 percent mean relative error per phase.

### Cost-model fits (`srl-regress`)

- Training fits are weighted by relative residuals, and a latency design matrix that does not
  reach full rank raises unless `--allow-rank-deficient` is passed.
- Every entry stores the `feature_ranges` it was fitted over, but only the `fsdp` and `hydraulis`
  training models read it back. A training query outside them raises `TrainingOutOfDomainError`
  unless the feature is named in `training_cost.extrapolate`, and each permitted exceedance is
  recorded in the `train` telemetry stream. A fitted rollout model stores the range and never
  checks it, so see {doc}`/pipeline/simulation/domain-gates` for which gate covers what.
- `ComposedTraining` is scored by `score_composed_training` in `srl/cost/training/validate.py`,
  which also reports the signed mean and the share of the prediction each term contributes. A
  signed mean equal to the negated mean error means every record is under-predicted, which
  indicates a missing additive term and not noise.

---

## Figures that reproduce

All figures are for Qwen3-8B on H20 and use the vLLM profile and kernel tables under `outputs/`,
which are gitignored. The pinned values live in tests that skip when that data is absent, so a
fresh clone cannot reproduce them without re-running the sweeps. Re-measuring moves wall-clock
latencies slightly, so re-running a sweep can legitimately shift a figure by a few hundredths of a
percentage point.

### Rollout regressions (in-sample)

From `outputs/cost/qwen3_8b/rollout_*.json`, fitted on `outputs/profile/qwen3_8b/vllm_tp1/profiles/vllm.jsonl`
(49,208 successful iterations, TP=1) with the default `--validation-fraction 0`.

| Model | Samples | Design rank | MRE | Held out |
|---|---|---|---|---|
| `roofline` | 49,208 | 4 | 5.252% | No |
| `psrl` | 49,208 | 3 | 5.164% | No |
| `distserve` | 49,208 | 4 | 5.252% | No |

`distserve` reproduces the `roofline` figure because it re-expresses the same fit through
architecture constants. These are lower bounds on error on unseen queries.

### Kernel holdout, TP=1 tree

Pinned in `tests/test_kernel_baseline_regression.py`, `--fraction 1.0`, leave-one-out over
bracketed points. Tolerance 0.01 percentage points.

| Op | Backend | Points scored | MRE | Under the 5.0% gate |
|---|---|---|---|---|
| `gemm` | vllm | 106 | 4.03% | yes |
| `context_attention` | vllm | 77 | 4.38% | yes |
| `generation_attention` | vllm | 108 | 8.46% | no |
| `context_attention` | flashinfer | 77 | 7.68% | no |
| `generation_attention` | flashinfer | 108 | 4.64% | yes |

The decode attention table is timed by CUDA graph replay because the serving engine replays a
captured graph for decode batches. The surface over that table has real curvature to fit, which
is why its holdout error is the largest of the five while the end-to-end decode error below is
small.

### Composed rollout against a vLLM baseline, TP=1

Pinned in the same test. `pchip` surface, `--min-samples 1`, baseline
`outputs/profile/qwen3_8b/vllm_tp1_sync/profiles/vllm.jsonl`. Not fitted to this baseline.

| Phase | Buckets | MRE |
|---|---|---|
| decode | 261 | 2.49% |
| prefill | 28 | 3.55% |
| mixed | 20 | 0.43% |

The sync capture exists because the composed model sums per-op times and has no term for
async scheduling overlap. The deployment-mode capture (`vllm_tp1`, collected 2026-11-09 with
`--async-scheduling`) makes single-request prefill iterations bimodal, and the same model
scores 13.1% decode, 37.6% prefill and 46.3% mixed against it; that gap is the missing
async-cadence model, not a table error. The same grid and card type were used for both
captures (`examples/profile/vllm/qwen3_8b_tp1_sync.yaml`).

### Prefill attention under prefix hits, TP=1

Measured against a real vLLM server on 2026-11-03, Qwen3-8B, H20, TP=1, vLLM
0.26.1.dev0. Each hit step sends prompts whose first `P` tokens were warmed into the
prefix cache by an earlier request, so vLLM schedules only the `C = L - P` new tokens
per request and the iteration pair records `(P, C)` with its measured `elapsed_ms`.
Reproduce with `examples/analysis/vllm_prefix_bench.py`, then
`examples/analysis/score_prefill_prefix.py`. Two independent single-request runs agree
within 1%.

The clean statistic is the hit/cold ratio: the cold step for the same `L` and batch
size is predicted identically by both modes, so the ratio cancels calibration and
isolates the prefix term. Sixteen cases, `B=1` and `B=4` pooled:

| Model | mean absolute ratio error, `mean_extent` | `chunk_work` |
|---|---|---|
| `composed` | 62.6% | 2.2% |
| `psrl` | 56.8% | 2.1% |
| `roofline` | 61.9% | 2.2% |
| `distserve` | 61.9% | 2.2% |

Eight `(L, P)` cases per batch size, `L` in 4096/8192/16384, `C` from 1024 to `L/2`,
five repeats. `ComposedRollout` breaks down as 64.6% against 3.5% at `B=1` and 60.6%
against 0.9% at `B=4`; the measured ratio moves by less than 2% between the two batch
sizes, so the prefix term does not interact with batch size. The worst case,
`L=16384, P=15360, C=1024`, is +288% under `mean_extent` and +2.4% under `chunk_work`.

Cold-step MRE is unchanged by the switch for every model, which is the expected
identity: with nothing cached `2 * prefill_work == sum_l2` exactly, and the fitted
artifacts were regressed on prefix-free traces. It is 0.8% for `composed` at `B=1`
(5.6% across both batch sizes), 5.4% for `psrl`, and 6.0% for `roofline` and
`distserve`. The residual few percent on `chunk_work` is the unmodelled CPU cost of hashing
the full prompt for the cache lookup.

### Kernel holdout and composed rollout, TP=2 tree

Pinned in `tests/test_collective_baseline_regression.py`. The holdout rows use `--fraction 1.0`.
The collective rows have 96 points each, spanning world sizes 2, 4 and 8 and both dtypes in one
table keyed by `(world_size, nodes)`.

| Op | Backend | Points | MRE |
|---|---|---|---|
| `gemm` | vllm | 174 | 3.72% |
| `context_attention` | vllm | 59 | 6.59% |
| `generation_attention` | vllm | 72 | 9.50% |
| `context_attention` | flashinfer | 59 | 9.83% |
| `generation_attention` | flashinfer | 72 | 6.36% |
| `elementwise` | vllm | 65 | 6.71% |
| `all_reduce` | vllm, nccl | 96 each | 6.31%, 4.66% |
| `reduce_scatter` | vllm, nccl | 96 each | 4.71%, 10.17% |
| `all_gather` | vllm, nccl | 96 each | 3.16%, 7.11% |
| `broadcast` | vllm, nccl | 96 each | 4.73%, 6.52% |
| `p2p` | nccl | 96 | 4.97% |

End to end at TP=2 against the serial vLLM TP=2 baseline, whole grid, `pchip`,
`--min-samples 1`. The baseline is the file `outputs/baseline_a0/vllm_tp2_spliced.jsonl`, in which
the single-request prefill points are replaced by a re-measurement made with enough prompts per
iteration to drop the cold-start overhead that a one-prompt run records.

| Phase | Buckets | MRE |
|---|---|---|
| prefill | 29 | 4.02% |
| decode | 204 | 4.03% |
| mixed | 7 | 4.55% |

### Cross-node collective tables

Not pinned by a test. `holdout_report` over the local `outputs/profile/qwen3_8b/kernel_multinode/kernel`
tree, `--fraction 1.0`, 64 points per row, NCCL backend only (vLLM disables its custom all-reduce
across nodes, so there is no `vllm` row).

| Op | MRE |
|---|---|
| `all_gather` | 9.86% |
| `all_reduce` | 14.15% |
| `broadcast` | 17.31% |
| `p2p` | 3.44% |
| `reduce_scatter` | 11.77% |

Apart from `p2p`, these are less accurate than the intra-node rows above. See {doc}`/reference/limitations`.

### `ComposedTraining` against Megatron THD steps

Pinned in `tests/test_training_composed_accuracy.py`: 22 profiled records at TP=2, PP=3 with full
recompute and THD packing, scored against kernel tables for TP=2. The step is now scheduled as a
1F1B graph (one compute stream per stage plus `p2p` handoffs), and the mean relative error is
**4.47 percent** with signed mean -4.47 percent, tolerance 0.5 percentage points. Every record is
under-predicted, so the remainder is a missing additive term and not noise.

Most of the 3.66-point gain over the pre-graph model is one corrected term: the loss logits were
charged once per step, but Megatron computes them for every microbatch, so the nmb=4 and nmb=64
records were under-priced by `nmb`. The traced 12288-token record predicts to -0.10%. The term
shares are pinned too, because a pooled error cannot distinguish an improvement from one term
growing to cover another's omission; entering a new term moves every share, and the 1pp tolerance
still catches composition drift.

On Qwen3.5 the same model is run in its only viable Megatron layout, BSHD, and it is not yet
within the gate:

| Cells | Model / mesh | MRE | Signed | Range |
|---|---|---|---|---|
| 6 | Qwen3.5-4B, tp2/pp2, bshd | **1.06%** | -1.06% | -1.9% to -0.3%, with the framework calibration |
| 4 | Qwen3.5-4B, tp2/pp1, bshd | **1.87%** | +0.79% | -2.2% to +3.6%, with it |
| 6 | Qwen3.5-4B, same pp2 cells without it | 11.02% | -11.02% | -10.1% to -11.6%, flat in tokens |
| 6 | Qwen3.5-9B, tp2/pp2, bshd | **2.17%** | +2.01% | -0.5% to +4.1%, with it |

Without the calibration the 4B residual is uniform across an 8x token range, so it is not a
shape term; its GEMM and attention terms match a trace on verified-idle cards (2.514 against
2.500 s, 0.535 against 0.541 s). A trace of the same step prices the population no table names
(staging copies, fp32 gradient accumulation, compiled regions), and a second trace of the last
stage measures the loss head over its table time and the extra staging the head adds there. Host dispatch idle is the last coefficient, per million tokens: the traced step's wall minus the
union of its kernel intervals, which the profiler cannot inflate because the timestamps are
GPU-side. An earlier single-rate version read 0.74% on the 4B because the rate
and the un-corrected head traded errors; the four-coefficient version reads 1.06%. An earlier run of the same cells read
17.10% because its mesh included GPU5, a card that measures up to 21% slower at 16k tokens; the
re-run on verified-idle cards is the figure above. See
{doc}`/pipeline/cost-models/training-megatron`.

### Megatron training model (held-out split)

From `outputs/cost/qwen3_8b/training_hydraulis.json`, fitted from
`outputs/profile/qwen3_8b/megatron_bridge/profiles/megatron_bridge.jsonl` (40 candidates, all
successful) with `--validation-fraction 0.2`. Every entry carries `validation_is_in_sample: false`.
Each cell holds 8 training and 2 held-out points, so a held-out figure here is set by two
measurements.

| Cell | Latency train MRE | Latency held-out MRE | Memory train MRE | Memory held-out MRE |
|---|---|---|---|---|
| TP=1 PP=1 | 3.845% | 2.322% | 0.773% | 2.475% |
| TP=1 PP=4 | 5.485% | 4.809% | 2.744% | 2.373% |
| TP=4 PP=1 | 8.877% | 23.282% | 0.745% | 1.297% |
| TP=8 PP=1 | 10.937% | 9.010% | 0.389% | 0.809% |

Do not read 23.282 percent as a generalisation estimate. With two held-out points one unlucky
shape sets it.

### FSDP2 and HSDP training model (held-out split)

From `outputs/cost/qwen3_8b/training_fsdp.json`, fitted from
`outputs/profile/qwen3_8b/fsdp/profiles/fsdp.jsonl` (108 candidates: 73 success, 34 OOM, 1
failed) with `--validation-fraction 0.2`. Every entry carries `validation_is_in_sample: false`.
OOM candidates enter the memory fit as inequality bounds.

| Cell | Latency train n | Latency train MRE | Latency held-out n | Latency held-out MRE |
|---|---|---|---|---|
| shard 2, replicate 4 | 15 | 4.236% | 4 | 6.519% |
| shard 4, replicate 2 | 22 | 0.777% | 5 | 0.820% |
| shard 8, replicate 1 | 22 | 0.648% | 5 | 1.394% |

| Cell | Memory train n | Memory train MRE | Memory held-out n | Memory held-out MRE |
|---|---|---|---|---|
| shard 2, replicate 4 | 15 | 5.053% | 4 | 4.897% |
| shard 4, replicate 2 | 22 | 4.673% | 5 | 5.981% |
| shard 8, replicate 1 | 22 | 4.268% | 5 | 5.388% |

The training $r^2$ of the shard-2 memory cell is negative (about $-8.19$). That is the OOM
inequality constraints raising the intercept above what the successful records alone support, so
the model is deliberately conservative about predicting that a workload fits. It is not a fit
failure.

### Analytic FSDP memory (allocation peak)

`analytic_fsdp_memory` in `srl/cost/training/fsdp/memory.py` sums five structural terms --
the device-resident shard, the checkpointed hidden and intermediate tensors, one full
output-head weight copy, the unsharded gradient reduction buffers, and one 512-token loss
chunk -- with no fitted coefficient. It covers the packed THD path with the fused loss and
full recompute, which is the deployment's contract, and refuses other combinations.

| Model | Records | MRE | Signed | Max |
|---|---|---|---|---|
| Qwen3.5-4B, thd, SP4, optimizer offload | 12 | 1.98% | -0.89% | +2.2% (worst -3.6%) |
| Qwen3.5-4B holdout campaign (same contract) | 6 | 2.11% | -0.73% | +4.2% (worst -7.3%) |
| Qwen3.5-9B (same contract) | 2 | 5.46% | +5.46% | +5.6% |

Errors span -3.6% to +2.2% on the twelve THD records, and the holdout's worst under-prediction
is -7.3% at its smallest step, so the model is neither systematically conservative nor
optimistic. It predicts allocated bytes only; reserved bytes and OOM safety are not modelled.
The two terms a 9B snapshot settled: the root's unsharded reduction buffer is in the compute
dtype, and the fused loss holds two head-weight copies.

The slope is the load-bearing part: the checkpoint term predicts 0.759 MB per token in a
packed microbatch against 0.764 measured across the 16384 and 49152-token records. The
constant term is resolved by an allocator snapshot of the 16384-token cell, which names the
checkpoint blocks (9.2 GiB), the head-weight copies (2 x 1.27 GiB), the root gradient
reduction (2.4 GiB) and one block's buffer (0.41 GiB).

### Kernel-composed FSDP graph (all successful records)

`FsdpTrainingOps` + `FsdpGraphBuilder` + `GraphEvaluator` price each step from kernel tables and a
stream schedule instead of a fitted curve. The scores below are over the same successful records,
with no fitting to them: only two structural corrections came from traces (the HSDP replica
all-reduce message size and the per-row pricing of a padded GDN batch).

| Model | Records | Pooled MRE | Signed | Per-mesh MRE |
|---|---|---|---|---|
| Qwen3-8B, bshd, recompute full | 73 | 3.70% | -1.65% | shard 8: 1.00%, shard 4: 2.72%, shard 2: 8.93% |
| Qwen3.5-4B, thd, SP4, eager GDN, optimizer offload | 12 | 3.19% | +2.93% | one mesh (8 ranks, shard 8) |
| Qwen3.5-4B, bshd, eager GDN, optimizer offload | 9 | 7.66% | -3.38% | one mesh (8 ranks, shard 8) |
| Qwen3.5-4B, bshd, fla GDN, SP1/SP4, optimizer offload | 50 | 15.61% | -14.71% | one mesh (8 ranks, shard 8) |
| Qwen3.5-4B holdout campaign, thd, SP4, eager GDN, optimizer offload | 6 | 5.25% | -0.28% | one mesh (8 ranks, shard 8) |
| Qwen3.5-9B, thd, SP4, eager GDN, optimizer offload | 2 | 4.95% | -4.95% | one mesh (8 ranks, shard 8) |

A `fla` variant of the deployment cell (same THD/SP4/offload switches) scores 6.4% over two
cells (+2.0% at 16384 tokens, +10.8% at 49152), and its memory 1.35% (+0.26% signed): the fused
kernel's peak holds 12 per-block intermediates instead of one per layer, a count the two cells
bracket at -1.5% and +1.4%.

The holdout campaign is six new shapes (3x4096, 3x8192, 4x6144, 2x12288, 2x2048, and 3x8192 at
three microbatches) that took part in no correction: the structural fixes came from other cells.
Its per-cell errors span -12% to +6%. The worst cell is the
smallest step (6.75 s), where the device model under-prices the kernel sum; the pooled signed mean
is essentially zero, so the errors are scatter rather than a missing term.

#### Qwen3.8-27B (outside the gate)

Two cells on four H20s, shard 4, Ulysses 4, THD, eager GDN, full recompute, optimizer offload, and
one on eight H20s without offloading (the mode the 4B/9B calibration was taken in):

| Cell (local tokens/rank) | Offload | Measured step | Predicted | Error | Measured peak | Predicted peak |
|---|---|---|---|---|---|---|
| 2 x 4096 = 8192 | yes | 75.34 s | 54.03 s | -28.3% | 21.65 GiB | 60.47 GiB |
| 3 x 4096 = 12288 | yes | 85.48 s | 73.77 s | -13.7% | 28.14 GiB | 71.47 GiB |
| 1 x 4096, shard 8 | no | 17.97 s | 16.39 s | -8.8% | 61.45 GiB | 75.30 GiB |

The non-offloaded cell is the one to read against the 4B/9B records: its static pool is 48.77 GiB
(parameters, gradients and moments on the card) against the offloaded cells' 0.06 GiB. It lands
within 9% on latency, so the graph and the clean tables carry to this model; the residual is
partly GPU5, which measures up to 21% slower than GPU0 at 16k tokens on this node (identical at
8k) and sets the pace of every collective.

The two offloaded cells fail for a mode reason, not a table reason. 27.8B parameters at fp32 is
111 GB, so the launcher cannot materialize the master copy on one card: it builds on the meta
device, shards, and materializes on the host, and `CPUOffloadPolicy` keeps every parameter there.
Each step then stages block parameters to the card, which the graph has no term for. The
optimizer is ruled out as the missing term: isolated CPU Adam at the 27B shard size runs at
1.7e-9 s/parameter, half the model's 3.4e-9 coefficient. The forward is priced correctly (model
6.5 s against 5.57 s measured at 8k), so the residual is backward and host staging.

The memory terms overpredict in both modes, by 23% without offload and by 155-179% with it. A
full-step allocator history of the 8k offloaded cell (1.65M events, peak 21.62 GiB against the
21.65 GiB measured) names the live set at the peak:

| Blocks | Bytes | What |
|---|---|---|
| 2 | 2 x 2425 MiB | the fused head's `full_tensor()` copy and its cast |
| ~63 | ~5.0 GiB | hidden-width checkpoint inputs, one per layer |
| 44 | 5.23 GiB | per-layer intermediates: 272 MiB MLP width, 192 MiB attention width |
| 7 | ~2.8 GiB | FSDP gradient reduction and prefetch buffers |
| - | 0 | no device-resident shard: under full offload it lives on the host |

Three corrections follow. The offloaded mode must not charge the device shard (the predicted
60.47 GiB is 25.87 GiB of base). The per-layer intermediate term should count the measured live
blocks (44 here) rather than one MLP width per layer (64). The reduction-buffer term is about
twice the measured 2.8 GiB. The head copies do coexist with the checkpoint peak, so that term is
right. Applying these would change the 4B/9B predictions too, whose records were taken with the
master copy resident on the card, so the residency has to become an explicit argument of the
memory model rather than a change to the current terms.

An earlier sweep of this model ran on a shared card. Its GDN backward rows were 2.2x a standalone
layer (forward 1.6x), and against those tables the same two cells read -3.9% and +25%. The
re-measured tables are the ones in the tree; the contaminated copy is kept under
`kernel_tp1_contaminated/` as evidence. The accident is worth remembering: inflated tables can
land closer to an end-to-end step than clean ones when a different term is missing.

At the simulator level the two training models agree across policies. The same workload (32
groups of 1024-prompt plus 4096-8192-output samples), token budget 65536, two instances, five
versions and the same rollout model:

| Policy | Fitted tok/s | Composed tok/s | Difference | Staleness mean (fitted / composed) |
|---|---|---|---|---|
| `psrl` | 2434.3 | 2406.4 | -1.1% | 1.48 / 1.48 |
| `verl` | 2432.6 | 2441.7 | +0.4% | 1.47 / 1.45 |
| `nemo_rl` | 1802.3 | 1818.1 | +0.9% | 0 / 0 |

This is agreement between two models, not a measurement: the fitted one carries its own
held-out error. The composed run needed `interpolate_gemm_token_axis=true`, because the ragged
microbatches (11622 tokens) had no measured weight-gradient slice.

The same preset with the Qwen3.5-9B composed model runs end to end at 2481 tok/s (mean
staleness 1.48). At this batch the rollout, not the training step, sets the pace: the 9B step
is roughly twice the 4B one but the throughput moves by 3%.

A four-cell switch matrix (Qwen3-8B, shard 8, 2048 tokens, one microbatch) exercises gradient
checkpointing and reshard-after-forward independently: the predictions are 1.25/1.12/1.02/0.89 s
against measured 1.30/1.28/1.09/1.06 s for (checkpointing, reshard) on/on, on/off, off/on and
off/off. Both switches move the prediction in the measured direction; the reshard saving is
overstated because the graph serializes the backward all-gather.

The Qwen3.5 residual used to be host time the graph could not price: a 16384-token cell ran
26.98 s of wall clock against 20.12 s of device occupancy. NVML probes aligned with each step's
wall-clock start show the idle is a property of the GDN loop, not of launch count: eager torch
issues one Python recurrence step per 64-token chunk and pays about 0.245 ms per chunk-pass,
while the fused fla kernel pays a fixed cost per layer call. The graph now charges that idle in
series with each microbatch, which moved the deployment-shaped THD set from 8.3% to 3.2%.
GDN rows are timed by a per-call median: at 32768 tokens a loop mean and the median differed
by 13%, and the mean inflated that row. The padded set keeps a batch-scaling gap: four rows amortize dispatch
that one row cannot, and a table measured one row at a time prices the row, not the batch. See
{doc}`/reference/limitations`.

---

## Reading these numbers

- A latency or memory figure describes queries inside the fitted `feature_ranges`, so no figure
  here covers an extrapolated query. For the training figures the domain gate enforces that, and
  outside the range the simulator refuses unless extrapolation is requested by feature name. For
  the rollout figures it holds because of how they were measured and not because anything checks
  it, as described in {doc}`/pipeline/simulation/domain-gates`.
- A per-kernel holdout figure and an end-to-end figure answer different questions, and they can
  move in opposite directions. Moving a table from event timing to graph replay raised the decode
  attention holdout error and lowered the end-to-end decode error.
- Cross-hardware transfer of the kernel tables is not validated. Every figure above is H20.
- Whether a simulated system matches a real run is a separate question from any cost-model
  figure. `srl-compare` reports where a simulation differs from a converted real run.
