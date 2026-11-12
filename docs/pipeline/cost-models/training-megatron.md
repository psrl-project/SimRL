# Megatron training cost model (Hydraulis)

This page documents the Hydraulis cost model fitted from Megatron-Bridge profiles
({doc}`/pipeline/profiling/megatron`): the latency decomposition, the memory formula, how fitting and
lookup work, and the composed alternative. Measurement rules are in
{doc}`/pipeline/profiling/methodology`. Accuracy is in {doc}`/reference/validation`.

## Latency model

The form follows Appendix C of the Hydraulis paper (https://arxiv.org/abs/2412.07894) and is
restructured so that every cost with a different scaling law gets its own column. One design row
per candidate:

```text
row = (1, weighted_tokens, weighted_slots, weighted_sum_squared_tokens)

latency = per_step_overhead
        + token_cost              * weighted_tokens
        + microbatch_overhead     * weighted_slots
        + token_quadratic_cost    * weighted_sum_squared_tokens
```

`LATENCY_TERM_COUNT` is 4 and the coefficient order is fixed by `LATENCY_COEFFICIENT_NAMES`, so
the fit and the predictor cannot disagree about which coefficient multiplies which column.
`latency_from_coefficients` is the single evaluator shared with the FSDP model.

The features are built by `latency_features` for the critical DP rank:

```text
stage_share = 1 / PP

weighted_tokens = (sum over microbatches of sum_tokens
                   + (PP - 1) * max_microbatch_tokens) * stage_share

weighted_sum_squared_tokens = (sum over microbatches of sum_squared_tokens
                   + (PP - 1) * max_microbatch_sum_squared_tokens) * stage_share

weighted_slots = (num_microbatches + PP - 1) * stage_share
slots          = num_microbatches + PP - 1
```

Read this carefully, because it is where a plausible reimplementation goes wrong.

- **The token terms are sums over the microbatches a stage actually runs**, not the largest
  microbatch times the slot count. A stage executes every microbatch it is given, so a step costs
  the sum of their costs. The `PP - 1` bubble slots it cannot fill are charged at the largest
  microbatch, because that sets the rate at which the pipeline fills and drains. Charging every
  slot the maximum treats a ragged batch as though every sequence were the longest: it
  overpredicts and flattens the prediction to near-constant, since the longest sequence barely
  moves between steps while the token total varies widely. Profiling measures uniform
  microbatches, where the two forms coincide, which is why a formula written the old way still
  fitted correctly and could not be reimplemented faithfully.
- **Every term carries `1 / PP`.** A 1F1B stage owns `num_layers / PP` of the model, so its cost
  per slot falls by `PP` while the slot count rises to `nmb + PP - 1`. Both factors are known from
  the topology, which is what makes pipeline parallelism derivable rather than something to
  profile. Point-to-point activation sends between stages are folded into the fitted
  per-microbatch cost rather than modelled.
- **The quadratic term is $\sum_i s_i^2$, not $(\sum_i s_i)^2$.** Attention does not cross a
  `cu_seqlens` boundary, so a packed microbatch costs the sum of each sequence's square. Squaring
  the packed total overcharges by the sequence count. `SequenceStats.sum_squared_tokens` records
  the right quantity, and a THD sweep with shapes that share a total but split it differently is
  what makes the column identifiable rather than collinear with the linear one.
- **The per-microbatch overhead** is charged once per slot, covering tensor setup, optimizer
  updates and communication that do not grow with sequence length. Measured per-microbatch times
  grow by less than the token count when sequence length doubles, and that sub-linear growth is
  exactly this term.

`tokens` and `sum_squared_tokens` (the per-microbatch maxima) are kept separately in
`LatencyFeatures` because they are what the feature ranges gate on: exceeding a profiled range is
a property of one microbatch, not of the batch total.

### Why this restructure

The original Appendix C form folds the pipeline bubble into the workload features `Q_eff` and
`T_eff`. Those two columns are collinear by construction at uniform microbatch shape, so a
quadratic term cannot be separated from a linear one. Separating the four costs above leaves each
coefficient identifiable in principle. Whether they are well conditioned in practice is a separate
question, and {doc}`/pipeline/profiling/methodology` covers it: the two token columns stay highly
correlated on a grid that varies length without varying the packing structure, and a coefficient
pushed to its bound of zero is a symptom of that, not a measurement.

### The quadratic term is domain-dependent

Whether a quadratic token term earns its place depends on the sequence lengths swept. At short
lengths attention is a small share of a layer under full activation recompute, so the term
absorbs residual and leave-one-out can prefer the linear form. At the lengths a real RL batch
produces, attention dominates enough that omitting the term is off by a factor. The fitted
`feature_ranges` are therefore also a statement about which form is valid where: a prediction
beyond the profiled length is extrapolating the functional form as well as the value.

### DP treatment

DP communication is not modelled. DP affects the local workload because the planner distributes
trajectory lengths across DP ranks and the critical rank's microbatches are the input, and the
fitted coefficients describe one rank running that work. The DP collective is assumed ideal, and
the artifact records `dp_latency: ideal-local-workload-scaling`.

## Memory model

Peak memory on the most loaded rank is

```text
predicted = static_inventory(parameter_count, parallelism, dtypes, distributed_optimizer)
          + activation_scale * activation_bytes(geometry, microbatches, parallelism)
          + residual_constant
```

and the result is rounded up to an integer byte count at predict time.

The activation feature is an **architecture-derived byte count**, not an opaque token count, so
`activation_scale` is a dimensionless correction that should land near one. A value far from one
means the geometry is wrong rather than the machine being unusual.

### Activation geometry

Under full recomputation with `recompute_method=uniform`, each transformer layer keeps only its
own input. Intra-layer tensors are rebuilt one layer at a time during backward. The output
projection is not recomputed, so vocabulary-sized logits survive the forward pass. Per token:

```text
checkpoints = (num_layers + 1) * hidden_size * activation_dtype_bytes / TP
logits      = vocab_size * activation_dtype_bytes * LOGIT_OVERHEAD
```

The layer term is divided by the tensor degree. The logit term is not, because each rank
materialises a full-vocabulary-sized loss footprint however the logits are sharded.

Under 1F1B the first stage keeps up to `min(nmb, PP)` microbatches in flight before its first
backward but holds no logits, while the last stage holds the logits with an in-flight depth of
one. `activation_bytes` therefore models both ends and returns the larger:

```text
first_stage = (checkpoints / PP) * min(nmb, PP)
last_stage  = (checkpoints / PP) + logits
```

Modelling only the first end, or scaling checkpoints by `min(nmb, PP)` on whichever stage is
heaviest, fails to reproduce the measured fact that the peak stage's footprint is insensitive to
the microbatch count at `PP > 1` while non-peak ranks do move.

### Static inventory

`srl/cost/training/inventory.py` sizes the Megatron distributed-optimizer layout on the heaviest
pipeline stage:

| pool | per-rank size | sharded by |
|---|---|---|
| model parameters | `local * parameter_bytes` | TP and PP |
| gradient buffer | `local * gradient_bytes` | TP and PP, **not DP** |
| fp32 master copy | `local * optimizer_state_bytes / DP`, only when the parameter dtype is narrower | TP, PP, DP |
| two Adam moments | `local * 2 * optimizer_state_bytes / DP` | TP, PP, DP |

The gradient buffer is the reduce-scatter source, so every rank holds it at full
model-parallel-local size. Only master weights and optimizer state are sharded by DP. Omitting the
gradient buffer from the DP divisor, or sharding it, changes the static term roughly twofold.
Moments are allocated lazily on the first optimizer step, so a snapshot taken before that step
reports less than steady state.

`local` is not `parameter_count / (TP * PP)`. The embedding sits on the first stage and the output
projection on the last, and neither is a transformer layer, so `heaviest_stage_parameters` adds
one vocabulary-sized embedding to a stage's share of the transformer layers and divides by TP.
Peak memory is set by the worst stage.

### Target and OOM constraints

The regression target is `peak_allocated_bytes`, the live-tensor high-water mark. Reserved bytes
are the caching allocator's segment pool: quantised, sticky, and under full recompute nearly
unresponsive to sequence length, which makes them a near-zero-signal target. Reserved is still
recorded. A caller that needs a provisioning number should add an allocator margin on top of the
prediction rather than treating this model's output as one.

Each OOM record contributes an inequality: the true peak was at least the device capacity. The fit
computes the deficit between that requirement and the fitted surface and raises
`residual_constant` by the largest deficit, so the shipped model never predicts that an
OOM-measured configuration fits. The increase is recorded in `oom_intercept_increase`.

## Cell key and lookup

`_CellKey` is

```text
(tp, pp, cp, ep, schedule, recompute, optimizer,
 parameter_dtype, gradient_dtype, optimizer_state_dtype,
 distributed_optimizer, parameter_count, activation geometry)
```

- `ep` is part of the key because a different expert degree means different all-to-all traffic and
  a different number of experts per rank. It is 1 for every dense model.
- `parameter_count` keeps a smoke run or a different checkpoint out of a production cell.
- The activation geometry keeps two models with the same parameter count but different depth or
  width apart.

**Latency pools pipeline degrees. Memory does not.** The latency features are per-layer and the
slot count is analytic, so every PP in a TP group is fitted together and the surviving entry is
addressed with `pp = 1`. `CostArtifact.entry_for(..., ignore_pp=True)` finds it for any requested
PP. Memory is fitted per PP, because the 1F1B peak depends on which stage is in flight and how
many microbatches it holds, which is not a per-stage division of one number.

At predict time DP is canonicalised to 1 and the query's own DP scales the local workload, so a
cell fitted at one DP answers queries at another. Every other selector must match exactly, and an
unrecognised combination raises `KeyError` rather than falling back to a neighbour.

`feature_ranges` gate the query: `tokens`, `pipeline_slots`, `sum_squared_tokens` and
`micro_batch_size` for latency, `activation_bytes` for memory. A value outside a
recorded range raises `TrainingOutOfDomainError` unless the name is listed under
`training_cost.extrapolate`. A permitted extrapolation is recorded in the estimate's diagnostics.

`profiled_dp` is recorded in `feature_ranges` and can be named under `extrapolate`, but no
prediction path compares a query against it. The memory model pools DP into one cell, so the
degree a cell was fitted at does not constrain the queries it answers.

## Fitting

```bash
srl-regress training \
    --latency-model hydraulis --memory-model hydraulis \
    --input  outputs/profile/qwen3_8b/megatron_bridge/profiles/megatron_bridge.jsonl \
    --output outputs/cost/qwen3_8b/training_hydraulis.json
```

- Records must be `training` records with `cp = 1` and schedule `1f1b`. Anything else is skipped
  during grouping and the fit raises if nothing remains.
- Each candidate contributes one design row: its retained step times reduced by `robust_step_time`,
  a median. Every step entering as its own row would let a noisy candidate outvote a clean one.
- The split is by `run_id` at `--validation-fraction` (default `0.2`).
- The solve is non-negative soft-L1 least squares on column-scaled, **relatively** weighted
  residuals, followed by one MAD-based refit. Relative residuals matter because a training sweep
  spans orders of magnitude: minimising absolute error optimises the largest candidates and lets
  the small ones absorb any relative error.
- `check_latency_rank` requires rank 4 and names the axes to vary when it is not reached.
  `--allow-rank-deficient` lowers the check. The memory design is `[activation_bytes, 1]` and
  requires rank 2.
- Each entry records `max_step_dispersion` and `median_step_dispersion` alongside the usual fit
  metrics, and whether its validation metrics are in sample.

## Artifact structure

One `CostArtifact` holds a `latency` entry per `(TP, EP, parameter count, geometry)` group and a
`memory` entry per full cell. The fields a reader should expect:

```javascript
{
  "parallelism": {"tp": 1, "pp": 1, "dp": 1, "cp": 1, "ep": 1},
  "selector": {
    "component": "latency",            // or "memory"
    "schedule": "1f1b",
    "recompute": "full",
    "optimizer": "adam",
    "parameter_dtype": "bf16",
    "gradient_dtype": "fp32",
    "optimizer_state_dtype": "fp32",
    "distributed_optimizer": true
  },
  "coefficients": {
    // latency
    "per_step_overhead": 0.0, "token_cost": 0.0,
    "microbatch_overhead": 0.0, "token_quadratic_cost": 0.0
    // memory instead carries activation_scale, residual_constant, parameter_count
    // and geometry_* keys (num_layers, hidden_size, vocab_size, activation_dtype_bytes)
  },
  "feature_ranges": {
    "tokens": [0, 0], "pipeline_slots": [0, 0], "sum_squared_tokens": [0, 0],
    "micro_batch_size": [1, 1]
    // memory: activation_bytes, profiled_dp
  },
  "train_metrics": {"n_samples": 0, "design_rank": 4, "r_squared": 0.0, "mre_percent": 0.0},
  "validation_metrics": {"n_samples": 0},
  "diagnostics": {
    "formula": "per_step_overhead + (token_cost * (sum_over_microbatches(sum_tokens) + (PP - 1) * max_microbatch_tokens) + token_quadratic_cost * (sum_over_microbatches(sum_squared_tokens) + (PP - 1) * max_microbatch_sum_squared_tokens) + microbatch_overhead * (num_microbatches + PP - 1)) / PP",
    "pipeline_latency": "derived-per-layer-1f1b",
    "profiled_pipeline_degrees": [1],
    "dp_latency": "ideal-local-workload-scaling",
    "step_aggregation": "median-per-candidate",
    "validation_fraction": 0.2,
    "validation_is_in_sample": false,
    "max_step_dispersion": 0.0,
    "median_step_dispersion": 0.0
    // memory adds memory_metric, oom_constraints, oom_intercept_increase
  }
}
```

Read the `formula` string as documentation of the shipped form: it is written in the same terms
`LatencyFeatures.design_row` builds.

## Using the artifact

```yaml
training_cost: hydraulis
training_cost:
  artifact_path: outputs/cost/qwen3_8b/training_hydraulis.json
  parallelism: {tp: 1, pp: 1, dp: 8, cp: 1}
  schedule: 1f1b
  activation_recompute: full
  optimizer: adam
  parameter_dtype: bf16
  gradient_dtype: fp32
  optimizer_state_dtype: fp32
  distributed_optimizer: true
  extrapolate: []
```

Dtypes and `distributed_optimizer` may be omitted when the artifact holds a single value for them.
`from_artifact` infers it and raises when the artifact holds several. An unknown name in
`extrapolate` raises at construction rather than silently enabling nothing.

The model supports CP=1 and the 1F1B schedule. VPP, interleaved 1F1B and non-uniform pipeline
partitions are not modelled. Coverage gaps are listed in {doc}`/reference/limitations`.

## The kernel-composed alternative

`training_cost.name: composed` with `schedule: 1f1b` builds the step as a kernel graph instead of
summing terms: `srl/cost/training/megatron/builder.py` gives each pipeline stage a compute stream
carrying its share of every microbatch's kernels in 1F1B issue order, and the stage boundaries are
`p2p` handoffs on communication streams. `srl/cost/training/megatron/composed.py` schedules that
graph and reports the critical path. The bubble is the idle time the schedule derives, not a
formula applied to a sum, and the graph IR is the same one the FSDP path uses.

```yaml
training_cost:
  name: composed
  schedule: 1f1b
  kernel_table_root: outputs/profile/qwen3_8b/kernel_tp2/kernel
  gpu: H20
  model_path: $MODEL_PATH
  artifact_path: outputs/cost/qwen3_8b_tp2_pp3_thd/training_hydraulis.json
  parallelism: {tp: 2, pp: 3, dp: 1, cp: 1}
  activation_recompute: full
```

The graph prices TP, PP and CP, and refuses `dp > 1` and `ep > 1`: a DP gradient reduction and an
expert-dispatch all-to-all are not in it, so accepting those degrees would silently under-predict.
Score such cells with the fitted `hydraulis` model until those collectives are added.

`artifact_path` is required: latency is graph-built, but memory still comes from the fitted
Hydraulis model, because the 1F1B peak depends on stage occupancy and no analytic treatment of it
is validated. The latency half can also be constructed directly:

```python
from srl.cost.kernel.database import KernelDatabase
from srl.cost.training.megatron.composed import ComposedTraining

db = KernelDatabase.from_root("outputs/profile/qwen3_8b/kernel_tp2/kernel", gpu="h20")
model = ComposedTraining.from_checkpoint(
    "outputs/profile/qwen3_8b/kernel_tp2/kernel",
    "/path/to/Qwen3-8B",
    gpu="h20",
    tensor_parallel=2,
    recompute="full",
)
latency = model.predict(workload, TrainingParallelism(tp=2, pp=3, dp=1))
```

What it prices, and where its input comes from:

| term | source |
|---|---|
| `gemm_fwd`, `gemm_bwd` | the `gemm` table. Backward includes dgrad and wgrad, whose `(n, k)` slices differ from the forward's |
| `attn_fwd`, `attn_bwd` | the `attention_training` table, both directions and both layouts measured. THD over `cu_seqlens`; BSHD as a padded batch on its own rows. Never the rollout `context_attention` table |
| `elementwise` | the `elementwise` table. Uncalibrated, it includes a traced `tensor_plumbing` count; a framework calibration replaces that proxy with the trace's own unnamed population |
| `tp_collective` | `reduce_scatter` and `all_gather` from the `collective` table, one node per direction plus the replay |
| `pp_comm` | `p2p` per microbatch per boundary, one handoff node each way |
| `bubble` | idle time in the schedule. For a uniform plan it is `pp - 1` stage passes |
| `logits` | the `gemm` table, **per microbatch** on the last stage; the wgrad is charged with the backward |
| `optimizer` | the `optimizer_step` table over one rank's parameter shard. Disable with `charge_optimizer=False` |

Per-layer work is charged **per microbatch** and scaled by `1 / pp` per stage. Attention is priced
per sequence in the pack rather than over the pack total, and the token count one slot is priced
at is the mean across the plan. Full recompute is a replay group inserted at the start of each
backward, after the upstream-gradient handoff, which is where Megatron issues it.

`decompose_microbatches` returns one rank's seconds per term: work every stage executes is divided
by `pp`, the step-level terms are not, and `bubble` is the makespan beyond that work. Its values
sum to `predict_microbatches`, so the decomposition cannot drift from the prediction. Validation
calls `predict_microbatches` with the plan the measured run actually executed, so a planning
disagreement is not folded into a composition error.

Against the 22 pinned THD records the graph scores **4.37% MRE (signed -4.36%)**, down from the
pre-graph 8.13%. Most of the gain is one corrected term: the old model charged the logits GEMM
once per step, and Megatron runs it for every microbatch, so the nmb=4 and nmb=64 records were
under-priced by `nmb`. The traced 12288-token record still predicts to -0.10%.

### Qwen3.5 models are BSHD, and that needs its own tables

Two of Qwen3.5's properties decide how a cell is measured:

- **The gated-delta-net layer refuses packed sequences** (`NotImplementedError` in
  `megatron/core/ssm/gated_delta_net.py`), so every Qwen3.5 Megatron cell is BSHD. Qwen3-8B's
  THD validation does not transfer: attention needs its BSHD rows (now part of the family, and
  a different kernel from the THD ones at batch > 1), and the GEMM token basis is the padded
  one.
- **MTP must be off.** An RL step does not train the multi-token-prediction head, and this bridge
  build shadows `text_model.embedding` with a function while MTP is active, which breaks
  `shared_embedding_or_output_weight` on a tied-embedding checkpoint (Qwen3.5-4B). Set
  `training.mtp_num_layers: 0`, as `qwen35_27b_nomtp.yaml` already does.

The BSHD path also places `tokens` and `position_ids` on every stage: the VL text model derives
mrope from `input_ids` when position ids are absent, and Bridge otherwise hands a non-first stage
nothing. A cell with a *middle* pipeline stage (`pp > 2`) still receives an empty batch from
Bridge and is not supported yet; `pp2` cells are.

Tables a Qwen3.5 Megatron cell needs beyond the 8B set: `attention_training` measured at the
model's head geometry in **both** layouts (the BSHD rows are a separate TE kernel, not a THD
row reused as a proxy), `gdn_scan` at the per-rank head counts for the target TP, and the
model-independent `optimizer` table. The examples
are `examples/profile/kernel/qwen35_4b_h20_tp2.yaml` and `qwen35_9b_h20_tp1.yaml`, and the cells
are `examples/profile/megatron/qwen35_{4b,9b}_*_bshd.yaml`.

Composed against those cells, on a node whose cards were verified idle:

| Model / mesh | Cells | MRE | Signed | Range |
|---|---|---|---|---|
| Qwen3.5-4B, tp2/pp2, bshd | 6 (4k-49k tokens) | 11.02% | -11.02% | -10.1% to -11.6% |
| Qwen3.5-9B, tp2/pp2, bshd | 6 (4k-49k tokens) | **4.14%** | -4.14% | -2.4% to -6.9% |

The 9B cells are within the gate; the 4B cells carry a uniform 11% under-prediction. That shape
is diagnostic: the residual does not grow with tokens (4096 tokens is -11.2%, 49152 is -11.2%),
so it is not a shape term. A trace on verified-idle cards puts the two largest work terms exactly
on their tables (gemm 2.514 s against 2.500 composed, attention 0.535 against 0.541), so the gap
is not in them either.

Two measurements split what remains:

- **PP=1 scores 8.08%** on the same shapes (four cells, 4096/8192 tokens) before the
  calibration; the coefficients below close it to 2.87%. A traced PP=1 cell (8192 tokens,
  four microbatches) decomposes that gap completely: measured device time is 5.796 s against
  5.101 s composed, and

  | term | traced | composed | gap |
  |---|---|---|---|
  | gemm + logits | 3.863 s | 3.692 s | +0.17 |
  | elementwise/staging + gdn | 0.927 s | 0.436 s | **+0.49** |
  | attention | 0.490 s | 0.498 s | -0.01 |
  | tp collectives | 0.459 s | 0.452 s | +0.01 |
  | optimizer | 0.057 s | 0.024 s | +0.03 |

  The largest piece is the staging population, not a GEMM: the trace issues 2208 `direct_copy`
  kernels plus 1224 adds and 288 concatenations that the `tensor_plumbing` term prices from a
  per-launch count, and they cost 0.49 s more than it charges. The gated-delta-net core is its own table. Megatron's layer runs fla's chunked scan, not the
  vLLM fused scan the rollout `gdn` table measures, and pricing it from that table under-priced
  the core by about 30%. `gdn_scan` times the causal convolution, fla's chunked delta rule and
  the l2norm the layer applies, by kernel device time rather than the wall of the composite
  call: the dispatch idle between those launches is already one of the calibration's terms, so
  an event-bracketed call would charge it twice.

  **The scan's token axis is the rank's sequence shard.** Megatron never gathers the sequence
  for this layer, so under sequence parallelism the kernels see `tokens / tp`; pricing the full
  microbatch over-priced the core by about 2.6x and looked like a 4.6% step error. The query
  divides by the SP degree, and the traced 9B core then agrees with the table (0.123 s composed
  against 0.133 s traced).
- **PP=2 adds about 3 pp**, which is the pipeline's bubble being under-derived. The schedule gives
  1.40 s of makespan beyond the slowest stage's work; the measured step carries about 1.6 s.

Neither is a fitted correction yet: the GDN term needs a table of the kernel Megatron actually runs,
and the bubble needs the per-microbatch staging that the trace shows as unmatched copy/concatenate
kernels.

### One trace calibration prices what no table names

The residual above is a population of kernels the composition has no term for: staging copies,
fp32 gradient accumulation, concatenations, and fused regions a compiled graph emits. They are
real per-token work, and a kernel table cannot price them because the population depends on how
the framework stages its buffers. That is what the design called a one-time trace calibration,
and it is a measurement rather than a fit to end-to-end step times.

Produce one per (model, framework build) from any step trace:

```bash
python -m srl.profiler.adapters.megatron.calibrate \
    --trace outputs/profile/<model>/<campaign>/raw/megatron_bridge/<id>/trace_step2.json \
    --tokens 32768 --model $MODEL_PATH --evidence <campaign>-<id> \
    --out outputs/calibration/<model>_megatron_bridge.json
```

It sums the device time of every kernel that is neither a priced family (GEMM, attention,
collective, optimizer, elementwise, loss) nor one of FLA's gated-delta-net kernels, and divides
by the tokens the traced step processed. The GDN exclusion matters: that term is already priced
from a table, so counting its kernels here would charge them twice. Set
`training_cost.framework_calibration_path` and the graph spends the rate as one node per
microbatch on every stage; the in-code `tensor_plumbing` proxy is dropped, because it priced the
same population.

The calibration has four measured coefficients, all from two traces of the same step (an
ordinary stage and the last stage):

- the unnamed population per **layer** per million tokens, so one file serves any pipeline depth
  (`layers / pp` on a stage);
- the last stage's extra staging per layer per million tokens, which is the loss gather and its
  gradient scatter;
- the loss head's measured time over its `gemm`-table time (`logits_factor`);
- host dispatch idle **per million tokens**, measured as the traced step's wall minus the union
  of its kernel intervals. Kernel timestamps are GPU-side, so the profiler does not inflate that
  difference; the trace's own span is not used because the profiler does perturb host timing.
  The rate is per token rather than per layer: the 4B's PP=1 stage has twice the layers of a PP=2
  stage, and its rate is 2.91 s/Mtoken against 3.11 (the 9B is 2.85).

| Model | Cells | Uncalibrated | Calibrated |
|---|---|---|---|
| Qwen3.5-4B, tp2/pp2, bshd | 6 | 9.17% | **0.71%** (max 1.42%) |
| Qwen3.5-4B, tp2/pp1, bshd | 4 | 8.08% | **2.83%** (max 5.44%) |
| Qwen3.5-9B, tp2/pp2, bshd | 6 | 4.14% | **3.93%** (max 5.26%) |

**An earlier version of this table read 0.74% for the 4B, and that number was two errors
trading.** With a single per-token rate and no head correction, the staging term was over-priced
by the layer-count mismatch while the loss head - which the rank-3 trace shows running at 1.50x
its table - was under-priced. The two happened to cancel on the same cells. Normalizing the rate
per layer, pricing the head from the trace, and charging the measured dispatch idle gives the
honest table above.

The dispatch term closed the 4B PP=2 gap: its implied bubble was 1.17x the schedule's before
the term, and the traced step's kernel intervals cover 5.609 s of its 5.762 s wall (0.153 s of
idle) with a per-token rate that agrees across meshes (2.85-3.11 s/Mtoken). Pricing the GDN core
correctly then moved the 9B and the 4B PP=1 cells slightly over: their earlier fits had been
absorbing that under-price, the same cancellation pattern the 0.74% episode showed. What remains
on the 9B is the schedule's own bubble, now about 1.2x the measured idle at that mesh; that is
the next structural term, not a table error.

### The switches are priced, even where the scale is not

Holding the model and mesh fixed and moving one switch at a time on the 4B:

| switch | cells | MRE |
|---|---|---|
| full recompute, one sequence per microbatch (baseline) | 6 | 11.02% |
| no recompute | 2 | 13.26% |
| two sequences per microbatch (BSHD padding) | 2 | 10.65% |
| PP=1, no pipeline | 4 | 8.08% |

The no-recompute cells are the same absolute gap on a smaller step, so their percentage is
larger; the two-sequence cells exercise `count * max_tokens` and the batched attention pricing
and land where the equal-length single-sequence cells do. Neither switch introduces a new shape
of error, which is what pricing it means here: the residual population is not switch-specific.

**An earlier 4B campaign read 17.1%, and the difference was a faulty card, not the model.** Those
cells ran on a mesh that included GPU5, which measures up to 21% slower at 16k tokens, and the
traced rank 0 landed on it. Re-running the same six cells on verified-idle cards moved them to
11.02% with a flat residual. Check the mesh's cards before reading any composed accuracy number;
see {doc}`/reference/limitations`.

