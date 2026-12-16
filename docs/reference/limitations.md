# Limitations

What the code does not do today. Each item below was checked against the code, and the file or
symbol that decides it is named. Items that are accuracy figures live on {doc}`/reference/validation`.

---

## Scope

- SimRL models time and memory. It does not simulate correctness, rewards or learning dynamics.
- A training batch is whole prompt groups. `take_complete_groups` and every preset select complete
  groups, so a policy that trains on part of a group (TRL drops individual stale samples in the real
  system) is approximated by dropping the whole group.
- The rollout fleet is homogeneous unless an elastic multi-TP run opts into a slot catalogue.
  `Simulator` otherwise builds `rollout.n_instances` identical engines against one rollout cost
  model. `srl/simulator/elastic/` can pre-build every TP slot and reshape which serve, but the
  router still prices a hypothetical batch against one representative model, not a per-degree
  one.
- There is no network topology model. Collective cost comes from measured tables at the world
  sizes and node counts that were swept. Weight sync is a configured constant (see below).
- Only H20 hardware is described. `srl/cost/kernel/data/gpu_specs.yaml` holds one entry, and
  cross-hardware transfer of the kernel tables (SOL on the target GPU, utility from the measured
  one) is possible by construction but has never been validated.

## Dependencies and installation

**`psrl` is a hard dependency of the whole simulator.** `srl.simulator`, `srl.forecast`,
`srl.policy` and therefore `srl.cli.main` import `psrl.workers.ps.staleness` at import time,
whichever policy is selected. `srl/policy/__init__.py` imports `srl.policy.psrl`, so no policy
module can be imported without `psrl`, not even `srl.policy.base`.
`srl.diagnosis.cadence` imports `psrl` as well, but `srl/diagnosis/__init__.py` does not import
`cadence`, so importing `srl.diagnosis` does not need `psrl`. `psrl` is not listed in
`pyproject.toml`. Without it, importing `srl.simulator` raises `ModuleNotFoundError`.

**The C++ engine is a prebuilt binary for one interpreter.** `srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so`
is committed. The default `SIMRL_BACKEND=cpp` raises `ImportError` on another CPython version or
platform until the module is rebuilt from `srl/component/rollout/engine_cpp/` with CMake and
pybind11. Set `SIMRL_BACKEND=auto` to fall back to the Python engine instead, or `native` to use it
outright. `SIMRL_BACKEND` accepts `cpp`, `auto` and `native`. Any other value raises `ValueError`.

**Profiling needs the real stack.** `srl-profile` drives vLLM, Megatron-Bridge or torch and needs
GPUs. Simulation and `srl-regress` do not.

## Configuration

- `build_training_cost` in `srl/cli/main.py` builds `fixed`, `analytical`, `linear`, `hydraulis`,
  `fsdp`, `program` and `composed`. The {doc}`/training-program` estimator supports CP=1 and
  non-interleaved 1F1B with measured stage ownership and blocking adjacent-rank transfers.
  TP, DP and EP groups must be local to each stage. It requires a fixed peak memory value.
  It rejects missing stage coverage, unpaired transfers, asynchronous pipeline exchanges
  and virtual stages. The deployment must also work in the selected Megatron recipe.
  For context parallelism use `training_cost=composed`, `training_cost.schedule=1f1b`
  and DP=EP=1. The `fsdp` schedule
  selects the FSDP graph model.
- `recompute_cost.hidden_size`, `vocab_size` and `parameter_count` appear in `simulate.yaml` and are
  never read. The `training_forward` geometry comes from the training artifact or the checkpoint.
- Only the `policy` group is type-checked against its dataclass. A value of the wrong type in
  another group is not rejected at composition.

## Rollout cost models

- `ComposedRollout` handles tensor parallelism only. `pp`, `dp` and `cp` in `rollout_cost.parallelism`
  are not used by it, and `tensor_parallel` must equal the degree the `ModelOps` were sharded for.
- A mixed step (prefill and decode tokens together) is priced as context attention plus
  generation attention at the step's batch size, because only the two pure phases are measured. The
  assumption suits near-uniform batches. A chunked-prefill step that spreads one long chunk across a
  large decode batch understates the quadratic context term.
- Every rollout model prices the quadratic prefill term through one switch.
  `prefill_attention: mean_extent` uses the sum of squared extents and charges the cached prefix's
  causal triangle. `chunk_work`, the default, uses twice the causal chunk work, which equals that sum
  when nothing is cached. The fitted artifacts were regressed on prefix-free traces, so `chunk_work`
  is an identity on their training distribution and only changes steps whose prefix came from
  the cache. They have not been refitted on a corpus that contains prefix hits.
- For `ComposedRollout` the prefilling set is reduced to one uniform `(batch, length)` query,
  because the table is only measured there. Neither reduction can express a skewed length
  distribution: one long chunk beside many short ones is priced as a uniform batch carrying the
  same total work. Measuring a skewed mixed batch directly is not implemented.
- The model sums per-kernel latencies and has no per-step CPU scheduling or sampling overhead term.
- Overlap of communication with compute is not modelled. Each collective is timed in isolation.
- Tensor-parallel degrees above 2 have collective tables but no end-to-end baseline against a real
  server in the validation set.
- Collectives are priced by `(world_size, nodes)` slices. Cross-node tables score below the
  intra-node ones (see {doc}`/reference/validation`), because a flat-ring SOL describes a hierarchical
  collective poorly. Cross-node rows exist for NCCL only, since vLLM's custom all-reduce is disabled
  across nodes. NUMA placement inside a node is not represented.
- Hybrid attention models (softmax plus gated delta net layers) and routed mixture-of-experts models
  are priced for the `Qwen3_5Moe*` architectures. Gated-delta-net layers are priced from their
  device time in both phases, because inside a real forward the host-side marshaling those
  kernels also perform is overlapped with the step's own GPU work; timing the op in isolation
  instead records that host cost and overstates a hybrid prefill severalfold.
- The composed sum predicts an engine iteration's **GPU time**, not its wall clock. Measured on
  Qwen3.5-4B at TP=2, the engine's own iteration is about 6 ms longer than the sum of its
  kernels, from CPU scheduling plus the all-reduce's wait for the slower rank. That is a small
  share of a large prefill and the dominant term for a small one, and for decode it is the
  residual the model has always had. Elementwise and conv are also not summed: the engine fuses
  them, so charging each measured op separately would double count.
- A tensor-parallel collective reads the eager `vllm` table in every phase. `vllm_graph` holds
  captured-graph replay timings; reading it for decode measured 12.5% composed MRE against
  3.4% for the eager table, so it is measured but unused until a trace of a real decode step
  shows which collective kernels run inside the graph. A step also fuses an RMSNorm into one
  of the two reductions that neither table represents, and the large prefill messages are
  under-priced (12.0 ms charged against a measured 15.4 ms at an 8192-token prefill on
  Qwen3.5-4B TP=2).
- The closed-form decode fast path (`saturation_step_threshold`) is off by default because it
  trades accuracy for little end-to-end speed.
- The FlashInfer decode kernel compiles only some GQA group sizes (1, 2, 3, 4 and 8). A model whose
  query to KV head ratio is outside that set, such as 40 to 8 heads, gets a FlashInfer context table
  and no generation table. Tensor parallelism does not change the ratio. The vLLM backend is
  unaffected.

## Training cost models

- Pipeline schedules other than `1f1b` are not represented (the only values the payload accepts are
  `1f1b` and `fsdp`). Interleaved, zero-bubble and virtual pipeline schedules are not modelled.
- `ComposedTraining` raises `NotImplementedError` for `dp > 1` (`TrainingOps.dp_comm_queries`).
  Its validation set is `dp=1` only, so a data-parallel gradient collective term could be written
  but not scored.
- `ComposedTraining` under-predicts every record of its validation set (see {doc}`/reference/validation`), so it
  is missing at least one additive term. The two residual adds that Megatron fuses into
  `bias_dropout_add_fused_train` are not charged. A ragged microbatch plan is priced from a mean slot.
  The count of tensor-staging launches per layer is traced from one framework version and does not
  transfer to another, so it is a single named constant (`PLUMBING_LAUNCHES_PER_LAYER`).
- The fitted Megatron and FSDP models answer only for cells that were profiled. A discrete selector
  without a matching entry (an `optimizer`, `recompute`, dtype, `optimizer_offload` or
  `reshard_after_forward`, `sequence_parallel` that no candidate used) raises `KeyError`.
  Sequence parallelism is a discrete selector: a cell is one measurement of one degree, and the
  degree is never interpolated.
- A fitted feature range is a hard limit unless the feature is listed in `training_cost.extrapolate`.
  Extrapolation is recorded in the `train` stream and is as accurate as the form is linear in that
  feature. The latency form is linear in token count plus a quadratic term, so a stretched tail is
  understated if the sweep did not reach it.
- Data-parallel scaling is ideal. Both fitted models record `dp_communication: ignored` and
  `dp_latency: ideal-local-workload-scaling` in their artifacts, so a data-parallel degree that was
  not profiled divides the workload per rank and adds no gradient reduction cost. For FSDP the
  profiled mesh cell carries its own sharding communication.
- Activation recompute is a discrete selector (for example `full`, `none`). Selective, uniform and
  block-level granularities are not distinguished.
- Memory predictions are allocated peaks. Allocator fragmentation, CPU offload of optimizer state
  beyond the profiled `optimizer_offload` cell, and activation offload are not predicted.
- The kernel-composed FSDP graph is selectable (`training_cost.name: composed`,
  `schedule: fsdp`), but it has no pinned accuracy campaign comparable to the Qwen3-8B THD and
  Qwen3.5 BSHD pins the Megatron graph has. Treat its latency as unvalidated until one exists.
- The composed FSDP model's GEMM table keys the token count of a weight-gradient projection as a
  slice, so a microbatch whose token count was not swept raises `KernelCoverageError` unless
  `training_cost.interpolate_gemm_token_axis` is set. That fallback interpolates linearly between
  the nearest measured slices and was measured at 6.0% MRE (p90 19%, worst 83%) on the
  Qwen3.5-4B table; it is off by default because it is a model, not a measurement.
- `analytic_fsdp_memory` predicts allocated peak bytes for the packed THD layout with the
  fused loss and full recompute only. Its fused-`fla` term holds `FLA_PEAK_MLP_LAYERS = 12`
  per-block intermediates at the peak instead of one per layer; that count is a
  snapshot calibration (the two THD cells bracket it at -1.5% and +1.4%), not an
  architectural constant, so it needs re-probing for a different kernel version; the padded records have a different slope and intercept
  and the unfiltered HuggingFace loss scales with vocabulary x tokens, so both are refused
  rather than extrapolated. It is selected with the composed FSDP model, but it has no pinned
  measured campaign of its own, and it does not predict reserved bytes: `reserved/allocated` is size-dependent (1.88 at 16384 tokens against 1.50 at
  49152 across the measured cells), so one ratio cannot serve OOM decisions.
- The composed graph's GDN idle and offloaded-optimizer terms are **host** properties. They
  ship as the coefficients of the host they were measured on; another machine supplies its own
  through `training_cost.host_calibration_path`, and using the defaults elsewhere under- or
  over-predicts by the host ratio. A calibration file that omits the GDN implementation a run
  uses, or the offload coefficient, is refused rather than completed from the in-code values:
  blending two hosts' measurements is the error the file exists to prevent. Kernel and
  collective tables do transfer between nodes.
- A framework calibration records the tokens, layers, recompute mode, packing, TP and dtype its
  trace ran, and the 1f1b composed cost refuses one that does not match the requested schedule.
  A file written before those fields existed cannot be checked and is accepted with its
  evidence string as the only guard.
- The composed graph's GDN idle term is a calibration, not a prediction. It is measured on
  Qwen3.5-4B with this transformers version by sampling NVML against the sidecar's step starts:
  0.245 ms per eager recurrence chunk-pass and 3.5 ms per fused `fla` layer call. A different
  model family or framework version needs its own probe; the code cannot tell that its number
  is stale. The `fla` coefficient rests on one shape, and the padded layout's batch scaling is
  only partly captured, because the GDN table prices one row at a time while the real kernel
  vectorizes the batch: the padded eager set still spans -17% (one row) to +8% (four rows).
- The composed graph prices the kernel tables' device time plus the GDN idle. Host stalls
  outside the GDN loop, such as a slow Python dispatch in another module, are not represented;
  `FsdpGraphBuilder(fixed_plumbing_s=...)` accepts a per-step measured term for those.
- The composed graph's optimizer node prices the fused Adam table, while the FSDP launcher runs
  `torch.optim.AdamW`. The two kernels move different bytes per parameter and the measured
  occupancy differs; the term is small on large steps and visible at 512 tokens.
- `fsdp_inventory` divides its static state by the whole mesh, but HSDP shards by the shard group
  and replicates the shard: measured peaks at a fixed world size scale as 1/shard_size, not
  1/world_size. The fitted per-cell constant absorbs the difference inside the cells it was fit
  on, so the fitted model's predictions stand, but the `static_bytes` diagnostic understates an
  HSDP cell by its replicate degree and must not be read as a per-rank inventory.
- With `packing="thd"` the Ulysses profiler splits the rank's packed row by the sequence-parallel
  degree without realigning segment boundaries. The redistribution is exact when the packed token
  count divides into one segment per rank, which is the `n_seqs == sp` cells; for other counts the
  measured attention kernel runs over a different segmentation than the trainer's, so those
  attention figures are lower bounds.

## Profiling

- A candidate that dies before it writes its OOM marker file is classified `failed`, not `oom`, and
  contributes no lower bound to the memory fit. OOM is read from per-rank marker files and never from
  log text, so an out-of-memory condition that surfaces as another error, such as an NCCL
  allocation failure, is lost.
- `verify-shapes` supports `tensor_parallel=1` only, runs by hand, and compares against the
  HuggingFace module graph with a hard-coded fusion map. It cannot detect that the serving engine
  stopped fusing a projection.
- Each model family must be registered. An architecture with no family, and any mixture-of-experts or
  compressed-KV architecture the dense family does not cover, is refused with a message naming the
  missing kernel. See {doc}`/development/model-families`.
- Multi-node Megatron profiling needs a per-host launch with `--node-rank`. The tool does not start
  the other hosts.

## Simulation fidelity

- **Prefix reuse is derived from provenance.** Block identity is `(source_group_id, block_index)`
  for prompt-interior blocks and `(rid, block_index)` otherwise, because the simulator holds no
  token ids. Two different prompts that share leading full blocks hit in a real engine and miss
  here. The error is one-directional and never reports a hit that would not occur. A workload with
  a shared system prompt would amplify it.
- **No cross-instance cache reuse.** Each instance owns its block pool. A group's responses share
  prefix blocks only on the instance that holds them, so `rollout.router.enable_group_sticky`
  changes the hit rate.
- **A trace extracted from a PSRL run has fabricated grouping.** `extract_workload_trace` chunks
  completed requests into groups of `group_size` in request-id order, because the route trace does
  not record which prompt a response belonged to. The length distribution and group arity are exact.
  Which responses share a prompt is not, so a prefix hit rate measured on that trace is not
  meaningful.
- **`kv_blocks` is a placeholder unless sized.** Without `rollout.kv_cache_sizing.model_path`, the
  literal `100000` is the denominator of every reported `kv_cache_usage`. The `probe: true` path
  needs vLLM and a GPU the first time, and `probe: false` is only reliable for dense models because
  the engine's measured peak activation, non-torch memory and hybrid page alignment cannot be
  derived from `config.json`. A capacity does not transfer between TP degrees or GPU models.
- **Length prediction is an oracle.** `inventory_deadline` and the forecast modules require
  `policy=psrl` and use `oracle` or `noisy_oracle` lengths, which read the trace's `target_len`. No
  predictor that estimates lengths from prompts is built in. The strategy also requires the native
  or `auto` engine backend, because it reads Python request state the C++ engine does not carry.
- **Livelock detection is a guard.** The run returns `livelocked=True` after `rollout.livelock_rounds`
  idle rounds. A configuration that the guard ends early produces a result that is not comparable to a completed run.
- **SCG is a rate.** `SimResult.scg` divides tokens by simulated time, so two runs are comparable
  only if they consumed the same trajectories. Compare the printed `Consumed:` line first.

## Deferred

Not implemented, with the condition that would justify building each:

1. Topology-aware communication with explicit overlap.
2. The Ulysses GDN convolution-prefix exchange. The profiling wrapper redistributes full-attention
   layers and gathers logits, but linear-attention layers run on the local sequence slice without
   the cross-rank prefix exchange verl performs.
3. Per-sample, non-group-atomic training batches.
4. A second GPU type, to test hardware transfer.
5. Cross-model DistServe calibration of `C3` and `C4`.
6. Automatic GPU allocation between rollout and training that rejects unsupported cells instead of
   extrapolating.


## Composed Megatron on Qwen3.5 (BSHD)

- The gated-delta-net layer in this Megatron build refuses packed sequences, so Qwen3.5 cells
  are BSHD. `attention_training` measures both layouts; BSHD is a separate TE dispatch with its
  own batch axis, not a THD row reused as a proxy. Without the framework calibration the cells
  score 4.14% (9B) and 9.17% (4B); with it they score 3.93% and 0.71%. An earlier 4B campaign
  read 17.1% because its mesh included GPU5, which is up to 21% slower at 16k tokens.
- The composed calibration runner cannot run a Qwen3.5 cell with a middle pipeline stage
  (`pp > 2`). Bridge returns an empty batch there, and the VL text model needs `input_ids`
  for mRoPE. The separate `program` calibration adapter supplies the local microbatch on
  intermediate stages. The latter was tested on Qwen3.5-4B with four BSHD stages.
- The framework calibration is a per-(model, framework build) measurement from two traces of one
  step, not a table property: it must be re-derived when either changes, and the
  gated-delta-net kernels are excluded because the `gdn_scan` table prices them separately. The 4B PP=2
  cells are now within 2% after the dispatch-idle coefficient. The 9B over-predicts its longest
  cells by up to 4% because its schedule bubble already sat close to the real idle before the
  dispatch term was added.
- Megatron's gated-delta-net runs fla's chunked scan kernels, while the graph prices the rollout
  `gdn` table (vLLM's fused scan). On the traced 4B stage that is 0.17 s of kernels against
  0.09 s composed; the term is a few percent of a step.
- The composed Megatron graph prices TP, PP and CP only. `dp > 1` and `ep > 1` are refused
  rather than silently under-priced, because DP gradient reduction and expert dispatch are not
  modelled.
- MTP must be disabled for Qwen3.5 cells in this environment: the bridge shadows the embedding
  module while MTP is active, which breaks tied-embedding checkpoints, and RL does not train the
  MTP head anyway.
