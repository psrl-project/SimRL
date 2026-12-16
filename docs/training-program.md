# Prospective Megatron training graphs

Use the program for decoder training with one stage or a non-interleaved Megatron 1F1B pipeline and CP=1. It supports tensor, data and expert groups, rectangular BSHD batches, single-row THD packs, gradient accumulation, explicit checkpoint regions and measured optimizer placement. The model, Megatron recipe, process groups, observed implementation and machine are part of the calibration. A CPU host with the SimRL dependencies can use the artifact without a checkpoint or GPUs.

## Input and measurement contract

Use the same deployment JSON that the Megatron `mixed_runtime` adapter accepts. Include `checkpoint`, the dataset-independent `recipe`, `seq_length`, `precision`, `gpu`, `optimizer`, `tp`, `dp`, `ep`, `pp`, `warmup`, `packing`, `alignment`, `padding_multiple`, `micro_batch_size`, `num_microbatches` and `recompute`. Use the deployed checkpoint policy and CPU placement fields when enabled. The world size is `tp * dp * pp`. The default is `pp=1`. EP groups stay within a stage. Do not multiply by EP again.

The batch file holds `pad` and `steps[step][data replica][microbatch][sample]`. Each sample supplies its unique `id`, token `ids` and a same-length supervision `mask`. The label shift removes one input token. The plan retains the unpadded lengths, physical attention lengths, total token rows, sample ownership and input histogram. It contains no predicted-step activations or measured durations. BSHD uses the padded maximum across replicas for that microbatch. THD aligns each packed sequence independently. Pass the actual replica ID for each rank using `plan --replicas` if TP is not contiguous. Preserve the actual collator layout for variable pack sizes.

Use separate examples for the warmup, structural captures, timing samples, independent structural witness and test workload. The optional compiler pass can reuse the structure examples. Make every shape and supported checkpoint region appear in the native captures. Cover multiple physical lengths to derive changing dimensions. The timing run must have the same deployment, hardware and runtime. For CPU offload, keep CPU threads and affinity stable across captures or price the changed host independently.

## First calibration

Run from the SimRL root in the configured environment. Use a new output directory. The example assumes a single host with preselected GPUs and matching input files. Set the process count from the actual deployment. Only run the last measurement command after freezing the prediction.

For CPU offload on a host with multiple NUMA nodes, use the same placement on every launch.
If the training deployment uses GPU locality and the installed launcher supports it, set
`binding=(--numa-binding node)` below. This selects CPUs near each worker's GPU. Check the actual
affinity and memory policy in each rank's `program-environment-*.json`. Keep `binding=()` when
the batch scheduler already provides the assignment or the target job uses unrestricted CPUs.

```bash
set -euo pipefail
program=srl.cost.training.megatron.program
adapter=srl.profiler.adapters.megatron.mixed_runtime
world=$(python -c 'import json; p=json.load(open("deployment.json")); print(p["tp"] * p["dp"] * p.get("pp", 1))')
binding=()
for part in warm structure times witness test; do
    python -m "$program" plan deployment.json "$part.json" -o "$part-plan.json"
done

capture_training() {
    local mode="$1" part="$2" output="$3"
    shift 3
    python -m torch.distributed.run --standalone "${binding[@]}" --nproc-per-node "$world" \
        -m "$adapter" --deployment deployment.json --mode "$mode" \
        --batches "$part.json" --layouts "$part-plan.json" \
        --warmup-batches warm.json --warmup-layouts warm-plan.json --output "$output" "$@"
}
capture_training program structure native
capture_training policy_windows times clean
capture_training program_compile structure compiler
capture_training program witness independent

python -m "$program" fit native clean --compiler compiler -o train.program.json.gz
python -m "$program" verify train.program.json.gz independent -o witness-check.json
python -m "$program" estimate train.program.json.gz test-plan.json -o prediction.json
python -m "$program" inspect train.program.json.gz test-plan.json --step 0 -o execution.json
sha256sum deployment.json test.json test-plan.json train.program.json.gz prediction.json > forecast.sha256
capture_training policy_measure test measured
sha256sum -c forecast.sha256
```

`program_compile` records compiler provenance for supported regions. Omit that command and the `--compiler` pair if unavailable. FX and AOTAutograd operations retain their inputs, writes and module owners. A native backward owner may be used when that region is differentiated outside AOTAutograd. Never use the compiler process for clean timing.

The structure captures partition the observed issuing intervals at module, gradient, collective, explicit wait and optimizer boundaries. Every consecutive interval has one owner. Unscoped work remains in phase envelopes. Only the primary tensor or gradient at a module boundary is recorded. A module interval can contain fused kernels and host submission gaps. This graph cannot certify individual GPU kernels or attribute every internal operation. Unknown or inconsistent launches, missing ranks, waits, activation replays, payloads, tensor bindings and price columns fail validation.

Clean records normalize the independent native profiles per schedule entry. Retain the vectors measured together, solve the path for each joint scenario and then average. Blocking collectives join their participants once. Nonblocking work has a submission, a zero-duration rendezvous and a priced wait tail. Optimizer shards retain copies, host updates, GPU work and their readiness dependencies. Each trial has coherent rank times. Across shapes the interpolation couples compatible scenarios by their quantile and retains the measured per-unit weights. An upper or lower model-wide correction is never inferred from a target observation.

## Pipeline stages and step timing

For TP=2, DP=1, PP=2 use four ranks. With contiguous TP lanes the default replica map
is `0 0 0 0`. Both stages must see the same examples in the same microbatch order.
The adapter reads the actual TP, DP, EP and PP groups, global layer indices, tied embeddings,
and first and last stage ownership from the initialized model. Uneven layer counts are supported
when the recipe exposes the partition. Each stage must own at least one decoder layer.
The calibration adapter consumes the same replica-local input on intermediate stages
to retain token IDs for positional encoders and the packed sequence boundaries.
These stages receive their hidden states over the pipeline and do not compute the loss.
The adapter uses variable sequence lengths by default for PP and sets the all-to-all token
dispatcher for that mode. Static transfers require full-length buffers. Changing the
dispatcher, placement, schedule, checkpoint policy or offload placement requires compatible evidence.

For four microbatches the two stages issue the following local computations.

```text
stage 0   F0 F1 B0 F2 B1 F3 B2 B3
stage 1   F0 B0 F1 B1 F2 B2 F3 B3
```

Each forward activation and each gradient has one matching peer. A duplex exchange can
carry two different microbatch IDs. The plan binds its tensor shapes after packing and
sequence sharding. The two endpoints must agree on the implementation, direction, dtype,
shape and byte count. The graph joins the two arrivals once. It uses the shorter concurrent
blocking interval as an estimate of shared service, including any transport handshake.
The graph schedules arrival skew explicitly. This approximation assumes a blocking
rendezvous and can include host launch overhead. A cross-stage gradient collective
similarly separates local intervals from the shared operation.

The price coordinate includes the physical pair and both microbatch IDs.
For an unchanged schedule every exchange uses its own position. For a
different accumulation count, forward sends align from the start and
gradient drains align from the end. Additional duplex calls repeat the final
scheduled duplex on that link, preserving the distance between the forward
and backward IDs. For example, with four calibrated microbatches on two
stages, F4/B3 uses the F3/B2 position with the actual F4 and B3 payloads.
The lookup never chooses a position based on which payloads have prices.

`coverage.link_methods` counts `exact` and `interpolated` at the original
position. Mapped calls report `reused` or `reused_interpolated`. Both length
anchors must belong to the selected position. A missing price reports
`absent` and blocks the total even when approximate compute pricing is enabled.

`inspect` reports arrivals and exposed waits for a selected joint scenario. The estimate
reports expected per-rank F/B time, link service, peer wait, drain and completion skew.
`pipeline.bubble_fraction` averages peer waits plus drain over ranks, relative to the
elapsed pipeline window. Gradient finalization can overlap drain. These diagnostics
are already reflected in the dependency schedule. Adding them to the step would count
time twice. The sums under `critical_s` each partition the total by a different attribute.
Phase maxima can originate on different ranks and need not sum to elapsed time.

## Reuse and missing coverage

A directory may contain several `*.program.json.gz` files from one deployment.
Keep at most one file per measured width and accumulation count. Prefer an exact
width. Interpolation requires compatible non-routed rectangular layouts on both
sides. Checkpoint policy, rank placement, transport and the signatures of the
observed launches must remain compatible.

A `ScheduleUnit` owns a local operator order with its dependencies and price
slots. A `ScheduleEntry` invokes one unit at a microbatch index. The
`ScheduleEvaluator` connects these invocations and pipeline exchanges. Two
microbatches provide the ordinary post-backward window and the separate
gradient finalization window. Four microbatches reuse the same forward and
backward units four times. Only the last backward pass leads to gradient
finalization. The optimizer runs once. A single-microbatch capture alone
cannot supply an unobserved accumulation window or duplex exchange.

Position is a price coordinate. With matching counts the lookup uses the
original joint trial for each position. When counts differ, the first forward
and last backward keep their boundary prices. Additional interior calls reuse
the last measured interior position, or the non-final position of a two-pass
calibration. Each price panel keeps the segment counts, extent limits and
interpolation anchors measured at that position. Width interpolation pairs
the same position and sequence length at both source widths. If no common
length exists, a call at that position requests calibration with its `micro`
coordinate. Even approximate pricing stays within that position and packing.
Pipeline exchanges share trial indices with the local work. Single-stage
runs cycle through the simultaneous rank samples for that shape with equal
frequency per cycle. The schedule still requires compatible tensor shapes,
exchanges and operator prices. Compare `coverage.calibrated_microbatches` with
`coverage.microbatches` to identify this reuse.

The `megatron.program.v2` format stores each unit once per program. Rebuild
older programs from the original independent native and timing records and
republish the training catalog. A changed operator sequence across invocations
fails validation during compilation.

`coverage.topology` identifies the unit inventory, ownership, policy, compiler
origins and transport contract. It excludes the target microbatch count and
bound dimensions. `coverage.schedule_id` includes the selected order and count.
With four stages, one data replica and a microbatch width of two, a global
batch change from 80 to 128 replaces 40 invocations of each phase with 64.
The same local units can serve both plans if all required exchanges and prices
are present. BSHD or THD geometry, payload shapes and observed activation
replays are checked separately for each workload.

The standard evaluator uses a clock per visible exit, including the last event
on each local stream. Every output takes the latest reachable input time plus
the corresponding internal path delay. Keep simultaneous rank samples together
through all exchanges and take the weighted mean after scheduling. Numeric
transfers are cached by unit and the complete ordered panel of prices.
`TrainingProgram.cache_info()` reports this cache separately from the plan and
result caches. The regular path does not expand the step. Request
`step.estimate(explain=True)`, `step.inspect()` or `step.reprice(...)` to build
the reference DAG on demand. Regrouping floating-point sums can change their
least significant bits. Compare clocks in seconds with an absolute tolerance.

See {doc}`development/execution-catalog` to publish training units for several
deployments and compare plans without loading the training framework.

The standalone estimate returns exit status 3 and a JSON report with `total_s=null` and deduplicated `requests` when any price is missing. Invalid input or inconsistent evidence is a validation error. An output path must be new. Work on the individual source artifact identified by the report when extending a directory.

| Missing evidence | Action |
| --- | --- |
| No shared length at a position (`no_common_length`) | Add an independent timing observation at the reported `micro` and a length already covered by the other source width. Refit that source and derive the requested width again. |
| Unseen packing at a position | Collect native and timing evidence for the reported segment counts at that `micro`. A boundary extension needs an existing price panel for the same position and packing. |
| Known operation, missing price | Run `probes PROGRAM REPORT -o manifest.json`, collect the matching samples and run `fill PROGRAM REPORT evidence.json -o repaired.program.json.gz`. |
| New length outside the supported region | Run a separate `policy_windows` calibration at the required boundaries, then `extend PROGRAM REPORT WINDOWS -o extended.program.json.gz`. This updates requested units only. Re-evaluate and verify the resulting shape rules with separate native samples. |
| Missing pipeline link price | Match the endpoints, `forward` and `backward` calibration IDs and both tensor descriptors in the `pipeline` request. Run independent `policy_windows` for that exchange, then use `extend`. Unequal duplex lengths require a matching pair. |
| Unobserved exchange (`unobserved_exchange`) | Calibrate a schedule long enough to contain this transfer. A timing supplement cannot introduce an exchange absent from the calibration schedule. |
| Different launch order, process group, kernel strategy or missing execution unit | Collect the missing structural and clean evidence. Keep incompatible programs in different deployment directories. |
| First-use cost | Collect a disjoint ordered timing panel with first visits and repeats. Run `visits PROGRAM WINDOWS -o cold.program.json.gz` and request `--track-visits`. This is optional. A single observed startup penalty can be noisy. |
| Optimizer copy or CPU update prices | Run a concurrent shard probe under the original host placement. A changed placement requires a matching deployment calibration. |

For synchronous all-reduce, all-gather-into-tensor and reduce-scatter-tensor holes, run the following without model weights on the deployment's devices.

```bash
python -m torch.distributed.run --standalone "${binding[@]}" --nproc-per-node "$world" \
    -m srl.profiler.adapters.megatron.program_probe \
    --manifest manifest.json --output evidence.json
```

Other operations require matching independently measured evidence. Dynamic expert exchanges and asynchronous waits require native workload context. A new checkpoint or strategy can require a new calibration. Expert work is estimated using the independent per-layer prior and optional input token histograms. Dispatch and return are directed matrices of expected token assignments. Timing for these collectives follows calibrated group anchors. Individual future routes and link contention are unknown.

### Estimate beyond a measured length

Strict estimates require coverage on every rank. For exploratory simulation set
`training_cost.allow_approximation=true`, or use `--allow-approximation` with `estimate` or `inspect`.
The program still checks the topology, tensor rules, required units and optimizer placement.
The option applies only to variable forward and backward units without expert routing. Missing
operator prices, new segment counts on any rank and missing first-use observations remain blocking.

```bash
python -m "$program" estimate train.program.json.gz test-plan.json --allow-approximation -o preliminary.json
python -m "$program" extend train.program.json.gz preliminary.json additional-windows -o extended.program.json.gz
python -m "$program" estimate extended.program.json.gz test-plan.json -o checked.json
```

For each unit, the program groups observations by the number of segments on each rank. It needs
at least two measured row counts in the matching group. Within twice the observed length range
and four times the squared-length range, it scales a complete joint observation using the measured
growth of each operation. The exponent is bounded between zero and one. Attention uses the sum
of squared segment lengths, other work uses rows and collectives use the rows of their participants.
The scheduler recomputes dependencies for each trial. These limits constrain how far the estimator
can extrapolate. They do not bound prediction error.

Inspect `coverage.approximations` for the affected microbatches and anchors. The top-level
`recommendations` contain the additional boundary requests. Supply independent `policy_windows`
observations for those requests as `additional-windows` above. Recheck coverage after extending.

### Refresh CPU optimizer prices

For serial AdamW offload with one CPU bucket per sub-optimizer, run the following before the prediction and
measurement. Use the training job's rank order, CPU allocation, memory policy, thread count and gradient dtype.
The probe constructs only optimizer shards. Keep all ranks in the same launch so the shared memory bandwidth
and simultaneous rank samples belong to one trial. The default observation count matches the joint trials
in the training program.

```bash
if (( world == 1 )); then
    output=rank-0.json
    inputs=("$output")
else
    output=optimizer-evidence
    inputs=()
    for ((r=0; r<world; ++r)); do inputs+=("$output/rank-$r.json"); done
fi
python -m torch.distributed.run --standalone "${binding[@]}" --nproc-per-node "$world" \
    -m srl.profiler.adapters.megatron.program_offload --program train.program.json.gz \
    --gradient-dtype float32 --output "$output"
python -m "$program" offload train.program.json.gz "${inputs[@]}" -o refreshed.program.json.gz
python -m "$program" estimate refreshed.program.json.gz test-plan.json -o refreshed-prediction.json
capture_training policy_measure test measured-offload --check-program refreshed.program.json.gz
```

The Linux capture binds the CPU model, affinity, thread count, NUMA CPU groups, allowed memory nodes, heap
policy, local worker count, GPU UUID and GPU NUMA node to the optimizer placement. The optional
`--check-program` checks the target process before measurement. The merge only changes D2H, CPU update and
H2D prices. GPU work and dependencies retain their native calibration. External optimizer supplements without
the host and joint trial evidence are rejected. Recollect the native and timing captures under the intended
placement, then rerun the shard probe if needed. Keep the native prices for overlapping or unsupported optimizers.
If any worker can migrate across NUMA nodes, the refresh warns about run to run variation. Matching masks
cannot control interference or page placement. For unrestricted jobs, repeat the independent launch in
separate processes and compare estimates before using a single table. A change to a bound deployment
requires the same change in the real job and a separate calibration.

When interpolating two rectangular widths, the program preserves both source cohorts and checks each
against its original trial count. The two widths must use compatible placements and gradient types.

### Check compiler specialization across widths

For a rectangular batch of one, AOTAutograd can specialize the leading dimension to a literal
`1`. A wider batch can carry that dimension through a leading scalar input, a saved value and a
backward `view`. The fitter keeps the original FX graphs and records a comparison signature for
this case. The width command checks the operation, arguments, tensor metadata and dependencies after
specialization. It keeps the wider graph for an intermediate width greater than one. A mutation,
another use of the scalar or missing evidence prevents this substitution. Both endpoints still need
matching native launches and compatible tensor rules.
If only one width has an optional compiler capture, the result retains native module ownership only.

For older artifacts with different FX graphs, repeat `fit` on the existing native, clean and compiler
captures to generate the signatures. Regenerate external optimizer probes for the new program identities.
Run `verify` with disjoint samples at the requested width before measuring the workload.

## Simulator and diagnostics

Select `training_cost=program` with `training_cost.artifact_path`, the actual `training_cost.parallelism.{tp,dp,ep,pp,cp}`, `training_cost.micro_batch_size`, `training_cost.activation_recompute` and, optionally, `training_cost.track_visits=true`. The length-only MoE path uses the prior. Shape history is isolated per simulation. Only accepted training steps update it. The memory model is fixed separately using `peak_memory_bytes`. Zero means unconfigured.

For length-only THD input, the planner aligns each sequence and packs whole sequences in input order.
`training_cost.micro_batch_size` caps the logical samples per pack. Setting
`training_cost.max_tokens_per_microbatch` replaces this cap with a row budget. The deployment's
`seq_length` always applies. Each pack must divide evenly across TP shards. The planner distributes
packs across DP replicas, splitting a pack at a sequence boundary when needed to fill a final round.
It derives the accumulation count from these rounds. The same units can be scheduled again.
A single sequence longer than the limit requires a longer-context deployment. The planner
never truncates it or inserts empty microbatches. Explicit physical collator layouts take precedence.
BSHD retains its rectangular width and padded maximum across replicas.

```python
from pathlib import Path
from srl.cost.training.megatron.program.library import TrainingLibrary
from srl.cost.training.megatron.program.record import read

plans = read(Path("test-plan.json"))
bank = TrainingLibrary.load("train.program.json.gz")
forecast = bank.evaluate(plans)
if not forecast["complete"]:
    raise ValueError(forecast["requests"])
model = bank.select(plans[0])
bound = model.lower(plans[0])
result = bound.estimate(explain=True)
details = bound.inspect(result["example"]["trial"])
slower = bound.reprice({"attention": 1.10})
```

The representative trial reproduces the timing of its own graph, while `total_s` integrates all scenarios. `critical_s` partitions the expected total by phase, stream or family. A checkpoint replay is a separate critical-path category but belongs to the measured backward phase. `arrivals` report the input readiness and exposed pre-service delay of a blocking collective. Do not sum participants' waiting times into a step. A fixed-graph duration experiment assumes unchanged launches and dependencies.

Compare each forward, backward and optimizer prediction against the slowest rank's accumulated CUDA phase measurements for the same step. Compare the full step against the largest synchronized rank callback wall time, including synchronization and CPU optimizer work. Warmups are excluded. These maxima need not occur on the same rank. Report the signed cumulative ratio, per-step absolute errors and any missing coverage separately. No rollout cost, queueing, data-loader startup or checkpoint loading enters the measured training window.
