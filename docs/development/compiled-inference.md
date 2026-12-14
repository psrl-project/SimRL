# Collecting vLLM graph evidence

Use this guide to collect independent passes for [parametric inference programs](parametric-inference.md).
The worker observes the FX partitions received by the compiler, resolves their tensor and state dependencies,
and records native CUDA Graph nodes and edges. Each step keeps its own dispatch mode, rank membership and
token layout. A multi-stream replay needs the driver DAG to establish which launches can overlap.

Capture uses private compiler hooks in vLLM 0.26.0. The pinned checkout at
`568afb3a13806beb53bb2e6bd518269357b237c0` reports `0.26.1.dev0+g568afb3a1.d20260818.precompiled`.
The collector checks the version and hook signatures before loading the model. Each worker checks
the FX partitions and codegen bindings before saving its inventory. For a new version, validate the
hooks and run a real capture before widening the supported range. Replaying existing artifacts
requires no vLLM installation.

The V2 worker records the start immediately after `eplb.prepare_forward` and the end immediately
after `model.compute_logits`. It preserves the pending batch across the separate sampling call
and rejects a missing logits boundary. On stock vLLM, nonempty iterations get call-local IDs
in scheduling order. Deployments that already assign batch IDs keep them.

Install SimRL in the vLLM profiling environment. Build the submission probe once against the CUDA and CUPTI
libraries available to the workers. The following command uses a CUDA installation with CUPTI
under `CUDA_HOME/include` and `CUDA_HOME/lib64`. Substitute the paths for your installation.

```bash
c++ -std=c++17 -O2 -fPIC -shared srl/profiler/adapters/vllm/submission_probe.cpp \
    -I"$CUDA_HOME/include" \
    -L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" -lcupti -o submission_probe.so
PROBE="$PWD/submission_probe.so"
```

## Complete inference workloads

The `python -m srl.cost.rollout.program` command accepts an ordered slice of a Parquet or JSONL dataset. A list of messages in the selected column goes through `LLM.chat`. A string goes through `LLM.generate`. Each call runs to its normal finish condition. The capture stores finish reasons, token counts and input digests. It records the scheduler's actual computed, prompt and query token counts, and the resolved CUDA graph mode and padded size on each TP worker. The CUDA event window starts at forward submission and ends after logits. The client wall clock surrounds the whole API call after engine startup.

### Independent calibration on one deployment

Use the same device set and ordering, checkpoint, compiler options and serving configuration for calibration and evaluation. Supply the CUPTI library built from `srl/profiler/adapters/vllm/submission_probe.cpp`. Use disjoint datasets and keep the target free of kernel, route and submission probes.

```bash
workload=(python -m srl.cost.rollout.program)
deployment=(--checkpoint "$MODEL" --tp "$TP" --batch-size 1 --max-model-len 12288 --max-num-seqs 4)
"${workload[@]}" calibrate "${deployment[@]}" --dataset "$CAL" --count 2 --max-tokens 384 \
    --submission-probe "$PROBE" --rounds 2 --kernel-runs 1 --out calibration
"${workload[@]}" collect "${deployment[@]}" --dataset "$HOLDOUT" --count 4 --out reference
"${workload[@]}" predict --artifact calibration/prices.json --capture reference \
    --engine-state fresh --submission-support --out prediction.json
"${workload[@]}" verify --artifact calibration/prices.json --capture reference \
    --engine-state fresh --submission-support --out verification.json
```

For chat data, pass identical `--chat-template-kwargs` JSON to calibration and collection when needed. Calibration uses greedy decoding to align independent route and kernel observations. Target generation uses its normal sampling policy. Greedy sampling alone does not prove that routes match. The estimator checks exact per-rank token digests, prompt identities and step geometry.

The driver starts distinct worker processes for the initial submission probe, another submission probe after the first process, uninstrumented timing, optional route observation and kernel collection. Each submission process repeats the ordered calibration calls after resetting the prefix cache. The reset retains process and compiler state. `--collect-only` ends after recording the passes. Complete pricing later with `calibrate --fit-only --out calibration`. The manifest checks the deployment, sampling configuration, inputs and probe roles. `coverage.json` records pricing coverage on the calibration trajectories for all three engine states. The driver rejects failed physical attribution or missing prices before publishing `prices.json`.

Use `--kernel-runs 2` to check independent physical implementations. A change of Triton tiling at the same named FX launch can share a structural identity. Exact block shapes, grid volumes and prices remain distinct. The contract retains the lane, execution slot, rank, operation, communication membership, parents, exits, submission bindings and expert transfers. The estimator prefers exact feature coordinates, then uses the most frequently sampled complete compatible graph. A tie uses the graph digest. The report gives the candidate and contract counts. Unresolved dense topology changes still prevent a complete estimate.

Choose the engine state before prediction. `initial` models the first calibration process with the cache as found. It does not clear caches or guarantee cold compilation. `fresh` models a new process after that initial run. `warm` assumes every requested dispatch was already exercised and requires an existing warmed capture for comparison. The `run` command always starts a new process. For direct API calls use one `SubmissionHistory` per engine lifetime. The simulator keeps its own history on each estimator instance.

The initial call, first occurrence of another dispatch and repeated dispatches use separate observations. Per-rank vLLM JIT callbacks subdivide these states in `body.submission.compilation` and `price_states`. They provide evidence only for the monitored backends. A callback gives no direct measure of time spent compiling. When both probes observed the same first dispatch without a JIT callback, the fresh estimate uses the complete rank sample whose scheduled window was closer to the independent uninstrumented calibration window. The two estimates and the selection are recorded under `body.submission.selection`. No times are scaled. A repeated step that triggers compilation is excluded from the steady samples. Paired calibration requires active monitoring on all ranks. Missing prefill or mixed states require independent coverage of that call order. Submission times never come from the target. The estimator does not infer target cache contents, JIT events or Triton launch dimensions from target timings.

For FULL decode, the automated fit intersects repeated, unsampled steps across the independent calibration processes. Each process contributes the median of the maximum rank GPU window at those common layouts. Given the fastest and slowest medians `a` and `b`, the anchor `2ab/(a+b)` balances their relative errors. A critical path solve puts one effective multiplier on compute nodes bound to a CUDA Graph launch at the median layout. The graph retains the individual quotes, dependencies, communication, host submissions, logits and context scaling. The factor is an empirical replay calibration, not a causal decomposition of process variability. It cannot identify which timing mode a future process will enter. `body.replay` records the sample counts, unadjusted and anchored costs, process medians and factor per implementation. Use `--no-replay-calibration` for the unadjusted comparison. No common sample leaves the raw prices unchanged.

### Individual capture passes

For example, set `CHECKPOINT` and `DATASET` to a local checkpoint and dataset visible to all workers, then use fresh output directories.

```bash
collect() {
    python -m srl.cost.rollout.program collect \
        --checkpoint "$CHECKPOINT" --dataset "$DATASET" --column prompt \
        --tp 2 --batch-size 4 --max-tokens 10240 "$@"
}
collect --start 0 --count 16 --sample-kernels --out kernels
collect --start 0 --count 16 --out clean
python -m srl.cost.rollout.program fit \
    --kernels kernels --clean clean --out prices.json
collect --start 16 --count 4 --out holdout
python -m srl.cost.rollout.program verify \
    --artifact prices.json --capture holdout --out results.json
```

Sparse kernel traces identify the actual compiler partitions and native launches in each sampled dispatch class. Prices retain rank, CUDA graph mode, owning partition, kernel implementation and communication group. Launch size and scheduled work are pricing coordinates. Attention includes causal token pairs and longest extent. Nearest samples in log-space provide prices between calibration points and at the edge of the sampled range. Two-shot reduction and normalization use their interval union. A shared collective waits for all participant inputs and is charged once. The rank windows follow the resulting critical paths.

### Routed experts

For a model with routed experts, run one independent routing pass on the same calibration prompts and input tokens as the kernel samples. Specify the same deployment on every collection, including `--ep` for expert placement across TP workers. Routing capture collects each layer's top-k, global expert histogram and local expert IDs outside the pricing run, including in FULL decode replay.

```bash
collect --start 0 --count 16 --sample-routes --out routes
python -m srl.cost.rollout.program fit \
    --kernels kernels --routes routes --clean clean --out moe-prices.json
python -m srl.cost.rollout.program predict \
    --artifact moe-prices.json --capture holdout --out prediction.json
```

Kernel, route and optional `--submissions` observations are independent passes. The estimator joins routing to physical work by deployment, prompt digest, step geometry and per-rank input tokens. The FX module identifies the layer for expert kernels and layer-owned communication. Each collective waits for its measured participant group. By default the predictor uses the calibrated empirical expert loads for the dispatch. An independent caller-supplied `--routing-plan` JSON can instead map call folder, batch ID, rank and layer to a record containing `counts`, `local`, `top_k` and `tokens`. Predict needs the scheduler steps and resolved modes. Verify additionally reads the rank-local CUDA events and client reference. The full-request collector also supports independently scheduled DP replicas sharing an expert group. Pass `--dp 2 --ep --tp 1` on every collection. The batch size is global. Inputs are distributed round-robin across replicas. Each replica runs its ordinary scheduler through completion. The external launcher drives one process per device; an early-finishing replica continues through vLLM's native dummy forward until the last request finishes.

For example, use disjoint dataset slices for the two `collect` groups below. Select a sampling policy, kernel coverage and optional independent submission calibration appropriate for the deployment.

```bash
dp_collect() {
    python -m srl.cost.rollout.program collect \
        --checkpoint "$CHECKPOINT" --dataset "$DATASET" --column prompt \
        --tp 1 --dp 2 --ep --batch-size 2 "$@"
}
dp_collect --start 0 --count 4 --sample-kernels --out dp-kernels
dp_collect --start 0 --count 4 --sample-routes --out dp-routes
dp_collect --start 0 --count 4 --out dp-clean
python -m srl.cost.rollout.program fit \
    --kernels dp-kernels --routes dp-routes --clean dp-clean --out dp-prices.json
dp_collect --start 4 --count 2 --out dp-holdout
python -m srl.cost.rollout.program verify \
    --artifact dp-prices.json --capture dp-holdout --out dp-report.json
```

Joint rounds use the common EP forward sequence and retain each local scheduler's batch ID, actual dispatch, token counts, layout and idle flag. All-to-All dispatch and combine carry participant ranks, expert-layer identity and the observed physical implementation. Per-source top-k histograms and expert placement yield logical source-to-owner assignment counts. Physical traffic in the allgather/reducescatter backend follows the backend's tensor layout. The simulator's `distributed_step` takes maps of rank to request layouts and rank to dispatch, including an empty layout and an actual dispatch on idle ranks. The calibration artifact includes the independently observed joint dispatch classes; missing classes appear in coverage.

The `rounds.joint` report adds the maximum rank-local GPU window per round. `rounds.replicas` reports intervals with active requests separately from idle participation. Prefill, mixed and decode classify the scheduled real tokens. A dummy forward ends after the model forward and has no logits. These rank-local CUDA events do not supply cross-device absolute wall-clock boundaries.

Check `covered` against `steps` in each dispatch, phase and replica group. If only some steps have prices,
`covered_gpu_ms` gives their subtotal and `predicted_gpu_ms` is null. A dispatch with no prices has no
predicted duration. Compute relative errors only for fully priced groups.

A different prompt or KV depth can reuse the same prices. For dense calibration without frozen submission offsets, to supply a physical topology first encountered in a new workload, collect a separate kernel sample run of the same input slice and pass its directory with `--witness`. Dispatch and kernel identities select the graph. Durations for the new graph still come from the frozen prices. The report lists missing graphs, implementations and covered steps. A partial workload has no predicted batch total.

The batch estimate adds a separately fitted amortized wall-clock remainder to the sum of predicted step windows. Calibration computes the remainder from full, unprofiled client calls and their rank-local CUDA events. The estimate is conditional on the observed scheduling trajectory. Output length, arrivals and the timing of an online HTTP service require separate inputs or models. The collector observes the vLLM V2 runner directly. The simulator loads the frozen artifact with `rollout_cost=program`. For per-rank use, call `distributed_step` with real layouts and the resolved `dispatch=[mode, padded_tokens]`. The compact simulator can infer dispatch for unambiguous scheduling classes previously observed in clean calibration.

For a new evaluation slice, the single `python -m srl.cost.rollout.program run` entry handles the clean reference, direct prediction and any necessary structural replay. It profiles only the missing dispatch classes during structural replay. Each collection runs in a fresh process. The default allows two structural passes, and the report retains any remaining gaps. The command below evaluates four requests.

```bash
python -m srl.cost.rollout.program run --artifact prices.json \
    --checkpoint "$CHECKPOINT" --dataset "$DATASET" --column prompt \
    --tp 2 --batch-size 4 --max-tokens 10240 --start 16 --count 4 --out evaluation
```

A missing operator quote can be calibrated on extra independent requests. Pass all kernel capture directories together to `workload fit --kernels kernels extra_kernels --clean clean --out expanded.json`. Prices distinguish physical execution slots within each FX partition, including slots which launch the same CUDA binary at the same grid size on different operands. The frozen artifact records every discarded sample and its failed attribution check. Use fresh input rows for the next blind verification.
