# Parametric inference programs

A `workload.program.v4` artifact serves one compiled deployment. The GPU window starts at forward submission and ends
after logits. The program estimates rank completion times and charges their maximum once per synchronized step. The
scheduler supplies the work to execute. Chat formatting, tokenization, client-side waiting, sampling after logits,
arrival prediction and output length prediction are outside this window.

## Start with a deployment

Use the [compiled vLLM collection setup](compiled-inference.md) and set `SUBMISSION_PROBE` to the built library.
The examples assume a checkpoint, a submission
probe shared object and independent prompt files. Each calibration folder holds `prices.json`, a clean run, kernel
samples including the compiler partitions, and the submission and optional routing passes. Preserve the entire
calibration directory until the program is built. A complete program can be used without these directories.

```bash
estimate_graph() {
    python -m srl.cost.rollout.program "$@"
}

estimate_graph calibrate --checkpoint "$CHECKPOINT" --tp "$TP" \
    --dataset "$CALIBRATION" --count 32 --batch-size 4 --max-num-seqs 32 \
    --submission-probe "$SUBMISSION_PROBE" --out cal-4
estimate_graph build --calibration cal-4 --out program.json
```

Use the same `--max-num-batched-tokens` for `calibrate` and `collect` when the serving engine
has a per-step token limit. Leave it unset for the vLLM default. A single client batch can span
several prefill chunks, mixed steps and a shrinking decode tail. Price the scheduled rows at
each step, including partially processed prompts.

Pass multiple directories to `--calibration` to index different layouts of one deployment. The order breaks ties
when several panels contain the same layout. An observed client width can prefer a matching panel among compatible
candidates. Each step still needs its own layout, dispatch and complete set of prices. Every panel must agree on
the checkpoint, workers, rank mapping, precision, compiler, backend, expert coverage and submission lifecycle.

For a non-routed prefill or mixed step, the two probes can both stall on first use of a new
dispatch in a running process. Calibration may select a complete repeated launch sequence if
both first-use estimates exceed the independent clean measurement and every eligible repeat
from both probes is closer. This requires identical request layouts and the same physical
implementation. The artifact records the candidate durations and selected state. No launch
offsets are fitted to the test run.

JIT callbacks identify compilation but do not establish its uninstrumented latency. On the
first use of a prefill or mixed shape **after** startup, both probes can report JIT while even
their last launch on each rank falls outside that rank's entire clean calibration window.
In this case a repeated joint record is eligible only for the same feature vector and graph.
Both processes must provide at least two repeats, with no late compilation. Every repeat
must agree with the independent clean window on every rank to within 5%. This requires
at least three calibration rounds. The observed `submission` and the actual
`selected_submission` are both visible in the plan. Raw JIT observations are retained.
The explicit initial process, process startup and decode keep their original timing rules.

Optionally pass independent clean runs to `build --replays RUN_A RUN_B RUN_C`. The same request files can be used
in fresh calibration processes. Use disjoint prompts for evaluation. The fitter selects repeated FULL decode
samples with at least eight steps per run and prefers full cohorts over tails. Each dispatch needs an unambiguous
implementation and at least three independent processes. The fitter evaluates each process at its own KV geometry.
It leaves one process out at a time, fits a scale that balances the extreme relative errors on the others, and
tests it on the omitted process. Choose the lower worst absolute relative error across held-out processes.
Use the mean to break a tie. Insufficient data or a fixed critical path keeps the original panel.
Only exposed computations inside FULL replay with a known FX owner can change. Collectives, host
releases and logits stay fixed.
When extending a sealed program, startup prices, projections and duplicate runs leave replay prices
unchanged. Only dispatches with new replay evidence are reconsidered.

Inspect `body.measurements` and the panel's `replay_validation` for source IDs, decisions and held-out errors.
For an accepted adjustment, `replay` records the final fit on all qualifying runs. Its `support_ms` and
`minimax_relative` describe calibration medians. They cannot bound future request errors.

## Plan a real or simulated schedule

The preflight command consumes a JSON list of steps in scheduling order, without target prices or clocks. A
single-replica step contains ordered triples of computed tokens, prompt length and scheduled query length. For a
joint DP round supply `ranks` with a local layout, actual dispatch and `dummy` status for each rank. A prediction
with a supplied routing plan requires measured calibration support for the appropriate expert implementation.

```json
[
  {"layout":[[0,64,64]]},
  {"layout":[[64,64,1],[0,70,70]]},
  {"layout":[[65,64,1],[70,70,1],[0,64,64],[0,70,70]]}
]
```

Save an actual schedule as `steps.json`. These example lengths just illustrate how two separate arrivals change
the mixed step. Each entry can include `dispatch`, such as `["NONE",136]`, and `state_slots` or `logits_tokens`.
With the V2 runner's captured candidate list, the simulator matches the actual token count, request capacity and
uniform query condition in backend order. Without a candidate list only a unique observed choice is admissible.
LoRA-specific dispatch, speculation and other unsupported execution policies require their own validation.

```bash
estimate_graph plan --artifact program.json --steps steps.json --inspect --out plan.json
```

A `Complete` plan includes rank estimates in milliseconds, price sources, physical graph identities and the
cumulative GPU estimate. `--inspect` adds tensor-parallel local GEMMs, attention coordinates, state and region
dependencies and FX collective input bytes. The byte count is the tensor payload per participant. Physical runner
collectives outside FX, such as the logits gather, remain in the graph and its collective count. An
`Incomplete` plan has no cumulative time. Inspect `calibration.tasks` and `calibration.contexts`. A workload
score also keeps per-call coverage, per-step rank times and a diagnostic sum of covered work. Never use that
diagnostic sum as a full prediction.

### Estimate a nearby whole prefill

Strict pricing is the default. For exploratory runs with sparse length coverage, enable
`rollout_cost.allow_approximation=true` or pass `--allow-approximation` to `plan`, `predict`, `verify` or `run`.
This requires a parameterized program. Exact plans and validated interpolation take priority.

```bash
estimate_graph plan --artifact program.json --steps steps.json --allow-approximation --out approximate.json
```

If there is no six-point interval, the planner can reuse a complete physical plan from two nearby
uncached, unpadded prefills. Both must have the same request count, query-length direction and
`NONE` or `PIECEWISE` dispatch. For each prompt the larger length divided by the smaller length must
be at most 1.25 against **both** examples. The two captures must agree on dependencies, launch identities,
collectives and submission order. Each price needs a measured coordinate. A missing price, conflicting
projection probe or failed validation of a six-point interval still blocks the estimate. This option
does not synthesize expert routing, distributed replicas, mixed steps or replay plans.

The planner binds the requested FX shapes and collective payloads. It retains the nearest plan's
fixed grids and scales varying grids and their non-logits service times by the row ratio.

For a different active width, the opt-in path can also interpolate whole-operator service.
It requires two complete, non-routed prefills from one panel, one host launch binding and one
replica. The observations must bracket request count, total rows and causal attention work.
The ratio of larger to smaller must stay within 1.25 for all three quantities and the maximum
context length. The planner uses attention work for attention, request count for logits and
row count for other operators. It distributes each estimate over the nearer observation's
launches in their measured proportions. Missing prices or startup evidence still block a
total. The report marks this as approximate and recommends a price probe.

If the individual prompt lengths change in different directions, the same opt-in flag can
use three smaller and three larger total token counts. This requires whole, uncached,
unpadded prompts, one replica, one output per request, no routed experts, and a common
physical schedule. Request counts and dispatch modes must match. The 1.25 limit applies
to every pair of corresponding sorted lengths and to the total causal attention work.
Sorting is confined to this comparison. The scheduler and the FX binding retain their original
order. The six observations must pass the usual launch, projection and price checks.
Interpolation uses total rows as a proxy for the cost at the new length distribution.
`lowering.attention_pairs` and `lowering.support_pairs` expose the difference.

A backend may change its tile or fusion at the new length. Treat `method=approximate` as a
provisional estimate even when the plan is complete. The source dispatches appear in `lowering`.
The planner
deduplicates verification tasks under `recommendations`, separate from blocking tasks under `calibration`.
For admission checks, `recommendations.admissions` contains the corresponding independent arrival waves.
To verify a provisional dispatch, collect independent examples at that shape with `--only-dispatch`,
extend the program and rerun the plan with strict pricing. Never use the forecast request as a probe.

### Check alternative arrivals before collecting a target workload

For an ordered batch on one replica, supply token lengths after chat formatting. Each new prompt enters in
full. Every live request advances by one token on each subsequent round. The planner checks each distinct
prefix once, branching the submission history at every choice.

```bash
printf '%s\n' '{"prompt_tokens":[64,70,64,70]}' > arrivals.json
estimate_graph plan --artifact program.json --admissions arrivals.json --out coverage.json
```

With consecutive arrivals these four requests have eight possible partitions and fifteen distinct prefixes.
For example, `[1,3]` needs
one mixed dispatch. `[1,1,2]` needs two, with 71 and 136 query tokens respectively. Independent alternatives
have no cumulative time, even when `completion` is `Complete`.

An asynchronous engine can run decode between two arrivals. Set `"max_decode_gap":1` to check both
consecutive arrivals and up to one intervening decode round between any two waves. For these four requests
that covers 27 paths and 53 prefixes. The default gap limit is zero. For larger batches supply explicit
paths such as `"waves":[[1,3],[1,0,3],[1,1,2]]` instead of a gap limit. The default `max_prefixes` is 1024.
A zero inside a path releases no new requests on that round. In `[1,0,3]`, the first request has already
decoded once when the other three arrive. Both the preflight and the calibration scheduler accept this form.
Confirm the resulting layout after collection. The engine still owns token scheduling and cache allocation.
Use `--steps` for the actual path, decode tail, chunked prompts, early exits, reordering or joint DP rounds.

Read `calibration.admissions` for full calls that exercise unresolved contexts, prompt lengths, the required
generation depth and dispatches to sample. Use independent requests with those lengths for each call. After
adding measurements, repeat the same preflight. Powering up a fresh process for one wave cannot also measure
the startup of another wave. Each entry in `startups` supplies its own `waves` array. Save that array alone
as `cold-waves.json` and collect just the two submission passes for that entry.

```bash
estimate_graph calibrate --startup-only --checkpoint "$CHECKPOINT" --tp "$TP" \
    --dataset "$INDEPENDENT_INPUTS" --count 4 --batch-size 4 --max-num-seqs 32 \
    --submission-probe "$SUBMISSION_PROBE" --admission-plan cold-waves.json --out cold
estimate_graph extend --artifact program.json --startups cold --out cold-program.json
estimate_graph plan --artifact cold-program.json --admissions arrivals.json --out rechecked.json
```

The first layout must be covered by a single physical implementation with matching per-rank launches in
both passes. Only the missing startup regimes are added. Steady-state releases, compute costs, expert
profiles and communication prices stay unchanged. Recheck each intended `--engine-state`.

## Add independent measurements

The planner deduplicates projection tasks by deployment, rank, local M, N, K and dtype. A repeated missing task
increases its use count. If the plan contains projection work, run the following on the original devices in rank
order. The probe runs isolated linear operators with rotating input weights, measures CUDA events, and separately
records their physical launches. It does not load a model. The probe handles the supported dense linear layout on
one host. Fused or quantized operators need a compatible implementation probe.

```bash
estimate_graph probe --plan plan.json --out extra-gemm.json
estimate_graph extend --artifact program.json --projections extra-gemm.json --out extended.json
estimate_graph plan --artifact extended.json --steps steps.json --inspect --out checked.json
```

A changing physical slot inside an opaque `vllm::moe_forward` can be a hidden router projection. For a single
unambiguous hidden-state matrix, the binder derives M and K from the compiled rank interface and N from the
expert count in the independent routing profiles. The planner requests the target and the six supporting sizes,
deduplicated across layers. All six isolated probes must match the same logical slot uniquely, including launch
identity and grid, and each must be separately issued. Only then does the new slot use its measured launch and
duration (reported under `router_projection`). Ambiguous tensors, fused routers and conflicting expert axes
remain explicit implementation tasks. No routing decision from the forecast request is needed.

A new launch topology, collective implementation or submission regime can require a real model context. Use the
missing dispatches and independent input suggestions in `calibration.contexts`. For example, a wave list
`[[1,1,2],[1,1,2]]` asks the scheduler to admit two batches of independent requests, each with three arrival
waves. Match prompt lengths using the deployed chat template. Choose prompts that last through the desired step.
The scheduler still chooses cache placement, scheduling, fusion and replay. Recheck actual coverage after
collection. A null suggestion means that the simple wave model cannot reconstruct this schedule.

```bash
estimate_graph calibrate --checkpoint "$CHECKPOINT" --tp "$TP" \
    --dataset "$INDEPENDENT_INPUTS" --count 8 --batch-size 4 --max-num-seqs 32 \
    --submission-probe "$SUBMISSION_PROBE" --admission-plan waves.json \
    --only-dispatch NONE/mixed/136/4 --out extra-context
estimate_graph extend --artifact extended.json --calibration extra-context --out updated.json
```

This last command family demonstrates scoped measurement of a missing dispatch. To test parametric generation
of that same shape, **exclude** it from every calibration directory. Collect supporting sizes on both sides
instead. Never use the input being scored as a source of device activities, clocks or expert assignments.
The scoped path still starts vLLM for clean, initial submission, primed submission, kernel and optional route
passes. Only the designated physical shapes are sampled. A changed TP or compiler domain needs a separate build.

## Reusing a schedule across shapes

Each deployment stores at most one local order per rank and supported CUDA Graph mode in
`body.graphs[mode][rank]`. Only `NONE`, `PIECEWISE` and `FULL` are valid local modes. Calibration
need only cover the modes the backend uses. A mixed-replica dispatch can use `MULTIPLE` as a
price index. The loader links the existing local orders at collective ports once per observed
mode vector. Every participant must agree on the group and operation. A conflicting public
dependency for an existing rank and mode blocks publication and reports a dependency task.

Before reading device activities, `RankSemantics` declares the FX regions, KV reads, tensor and
state predecessors, collective sequence and expert ownership. The unit of ownership is a compiler
partition. Launch observations establish the stream and synchronization boundaries inside it.
The capture adapter uses backend metadata and device symbols to locate physical collectives and
fused pairs. Their public ports must agree with the compiler contract. The spelling of an
attention kernel cannot select a different operator family or erase its KV axes.
After folding private launches, the builder orders independent operators by dependency depth
and public stream. Splitting a kernel on one stream leaves the other streams' dependencies intact.

The inspection fields `graph` and `topology` identify the linked order. Reports key generated
prices by `price_row` so that widths sharing the order retain separate interpolation evidence.
Each implementation identifies its rank and mode. Before taking medians, calibration groups samples
by local padded size, request count and phase. Output projection and logits communication also
match the actual output row count on that rank. A partial prompt can produce zero rows.
Ordinary lookup and both replay evaluators check that every price in the selected group is
finite and nonnegative before interpolating over coordinates such as KV work, extent and grid.
Expert pricing selects the group before comparing route loads. With just one context sample for
a measured width, the estimate uses that sample throughout the context range.

A private serial group with ready time `t` finishes at `max(t + service, earliest)`. The service
sums all internal prices. The earliest completion uses ready inputs at zero and each original
release time. A second consumer, rank exit, different stream or replay boundary remains visible.
Launch positions are captured even when submission timing is disabled. In that case the estimate
uses device service only. A panel that enables submission timing still requires its clock samples.

The Python and C++ replay evaluators share the FULL order across widths. Preloading constructs the
native dependency plan. Binding a width only supplies prices, including dynamic attention columns.
The explicit packet DAG returned by `execution_graph()` supports diagnostics and runner integration.
Ordinary pricing evaluates the shared operator order directly. A missing shape interval increments
`missing_price_steps`. A missing mode or incompatible dependency increments `missing_graph_steps`.
Both leave the total unset.

Earlier price tables may pool distinct request counts or logits row counts into one median.
To rebuild tables that lack the output row coordinate,
use a copy of the original calibration directory with its `passes.json` manifest and recorded passes.
The following commands rebuild the price table and program without a new GPU capture.

```bash
estimate_graph calibrate --fit-only --out cal-4
estimate_graph build --calibration cal-4 --out program.json
```

Keep the original `routes` directory for expert workloads. Reuse the original build options
for projection probes, additional replay runs and startup samples. Republish the catalog with the
rebuilt program. A price-only artifact cannot recover missing observations.

Use the backend descriptors captured during calibration to select a dispatch.
An unmatched entry in a complete table selects `NONE`. Without such a table, the
program requires a unique observed decision. Replicated deployments need a joint
decision, including idle ranks. To inventory observed single-replica FULL decode
widths and plan additional probes, run

```bash
python -m srl.cost.rollout.program decode-coverage --artifact program.json --widths 64 80 96 128 --out widths.json
```

The inventory distinguishes active logits rows from padded forward rows. It lists
candidate probes for unknown widths and missing prices. Run a full
workload plan to verify the actual KV price surface, dispatch and startup coverage.
See {doc}`execution-catalog` for offline publication and CPU searches.

The planner validates request slots before caching a generated binding without request
IDs. It still checks the actual layout, dispatch, FX interfaces, implementation and price
support. During decode, KV growth can change the attention price without changing
the scheduled order. For an unseen prompt shape, the planner reuses the verified
alignment of its supporting observations and binds the target grids and payloads again.
Request count alone cannot select a template. A client batch that arrives in waves can
also contain a partial prefill, mixed steps and a short decode tail. Each needs coverage.
A shared schedule never supplies missing prices, dispatch or startup evidence.

For single-replica, non-routed FULL decode with one token and one output per
request, the active width can change within a padded replay bucket. At least
four measured widths in a single panel must bracket the target. Validation uses four consecutive
widths from the selected panel, with two on each side when available. The two interior
checks must pass, the dependencies and launch positions must agree, and the
captured launches must keep their grids. Only a verified row-linear runner
grid can resize. Only the two adjacent widths supply attention samples for a new width.
The remaining widths validate the interval. Attention still uses the current KV lengths. Each generated
binding can use the same repeated-replay evaluator as a directly observed step.

If a separately issued output projection changes kernel, its isolated launches
must match all supporting widths and the requested width must have a measured
price. A unique rank-local FX embedding matrix can suggest probe dimensions.
The probes must confirm the shape hypothesis against every supporting launch.
For a prefill GEMM or output projection, match the entire launch sequence,
including any preceding memset, and charge setup only once.
Ambiguous ownership, a new sequence or a missing price
produces a calibration task. This procedure does not capture a new CUDA Graph
and does not imply coverage for the corresponding prefill or mixed batch.

## Internal contracts

1. `ModelProgram` reads the FX graphs from the backend, the stitching graph and the compact physical interfaces
   of the partitions. It binds the runner token axis through integer shape expressions. Sharded weights already
   have local dimensions. `StepLayout` keeps request boundaries, padding, state slots and rank membership.
2. An observed layout selects a coherent measured implementation. For strict lowering of an unseen, unpadded NONE or PIECEWISE
   single-replica shape, the lowerer requires a common request mix, aligned variation in query lengths and at
   least three supporting sizes on each side. Auxiliary observations may resolve fused grids. The two nearest
   support points check the grid rule. Independent projection signatures constrain changing multi-launch bundles.
3. `verify_regions` checks partition coverage, tensor and state precedence, launch slots, collective members,
   terminal reachability and submission order. Every runner packet keeps its origin. FX collective payloads
   must match the participating ranks. Service time is reduced across the participating ranks of the same
   observation before pooling or interpolating. A two-stage fused packet retains its measured union.
4. Interpolation requires compatible physical bindings. Two interior checks reprice eligible slots using outer
   samples while keeping their measured graph and submission times. A relative change of 5% or more in a rank
   completion, with or without submission gates, requests additional calibration. This check covers local
   interpolation only. It cannot detect every change in an unseen compiler decision.
5. `BoundRolloutStep.execution_graph` builds the explicit DAG. Repeated unambiguous FULL decode may contract constant
   paths using max-plus arithmetic, retaining attention context and release times as inputs. Explicit routing,
   DP, ambiguous branches and unsupported price axes use the full evaluator. An unknown MoE route is estimated
   from the independent calibration distribution. Generated regions currently support this empirical case only.

## SimRL integration and verification

Choose `rollout_cost=program`, `rollout_cost.artifact_path=program.json`, and matching
`rollout_cost.parallelism.tp`. Set `rollout_cost.model_path` to check the deployment's checkpoint digest.
The CLI defaults to `SIMRL_BACKEND=cpp` for both `workload.program.v4` and `workload.prices.v4`.
Use `SIMRL_BACKEND=native` to run the Python reference. Both engines bind the same scheduled request rows
to the same physical graphs and price tables. C++ handles admission, KV allocation, undo and event batching.
It also evaluates the numeric plans for eligible repeated FULL decode steps. See
[the backend contracts](../pipeline/simulation/backends.md#cost-models-across-the-boundary).
It retains discrete decode iterations because context and dispatch may change at each step.
Each engine has its own submission history. Lookahead, rollback and missing prices leave the next
committed step's startup state intact.
Simulator checkpoints retain the calibration and submission history. Restoring a checkpoint rebuilds
the graph indexes and lookup caches in the new process without reading the original artifact file.
The simulator reports seconds. Its single-engine path expects one TP replica. Joint DP inputs go through the
distributed workload API. The training estimator is separate.

Use `predict` with a layout-only capture to produce an independent prediction. The required files are
`workload.json` and the call folders' `steps-rank*.json`, preserving step order. For multiple consecutive
captures from the same process, pass the prior `dispatch_history` to `score(..., prior_dispatches=...)`.
Freeze the prices, predictions and input digests before opening reference clock files for validation.

```bash
estimate_graph predict --artifact updated.json --capture holdout-layouts --out predictions.json
estimate_graph verify --artifact updated.json --capture clean-holdout --out comparison.json
python -m pytest -m "" -q tests/test_workload_program*.py tests/test_workload_cost.py \
    tests/test_workload_calibration.py tests/test_engine_cpp_scheduled.py tests/test_vllm_compiler_api.py
```

Both commands reject overlapping calibration prompts, staged arrivals, witness traces and instrumented target
runs for graph programs. Check each call's `predicted_gpu_ms` against `measured_gpu_ms`. A signed aggregate error
is the ratio of the two sums minus one. Evaluate prefill, mixed and decode separately and report coverage along
with the error. No universal accuracy guarantee follows from a complete graph.
