# Simulation

The simulator replays an asynchronous RL loop on a single global clock. Rollout engines
generate trajectories, a staleness policy decides what may be admitted and consumed, a
training step is priced by a cost model while rollout keeps running, and the new weights
are published at the end of the step. The run itself uses no GPU: every duration comes from a
cost model, and every scheduling decision is made by the same Python components that define the
system being studied. One optional step before the run does need one. Sizing the KV pool from a
real engine (`rollout.kv_cache_sizing.probe`, on by default once a model path is set) starts
vLLM on the GPUs the deployment would use, and caches the block count
({doc}`/pipeline/simulation/prefix-cache`).

This section covers how the clock and the event queue work
({doc}`/pipeline/simulation/how-it-works/index`), how GPUs are assigned to rollout and training
and how one hands pods to the other ({doc}`/pipeline/simulation/placement`), how a run is wired,
the per-system policy presets, routing, the KV cache, the guards that stop a cost model from
answering outside its fitted range, the two engine backends, and what a run writes.

## The loop

```{mermaid}
flowchart LR
    W[Workload groups] -->|stage| R[Router queue]
    R -->|policy.admit_quota| E[Engine instances]
    E -->|group complete| P{policy.on_group_complete}
    P -->|KEEP| B[ready groups]
    P -->|DROP| X[dropped]
    B -->|policy.on_batch_attempt| B
    B -->|policy.take_batch| T[Training step]
    T -->|deadline| U[Publish]
    U -->|policy.on_publish| C[Cancels]
    U -->|pause mode| A[Abort or continue in place]
    U -->|credits| W
```

One iteration of `Simulator.run` does the following.

1. **Stage.** `_stage` turns ingress credits into whole prompt groups and enqueues them in
   the router. Staging does not admit anything. The preset's `ingress_window_groups` limits
   how many groups may be staged before the first publish, and each publish releases more
   (step 6). The window and its optional lifetime cap are described in
   {doc}`/pipeline/simulation/policies`.
2. **Admit.** Router dispatch places a group's first response on an instance only if
   `policy.admit_quota(state)` covers a whole group. That placement commits the admission
   of the entire group (`on_admit`, ledger entry, `v_traj` stamped). Siblings may still
   wait in the router. Dispatch happens only at committed points, never inside a
   speculative event. The points that free room for waiting requests are a completion, a
   preemption and a weight publish, and a decode segment only uses KV blocks up, so nothing
   becomes placeable in the middle of one. {doc}`/pipeline/simulation/routing` lists every
   point where dispatch runs.
3. **Generate.** `_run_engine` advances every instance in global time order and collects
   finished responses. It returns as soon as a batch is worth taking, when a running
   training step reaches its deadline, or when the queue is empty because every participant
   is idle. How it orders the three kinds of participant that share its event queue is
   described in {doc}`/pipeline/simulation/how-it-works/index`. A group is released to the
   policy only when all of its responses are done (`on_group_complete` returns `KEEP` or
   `DROP`).
4. **Consume.** When `policy.can_sample` is open, `on_batch_attempt` runs live,
   immediately before the batch is actually taken, giving the policy one more chance to
   cancel (and backfill) a ready group the sampling pool itself tracks as stale -- the same
   event every real system's own L3 check ties itself to, rather than a sweep decoupled from
   consumption. If `take_batch` then returns `batch_size` complete groups, the step starts.
5. **Train.** The step lasts `train + sync + recompute` seconds. Rollout keeps generating
   until that deadline, then speculative events past the deadline are undone and all
   instances are aligned to it.
6. **Publish.** `train_version` advances, then `policy.on_publish` returns cancels for
   live groups the new version makes worthless, `rollout_version_after_train` picks the
   version the engines serve, and `policy.pause_mode` decides whether in-flight work is
   aborted and re-enqueued (KV lost, re-prefilled) or continues in place. If the served
   version changed, `sync_cost.weight_load_time` is charged. `job.batch_size` new ingress
   credits are granted and the next batch is staged.

The run ends after `job.n_versions` training steps, or earlier with
`SimResult.livelocked` set when nothing changes for more than `rollout.livelock_rounds`
rounds.

## Running one

```bash
srl policy=verl workload=normal rollout_cost=roofline training_cost=fixed \
    job.n_versions=20 job.batch_size=64 rollout.n_instances=4 output_dir=/tmp/run
```

`srl` is a Hydra application, so every key is an override. `srl --help` prints the config
groups and the resolved defaults, and `srl --cfg job` prints the composed config. The full
key list is in {doc}`/reference/configuration`. The example scripts under
`examples/simulate/` wrap the same entry point: `simulate.sh` is the general launcher and
`psrl_aligned.sh` transcribes one measured PSRL run.

### Config groups

| Group | Options | Defined in |
|---|---|---|
| `policy` | `psrl`, `areal`, `roll`, `slime`, `verl`, `verl_v1`, `skyrl`, `openrlhf`, `dressage`, `nemo_rl`, `trl`, `prime_rl` | typed presets in `srl/config/policies/`, defaults in `srl/config/defaults/policy/` |
| `rollout_cost` | `roofline` (default), `psrl`, `distserve`, `composed` | `srl/config/defaults/rollout_cost/` |
| `training_cost` | `fixed` (default), `linear`, `analytical`, `hydraulis`, `fsdp`, `composed`, `program` | `srl/config/defaults/training_cost/` |
| `workload` | `uniform` (default), `normal`, `lognormal`, `bimodal`, `powerlaw`, `dapo_trace` | `srl/config/defaults/workload/` |

`sync_cost` and `recompute_cost` are plain blocks in `simulate.yaml`, not groups. The
structured schema for everything lives in `srl/config/schema.py`.

The default policy is `psrl`. The cost models are documented in {doc}`/pipeline/cost-models/index`
and the workload sources in {doc}`/pipeline/workload/index`.

### Top-level blocks

| Block | Purpose |
|---|---|
| `job` | `n_versions`, `batch_size` (groups per step), `group_size` (null reads it from the workload), `max_prompt_length`, `max_output_length` |
| `rollout` | `n_instances`, `token_budget`, `kv_blocks` or `kv_cache_sizing`, `block_size`, `enable_prefix_caching`, `max_concurrency`, `max_inflight`, `admission_control`, `router`, `livelock_rounds` |
| `placement`, `lifecycle` | how much of rollout's GPU budget training also claims, and what each sleep and wake costs, see {doc}`/pipeline/simulation/placement` |
| `elastic` | whether a planner may move pods between tenants mid-run, see {doc}`/pipeline/simulation/placement` |
| `sync_cost`, `recompute_cost` | the two small cost models described below |
| `output_dir`, `telemetry.level`, `telemetry.exclude`, `log_level` | where and whether to write, see {doc}`/pipeline/simulation/outputs` |

## Things that most often surprise people

1. **`job.batch_size` counts prompt groups, not responses.** A step consumes
   `batch_size * group_size` responses, and a batch is always whole groups because GRPO
   scores a response against its own group. `group_size` comes from the workload. An
   explicit `job.group_size` that disagrees with the workload raises.
2. **The staleness bound is a property of the policy preset, not of `job`.** There is no
   `job.max_staleness`. Each preset exposes its own knob (`psrl.staleness`,
   `areal.max_head_offpolicyness`, `trl.max_staleness`, ...) with a different meaning, and
   some systems have no version bound at all. See {doc}`/pipeline/simulation/policies`.
3. **`psrl` must be importable.** `srl.simulator` and `srl.forecast` import
   `psrl.workers.ps.staleness`, so the separate `psrl` package has to be installed even
   when another policy is selected. The editable install must use strict mode:
   `pip install --no-deps -e <psrl> --config-settings editable_mode=strict`.
4. **Length caps clip the pair, not each axis.** The prompt is clipped to
   `max_prompt_length`. The output is clipped to
   `max_prompt_length + max_output_length - prompt_len`, so a short prompt buys extra
   output room. Training sees per-axis caps, so rollout can generate tokens that training
   never charges. See `clip_total_length` in `srl/simulator/config.py`.
5. **A training cost model refuses out-of-domain queries** instead of extrapolating. This is
   the most common first-run failure. The gate is the training models' alone: a fitted rollout
   model records its `feature_ranges` and never reads them back at prediction, so it
   extrapolates without saying so. See {doc}`/pipeline/simulation/domain-gates`.
6. **The C++ engine runs by default (`SIMRL_BACKEND=cpp`).** Some features only work on the
   Python engine. Those are marked `python_engine_only` and raise under `cpp` rather than
   silently switching. See {doc}`/pipeline/simulation/backends`.

## Sync and recompute costs

Two small cost models are added to every training step.

`sync_cost`, weight synchronisation to the rollout fleet
: `name: fixed` charges `sync_time` seconds, and only when the policy's
  `will_sync_after_train` is true. `name: bandwidth`
  exists in `build_sync_cost`, but the simulator calls it as
  `sync_time(0, n_instances, 0)`, so it divides by a zero bandwidth. Use `fixed`.
  `sync_cost.weight_load_time` is separate: the rollout-side pause charged at publish when
  the served weight version changed.

`recompute_cost`, the log-prob forward pass over the consumed batch
: `fixed` charges `time_per_token * tokens / dp`. `analytical` derives it from
  `model_params` and an achieved FLOP rate. `training_forward` prices it as the forward
  share of the fitted training step (2 of 6, 7 or 8 FLOPs per parameter-token depending on
  `training_cost.activation_recompute`, plus an unembedding correction) and reads the
  geometry from the training artifact, or from the checkpoint named by
  `rollout_cost.model_path` or `rollout.kv_cache_sizing.model_path` when the training model
  has no descriptor. `training_forward_fitted` instead reads the training artifact's measured
  `forward` component, a no-grad forward profiled with the same microbatches. It is the
  faithful choice when the backward's cost does not follow the 2:4 FLOP ratio, because it
  prices the forward from its own measurement instead of as a fixed share of the step. The
  default `fixed` with `time_per_token: 0.0` charges nothing.

## Environment variables

| Variable | Read in | Meaning |
|---|---|---|
| `SIMRL_BACKEND` | `srl/cli/main.py` | `cpp` (default), `auto`, `native`. See {doc}`/pipeline/simulation/backends` |

`telemetry.exclude=[instance,rollout_step]` drops telemetry streams at the source regardless of
`telemetry.level`, see {doc}`/pipeline/simulation/outputs`.

```{toctree}
:maxdepth: 2

how-it-works/index
placement
policies
routing
prefix-cache
domain-gates
backends
outputs
```
