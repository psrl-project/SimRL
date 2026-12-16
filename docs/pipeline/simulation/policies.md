# Staleness policies

A staleness policy is the part of an asynchronous RL system that decides what may be
admitted, what may be trained on, and what is thrown away when weights move on. The
simulator owns the clock, the queues and the group bookkeeping. A policy owns only its
counters and answers a fixed set of hooks. There is one typed preset per modelled system,
and each preset is a faithful, small reimplementation of that system's control logic.

This page first describes the contract between the simulator and a policy, then lists
every preset with what it sets, derived from `srl/config/policies/` and `srl/policy/`.

## From preset to policy

```{mermaid}
flowchart LR
    Y["policy=verl (Hydra group)"] --> P["preset_config -> VerlPolicyConfig"]
    P -->|build| S["VerlPolicy"]
    P -->|horizon| H["SimConfig.staleness_horizon"]
    P -->|ingress_window_groups| I["initial ingress credits"]
    O["rollout.max_inflight"] -->|build argument| S
```

`srl/cli/main.py` calls `preset_config(cfg.policy)`, which maps the composed Hydra node
onto the dataclass registered in `PRESETS` (`srl/config/policies/__init__.py`). The preset
then provides three things:

`build(max_inflight)`
: constructs the policy object and stamps `policy.name` with the preset name.
  `rollout.max_inflight` is the argument. Only some presets use it, see the table below.

`horizon`
: the version bound the system declares, or `None` for a system without one. It is copied
  to `SimConfig.staleness_horizon` and from there to `SimState.max_staleness` (0 when
  `None`), to the `StalenessReport.strict` check, and to the `<- policy.horizon` marker in
  the SCG table the CLI prints. Several policies read `st.max_staleness` as their bound, so
  the horizon is not only a label.

`ingress_window_groups(batch_size)`
: how many prompt groups the dataset may stage before the first publish. It is a flow
  limit on dataset ingress, not a staleness bound, and it is deliberately independent of
  the policy's admission quota so that the candidate set the router orders does not change
  with the policy.

  Two grants feed this window: a seed before the first publish, and a `batch_size`
  top-up at each later publish. With `job.ingress_lifetime_cap` off (the default), both
  are granted in full for the life of the run. Turning it on clamps both to a shared
  lifetime ceiling of `n_versions * batch_size`, so a late publish can receive less or
  nothing. Policies that replace dropped groups are unaffected either way, since their
  replacement credit backfills a group the ceiling already counted.

  `ingress_lifetime_cap` defaults off because no real system surveyed for this project
  manages admission against a lifetime budget. `psrl`, `areal`, `slime` and `dressage`
  run a continuous dispatcher that checks for a next step on its own. `verl_v1`, `roll`,
  `openrlhf`, legacy verl, `skyrl`, `nemo_rl`, `trl` and `prime_rl` submit a fixed batch
  every step for as long as their loop runs, with no pre-allocated total. Turn the flag
  on only for a policy whose real system is verified to manage a bounded lifetime budget
  this way. See `JobConfig.ingress_lifetime_cap` (`srl/config/schema.py`) for the
  measured effect of each setting.

There is no `job.max_staleness`. Change the bound through the preset's own field, for
example `policy.staleness=1` for `psrl`.

## The policy contract

`StalenessPolicy` (`srl/policy/base.py`) has two abstract methods, `admit_quota` and
`peek_batch`. Everything else has a do-nothing default.

| Hook | Called | Default |
|---|---|---|
| `admit_quota(st)` | when the router offers a group that is not yet admitted. Counted in responses. The simulator requires at least `group_size` | abstract |
| `on_admit(group, st)` | once per group, right after its first response is placed | no-op |
| `on_route(req, instance_id, st)` | after every placement, including re-placements | no-op |
| `on_group_complete(group, st)` | when the last response of a group finishes. `CompleteAction.KEEP` moves it to `ready_groups`, `DROP` discards the whole group | `KEEP` |
| `can_sample(st)` | before each batch request. `False` keeps generating | `True` |
| `on_batch_attempt(st)` | immediately before every `peek_batch`/`take_batch` call, but only applied (via `_apply_cancels`) when actually taking -- the engine loop's own stop-check peek runs read-only, since it can fire mid-event with another instance's event still uncommitted. Returns `Cancel` entries | `[]` |
| `peek_batch(st)` / `take_batch(st)` | peek is also used by the engine loop's stop check. Take consumes. A batch is `batch_size` whole groups | abstract / `peek_batch` |
| `on_batch_unavailable(st)` | each time no batch can be formed | no-op |
| `will_sync_after_train(st)` | when pricing a step. `False` skips `sync_time` | `True` |
| `on_publish(new_version, st)` | after `train_version` advances, before weights reach the engines. Returns `Cancel` entries | `[]` |
| `on_train_version_advance(v, st)` | after the cancels are applied | no-op |
| `rollout_version_after_train(st)` | picks the version the engines serve after publish | `st.train_version` |
| `pause_mode(st)` | `"abort"` or `"in_place"`, see below | `"abort"` |
| `on_interrupt(reqs, st)` | after an abort-mode publish re-enqueued the in-flight work | no-op |
| `on_discard(reqs, st)` | when committed requests are permanently removed | no-op |
| `replacement_groups_on_drop(groups, st)` | after a `DROP` from `on_group_complete`. Returns extra ingress credits | `0` |
| `check_invariants(st)` | after every training step | no-op |

`SimState` is the whole visible surface: time, `train_version`, `rollout_version`,
`batch_size` and `group_size`, `max_staleness`, `inflight`, `ready`, `ready_groups`,
`n_admitted`, `n_consumed`, `n_instances` and `groups`.

### The group ledger

The simulator keeps a `GroupLedger` (`srl/policy/ledger.py`) so a policy never scans
request lists. `SimState.groups` is a tuple of immutable `GroupView`s, one per live group:

| Field | Meaning |
|---|---|
| `group_id` | monotonic key, not the workload's own id |
| `admit_version` | rollout version stamped when the first response was placed. Never rewritten |
| `start_version` | earliest weight version among completed members, `admit_version` before any completes |
| `status` | `running`, `partial` (some members done) or `done` |
| `admit_time`, `complete_time` | `complete_time` is the latest member's completion once `done` |
| `members` | request ids in admission order |

The ledger is updated from committed completions only, so it never reflects a segment that
a speculative event may still undo. Groups leave the ledger when consumed or dropped.

### Publish hook, batch-attempt hook, and cancels

`on_publish` and `on_batch_attempt` both return `Cancel(group_id, action, reason=None)`
entries, applied identically through `_apply_cancels`, and together replace any notion of
"expiry": `on_publish` fires at the moment a training step publishes, for the runtime
(L2) cancels real systems trigger on a weight update; `on_batch_attempt` fires live,
immediately before the policy actually takes a training batch, for the sampling-pool (L3)
checks every real system in this study ties to the act of assembling a batch rather than to
a publish timer decoupled from consumption (`trl`, `verl_v1`'s `drop` strategy, and
`prime_rl`'s L3 half all use it this way; `dressage` uses it for its retroactive,
active-eviction resweep of the whole ready pool, alongside its own unrelated
completion-time check in `on_group_complete`). A policy with no separate L3 mechanism
simply leaves `on_batch_attempt` at its no-op default and does everything in `on_publish`.

| `CancelAction` | Effect |
|---|---|
| `DROP` | the group is discarded and no replacement is credited |
| `REPLACE` | the group is discarded and one fresh dataset group is credited |
| `RETRY_FROM_SCRATCH` | credited like `REPLACE`. The drop is logged with `retry: true` |

A cancelled group is always removed whole, siblings included, because a group that lost
one response can never be consumed. Drop reasons in `request.jsonl` are `l2_cancel` for a
cancel of a group still generating, `l3_stale` for a finished group (also the default for
`on_group_complete` drops), the cancel's own `reason` when set (`span_cap`), and
`queue_overflow` for verl.

### Pause mode

`pause_mode` belongs to the policy. After a publish that changed the served version:

`abort`
: every instance aborts all its requests. The requests keep their generated tokens but
  lose their KV, and the prefix-cache hash map is cleared. They return to the router, may
  land on a different instance, and re-prefill their whole context. `on_interrupt` fires.

`in_place`
: nothing is interrupted. Requests continue under the new weights with their KV retained.
  Their segment list records which version produced which tokens, so `v_min` and `v_max`
  differ for such requests.

If the served version did not change, nothing is paused either way.

## The rule library

`srl/policy/rules/` holds the reusable primitives, named after the three control layers.
L1 is admission, L2 is the runtime cancel at publish, L3 is sampling.

| Layer | Primitive | What it does | Used by |
|---|---|---|---|
| L1 | `ProgressQuota(ofp)` | `(ofp + train_version + 1) * batch_size - (accepted + running)` groups | areal, skyrl |
| L1 | `LegacyOverage(threshold, require_batches)` | bounded hand-off queue plus a sample-overage counter | verl |
| L2 | `CancelBelowVersion(horizon, action)` | cancel live groups with `admit_version < new_version - horizon` | nemo_rl, prime_rl |
| L2 | `VersionSpanCap(max_preempts, action)` | cancel groups whose members span more than `max_preempts + 1` distinct versions, counting the version being published | dressage |
| L3 | `FIFO` | oldest first by `(dispatch_time, group_id)` of the first member | areal, skyrl, openrlhf, dressage, trl, prime_rl, nemo_rl |
| L3 | `OffPolicySpan(threshold, strategy)` | `span = train_version - admit_version + 1`. `drop` replaces finished groups past the threshold at every batch-assembly attempt, `wait` blocks sampling while a running group has reached it | verl_v1 |
| L3 | `WarnOnly(threshold)` | counts taken groups past the threshold, never drops | skyrl |
| L3 | `VersionWindow(threshold, refill)` | at every batch-assembly attempt, finished groups with `new_version - admit_version > threshold` are cancelled, `REPLACE` when `refill` else `DROP` | trl, prime_rl |
| L3 | `DistinctVersionWindow(keep)` | keep the last `keep` distinct observed versions in arrival order. `keep <= 0` is off | dressage |

## Presets at a glance

Defaults are those of the dataclasses in `srl/config/policies/`. `B` is `job.batch_size`.

:::{figure} /_static/img/deck/policy-layers.png
:alt: One row per preset and one column per layer. L1 admission is an inventory slot, a progress quota, a step-clocked credit or a similar cap. L2 cancellation is none for most presets, a version span cap, or a cancel below a floor. L3 filtering is FIFO, an earliest ready buffer, a span drop or wait, a version window, or a sampler.
:width: 100%
:align: center

Every preset fills the same three layers: admission at L1, cancellation at publish at L2, and
sampling at L3. This is a summary of the shapes. The table below gives the exact bound and
defaults.
:::

| Preset | Version bound (`horizon`) | Initial ingress groups | Default pause | Honours `rollout.max_inflight` |
|---|---|---|---|---|
| `psrl` | `staleness` (2) | `(staleness + 1) * B` | abort | no |
| `areal` | `max_head_offpolicyness` (0) | `(2 * ofp + 1) * B` | abort | yes |
| `roll` | `ceil(async_generation_ratio)` (1) | `(ceil(ratio) + 2) * B` | abort | yes |
| `slime` | none | `2 * max(T, B) + B`, `T` = threshold groups | per `flush_cache_interval` | yes |
| `verl` | `ceil(staleness_threshold)` (2) | `(ceil(threshold) + 1) * B` | abort | yes |
| `verl_v1` | `max_off_policy_threshold` (8, or none) | `(max(h, ceil(warmup)) + 2) * B`, `h` = threshold or 1 | abort | no |
| `skyrl` | `max_staleness_steps` (4) | `(steps + 2) * B` | in place | yes |
| `openrlhf` | none | `(async_queue_size + 1) * B` | abort | yes |
| `dressage` | `keep_versions`, or none when 0 | `cap + 2 * B`, `cap` = `max_active_groups` or `B` | abort | yes |
| `nemo_rl` | by sampler: window, lookahead, or none | `max_buffered_rollouts + B` | abort | no |
| `trl` | `max_staleness` (4) | `cap + B`, `cap` = `max_inflight_tasks` or `max(max_staleness, 1) * B` | abort | no |
| `prime_rl` | `max_off_policy_steps` (8) | `min(max_inflight, max((lag + 1) * B, (steps + 2) * B))` | in place, fixed | no (own `max_inflight`) |
| `stacked` | `budget` (8) | `(2 * budget + 1) * B` | abort | yes |

Where `rollout.max_inflight` is honoured it caps concurrently generating prompt groups at
that value. Presets that ignore it have their own caps, listed below.

The **Initial ingress groups** column is the formula the preset declares. With
`job.ingress_lifetime_cap` set, the seed actually granted is that value clamped to
`n_versions * B`, the lifetime ceiling described under `ingress_window_groups` above --
a five-version run at `B = 4` can then never stage more than 20 groups whatever the
column says. With the (default) flag off, the formula's value is granted as-is.

## Per-system presets

Fields are given with their defaults. Every preset also has `name`, which must equal the
group name.

### `psrl`

`staleness: 2`, `proactive_filter: false`, `proactive_threshold: 0`.

Delegates all buffer logic to `psrl.workers.ps.staleness.StalenessInventory`, created
lazily with `num_entries = ready_num_entries = batch_size`, `staleness`, and
`rollout_n = group_size`. An inventory entry is one prompt group.

- **Reserve (`on_admit`).** Every response of the group reserves a slot with
  `max_bid = v_traj + staleness`, pessimistically in the highest buffer it could still fill.
- **Admission.** `admit_quota` is the number of empty entries up to buffer
  `rollout_version + staleness`, times `group_size`.
- **Occupy (`on_group_complete`).** `occupy_data_with_reserve` re-places the finished group
  in the earliest buffer with room, moving reserved entries across buffers to avoid false
  stuck states. A group with no inventory entry, or no buffer, is dropped.
- **Consume.** The batch is the entries of buffer `train_version` once its status is
  `READY` or `READY_WITH_CAPACITY` and `batch_size` of them are in `ready_groups`.
  `take_batch` deletes the buffer.
- **Stuck time.** `on_batch_unavailable` records when a buffer is `STUCK` and
  `take_batch` accumulates `stuck_time`. With `proactive_filter`, reserved entries of a
  stuck buffer are cleared when `0 < reserved <= proactive_threshold` (`filtered` counts
  them).
- **Interrupts keep reservations.** An aborted group keeps the reservation made from its
  original `v_traj`.
- `check_invariants` asserts every placement satisfies `buffer_id - generated_version <= staleness`.

`inventory_snapshot` exposes the inventory read-only. The `inventory_deadline` router
strategy needs it (see {doc}`/pipeline/simulation/routing`).

### `areal`

`max_head_offpolicyness: 0`.

A cumulative token bucket. `admit_quota = (ofp + train_version + 1) * B - (accepted +
running)` groups, with `ofp = st.max_staleness`. `running` increments at admission,
and at completion `running` falls and `accepted` rises. Selection is FIFO. Nothing is
dropped and nothing is cancelled, so the bucket bounds total unconsumed work but not the
age of any one sample. `check_invariants` asserts unconsumed responses never exceed
`(ofp + 1) * batch_size * group_size`.

### `roll`

`async_generation_ratio: 1.0`.

Only `ceil(ratio)` matters: the policy reads `st.max_staleness` as its window. The budget
starts at `window * B + B` groups (just `B` when the window is 0) and grows by `B` per
training step. Admission is `budget - (running + completed)` groups.

- Groups are bucketed in cohorts by admission version (`v_traj`).
- Consumption draws oldest cohort first from cohorts in `[train_version - window,
  train_version]`.
- At publish, every cohort with step `<= (new_version - 1) - window` is garbage-collected:
  its finished groups and its running groups are cancelled with `REPLACE`, and `gc_dropped`
  counts them. A late completion from a collected cohort is dropped.
- Dropped groups are replaced one for one.

### `slime`

`server_concurrency: 64`, `group_prefetch_factor: 1`, `flush_cache_interval: 1`.

No staleness parameter. Weights publish every training step. `admit_quota` returns one group
while fewer than `threshold` groups are still generating and fewer than `threshold` are
complete and waiting, with `threshold = max(1, server_concurrency * n_instances // group_size)
* group_prefetch_factor`. The running count comes from the ledger (`len(groups) -
len(ready_groups)`), so a group with some members finished still counts as active. The batch
is the first `B` ready groups in arrival order.

`pause_mode` follows `flush_cache_interval`: the first publication always aborts in-flight
generation, later ones abort when `(version - 1)` is a multiple of the interval, and a
nonpositive interval never aborts again. In place otherwise. An aborted flat sample keeps its
segments and is requeued, so its `v_min` survives the abort. Nothing is ever discarded.
`validate` refuses a configuration whose threshold is below one batch.

### `verl`

`staleness_threshold: 2.0`, `require_batches: 1`.

The threshold is a float sample-overage ratio, not a version count (the `horizon` is its
ceiling, used only for reporting and the ingress window). `LegacyOverage` derives
`max_required = int(B * require_batches * (threshold + 1))` and a hand-off queue of the same
length, in groups.

- **Admission.** 0 when the queue is full or `staleness_samples >= max_required`, else
  `max_required - staleness_samples` groups. `staleness_samples` increments at admission and
  is reset at every publish to the in-flight groups plus the queue length.
- **Completion.** A finished group enters the queue. If the queue is full the new group is
  dropped with reason `queue_overflow`.
- **Consumption.** FIFO from the queue. The step starts once the queue holds
  `B * require_batches` groups and consumes exactly that many.

### `verl_v1`

`num_warmup_batches: 1.0`, `max_off_policy_threshold: 8` (`null` disables L3),
`max_off_policy_strategy: drop`, `pause_mode: abort`.

Admission is a step-clocked feed and is not staleness-gated: `floor(warmup * B) + B` groups
are credited once at startup -- the warmup prefetch plus round 1's own normal per-round
share, granted up front because `on_train_version_advance` only fires after a round
finishes, too late to cover round 1 itself -- and `B` more at every later version advance.
The only staleness-aware control is `OffPolicySpan`, keyed on `admit_version`, checked live
in `on_batch_attempt` immediately before every batch-assembly attempt: real verl's `drop`
strategy re-checks a group's span inside the same loop that assembles the training batch,
not on a publish timer decoupled from consumption, and `VerlV1Policy.on_publish` no longer
exists. With `drop`, finished groups whose span exceeds the threshold are `REPLACE`d there;
running groups are never cancelled. With `wait`, `can_sample` stays false while any
unfinished group has span `>= threshold`, and nothing is evicted. Selection takes the oldest
admission versions first.

### `skyrl`

`max_staleness_steps: 4`, `pause_mode: in_place`.

Admission uses the same bucket as AReaL with `ofp = max_staleness_steps`. Selection is
FIFO. The threshold is warn-only: `take_batch` adds the number of taken groups with
`train_version - admit_version > threshold` to `staleness_violations`, and drops nothing.

### `openrlhf`

`async_queue_size: 1`, `partial_rollout_enable: false`, `pause_mode: abort`.

A generation permit pool. Each permit is one `B`-group lump, admitted only in full.
Admission is 0 while `async_queue_size` lumps are outstanding, else the remainder of the
current lump. `partial_rollout_enable` selects when a permit is released: at `take_batch`
(the next lump can generate while this one trains), or after the publish that follows
(admission stays closed for the whole training step, so nothing is in flight at a sync).
The pause mode is independent of that switch and stays `abort`: partial rollout keeps the
accumulated tokens across a publish, but the backend's default cache reset still preempts
them, so the prefix is prefilled again. The constructor rejects `async_queue_size > 1`
without `partial_rollout_enable`, because the weight-broadcast lock that would prevent
overlap is not modelled. Selection is FIFO.

### `dressage`

`keep_versions: 0`, `max_active_groups: null`, `output_queue_size: 1000`,
`max_partial_rollout_preempts: null`, `pause_mode: abort`.

- **L1.** Admit up to `max_active_groups` (default `B`) concurrently active groups, and
  nothing while `len(ready_groups)` has reached 80% of `output_queue_size`.
- **L2.** `VersionSpanCap` with `RETRY_FROM_SCRATCH`: at publish, a group with in-flight
  members that span more than `max_partial_rollout_preempts + 1` distinct versions
  (counting the one being published) is cancelled with reason `span_cap`. `null` disables it.
- **L3.** `DistinctVersionWindow(keep_versions)` keyed on each group's last token version
  (`v_max`): when a group completes, its version joins an arrival-ordered list and the group
  is dropped if its version is no longer among the last `keep_versions` distinct ones.
  `gc_dropped` counts these. Dropped groups are replaced one for one. `0` disables the
  window and also makes `horizon` `None`.

### `nemo_rl`

`sampler: in_order` (`windowed`, `weight_fifo`, `ready_first`), `max_staleness_versions: 1`,
`max_lookahead_versions: 1`, `sample_freshest_first: false`, `max_inflight_prompts: 32`,
`max_buffered_rollouts: 64`, `pause_mode: abort`.

All samplers share one admission gate: fewer than `max_inflight_prompts` active groups,
fewer than `max_buffered_rollouts` admitted-unconsumed groups, and
`dispatch_index < train_version + window`, where the window is `max_lookahead_versions` for
`in_order` and `max_staleness_versions` otherwise. The dispatch index advances by one for
every `B` groups admitted. They differ in selection:

| Sampler | Eligible groups | Order | Cancels at publish |
|---|---|---|---|
| `in_order` | stamped for exactly `train_version` at admission | completion order | none |
| `ready_first` | all | FIFO by dispatch time | none |
| `weight_fifo` | `admit_version == min(in_window)`, the oldest version still inside the window, counting groups yet to finish | waits while that version has not filled a batch | `CancelBelowVersion(window, DROP)` on finished groups only. Running groups are left alone |
| `windowed` | same window | oldest, or newest with `sample_freshest_first` | `CancelBelowVersion(window, DROP)` on running and finished groups |

`horizon` is the staleness window for `windowed` and `weight_fifo`, the lookahead for
`in_order`, and none for `ready_first`.

### `trl`

`max_staleness: 4`, `max_inflight_tasks: -1`, `pause_mode: abort`.

`max_inflight_tasks` (`-1` resolves to `max(max_staleness, 1) * B` when the first quota is
asked) bounds concurrent generation, not buffer residency: `on_group_complete` always
returns `KEEP` and only frees the generation slot (`self._buffered -= 1`) the instant a task
finishes generating, whatever its eventual staleness verdict, so new work is admitted
without waiting on the training side to consume this one. Buffered, completed groups then
drain FIFO. `VersionWindow(max_staleness, refill=True)` is checked live, in
`on_batch_attempt` immediately before every batch-assembly attempt, replacing finished
groups with `new_version - admit_version > max_staleness` -- matching real TRL's
`RolloutQueueDataset`, which checks the live model version the instant the trainer reads a
sample, not on a periodic sweep decoupled from consumption; `TRLPolicy.on_publish` no longer
exists. Real TRL drops single samples after groups are disaggregated. The simulator keeps
groups atomic, so the whole group is dropped.

### `prime_rl`

`max_off_policy_steps: 8`, `max_inflight: 1024`, `min_inflight: 1`,
`initial_inflight: null`, `target_lag: 1`, `action: replace`.

Admission has two independent gates, neither keyed on the staleness window itself: a
dispatch-lag check, `_ship_index - train_version <= target_lag` (`_ship_index` counts
batches actually cut and shipped to training, advanced in `take_batch` at the same point
real prime-rl increments `progress.step` in `finalize_train_batch`; a group completing, or
being dropped as stale, does not advance it), and a ramping inflight cap. The cap does not
snap to `max_inflight` immediately. `max_inflight`, `min_inflight` and `initial_inflight`
are episode counts, matching real prime-rl's `ConcurrencyConfig`. The cap starts at
`initial_inflight` when configured, otherwise at the first admission it bootstraps from
`SimState.kv_capacity_tokens / SimState.max_model_len`. The policy floors that episode
bound to whole groups, since the simulator admits groups atomically. It then grows
multiplicatively on every group completion, by at most `TURNOVER_GROWTH_MAX = 1.2` per full
pool turnover, until it reaches the `max_inflight` ceiling -- matching real prime-rl's
`ConcurrencyController`. Setting `min_inflight = max_inflight` recovers the old flat-cap
behaviour. The cap (and the ramp) bound concurrent generation, not buffer residency: a slot
frees the instant a group finishes generating, whatever its eventual staleness verdict, via
`on_group_complete` (always `KEEP`).

The staleness window itself is enforced by two genuinely separate mechanisms, both keyed on
`_ship_index` rather than on the published `train_version`, and now disjoint -- there is no
merge or overlap handling between them:

- **L2**, `CancelBelowVersion(max_off_policy_steps, action)`, runs in `on_publish` over live
  (still-generating) groups, cancelling those too far behind the current ship index with the
  configured `action` (`replace`, `drop` or `retry_from_scratch`).
- **L3**, `VersionWindow(max_off_policy_steps, refill=True)`, runs live in `on_batch_attempt`
  immediately before every batch-assembly attempt, over the finished, ready pool.

`action` defaults to `replace`, not `drop`: L3's own sweep already backfills every group it
expires, and matching the runtime cancel to that means a cancelled straggler is replaced
rather than permanently shrinking the dataset pool relative to L3's own
replacement behaviour. Generation is never interrupted by a publish except for these cancels,
so the pause mode is always `in_place`. `gc_dropped` counts both sweeps' cancels.

## The stacked ablation preset

`stacked` is not a port of any system. It exists to isolate the upper two control layers
on one admission implementation: L1 is AReaL's `ProgressQuota` plus `FIFO` selection, L3 is
verl v1's `OffPolicySpan(threshold=budget + 1, strategy="drop")` at batch assembly, and L2
cancels still-generating groups whose admission is more than `budget` versions behind at
each publish. L2 deliberately leaves finished groups to L3, so both layers stay active at
the same budget. `l2` and `l3` switch the upper layers independently; with both off the
policy is byte-for-byte AReaL's admission behaviour.

## Writing a policy

1. Subclass `StalenessPolicy` in `srl/policy/<name>.py`, implement `admit_quota` and
   `peek_batch`, and override only the hooks you need. Counters that change when a group is
   admitted, consumed, completed or cancelled have to be updated in the matching hook.
2. Register the class in `POLICY_REGISTRY` (`srl/policy/registry.py`).
3. Add a preset dataclass in `srl/config/policies/<name>.py` with `name`, its fields,
   `build(max_inflight)`, the `horizon` property, and `ingress_window_groups(batch_size)`,
   and add it to `PRESETS`. Registration with Hydra's ConfigStore follows from `PRESETS`.
   Use plain `str` for choice fields: structured configs reject `Literal`.
4. Add `srl/config/defaults/policy/<name>.yaml` documenting the defaults.
5. Test the contract the way `tests/` does for the existing presets, including
   `check_invariants`.

See {doc}`/development/index` for the surrounding workflow, and {doc}`/pipeline/simulation/outputs` for the
staleness report a policy's run produces.
