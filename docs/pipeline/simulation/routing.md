# Routing

The simulator does not place work directly on engines. Dataset groups are **staged in the
router**, and a request is placed on an instance only when a routing strategy picks one and
the engine accepts it. A group becomes admitted, in the policy's sense, at the moment its
first response is placed. Queue dwell therefore consumes no policy inventory and does not
fix the trajectory version early, and router queue depth is a real signal rather than a
constant zero.

## The path of a request

```{mermaid}
flowchart TD
    S["_stage: credits become whole groups"] --> Q["RouterQueue: one heap per v_traj"]
    Q -->|"oldest version first"| N["next request: pick_queued, rank_queued or heap head"]
    N --> A{"group admitted?"}
    A -->|no| K{"policy.admit_quota >= group_size"}
    K -->|no| STOP["dispatch stops, request stays staged"]
    K -->|yes| G
    A -->|yes| G["AdmissionGate filters instances"]
    G --> NC["strategy.narrow_candidates"]
    NC --> ST["sticky pin (soft)"]
    ST --> SEL["strategy.select_context or select"]
    SEL --> ADD{"instance.add_request"}
    ADD -->|refused| STAY["stays queued"]
    ADD -->|placed| COMMIT["first member: on_admit, ledger, v_traj. Every member: on_route"]
```

Three components are kept separate on purpose.

- `RouterQueue` (`router/request_queue.py`) orders what is waiting.
- A `RoutingStrategy` (`router/strategy.py`, `router/strategies/`) picks among instances.
- `Router` (`router/router.py`) owns the queue, applies the `AdmissionGate`, and runs
  dispatch.

The staleness policy gates the **first** placement of a group: `_can_place_from_router`
admits it only if `policy.admit_quota(state) >= group_size`, and a successful placement
admits the entire group atomically. Its siblings may stay in the router, but they bypass
the quota because the group already owns its slot. The engine's `add_request` stays the
authority on whether a request actually fits: it raises if the request could never fit even
on an empty instance, and returns `False` when a configured limit refuses it.

## Queue order

Each weight version owns one min-heap, and dispatch tries versions oldest first. The version
key is `v_traj`, the rollout version stamped at staging. Unadmitted staged groups are
re-layered to the new rollout version at every publish that changed it. Admitted work keeps
its history. Inside a version, `rollout.router.sort_key` orders requests:

| `sort_key` | Order |
|---|---|
| `small_id` (default) | arrival, by request id |
| `short_length` | shorter prompt first |
| `long_length` | longer prompt first |

The length keys use `prompt_len`, not the current context, so a request that came back
after an abort does not move further back each time it returns. `small_id` is the default
because a length key makes placement depend on how much of the dataset is staged.

## Picking a strategy

```bash
srl rollout.n_instances=4 rollout.router.strategy=kv_cache_aware
srl rollout.n_instances=4 rollout.router.strategy=length_aware \
    +rollout.router.strategy_args.order=spt
```

`strategy_args` starts empty, so keys are added with `+`.

| `strategy` | Rule | Arguments (defaults) |
|---|---|---|
| `request_num_balance` | fewest in-flight requests, ties to the lowest instance id. The default | none |
| `round_robin` | cycle through the eligible instances | none |
| `random` | uniform with an owned generator | `seed` (0) |
| `kv_cache_aware` | largest `free_blocks - committed_blocks`. Queued requests have allocated nothing yet, so raw free blocks cannot tell a full instance from an empty one | none |
| `cache_aware_v1` | the candidate with the most matched KV blocks, unless a KV-usage or load spread trips the imbalance override, in which case the least loaded. An admission gate rejects a candidate whose remaining prefill would pass its own KV-capacity threshold. Ported from PSRL's smg policy | `balance_abs_threshold` (16), `balance_rel_threshold` (1.5), `balance_token_usage_threshold` (0.75), `overload_token_usage_threshold` (1.0), `kv_capacity_threshold` (1.0), `gpu_overlap_weight` (1.0), `enable_kv_admission_control` (true), `reject_on_waiting` (true), `record_decision_trace` (false) |
| `prefix_aware` | the instance with the largest prefix hit for this request, unless the hit covers at most `cache_threshold` of its context or the fleet is imbalanced, in which case fewest requests | `cache_threshold` (0.3), `balance_abs_threshold` (64), `balance_rel_threshold` (1.5) |
| `throughput_balance` | smallest predicted step-time increase from `InstanceView.step_time_delta`, which calls the rollout cost model | none |
| `length_aware` | orders whole groups by their longest predicted member and places by predicted load | `order` (default `lpt`, one of `fifo`, `lpt`, `spt`), `balance` (default `load`, one of `count`, `load`), `window_groups` (0), `kv_watermark` (0.0), `length_model` (`oracle`), `length_model_args` |
| `tier_threshold` | routes a heterogeneous-TP fleet's two tiers by predicted total length, see below | see below |
| `inventory_deadline` | forecasts the training pipeline, see below | see below |
| `slack_lane` | plans the whole fleet's placement at every dispatch burst, see below | see below |
| `length_lane` | `slack_lane`'s static ablation: a fixed fast instance set behind one length threshold, see below | see below |
| `session_pinned` | places only the request the paired session scheduler pinned, plus the run's first placement. Chooses nothing on its own | none |

`session_pinned` must be paired with a `rollout.session_scheduler` that decides first placement
(`thunder_agent_original` or `shadow_length_agent`), which does so as well as
hang and continue ({doc}`/pipeline/simulation/how-it-works/agent`).

`imbalanced` in `prefix_aware` means the load gap exceeds both the absolute and the relative
threshold.

### `length_aware`

Two independent decisions share one length prediction.

- **Which request next.** A prompt group is trainable only when its slowest member finishes,
  so the group is keyed on its longest predicted member. `lpt` starts the longest group
  first, `spt` the shortest. Members of a group that has already started always go ahead of
  a new group. The ranking sees `rollout.router.queue_window` requests per placement
  (`rank_queued`), so a strategy that orders the whole backlog needs a window at least as
  wide.
- **Where.** `balance=load` picks the instance with the least predicted remaining tokens
  over its residents, `count` the fewest requests.
- **Whether.** `kv_watermark` refuses an instance when its committed blocks plus the
  newcomer's current context would exceed that fraction of the pool. It looks only at what
  residents hold now and needs no length prediction.

Reordering can change which trajectories are trained on, because consumption takes the
first groups to finish. Ranking the whole backlog starves whichever end of the length
distribution it ranks last. `window_groups` serves groups in consecutive blocks of that many
in arrival order and reorders only inside a block. One training batch of groups is the
natural size. A comparison across orderings should also report tokens per consumed group.

`length_model` and `length_model_args` select the `LengthPredictor`, which
{doc}`/pipeline/analyze/forecast` documents.

### `tier_threshold`

`length_aware` balances load across an otherwise homogeneous fleet. `tier_threshold`
instead assumes the fleet itself is heterogeneous, some instances at `tail_tp` and the
rest at `bulk_tp` (a static `SlotFleet` awake set, or the same fleet reshaping mid-round
under a `ReshapePlanner`), and decides which tier one request may land in: a request
predicted to need at least `tail_threshold` total tokens goes only to `tail_tp`
instances, everything else only to `bulk_tp` ones. Tier membership is read off each
candidate's own `tp` field rather than a fixed instance-id list, so the split stays
correct no matter which concrete slots are currently awake at that degree. Among the
instances of the chosen tier, placement goes to the one with the fewest predicted
tokens left.

Required arguments, with no default: `tail_tp`, `bulk_tp`, `tail_threshold`, plus
`length_model` (`oracle`) and `length_model_args`. Raises `ValueError` if `tail_tp`
equals `bulk_tp`. The split is deliberately a single fixed threshold rather than a
replanned boundary: `TierPlanner`'s three solvers (deprecated, see
`deprecated/srl/simulator/dynamic_parallel/planner.py`) already explored boundary
search and replanning, and a deployable, non-oracle length predictor lost to a fixed
threshold in every one of those trials.

## Strategy hooks

Only `select(req, candidates) -> index | None` is required. The rest are optional and
duck-typed, so a strategy implements what it needs.

| Hook | Called | Implemented by |
|---|---|---|
| `narrow_candidates(req, candidates, context)` | after the admission gate, returns indices that stay eligible | none built in |
| `allow_version_bypass(req, context)` | when a version's head cannot be placed. True lets dispatch try the next version | none built in (`inventory_deadline` returns false) |
| `select_context(req, candidates, context)` | instead of `select`, with the clock and fleet TP range | `inventory_deadline` |
| `rank_queued(window, now)` | per placement, over the first `queue_window` heap-ordered requests of one version | `length_aware` |
| `pick_queued(window, views)` | per placement, over the whole version layer, instead of `rank_queued` | `inventory_deadline` |
| `observe_enqueue(reqs)` | when a group is first queued, the one moment all members are known to be queued together | `length_aware`, `inventory_deadline` |
| `observe_completion(req)` | when a response completes | none built in |
| `observe_train_cycle(version, t)` | at publish | none built in |
| `bind_runtime(runtime)` | once, when the simulator builds the router | `inventory_deadline` |
| `begin_dispatch(t)` | at the start of each `dispatch()` call | `inventory_deadline` |

Two further hooks exist for a strategy whose job is to execute another
component's placement decisions rather than to make its own, so that a session
scheduler can decide first placement as well as hang and continue
({doc}`/pipeline/simulation/how-it-works/agent`). A strategy paired with a
session scheduler uses both. No other built-in strategy does.

- `set_pin(rid, instance_id)` is called once per session tick for a request
  still queued for its first placement. The strategy stores the target and, from
  then on, confines that request to it. A request the scheduler never pinned
  stays queued.
- `validate_gate(gate)` is called once, after the router and its gate are built.
  It exists so a strategy whose algorithm assumes an admission limb is disabled
  can raise instead of silently running behind a different policy.

`RoutingContext` carries `blocked_versions`, the smallest and largest TP degree in the
fleet, and `now`. `InstanceView` is what a strategy may read about an instance: load,
`free_blocks`, `committed_blocks`, `kv_blocks`, `block_size`, `prefix_hit_tokens(req)`,
`step_time_delta(req)`, `residents()` and the cost model. Strategies receive read-only
views and `TrajView` projections, never `PythonRolloutInstance`, so the same code runs on both
engine backends.

Before any of that, `Router._active_instances()` decides which instances exist at all for this
dispatch: every instance when `router.awake` is `None`, or only the subset named by `awake`
otherwise. A `SlotFleet` driving a reshaping, dynamic-parallel fleet sets `awake` to narrow the
router down to the instances currently serving, without shrinking `self.instances` itself (which
must stay dense and positionally indexed by `instance_id`). A strategy never sees a sleeping
slot as a candidate.

Adding a strategy means one module under `srl/component/rollout/router/strategies/`, one
class decorated with `@register_strategy("name")`, and an import in that package's
`__init__.py`.

## Admission gate

`AdmissionGate` decides which instances may be offered a request at all. It decides
eligibility only.

| Key under `rollout.router` | Refuses an instance when |
|---|---|
| `max_concurrent_seqs_per_instance` (0 disables) | it already holds that many requests, waiting plus running |
| `reject_on_waiting` | it has a queue of its own |
| `reject_preempted_on_waiting` | same, but only when placing a preemption loopback |

`rollout.max_concurrency` is a different limit: vLLM's `max_num_seqs` inside the engine. The
`rollout.admission_control.*` flags are engine-side gates inside `add_request`
(`reject_if_kv_full`, `reject_if_waiting`, `reject_if_running_full`). All default to false
because KV capacity is the scheduler's constraint, which the engine already enforces by
leaving a request that does not fit on its own waiting queue.

`rollout.max_active_trajectories` is a third limit and deliberately not part of this gate. It
is checked before a group is admitted at all (`Simulator._can_place_from_router`): a trajectory
keeps its slot while parked on a tool call, and a staged group that has not started holds none.
That is what lets the engines go idle while the router still holds work. Capping only
`max_concurrent_seqs_per_instance` can reproduce a peak occupancy, but not that idle: every
finished turn frees the instance for the next queued request, so the engine never drains.

A request that no candidate can take stays queued. Without `allow_version_bypass`, a blocked
head stops dispatch for all newer versions. After every successful placement dispatch
restarts at the oldest version.

Two sticky pins narrow the candidate set before a strategy ever sees it, both soft: each
falls through to the full candidate set when the pinned instance cannot help.
`rollout.router.enable_trajectory_sticky` (`srl/component/rollout/router/router.py`, default
`false`) is checked first, since it is the more specific of the two. It pins a *resumed*
request, one already carrying an `instance_id` from an earlier placement, back onto that
same instance. That covers the loopback paths that re-enqueue an already-placed request: a
weight-update abort, a preemption overflow and a returning tool call. A dynamic-parallel
reshape re-enqueues as well, and there the pin falls through by construction: the instance it
names is a slot that just went to sleep, which `_active_instances()` no longer offers. It is
off by default: leaving it on overrides what a cache-aware strategy would choose, and the
ThunderAgent arm already carries the paper's own ACTIVE-return affinity internally, so the
router-level pin only hides that decision.
(This "trajectory" is an older use of the word than the
agentic `Trajectory` class, and a different concept.
{doc}`/pipeline/simulation/how-it-works/agent` covers the latter.) Only when
trajectory-sticky does not apply, typically a request's very first placement, does a
group-sticky pin (`enable_group_sticky`) get a chance: it pins every response of a group to
the instance that took the group's first one, and is released when the group is consumed or
dropped.

## When dispatch runs

A dispatch attempt can only succeed if capacity was released, because `add_request`'s gates
are block counts and nothing else in the attempt varies with time. So `Router.dispatch` is
called only at committed points and never inside a speculative engine event (it asserts
that no instance has an open undo log):

- on entry to the engine loop.
- after a `REQUEST_COMPLETE` commits and frees blocks, when the queue is non-empty or
  ingress credits remain.
- after a cross-instance preemption has been reclaimed.
- after a tool call returns and `_resume_from_tool_call` hands the request back to the router.
  This one does not stage, because a return hands back work that was admitted long ago
  ({doc}`/pipeline/simulation/how-it-works/agent`).
- after staging new groups, including the batch opened by a publish.

Those five are every `_dispatch_router()` call in `srl/simulator/simulator.py`, which has six:
the staging bullet covers both the one inside `_stage` and the fallback a publish takes when it
staged nothing.

A decode segment only grows blocks, so it triggers nothing. A segment ends at the first
completion or KV exhaustion across the batch, which is the first instant capacity can
change, so the trigger set is exact for the engine's event granularity. There is no polling
interval to configure.

## Loopback

Two triggers, two rules.

**Weight update (abort mode).** Every instance aborts all its requests and hands them back
(`abort_all(requeue=False)`). The simulator enqueues them in the router, so they can land on
a different instance. `num_reroutes` counts re-placements and
`n_cross_instance_reroutes` the ones that changed instance.

**Preemption.** A preempted request stays at the head of its own instance's waiting queue.
It reaches the router only when `rollout.router.max_waiting_after_preempt` is set and that
instance's queue has grown past it, which is vLLM's `preemption_notification_threshold`.
That event is then treated as global: it is committed, other instances' speculative events
are undone and aligned to it, and `reclaim_preempted` takes back up to `overflow` waiting
requests from the tail that were preempted and have no prefill progress, keeping their
tokens. Requests that are mid-prefill are never moved. With the threshold at `null` (the
default) every preemption stays local.

## Eviction

When a decode step cannot get a block, the engine evicts a resident, keeps its generated
tokens, and requeues it locally. Which resident is a separate registry from routing:
`rollout.router.eviction`.

| `eviction` | Victim |
|---|---|
| `vllm_lru` (default) | latest `dispatch_time`, vLLM's reverse arrival order |
| `longest_ctx` | deepest context, freeing the most blocks |
| `shortest_ctx` | shallowest context: the mirror of `longest_ctx`. Protects the residents that have invested the most context (and are therefore the most expensive to re-prefill) by paying with whichever request has invested the least so far |
| `latest_deadline` | the largest `deadline_buffer`, then deepest context. Requests with `deadline_buffer == 0` are treated as most urgent |

A strategy returning `None` defers to the engine's default. `deadline_buffer` is stamped
only by `inventory_deadline` at admission, so `latest_deadline` is meaningful only with it,
and the stamp needs the Python engine, see {doc}`/pipeline/simulation/backends`.

## `inventory_deadline`

`inventory_deadline` admits and routes by forecasting what each option does to the training
pipeline. Instead of a configured cap on admitted work, every decision is priced as a whole
`Pipeline`: a predicted training-finish time `E_k` for each pending buffer. An option that
would delay a critical buffer loses to DEFER, and one that would not is free to go wherever
the forecast finds it feasible. The code is `router/strategies/inventory_deadline.py` and
the `srl/forecast/` package.

```bash
srl policy=psrl rollout.n_instances=4 \
    rollout.router.strategy=inventory_deadline \
    +rollout.router.strategy_args.kv_watermark=0.6
```

Requirements, both enforced by the code: the policy must be `psrl`, because
`SchedulingRuntime.inventory()` raises `TypeError` for any other policy, and the Python
engine must be used, because the strategy writes `deadline_buffer` on each request. The
strategy is marked `python_engine_only`, so `auto` picks that engine and `SIMRL_BACKEND=cpp`
is rejected.

### What is forecast

| Module | Role |
|---|---|
| `forecast/snapshot.py` | read-only value types: `Resident`, `Arrival`, `Interrupt`, `InstanceState` (built from a live `PythonRolloutInstance` or `CppRolloutInstance`, so it works on either backend) |
| `forecast/drain.py` | `InstanceForecast`: replays one instance to get every completion time, peak KV blocks and a `kv_overflow` flag |
| `forecast/fleet.py` | `FleetForecast`: the same for all instances, plus `fold_member`, `placement_order`, `chain_buffers` |
| `forecast/pipeline.py` | `PipelineForecast`, `Pipeline`, `TrainState`, `compare` |
| `forecast/plan.py` | `PlanSession`: one dispatch burst, evaluated incrementally |
| `forecast/length.py` | `LengthPredictor` (`oracle`, `noisy_oracle`) |
| `simulator/runtime.py` | `SchedulingRuntime`: the read-only facade a strategy binds to |

{doc}`/pipeline/analyze/forecast` owns how the drain replay, `Interrupt`, buffer chaining and
length predictors work. Here, an option whose replay sets `kv_overflow` is infeasible, and the
rest of this section covers how the strategy prices and ranks the options that remain.

**Comparison.** `compare(a, b, eps)` walks the two `train_end` vectors left to right over their
shared prefix and returns the first difference larger than `eps`, so a decision that barely
moves the nearest buffer is judged on the next one. A buffer that never becomes ready has an
infinite `train_end`, which loses to any finite value, and two infinite values of the same sign
tie. The tolerance is not transitive. The strategy uses `eps = eps_frac * cycle`.

### Decisions

`begin_dispatch` builds one `PlanSession.build(runtime, ...)` per dispatch burst. It
snapshots the psrl inventory, folds the queued members of already-admitted groups onto the
instances where they would finish soonest (`placement_order`: ascending deadline buffer,
then longest predicted remaining), and computes `defer_until`, the earliest future
completion anywhere in the fleet capped at the first publish. Every decision the strategy
commits updates the session in place, so later decisions in the burst see earlier ones
without replaying the fleet.

Two decisions are priced the same way:

- **Routing an admitted group's queued member.** `evaluate_member` prices each instance and
  DEFER, where DEFER means arriving at `defer_until`.
- **Admitting a staged group.** `evaluate_admission` prices the first member on each
  instance, folding the remaining members longest-first onto the best instances, against
  DEFER_GROUP, which is the baseline pipeline (or, with `lookahead_defer`, admitting at
  `defer_until` on the fleet with members predicted to finish before then removed).

Ordering. An admitted group's queued member always goes ahead of a staged group: by deadline
buffer, then longest predicted remaining. Staged groups are ordered by block of
`window_groups` groups in arrival order, then by the group's slowest predicted member
(`window_groups=0` ranks the whole backlog, which starves one end of the length
distribution). A deadline is real urgency and is never window-bounded.

Choice. Among options, the lexicographically best by `compare` wins. Options tied with it
within `eps` are broken toward the least-loaded instance (fewest active requests, then
lowest id). If `throughput_margin_frac > 0` and the winner is an admission, it becomes DEFER
unless adding the first member raises the instance's decode throughput
(`n_d / decode_segment_time`) by at least that fraction. `allow_version_bypass` is always
false: letting a newer version pass a blocked or deferred head would break the deadline
order. The deadline of a group admitted earlier in the same burst, which the snapshot
cannot know, is `rollout_version + horizon`, or the ingress window when the policy has no
horizon. Admission commits stamp `deadline_buffer` on the group's members.

### Knobs

Passed through `rollout.router.strategy_args`.

| Key | Default | Meaning |
|---|---|---|
| `length_model` | `oracle` | name in `LENGTH_PREDICTORS` |
| `length_model_args` | none | constructor keywords for the predictor |
| `horizon_buffers` | 2 | pending buffers each decision projects, clamped to the snapshot's buffers |
| `eps_frac` | 0.01 | tolerance as a fraction of the priced training cycle |
| `defer` | true | false removes DEFER and forces every feasible request onto the best instance |
| `window_groups` | 32 | staged groups per reordering block |
| `kv_watermark` | 0.0 | KV-peak admission watermark, below |
| `lookahead_defer` | false | price DEFER_GROUP as admission at `defer_until` on the reduced fleet |
| `throughput_margin_frac` | 0.0 | smallest decode-throughput gain that justifies an admission. 0 disables, ignored when `defer` is false |

### KV-peak admission watermark

`kv_watermark` in `[0, 1]` is the fraction of an instance's pool that the forecast KV peak
may reach before admitting a staged group there is refused. When pricing an admission
on an instance, the strategy replays that instance with the group's first member added and
rejects the option if `peak_blocks > kv_watermark * kv_blocks`, in addition to the
unconditional `kv_overflow` rejection. Zero disables the check, leaving `kv_overflow` as
the only feasibility bar.

It applies to admission only, never to routing an already-admitted member, which holds a
buffer reservation and must go somewhere. It checks the instance that would take the first
member. The group's remaining members are placed afterwards by soonest finish and are
subject to `kv_overflow` only. This is a different quantity from `length_aware`'s
`kv_watermark`, which compares committed blocks now, with no growth, to the pool.

## `slack_lane`

Where `length_aware` balances load one placement at a time and `inventory_deadline` prices
one placement at a time against DEFER, `slack_lane` plans the *whole* fleet at every
dispatch burst: `begin_dispatch` calls `_build_plan`, which hands every unplaced request and
every slot to `plan_lanes` (or `plan_cadence`, see below) and gets back an assignment for
all of them at once. `narrow_candidates` then confines a planned request to its assigned
instance, and `select_context` takes that instance (falling back to the least-loaded
candidate for a request enqueued too late to be in the plan). Requests already decoding when
a mid-burst dispatch happens are pinned to their current instance: moving one outside a
publish would discard KV the plan has no way to pay back. Planning the fleet as a unit is
what lets a straggler end up alone on an instance -- deliberately thinned out so nothing else
competes with it for decode throughput -- which no per-placement rule can arrange, and a
weight publish is what makes replanning the whole fleet affordable: psrl aborts every
in-flight request and hands them all back at once, so the plan is rebuilt on an empty fleet
at no extra cost. The strategy is `python_engine_only`: like `inventory_deadline`, it binds
to `SchedulingRuntime.inventory()`, which only `policy=psrl` implements.

Arguments, under `rollout.router.strategy_args`:

| Key | Default | Meaning |
|---|---|---|
| `length_model` | `oracle` | name in `LENGTH_PREDICTORS` |
| `length_model_args` | none | constructor keywords for the predictor |
| `horizon_buffers` | 2 | pending buffers the objective sums over |
| `c_max` | 4 | requests a fast lane may hold |
| `eps_frac` | 0.01 | fraction of one training cycle an upgrade must save to be kept |
| `max_moves` | 8 | upgrades one plan may accept |
| `enable_upgrade` | `true` | whether to search for fast lanes at all. `false` leaves the balanced assignment untouched, isolating what the lanes themselves buy from what planning the fleet as a unit buys |
| `cadence_target` | `false` | plan for the smallest uniform step period the fleet can hold (`plan_cadence`) instead of greedily fixing the nearest late buffer (`plan_lanes`) |

Raises `ValueError` if `horizon_buffers` is below 1.

### The lane planner (`srl/forecast/lanes.py`)

The planner is a pure function of the jobs, the slots, and the inventory snapshot it is
given, and nothing here touches the engine.

- `LaneJob` is one request to place: `rid`, `group_id`, `prompt_key`, `prompt_len`,
  `generated`, and `remaining` (predicted decode tokens still to generate, at least 1).
  `final_ctx` is `prompt_len + generated + remaining`, the context the job holds once it
  finishes, which bounds the blocks it will ever need.
- `LaneSlot` is one instance to assign jobs to: `instance_id`, `cost`, `block_size`,
  `kv_blocks`, `token_budget`, `max_concurrency` and `tp`.
- `lpt_assign` assigns every job to a slot, longest predicted remaining first, onto the
  least-loaded slot, keeping a pinned job on its named slot.
- `kv_safe_concurrency` returns the largest running count a slot's jobs could share without
  ever overflowing the pool, by summing `blocks_for(final_ctx)` over jobs taken longest-first
  until the pool would be exceeded -- a job's block usage only grows, so the sum of those
  bounds the running set's peak.
- `price(assignment, ...)` prices one closed assignment as a whole training pipeline: each
  slot's jobs are drained independently through `InstanceForecast`, the resulting member
  finish times become group ETAs (`group_etas`), `PipelineForecast.evaluate` turns those into
  each buffer's READY time, and the objective is the sum of `train_end` over
  `horizon_buffers` buffers -- `inf` if any of them is infeasible.
- `plan_lanes` starts from the balanced `lpt_assign` and repeatedly asks which pending buffer
  would make the trainer idle and which group holds it up, then tries giving that group's
  late members fewer neighbours -- joining a fast lane with room, or thinning a fresh bulk
  lane by rebalancing its jobs over the remaining bulk lanes -- and keeps whichever candidate
  move lowers the objective the most, by more than `eps = eps_frac * train.cycle`. It stops
  once no late buffer can be improved or `max_moves` is spent: a greedy, move-until-no-gain
  search, not an optimal one.
- `plan_cadence` asks a different question: the smallest uniform step period `P` such that
  spacing every deadline `P` apart leaves a feasible plan, found by bisection between
  `train.cycle` and the balanced plan's own mean spacing. It returns whichever of that
  feasible plan and `plan_lanes`'s own plan prices lower, since the two searches optimize
  different things (uniform spacing vs. total pipeline cost) and `plan_cadence` must never
  regress relative to `plan_lanes`.

### `length_lane`

`length_lane` is `slack_lane`'s static ablation, by its own docstring: the fast instance set
is fixed for the whole run, instance ids `0 .. n_fast - 1`, and membership is decided once by
a request's own predicted total length against one fixed `threshold`. Nothing is replanned
and nothing is priced. A result matching `slack_lane` means the planning and the slack
signal bought nothing a fixed threshold does not. Unlike `slack_lane`, it is **not**
`python_engine_only`.

Required arguments, with no default: `n_fast`, `threshold`, `c_fast`, plus `length_model`
(`oracle`) and `length_model_args`. Raises `ValueError` if `n_fast` is below 1 or `c_fast` is
below 1. `narrow_candidates` itself raises `ValueError` if the candidate set it is given
holds no fast instance or no bulk instance.
