# GPU placement

The rollout fleet and the training step are roles of one GPU budget. Which resources each may
claim, and which roles are awake right now, is decided in one place: `Coordinator`
(`srl/component/coordinator/`). The component is a queue participant
(`ComponentKind.COORDINATOR`), and its event fires when the next sleep or wake completes, so a
GPU becoming free at a known instant is an ordinary queue entry. This page covers the catalogue,
the placement, and the one switch that changes it. How the training step is priced is in
{doc}`/pipeline/simulation/how-it-works/training`, and who receives work is
{doc}`/pipeline/simulation/routing`.

## Resources, roles and the table

Three types carry the model.

`Resource`
: One GPU. It is the smallest unit a switch moves, and its `index` runs from 0 to
  `n_resources - 1`.

`Role(RoleKind, index)`
: A tenant. `rollout:3` is rollout instance 3 and `training:0` is the trainer. `RoleKind` is part
  of a role's identity because a role never changes kind. What moves between roles is hardware,
  not identity.

`ResourceTable(n_resources, rollout_resources, tp_degrees)`
: The budget and the legal shapes, not the claims. `rollout_resources` counts the leading
  resources the rollout slots tile, indices 0 to `rollout_resources - 1`, and training's
  outright block starts after them. `slot(tp, start)` returns a TP-aligned window: `tp`
  consecutive resources starting at a multiple of `tp`. `is_slot` checks one.

`ResourceTable` enumerates nothing. Legality is checked when a catalogue is built, so a claim
that no builder pre-created can still be legal.

## The catalogue: `Assignment`

An `Assignment(claims, parallelism_of)` is the frozen catalogue of every role that could ever be
awake, the resources it may claim, and the parallelism of each training role. Claims may overlap,
and that overlap is what a colocated run is. It never changes during a run: there is no version,
no install, and nothing that can go stale.

Construction refuses a role named twice, a role with no resources, a negative index, a training
role with no parallelism entry, a non-training role with one, and a training claim whose size
differs from its `world_size`. `validate_assignment(table, assignment)` additionally refuses a
rollout claim that is not an aligned window for its degree, and any resource outside the budget.

Two builders produce the catalogue a run starts from.

`static_assignment(table, rollout_widths, training, shared_gpus)`
: One claim per instance width, laid out in order, plus training. This is the static fleet.

`slot_degrees_assignment(table, training, shared_gpus)`
: Every slot of every configured degree, plus training. Only a subset is ever awake. This is the
  multi-TP fleet ({doc}`/development/architecture`).

## The placement: `Placement`

A `Placement(by_resource)` is one cut of the catalogue: a `resource -> role` map, where a
resource absent from it is idle. Because each resource maps to exactly one role, resource
disjointness is the type's shape, not a check a caller has to remember. At most one training
role may be awake.

`Placement.from_roles(assignment, roles)` is the blessed constructor: it expands each role's
fixed claim and refuses an awake set that is not disjoint. `Placement.diff(other)` names every
resource that changed hands and the roles that thereby release or acquire one. That diff is the
whole cost of a switch, read off one comparison.

## The initial placement comes from `placement`

`Simulator._build_pod_table` builds the table and the catalogue. One config key decides the
overlap:

```text
n_resources = rollout_resources + world_size - placement.shared_gpus
```

| `placement.shared_gpus` | Shape |
|---|---|
| `0` | disaggregated: training owns its own block, rollout keeps generating through a step |
| `n_instances x tp` | fully colocated: every rollout instance sleeps for each step |
| anything between | hybrid: only the instances on the shared resources sleep |

Training's claim is the first `shared_gpus` rollout resources plus a block of `world_size -
shared_gpus` after the rollout budget. Any value up to the smaller side is legal, including a
prefix that splits a TP slot, because claims are per resource and the coordinator makes the
shared resources wait for their sleeper.

This key is read once, when the simulator is built. After construction, which roles may awake is
the catalogue, and which are awake now is a `Placement`.

## Lifecycle on resources

Each resource holds one state per role that claims it, because two roles share a resource in a
colocated run, and during a switch the sleeper and the waker are both in flight on it. The four
states are `AWAKE`, `ASLEEP`, `WAKING` and `SLEEPING`. A role's resources always move together,
so `lifecycle_of(role)` folds them into one value and `ready_at(role)` reports when the role's
transition completes.

`Coordinator.plan(target_roles)` validates the target before anything mutates and returns a
`Transition(to_sleep, to_wake, unchanged)`. `plan_serving(required)` derives the target that
wakes exactly what conflicts with `required` and leaves the rest alone. `apply(transition, t)`
starts each sleep and wake, records its `ready_at`, and rebuilds the stored `Placement`:

- a sleep starts at `t`, or at the later of `t` and the resource entry's own `ready_at` when
  that entry is still transitioning.
- a wake starts at `_free_at(resource, t)`, the maximum over every role in flight there.

Sleep therefore strictly precedes wake on a shared resource by arithmetic, not by a caller
keeping the two in order. A rollout wake also pays `sync_cost.weight_load_time` when the served
weights changed, because the woken instance has to load them before it serves.

The `lifecycle` block prices the four operations (`LifecycleCost`): `rollout_sleep_s`,
`rollout_wake_s`, `training_sleep_s` and `training_wake_s`. A role in `unchanged` keeps its
clock, its KV and its readiness untouched.

## A switch

A switch changes one `Placement` into another, and nothing else. `Simulator._maybe_elastic(trigger)`
asks the planner for a target placement, checks it against the catalogue (`_check_placement`),
diffs it against the placement in force, and applies the difference in one transition
(`_apply_diff`):

1. **Plan.** The planner reads an `ElasticState` and returns an `ElasticPlan` whose one field is
   the target `Placement`. It proposes only declared roles; the catalogue is never altered.
2. **Check.** `_check_placement` refuses a placement where any awake role holds a resource set
   other than its declared claim, so a hand-built plan cannot put an engine on the wrong claim.
3. **Diff and apply.** `Placement.diff` names what changes. `apply` puts the releasing roles
   `SLEEPING` and the acquiring roles `WAKING` in one transition. A rollout instance going to
   sleep has its residents aborted and re-enqueued in the router, and the transition is emitted
   with reason `reshape` ({doc}`/pipeline/simulation/outputs`). No install and no barrier: the
   catalogue did not change, so nothing has to be released before the declaration is touched.

Concurrent sleep and wake means a shared resource is briefly double-booked in the model — the
same as the old TP reshape always was. That is a modelling choice, not a sequencing guarantee; a
switch that needed a hard barrier would be a different design.

## Where a switch can start

`Simulator._maybe_elastic` is called at five points, each one a place where the fleet is settled
and the loop is about to change shared state.

- `mid_round`, after `_rollback_rollout_fleet_and_align`, at the two sites `_run_engine` reaches
  once a round's work is committed: a batch about to be consumed, and a completion that leaves
  dispatchable work.
- `commit`, in the coordinator completion branch, after `commit` and before dispatch.
- `training_start`, in `_start_training`, after the batch is consumed.
- `publish`, in `_restore_rollout_gpus`, before the wake target is computed.

`build_elastic_planner` builds one by name. The registry holds `none`, which declines every plan,
and `resident_threshold`, the TP planner. `elastic.enabled` defaults to `false`; while it is
false no planner is built, and `_maybe_elastic` returns before reading any state, so a static run
never consults the seam.

## Where the config is split

| Block | What it decides |
|---|---|
| `placement.shared_gpus` | the catalogue's overlap, and therefore whether the run is disaggregated, colocated or hybrid |
| `lifecycle.*` | the seconds each sleep and wake costs |
| `elastic.*` | whether a planner may switch the awake set during the run, and which planner |

The key names and defaults are owned by {doc}`/reference/configuration`. A run that sets
`placement` and no `elastic` starts on one catalogue and keeps it. A run that enables `elastic`
still starts from the catalogue `placement` builds, and its planner proposes later placements
only — never a new catalogue.

## What a switch moves, and what it does not

**Whole roles.** A rollout claim is one TP-aligned slot window for its degree, so the smallest
thing a switch flips is a whole instance, not one GPU. The fleet builds each instance once, at
construction: one per slot in a multi-TP run, one per configured instance otherwise. Instance ids
equal their position in that list, which is what keeps `Simulator.instances[event.instance_id]`
and the per-instance telemetry valid across a change. A role may sleep and wake again, because
the instance still exists while it is asleep.

**Training width.** `Simulator.training_parallelism` reads the parallelism of the training role
that is serving, from `assignment.parallelism_of`. Because the catalogue is frozen, a run's width
is fixed by the config; declaring several training roles would let a planner switch between them,
and every `train` row reports the width it ran at.

**Sleep, not drain.** A sleeping role is emptied at once, by `abort_all` on each rollout instance
it holds. Nothing waits for residents to finish, so the price of switching often includes
re-prefill work, not only the configured sleep and wake seconds.
