# Pods, assignments, and what elastic does not cover yet

Status: the first elastic milestone is implemented (`srl/component/coordinator/`,
`srl/simulator/elastic/`). This note records the model's two levels, why a handover moves whole
slot windows rather than GPUs, and the three pieces deliberately left out.

## Pods are hardware, tenants are leases

A `Pod` is one GPU (`/apdcephfs_zwfy/share_303760348/lhy/SimRL/srl/component/coordinator/table.py`).
A `ResourceId(role, index)` is a tenant: `rollout:3` is instance 3, `training:0` is the trainer.
Role stays in the tenant id because a tenant never changes role. What moves between tenants is
hardware.

An `Assignment` is a versioned map tenant to pods. Claims may overlap, and that overlap is what
colocation is. What must never overlap is the set of tenants awake at one instant. The
coordinator keeps lifecycle state per pod and per tenant, because a colocated pod has two
claimants and a handover has one tenant sleeping while the next wakes on it.

`Coordinator.install` is the only way claims change. It swaps them only once every pod whose
owner set changes, and every tenant whose claim grows, shrinks or disappears, is fully `ASLEEP`.
That condition is what keeps a rolled-back or in-flight transition from being reinterpreted
under new claims.

## Why a rollout tenant is one slot window

A rollout claim must equal `PodTable.slot(tp, start)`, one TP-aligned contiguous window.
`validate_assignment` enforces it. Three things depend on that shape:

- the fleet builds each instance once, at construction, and never rebuilds it
  (`srl/simulator/dynamic_parallel/fleet.py`, and `Simulator.__init__` for the static fleet).
  Instance ids equal positions in that list.
- `Simulator.instances[event.instance_id]`, the per-instance telemetry stream and the router's
  dense positional views all key on that id, so renumbering or adding an instance mid-run would
  silently move history from one engine to another.
- one instance's TP degree is fixed by the cost model it was built with.

A handover therefore moves pods between tenants the run already has. A tenant can leave the
assignment and come back, and `tests/test_elastic_scenario.py` does exactly that: `rollout:1`'s
pods are lent to training and reclaimed later, and the instance exists throughout because it was
built at construction. A rollout tenant the fleet never built has no instance behind it, so a
handover cannot introduce one.

Keeping `Pod` as the assignment's unit is what makes this a policy choice rather than a model
constraint. The map itself already expresses any pod set. What would change for sub-slot lending
is the rollout-window validation and the fleet's construction, not the assignment model.

## Deferred

**Sub-slot windows and an instance pool.** Lending at sub-window granularity means a tenant whose
pod set is not a legal slot for any configured degree, and a rollout tenant that may not have
existed at construction. That needs a pool that allocates a stable id per `(window, tp)` pair,
never renumbers, and builds an instance when it first hands out an id. Without it, the fleet's
fixed length and position-equals-id indexing both fail.

**Drain before sleep.** A tenant going to sleep is emptied at once:
`Simulator._abort_for_sleep` calls `abort_all(requeue=False)` on every rollout instance it
covers and re-enqueues the requests in the router, so the KV is dropped and the re-prefill is
charged when the work is placed again. A policy that switches often pays more re-prefill than it
saves in sleep and wake seconds, and today the only way to avoid that is not to switch. A drain
mode would have to make the sleep completion depend on the instance's own event stream, which is
a different completion rule for `Coordinator.apply`, not a flag on `Transition`.

**Multi-step elastic policies.** The seam is one `plan` call at each of three committed points,
with at most one handover in flight and no cooldown. `ElasticState` carries `train_version` and
`since_publish`, so a planner that resizes only at version boundaries fits the seam as it is.
A planner that wants a change at some later instant has to hold that intention itself and
propose it again at each seam call until it is accepted, and the seam cannot hold two
conflicting futures: a call made while a handover is pending tries to finish that handover and
asks the planner only if it did. Sequencing two handovers therefore lives entirely inside one
planner object, and nothing in the simulator records or enforces the intended order.

The `"none"` planner is the only registered one, so none of the above has a shipped user yet.
The end-to-end lend-and-reclaim scenario in `tests/test_elastic_scenario.py` drives the seam
with a scripted planner attached directly.
