# The training step

Put the training step in the same queue as everything else, so the loop has one kind of entry.

Rollout keeps generating while a step runs, and keeps serving the old weights until the publish
({doc}`/pipeline/simulation/index`). The step itself generates no tokens, so it has nothing to run
ahead and nothing to take back. What it has is a duration, and that is known the moment its batch
is taken. This page covers what the training system holds, how its deadline gets into the queue,
and what happens when that entry pops. {doc}`/pipeline/simulation/how-it-works/index` has the
queue and its verbs, and {doc}`/pipeline/simulation/how-it-works/fleet` has the take-back that the
deadline triggers. Which batch is taken belongs to the policy
({doc}`/pipeline/simulation/policies`).

## What a step holds

`TrainingSystem` (`srl/component/training/system.py`) holds the step in progress as a
`TrainingStep`, or nothing while it is idle. A step is priced when its batch is taken and reported
when its deadline fires, so it carries everything the report needs in between, and the event can do
its own work when it pops. That is the batch, the deadline, the start time, the cost estimate, the
workload it was priced on, the train, sync and recompute durations, and the total token count. It
also carries `dropped_before`, how many requests had been dropped when the step started, so that
its `train` row reports only its own drops ({doc}`/pipeline/simulation/outputs`). The deadline is
the start time plus the three durations.

Its event is a `TrainEvent` that carries only the deadline. `speculate()` returns it while a step
is running and `None` while the system is idle, and it ignores both of its arguments, because the
event is one instant and not a run that a bound could cut short. `start()` refuses a second step,
so a batch that becomes ready during one waits for its publish, and `is_idle` is how the loop
tells whether a ready batch is worth stopping for.

## How the deadline gets into the queue

`Simulator.run` takes a batch at a committed point and calls `_start_training`. That removes the
batch from the inventory, prices the step once, and hands the result to `TrainingSystem.start`.
Nothing is pushed into the queue at that moment. The next `_run_engine` call seeds the queue by
asking every participant for its next event, and the training system answers with its deadline, so
the entry `(deadline, TRAINING_SYSTEM, 0)` joins like any other.

The whole batch is priced once, by `_train_cycle`. It builds one `TrainingWorkload` from the
batch's training sequence lengths and asks `TrainingCostModel` for the step's latency and peak
memory. `RecomputeCostModel` gives the recompute duration, and `SyncCostModel` gives the sync
duration when the policy says the step ends with a weight sync. The deadline is the clock plus the
three. A peak memory above the configured capacity, if there is one, raises
({doc}`/pipeline/simulation/domain-gates`). {doc}`/pipeline/simulation/index` describes sync,
recompute and the per-axis length caps, and {doc}`/pipeline/cost-models/index` describes the
latency models.

## Why the deadline is an entry

The loop never tests the clock against the deadline. The deadline is the time of a queue entry, so
the queue's own ordering already places the training event among the instance events and the
tool-call returns ({doc}`/pipeline/simulation/how-it-works/agent`), and an exact tie goes to the
lower `kind`
({doc}`/pipeline/simulation/how-it-works/index`). A separate test would be a second source of
ordering that the rest of the loop had to agree with. With only the queue, anything that must stop
short of the next event needs to know just what is on top of it. An instance's run of iterations
stops there, and a training deadline is one of the entries that can be on top
({doc}`/pipeline/simulation/backends`).

## What happens when it pops

The training branch of `_run_engine` does four things in order.

1. It takes the whole rollout fleet back and aligns it to the deadline. Every outstanding
   speculation is rolled back, the queue is cleared, and every instance is advanced to the
   deadline ({doc}`/pipeline/simulation/how-it-works/fleet` covers the helpers). A publish places
   work, so the router needs the fleet committed at one instant, as for any other placement.
2. It drops the agent proxy's pointer to its outstanding call.
3. It commits the training system, which clears the step.
4. It syncs the instances' telemetry, then `_finish_training` publishes the weights and writes the
   step's `train` row.

Then `_run_engine` returns, and `run()` stages work and takes the next batch if one is ready.
{doc}`/pipeline/simulation/index` lists every way `_run_engine` returns.

Step 1 is an invalidation and step 2 is bookkeeping for the loop leaving. A publish changes no tool
call's return time, and the proxy stores absolute times, so there is nothing to recompute. That is
why the branch does not call `_refresh_agent_proxy_entry`, the refresh the loop makes after each
completion, which may have parked a trajectory. `rollback` only clears the proxy's pointer, and it
is called because the queue that could decide that pointer is discarded when `_run_engine` returns.
A component should not report an outstanding event once nothing can decide it.

## Publish and the pause mode

A publish is step 6 of the loop in {doc}`/pipeline/simulation/index`. The part that matters to the
fleet is the policy's pause mode, which applies when the served version changed. `abort`
interrupts every request resident on an instance and sends it back to the router, and `in_place`
lets all of them continue. {doc}`/pipeline/simulation/policies` defines both.

## A recorded run

Every number in this section comes from one recorded run on a deliberately tiny configuration.
There are two instances, each with a pool of 8 KV blocks of 4 tokens and room for two requests. A
batch is three groups of one request each, and the run ends after two training steps. The cost
model charges one time unit per engine step and a training step takes four, so the clock counts
engine steps. The numbers are not defaults and do not track later changes to the simulator.

1. At t = 13 the batch r0, r2 and r4 is taken and `_start_training` prices the step at four time
   units. The next seeding queues its deadline as `t = 17 training`. By t = 14 instance 0 has
   speculated to t = 18, where r5 completes, and instance 1 to t = 16, where r3 completes. The
   deadline sits between the two, so instance 0's run-ahead reaches past it.

   :::{figure} /_static/img/replay/training-k1.png
   :alt: The fleet at t = 14 with training in flight. Instance 0 has speculated to t = 18 and instance 1 to t = 16, the training lane shows a deadline at t = 17, and the event queue lists the t = 16 entry of instance 1 as next, then the t = 17 training entry and the t = 18 entry of instance 0.
   :width: 100%
   :align: center

   At t = 13 a batch of 3 (r0, r2, r4) is consumed and training starts, its deadline enters the queue as t = 17 · training, and by t = 14 both instances speculate to t = 16 and t = 18.
   :::

2. At t = 16 training is still in flight and the instances keep generating. r3 completes on
   instance 1, which leaves room for r8, waiting in the router, so the loop takes the fleet back
   and places r8 on instance 1. The reseed puts the training entry back unchanged, because the
   training system was not rolled back.
3. At t = 17 instance 1 first commits its own iteration, which sorts ahead of the training entry at
   the same time, and speculates on to t = 22. Then the training entry pops. Whatever is still
   speculative reaches past the deadline, since an instance event at or before it pops first. Here
   that is instance 0's speculation to t = 18 and instance 1's to t = 22. Both are rolled back and
   the fleet is aligned to t = 17.
4. `_finish_training` publishes the weights from v0 to v1. The pause mode is `abort`, so r5, r6, r7
   and r8 lose their KV and keep their tokens, and the router places them again. The publish also
   opens the next batch, r9, r10 and r11, which waits in the router because the four requests fill
   both instances. The queue is empty, because step 1 cleared it and the branch returns without
   reseeding.

   :::{figure} /_static/img/replay/training-k4.png
   :alt: The fleet at t = 17 just after the publish. The training lane shows v1 published at t = 17, the event queue is empty, instance 0 holds r5 and r6 and instance 1 holds r7 and r8 with their KV dropped and tokens kept, and the router holds r9, r10 and r11.
   :width: 100%
   :align: center

   Weights publish from v0 to v1 with the abort pause mode, so r5, r6, r7, r8 lose their KV but keep their tokens and are placed again, while r9, r10, r11 wait in the router queue.
   :::

5. At t = 17 the next `_run_engine` call seeds a fresh queue. Both instances prefill the aborted
   requests again, one iteration each, to t = 18, and no training entry is queued because no step
   is running. Once those iterations commit, instance 0 speculates to r5's completion at t = 19 and
   instance 1 to r8's at t = 23. The second step starts at t = 19, when r5's completion makes a
   batch ready, and the run ends when it publishes at t = 23.

## Common misconceptions

- The training deadline is an entry in the queue, not a comparison the loop makes after every pop.
