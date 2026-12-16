# A fleet on one clock

When a commit may give the router work to place, take back every run-ahead on the fleet.

Rollout instances share no engine state. Each has its own `waiting` and `running` lists and its
own KV pool, and {doc}`/pipeline/simulation/how-it-works/single-instance` covers what one of them
does inside an event. This page covers what keeps the whole fleet on one clock when each instance
has already run ahead of the others. The queue and its three verbs are in
{doc}`/pipeline/simulation/how-it-works/index`. Which instance a request goes to belongs to the
router ({doc}`/pipeline/simulation/routing`).

## Why instances cannot run alone

The router is what couples the futures of two instances. A request that no instance had room for
waits in the router, and it is placed when an instance frees room, most often because a request
completes there. The router may put it on any instance that will take it, so an event on one
instance can change what another does after that time.

A run-ahead is a bet that nothing like that happens before its event. An instance speculates from
its committed state with no new request, so when another instance's event gives the router
something to place, every bet that reaches past that instant is in doubt. The loop cannot tell
which instance the router will pick until the router has read them all at that one instant, and
`Router.dispatch` refuses to run while any bet is open. It asserts that `has_speculation` is false
on every instance, which asks whether an instance's event is still undecided, not whether an undo
log is open. A placement made on top of an undecided event could be rolled back while the router
still believed it had happened.

## Speculate, commit, take back

`Simulator._run_engine` repeats three steps.

1. **Speculate.** Every instance runs ahead to its own next event and reports it. The entries go
   into the queue.
2. **Commit.** The earliest entry pops. That event is the one that really happens, so it is
   accepted and the global clock moves to its time.
3. **Take back the rest.** If the committed event needs the whole fleet at one instant, every
   other instance's speculation is rolled back and every instance is aligned to the committed
   time. The loop then acts on the aligned fleet, usually by letting the router place work, and
   speculates again.

Step 3 is conditional. An iteration that finishes, a completion with nothing for the router to
place and a preemption that stays on its instance each commit alone. The committing instance
speculates again and every other entry stays in the queue. The fleet is taken back when the router
may place work: after a completion while the router holds work or ingress credit remains, after a
preemption that is handed back to the router, and after a returning tool call
({doc}`/pipeline/simulation/how-it-works/agent`). It is also taken
back when the loop is about to leave with a committed fleet, after a completion that leaves a batch
ready while no training step is running and at the training deadline
({doc}`/pipeline/simulation/how-it-works/training`). Every point where dispatch
runs is listed in {doc}`/pipeline/simulation/routing`.

:::{figure} /_static/img/deck/rollback-scope.png
:alt: Four commits and what each takes back. A completion with nothing to place takes back nobody. A trajectory parking for a tool call takes back only the agent proxy. A completion that frees capacity, or a tool call returning, takes back every rollout instance. The training deadline takes back all instances and the agent proxy, then publishes.
:width: 100%
:align: center

A commit takes back only what it can invalidate. A completion with nothing to place removes no
bet, a park pauses only the agent proxy, and a completion that frees capacity invalidates every
instance's run-ahead.
:::

What is taken back is the whole rollout fleet and not only the instances the event touched. The
router chooses among all of them, and a loop that is leaving needs every one of them committed.
Three helpers in `srl/simulator/simulator.py` do it.
`_rollback_rollout_fleet` rolls back every instance whose `has_speculation` is true.
`_align_rollout_instances` brings every instance to the committed time. `_rollback_rollout_fleet_and_align`
runs the two with the queue cleared in between, because every rollout entry in it is stale.
Clearing the queue instead of filtering it is safe because `speculate()` is idempotent. When the
loop reseeds, it asks every participant again, and the training system and the agent proxy, which
were not rolled back, return the events they already hold.

## Why not lock-step

A lock-step simulator would advance every instance by one fixed round and align all of them before
the next round. Every instance pays for that alignment in every round, whether or not anything
needed agreeing on, so the cost grows linearly with the number of instances. Here the queue commits
one event at a time, and a commit that gives the router nothing to place takes nothing back. The
fleet pays for agreement only at the commits listed above. The price is the run-ahead a take-back
throws away, which the instances then simulate again.

:::{figure} /_static/img/deck/lock-step-vs-queue.png
:alt: On the left, a lock-step round advances every instance to the minimum event time and touches each instance twice. On the right, one global queue commits the earliest event, and usually only the popped instance speculates again. When that commit changes shared state, every untouched proposal is undone and all instances are realigned.
:width: 100%
:align: center

A lock-step simulator aligns every instance in every round. One global queue commits the earliest
event and pays for agreement only when that commit can change shared state.
:::

## What rollback undoes

Rollback undoes an action that already happened. Producing an event executes it against the
instance: tokens are generated, KV blocks are allocated and freed, requests move between `waiting`
and `running`, and `t_local` advances. In the Python engine the instance opens an `UndoLog`
(`srl/component/rollout/engine/undo/`) when an event starts, and each mutation registers the old
value it is about to overwrite instead of copying the instance. The C++ engine keeps an equivalent
journal ({doc}`/pipeline/simulation/backends`).

:::{figure} /_static/img/deck/undo.png
:alt: On the left, a field records its old value before the event changes it, and rollback writes that value back. On the right, the pool records that a block was taken from the free list, and rollback relinks it in the same position.
:width: 100%
:align: center

A field writes down the value it is about to overwrite. The pool records the inverse operation
instead, so a rolled-back block returns to the same place in the free list and the eviction order
is exactly what it was.
:::

`RolloutComponent.rollback` calls `undo_last_event`, which writes the captured values back from
newest to oldest. Where two captures name the same field, the oldest holds the value from before
the event, so it is written last and wins. `RolloutComponent.commit` calls `commit_last_event`,
which only drops the log.

An event is accepted or reversed whole. Instance 1's event in the run below covers t = 1 to t = 9,
so rolling it back at t = 6 returns the instance to t = 1, and alignment then simulates it forward
to t = 6 again as committed work. Records are written from committed state only, so an undone event
leaves nothing in the outputs ({doc}`/pipeline/simulation/outputs`).

## Alignment

After a rollback the instances sit at different clocks, each at the last time it committed.
`_align_rollout_instances` runs `advance_to(t)` on every instance that is behind, and the router
then reads the whole fleet at `t`. That advance is committed work, so it records no undo log, and
it can finish requests on its way. Those completions are committed too, so the loop collects them
instead of discarding them.

Only a rollout instance can be aligned, because only its state is indexed by time. Its tokens and
blocks are what they are at `t_local`, and an instance that has run to t = 9 cannot be read at
t = 6. The training system and the agent proxy store absolute times, so there is nothing to move
({doc}`/pipeline/simulation/how-it-works/index`).

## A recorded run

Every number in this section comes from one recorded run on a deliberately tiny configuration.
There are two instances, each with a pool of 8 KV blocks of 4 tokens and room for two requests, and
the cost model charges one time unit per step, so the clock counts steps. Five requests, r0 to r4,
arrive, and the router holds r4 until an instance has room. The run sets
`max_waiting_after_preempt` to 0 and turns trajectory stickiness off, so a preempted request may
leave its instance. The defaults, `null` and on, keep it there
({doc}`/pipeline/simulation/routing`). The numbers are not defaults and do not track later changes
to the simulator.

1. At t = 1 both instances have speculated. Instance 0 ran ahead to t = 6, where r0 and r2
   complete. Instance 1 ran ahead to t = 9, where its pool is full and r3 is preempted.
2. The earliest entry, t = 6 on instance 0, pops and commits. r0 and r2 complete and free 7 blocks.
3. With r4 still waiting, the router can now place work. Instance 1's speculation to t = 9 is
   rolled back and the instance is aligned to t = 6, holding 7 of its 8 blocks.

   :::{figure} /_static/img/replay/fleet-k3.png
   :alt: Two instances at t = 6. Instance 0 has completed r0 and r2 and holds nothing. Instance 1 holds r1 and r3 in 7 of 8 KV blocks, and its speculated preemption at t = 9 is marked as rolled back.
   :width: 100%
   :align: center

   The router can now place work, so instance 1's speculation to t = 9 is rolled back and instance 1 is aligned to t = 6, holding 7 of 8 blocks.
   :::

4. The router places r4 on instance 0, which instance 1's rolled back speculation could not have
   known about.
5. Both speculate again. Instance 0 commits the prefill iteration of r4 at t = 7 and speculates to
   t = 10, where r4 completes. Instance 1 speculates to t = 9, where r3 is preempted. That is the
   same event the rollback threw away. The router put r4 on the other instance, and the loop could
   not know that before the router decided.
6. At t = 9 the preemption on instance 1 pops and commits. r3 loses its 4 blocks and keeps its 8
   generated tokens.
7. A preemption can hand work to another instance, so instance 0's speculation to t = 10 is
   rolled back and the fleet is aligned to t = 9. `_is_rollout_cross_instance` decides this, and it holds
   for a preemption when `max_waiting_after_preempt` is set and the instance's queue is deeper
   than it.
8. The router takes r3 back from instance 1, because r3 was preempted and has no prefill progress.
   It may place r3 elsewhere because the replay sets `max_waiting_after_preempt` to 0 and turns
   trajectory stickiness off.
9. The router places r3 on instance 0, where it must prefill its 14 tokens again, its 6 prompt
   tokens and the 8 it had generated. Both instances hold one request, and the default strategy,
   `request_num_balance`, sends the tie to the lower id ({doc}`/pipeline/simulation/routing`).

:::{figure} /_static/img/replay/fleet-k9.png
:alt: Two instances at t = 9. Instance 0 holds r4, which uses 3 of its 8 KV blocks, and r3, which is marked as prefilling 14 tokens again. Instance 1 holds r1 in 4 of 8 blocks. The router is empty and shows r3 placed on instance 0.
:width: 100%
:align: center

The router places r3 on instance 0, where it must prefill its 14 tokens again.
:::

## Common misconceptions

- A rolled back event is not an event that did not happen. It happened, and then it was undone.
