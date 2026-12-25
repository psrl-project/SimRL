# One rollout instance

Price one engine iteration without simulating a single token.

A rollout instance never runs a model. It keeps the lists and the KV block pool that a real
engine keeps, moves them by the rules of one engine iteration, and asks a cost model how long
that took. When nothing but decoding can happen, it prices a whole run of iterations in one
call. This page stays inside one instance. Placing requests belongs to the router
({doc}`/pipeline/simulation/routing`), and aligning instances to one time belongs to the
simulator.

{doc}`/pipeline/simulation/how-it-works/index` treats an instance as a participant that answers
`speculate()` with its next event. This page covers what happens inside that answer. The code is
`PythonRolloutInstance` in `srl/component/rollout/engine/instance.py`, and the C++ engine ports
the same two paths ({doc}`/pipeline/simulation/backends`). An instance holds:

- `running`, the batch the engine holds: the requests that decode one token per iteration, plus
  the ones still being prefilled in chunks. This is vLLM's running queue, which a request joins
  the moment it is admitted, and `is_decoding` tells the two apart.
- `waiting`, the requests the engine has not admitted, new ones and preempted ones. None of them
  holds a KV block.
- A pool of KV blocks that both lists share ({doc}`/pipeline/simulation/prefix-cache`).
- Its own clock, `t_local`, which is how far this one instance has been simulated.

## Two kinds of iteration

When asked for its next event, an instance makes one choice in `advance_iterations`: whether any
request still owes prefill, queued or admitted.

**Something owes prefill.** The instance runs one engine iteration, `_engine_step`, which stands
for one forward pass of a real engine. Its running loop gives every decoder one token and every
admitted prefill its next chunk, then the waiting loop spends what is left of the token budget on
the head of `waiting`, admitting requests and prefilling them in chunks. The token budget (`rollout.token_budget`) is the most tokens one iteration may
process, so a prompt longer than the budget takes several iterations. Decode goes first, as in
vLLM, so a full pool stops admitting new work instead of evicting a request it admitted a moment
ago. Aggregate models price the batch with `step_time`. Scheduled models pass the actual
request rows to `scheduled_time` together with the history of this instance.

**Nothing owes prefill.** A scheduled model continues to price individual iterations, including
changes in context, dispatch mode and submission history. With an aggregate model the instance jumps.
`_decode_segment_event` advances all of them by `k` tokens in one call and prices the `k` steps
together. The code calls this a decode segment. The sections below cover how the steps are
priced and how `k` is chosen.

For aggregate models the test is whether anything owes prefill, not whether anything queued can be admitted. A queue the
pool will not admit from therefore keeps the instance on single iterations. Jumping instead would
barely change this one instance, but it would coarsen the events the fleet is aligned on and so
change how instances interleave. Event granularity is part of the timing model, not only a speed
trade.

:::{figure} /_static/img/deck/jump-decision.png
:alt: A conventional simulator runs one real iteration per step and ends each in ITERATION_DONE. SimRL checks whether the waiting list is empty. If not, it runs one real iteration. If so, it advances one decode segment by k steps, ending in REQUEST_COMPLETE or PREEMPT.
:width: 100%
:align: center

Waiting work keeps the instance on single iterations, because prefill must share the token budget
with decode. An empty waiting list lets it jump, and the jump ends at whichever comes first, a
completion or one step before the pool overflows.
:::

## Three events

An iteration or a jump ends in one `EngineEvent` (`srl/component/rollout/engine/event.py`),
timed at the instance's `t_local` after the step. Its `kind` is what the simulator's loop
dispatches on, and its `completed` and `preempted` lists carry everything that happened, because
one step can retire a request and also evict another.

| Kind | Produced when | Carries |
|---|---|---|
| `ITERATION_DONE` | One iteration advanced, nothing finished and nothing was evicted. | Nothing. It tells the loop to ask for the next iteration. |
| `REQUEST_COMPLETE` | A decode pass finished at least one request, in an iteration or at the end of a jump. The request is retired and its blocks are freed. | `completed`, and `preempted` when the same step also evicted. |
| `PREEMPT` | The pool could not fund a decode token. A jump stopped at the pool's ceiling, or an iteration's decode pass was refused a block. | `preempted`. |

A jump never ends in `ITERATION_DONE`. It runs until something happens, so it ends in
`REQUEST_COMPLETE` or `PREEMPT`. An instance with nothing running and nothing waiting produces no
event, which is why it has no entry in the queue. One `speculate()` call can also commit a run of
`ITERATION_DONE` events on its own, see {doc}`/pipeline/simulation/backends`.

## How a jump is priced

`step_time` prices one iteration from the shape of its batch. A jump is priced by three other
methods of `AggregateCostModel` (`srl/cost/rollout/base.py`). Each takes the number of running
requests `n_d` and their total context `ctxsum` at the start of the jump. Every request gains a
token per step, so step `i` sees a context `n_d * i` tokens deeper than the start.

:::{figure} /_static/img/deck/naive-vs-jump.png
:alt: On the left, a conventional simulator makes one cost call per decode step. On the right, SimRL makes one cost call for a whole stretch of 1,024 steps.
:width: 100%
:align: center

One cost call per step is exact but pays a full prediction for every token. A jump prices a
whole stretch with one call per 1,024 steps, and the steps inside it are still priced, not
skipped.
:::

| Method | Answers | Used for |
|---|---|---|
| `decode_segment_time(n_d, ctxsum, k)` | How long do `k` steps take? | The jump's `dt`, added to `t_local`. |
| `decode_steps_within(n_d, ctxsum, budget)` | How many steps fit in a time budget? | Stopping a jump at an alignment time (`advance_to`). |
| `decode_saturated_steps(n_d, ctxsum, k)` | How many of the `k` steps ran above the low-load floor? | `saturated_steps` in the step record. |

A fitted model (`roofline`, `psrl`, `distserve`) describes step `i` of a jump through
`decode_coeffs`, as the larger of a fixed floor and a line in `i`. All three answers are then
closed forms in `srl/cost/rollout/advance.py`. `elapsed` sums the first `k` steps.
`steps_within` inverts that sum for a time budget. `crossing_step` finds the step where the line
overtakes the floor, which splits the steps into those on the floor and those above it.
{doc}`/pipeline/cost-models/rollout` has the coefficients of each model.

The composed model integrates numerically by default, because a sum of measured kernels is not a
floor and a line. The integrator is `LatticeIntegrator` (`srl/cost/rollout/segment.py`). At the
default stride, its lattice nodes sit 0, 1024, 2048 and so on steps from the start of the jump,
and it samples the per-step cost once at each node a jump needs. The trapezoid average of the two
nodes around an interval is that interval's rate, and a jump that ends inside an interval pays
the rate for the steps it covers, so the last interval is linear. The total is therefore
strictly increasing in `k`, which lets `steps_within` invert it exactly.
{doc}`/pipeline/cost-models/composed-rollout` covers the stride and where the error is largest.

:::{figure} /_static/img/deck/closed-form.png
:alt: The per-step cost rises with context, so the integral grows faster than k. The integrator samples the cost at 0, 1,024, 2,048 and 3,072 steps, sums a trapezoid per interval, and treats a last partial interval as linear. Because the total is strictly increasing, bisection recovers the step count that fits a budget.
:width: 100%
:align: center

A jump costs the integral of the per-step cost, and that cost rises with context, so the total
grows faster than `k`. Each interval's rate is the trapezoid average of its two nodes, the last
partial interval is linear, and the strictly increasing total inverts exactly.
:::

A jump skips visiting the steps, not the steps themselves. The total of their modelled costs is
a closed-form sum for a fitted model and a numerical integral for the composed one. Telemetry
records a jump as one `rollout_step` row with `phase` `decode` and `steps` equal to `k`, and an
iteration as one row with `phase` `mixed` ({doc}`/pipeline/simulation/outputs`).

## Where a jump stops

A jump runs for the smaller of two counts.

- `advance.next_completion` gives the steps until the first running request finishes.
- `_kv_exhaustion_steps` gives the first step that would overflow the pool, and the jump takes
  one step fewer. The pool is the authority on capacity, and `_decode_segment` asserts that the
  pool granted every token, so a jump may not advance into a block the pool never granted. The
  count is arithmetic and not a search. Occupancy grows periodically with the step count, each
  of the `block_size` phases is one division, and the minimum over the phases is exact
  ({doc}`/pipeline/simulation/prefix-cache`).

When the completion comes first, the event is `REQUEST_COMPLETE`. When the pool binds first, or
ties, the jump stops one step short and the next event is an iteration, whose own allocation is
refused and which evicts there: preemption happens inside `_engine_step`'s retry around
`allocate_slots`, and nowhere else. By default the victim is `running[-1]`, which is vLLM's
reverse arrival order. The oldest request leads the queue, so the pop reaches it only once it is
the last resident, and that case ends the retry rather than evicting it.
{doc}`/pipeline/simulation/routing` lists the other eviction strategies. The victim keeps the tokens it generated and loses its blocks but not their
hashes, and it goes back to the head of `waiting` with nothing prefilled. Its next prefill
covers its whole context, less whatever the cache still holds.

## A recorded run

The two frames below come from one recorded run on a deliberately tiny configuration: a token
budget of 8, a pool of 10 KV blocks of 4 tokens, and at most two concurrent sequences. The
Python and C++ engines agree on that run, and its cost model charges every step one time unit, so
the clock counts steps. The frames are an archive of that run, so their numbers are not defaults
and do not track later changes to the simulator. Each frame shows one committed moment, with
`running` and `waiting` on the left, the KV pool below them, and on the right the queue entry
that was just popped and what it committed.

### A prompt longer than the budget

:::{figure} /_static/img/replay/engine-k1.png
:alt: The instance at t = 3 with r0 running, r1 waiting with 11 of 12 prompt tokens prefilled, and 7 of 10 KV blocks held.
:width: 100%
:align: center

With a budget of 8 tokens per iteration, the iteration ending at t = 3 first decodes 1 token for r0, then spends the remaining 7 on r1's prompt, which reaches 11 of 12 tokens: a prompt longer than the budget is prefilled in chunks.
:::

r1 is waiting with a 12-token prompt, so the instance is on the iteration path, and the budget
of 8 could not hold that prompt even if nothing else decoded. The iteration spends the whole
budget and is priced as one batch of 8 tokens. It ends in `ITERATION_DONE`, since nothing
finished and nothing was evicted. One more iteration completes r1's prompt, which empties
`waiting` and lets the instance start jumping.

### A jump that ends in a preemption

:::{figure} /_static/img/replay/engine-k2.png
:alt: The instance at t = 16 with r1 running, r2 back at the head of the waiting queue after a preemption, 6 of 10 KV blocks held and 4 free but still cached.
:width: 100%
:align: center

At t = 16 decoding runs out of the pool's 10 KV blocks, so r2 is preempted: it goes back to the head of the waiting queue and its blocks are freed, 4 of them keeping their hashes.
:::

r2 has just finished prefilling at t = 12, so `waiting` is empty and the instance jumps. The pool
holds 8 of its 10 blocks and both running requests sit on a block boundary, so each next token
needs a fresh block. r1 would finish in 6 steps, but `_kv_exhaustion_steps` puts the first
overflowing step at the 5th. The jump therefore takes 4 steps and ends at t = 16 with both
requests 4 tokens longer and the pool exactly full. A 5th step would need two blocks the pool
does not have, so the event is a `PREEMPT`. r1 is the older request and is never a victim, so
r2 is evicted. The jump before this one, from t = 4 to t = 10, ended differently. r0 finished
first, so its event was a `REQUEST_COMPLETE`.

## Common misconceptions

- A jump is not an approximation of the same steps. It is the same steps, integrated.
