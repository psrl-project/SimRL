# How the simulator works

This section explains one clock and one priority queue, and the three kinds of participant
that share it. What one run does from start to finish is described in
{doc}`/pipeline/simulation/index`. This section covers the machinery underneath that
description.

:::{figure} /_static/img/deck/participant-stages.png
:alt: Four stages. Stage 1 has one rollout instance. Stage 2 adds more rollout instances and a router. Stage 3 adds a training system. Stage 4 adds an agent proxy for tool calls.
:width: 100%
:align: center

The simulator is built one participant at a time. One instance is a single-engine replay, a
router joins several instances, a training system adds the deadline, and an agent proxy adds
tool calls.
:::

## One clock, one queue

The simulator does not step through time in fixed ticks. Each part of the system that has
something to do next, which this section calls a participant, reports its next event and the
simulated time at which it happens. The simulator keeps those reports in a priority queue,
which always hands back its earliest entry first. Once an event is accepted for good, which
the contract below calls committing it, the simulator moves its clock, `Simulator.t`, to that
event's time.

An entry in the queue is a tuple `(t, kind, id)`, defined as `QueueEntry` in
`srl/component/base.py`. `t` is when the event happens. `kind` says which class of participant
to ask, and `id` says which member of that class. The pair is also the key under which the
simulator keeps each participant (`Simulator.components`), so an entry names exactly one
participant. Tuples compare from left to right, so entries sort by time first. On an exact
tie the lower `kind` goes first (rollout instance, then training system, then agent proxy),
and a tie within one kind goes to the lower `id`. That keeps a run deterministic.

## Three kinds of participant

Three kinds of participant put entries in the queue. Each participant has at most one entry
there at a time, and none while it has nothing pending.

- A **rollout instance** (`ROLLOUT_INSTANCE`) is one simulated inference engine, and the
  fleet has one per engine. Its `id` is the instance's own. Its event is the next thing that
  happens inside it: an iteration finishing, a request completing or a request being
  preempted.
- The **training system** (`TRAINING_SYSTEM`) is the training step in progress, if there is
  one. There is a single training system, so its `id` is 0. Its event is the step's deadline.
- The **agent proxy** (`AGENT_PROXY`) holds every trajectory that is waiting for a simulated
  tool call. There is a single agent proxy, so its `id` is 0. Its event is the earliest tool
  call to return ({doc}`/pipeline/simulation/how-it-works/agent`).

Each of them implements `Component` (`srl/component/base.py`). The classes are
`RolloutComponent` (`srl/component/rollout/backend.py`, which wraps one engine of either
backend, see {doc}`/pipeline/simulation/backends`), `TrainingSystem`
(`srl/component/training/system.py`) and `AgentProxy` (`srl/component/agent/proxy.py`).

## The contract

The loop in `Simulator._run_engine` seeds the queue by asking every participant for its next
event, then repeatedly pops the earliest entry and commits the event that entry names.
`Component` writes down what the loop may ask of a participant, as three verbs and one
question.

`speculate()` produces the event the participant expects to happen next and returns it, or
returns `None` when it has nothing pending. Asking again while that event is undecided
returns the same event, not a second one. `commit()` accepts the event, because it reached the
front of the queue and really happened. `rollback()` takes it back, because something that
happened first made it wrong. The question is `has_speculation`, which asks whether the event
the participant handed out is still undecided. It does not ask whether the participant has
opened an undo log, the record of what an event changed so that it can be reversed. The agent
proxy keeps no undo log at all and still answers yes while its tool call is undecided.

:::{figure} /_static/img/deck/speculate-commit-rollback.png
:alt: Three panels. In the first every instance runs ahead and reports its next event. In the second the earliest proposal is committed. In the third the other proposals are undone and those instances catch up to the committed time.
:width: 100%
:align: center

Each participant proposes its next event by executing it tentatively. The earliest proposal is
committed, and every proposal that commit makes wrong is undone and realigned.
:::

The verb is `speculate` and not `peek` because a rollout instance cannot say when its next
event happens without producing it. Whether the next thing to happen is a request finishing,
the KV cache running out of blocks or just the end of an iteration depends on what the step
allocates and evicts while it runs, so the engine finds the time by running to it.
`speculate()` on an instance therefore really does the work: the batch advances, KV blocks
are allocated, and the instance's own clock moves to the event's time. Work that has already
happened cannot be forgotten, only undone, and that is why `commit()` and `rollback()` exist
at all. The other two participants only look up an answer they already hold. The training
deadline was priced when the batch was taken, and a tool call's return time was fixed when
the call began.

"Pending" therefore does not mean "not yet executed". A rollout instance's pending event has
already run. It means "not yet decided whether to keep", and `has_speculation` is true while
that decision is open. The training system is the one participant that never has an open
decision. Its deadline sits in the queue like any other entry, but nothing can revise it, so
there is nothing to take back. `has_speculation` is always false for it and `rollback()`
raises.

## Who has a clock

Only a rollout instance has a clock of its own. Its `t_local` is how far that one engine has
been simulated, which is not the global clock. A speculation leaves it ahead, at the event's
time, and a rollback can leave it behind the committed time. The training system and the
agent proxy store absolute times instead, a deadline and a call's return time, so they have
no clock to move.

When a committed event takes back the fleet's speculations, the simulator therefore
fast-forwards every lagging rollout instance to the committed instant, so that the router sees
the whole fleet at one time. That is alignment. It is something done to the fleet, not
something a participant does for itself, which is why `advance_to` is deliberately absent from
`Component`.

## The queue in the system map

:::{figure} /_static/img/simrl-system-map.png
:alt: The SimRL system map, with the simulator's event queue beside its participants
:width: 100%
:align: center

Three kinds of participant share one queue. Each row of the clock column is one queue entry,
a time and the participant to ask, and the highlighted row is the one committed next. The
engines, the training system and the agent proxy are the participants, and the tool call row
is the agent proxy's. The router is not a participant. It places requests only at committed
points ({doc}`/pipeline/simulation/routing`). The times shown are schematic.
:::

```{toctree}
:maxdepth: 1

single-instance
fleet
training
agent
```
