# Tool calls and multiple turns

Let a response stop mid-generation for a tool call and resume with more context.

Without tools a response is one request that runs until it finishes. With tools it generates a
turn, waits while a simulated tool call runs, and generates another turn on a longer context. The
engine takes no part in the waiting. It ends each turn as an ordinary completion and takes the next
one as an ordinary arrival, so what ties the turns into one response lives above it: a container,
the agent proxy as the third kind of participant in the queue, and a few rules about the KV cache
and the router. {doc}`/pipeline/simulation/how-it-works/index` has the queue and its verbs,
{doc}`/pipeline/simulation/how-it-works/single-instance` has the engine, and
{doc}`/pipeline/simulation/how-it-works/fleet` has the take-back that a returning call triggers.

## Three data structures

`Trajectory` (`srl/component/agent/trajectory.py`) carries one response across all of its turns. It
wraps one `Request`, the live state the engine works on, and adds `pending_turns`, the tool rounds
still to come, and `tool_wait`, which holds a `PendingToolCall` while the response is parked and
`None` otherwise. Every staged response gets one, kept in `Inventory.trajectories`, and a response
that never calls a tool has an empty `pending_turns`. The engine never sees the `Trajectory`, only
the bare `Request`.

`ToolTurn` (`srl/workload/agentic/source.py`) describes one tool round with three numbers.
`tool_tokens` is how many tokens the tool's output adds to the context, `tool_latency` is how long
the call takes in simulated time, and `next_gen_len` is how many tokens the following turn
generates. A response's whole plan is an `AgenticTrajectory`, which is `first_gen_len` for the first
turn plus one `ToolTurn` for each round after it.

`PendingToolCall` is what the proxy waits on. It records `fire_time`, the absolute time the call
returns, which is the clock when the turn parked plus `tool_latency`. It also carries the
`ToolTurn`'s `tool_tokens` and `next_gen_len` so the return can use them.

Three members of `Trajectory` handle a turn boundary.

- `has_next_turn` says whether a turn that just ended is a handoff or a real completion. It
  changes nothing.
- `begin_tool_call(now)` pops the next `ToolTurn`, puts the request back in `WAITING`, resets
  `prefilled` to 0 and records the `PendingToolCall`.
- `resume()` adds `tool_tokens` to `generated` and `tool_tokens + next_gen_len` to `target_len`,
  then clears `tool_wait`. The tool's output becomes context and the response owes `next_gen_len`
  more tokens. Because the output lands in `generated`, `SimResult.throughput` and `scg` count the
  tool's tokens too, so on an agentic workload they are not decode throughput alone.

An `AgenticWorkload` is a list of `AgenticGroup`s, each a prompt plus one `AgenticTrajectory` for
every member of the group, so a group can mix responses with and without tool calls. It reaches the
simulator as `SimConfig(agentic_workload=...)`, which replaces `workload`. `source: agentic` builds
one from a trace file ({doc}`/pipeline/workload/index`), and `tests/test_agentic_simulator.py`
builds them in code. That trace file is JSONL, and `write_agentic_trace` and `read_agentic_trace`
in `srl/workload/agentic/trace.py` are the only two functions that write and read it.
When `Simulator._stage_group` stages a group, the first turn's length becomes
the request's `target_len` and the rest of the plan becomes `pending_turns`. Each turn is clipped
like a single-turn response ({doc}`/pipeline/simulation/index`), against a context that also grows
by the tool tokens, and a turn with no budget left ends the plan there (`clip_agentic_trajectory`
in `srl/simulator/config.py`).

## The agent proxy

`AgentProxy` (`srl/component/agent/proxy.py`) holds every parked response in `pending`, keyed by
response id, and contributes one event to the queue: the pending call with the earliest `fire_time`,
as an `AgentEvent` of a time and a response id. Its three verbs are the cheap kind described in
{doc}`/pipeline/simulation/how-it-works/index`.

- `speculate()` scans `pending` for the earliest call and returns `None` when nothing is parked. It
  mutates nothing but its pointer to that call, so asking again returns the same call. Calls due
  together go one at a time, the one that parked first going first.
- `commit()` removes that call from `pending`, runs `Trajectory.resume()` and returns the resumed
  `Request`. Placing it is the simulator's job.
- `rollback()` drops the pointer. There is no undo log, because producing the event mutated nothing.

`accept(trajectory)` is how a parked response arrives. `discard(rid)` removes one that was dropped,
so no call returns for a response the rest of the simulator has written off.

A park is `Simulator._park_for_tool_call`, which `_collect` runs first for each finished request.
The trajectory says whether the end is a handoff (`has_next_turn`), starts the call
(`begin_tool_call`), and the proxy takes it over (`accept`). The response skips the completion
bookkeeping, so it stays in flight. Its group is not whole and cannot join a batch until its last
turn finishes, and it keeps its slot under `rollout.max_active_trajectories`
({doc}`/pipeline/simulation/routing`). At `telemetry.level=full` a park and its resume each write a
request event, which {doc}`/pipeline/simulation/outputs` draws as the agentic timeline.

## What a pause does to the KV cache

The engine retires a turn that ends in a park like any other completion, so its blocks go back to
the pool with their hashes kept ({doc}`/pipeline/simulation/prefix-cache`). Nothing else is done
for the KV. While parked the response holds no engine slot and no KV, and the resume needs no
`cancel` or `abort` because the blocks are already free. When the call returns, the request is
placed like an arrival. The engine's prefix lookup then hits whatever the instance still caches, and
only the rest of the context is prefilled. Three things decide whether it finds the earlier turns.

- `prefilled` must be 0. `_retire` leaves it untouched, and the engine skips the prefix lookup for
  a request with a non-zero value, so `begin_tool_call` resets it.
- `prompt_len` must not change. `block_hashes` in `srl/component/rollout/engine/kv/lineage.py` keys
  a block on whether it lies wholly inside the prompt, so a larger `prompt_len` would give a block
  that an earlier turn cached a different id, and the lookup would miss it. The tool tokens and the
  next turn's length go into `generated` and `target_len` instead, so every block the response has
  cached keeps its id.
- The request must come back to the instance that holds the blocks. `instance_id` survives a park,
  and the router's trajectory pin (`rollout.router.enable_trajectory_sticky`, on by default) sends
  a request that has one back to that instance when it can take it
  ({doc}`/pipeline/simulation/routing`). The pin is named for a different use of the word
  trajectory, but it is what brings a returning response back to its blocks.

A weight publish in `abort` mode clears every instance's hash map. A parked response is on no
instance, so the publish does not abort it, but a call that returns after one finds none of its own
response blocks.

## Why a return takes back the fleet

Three moments touch the proxy, and each has its own scope.

A **park** refreshes only the proxy. It puts nothing in front of the router, so no instance's
run-ahead is wrong because of it. What can change is the proxy's own answer, because a call that
parks later may fire sooner. After each completion event the loop runs `_refresh_agent_proxy_entry`,
which drops the proxy's pointer and its stale queue entry, asks again and pushes the new one. It
aligns nothing, because the proxy has no clock, and it is cheap enough to run whether or not
anything parked. The completion that carries a park still follows its usual rules, so if the router
holds work that the freed blocks can now take, the fleet is taken back for that reason
({doc}`/pipeline/simulation/how-it-works/fleet`).

A **return** takes back the whole fleet. When the proxy's entry pops, `_run_engine` rolls back every
instance's run-ahead and aligns them to the return time, then `_resume_from_tool_call` commits the
call and enqueues the resumed request. The router decides where it goes, and it cannot decide until
it has read every instance at one instant, so every instance's run-ahead is in doubt, as for any
placement. The loop then dispatches and reseeds. It does not stage, because a return hands back work
admitted long ago and is not a reason to pull new groups off the dataset.

A **publish** takes back the fleet as well, but the proxy needs no refresh. It changes no call's
return time, because every `fire_time` is absolute, so the training branch of `_run_engine` only
clears the proxy's pointer ({doc}`/pipeline/simulation/how-it-works/training`).

## A recorded run

Every number in this section comes from one recorded run on a deliberately tiny configuration. There
are two instances, each with a pool of 8 KV blocks of 4 tokens and room for two requests, and the
cost model charges one time unit per step, so the clock counts steps. Two groups of two responses
make a batch, and every prompt has 8 tokens. r0 and r2 call a tool once. They generate 4 tokens, park
for a call that takes 3 time units and returns 2 tokens, then generate 2 more. Their group mates r1
and r3 generate 7 tokens in a single turn. The numbers are not defaults and do not track later
changes to the simulator.

1. At t = 5 instance 0 finishes the first turn of r0 and r2. Each has a tool round left, so
   `_collect` parks it instead of completing it. Both calls return at t = 8, the blocks are freed
   with their hashes kept, and the only new queue entry is `t = 8 agent proxy`.

   :::{figure} /_static/img/replay/agent-k1.png
   :alt: The clock at t = 5. Instance 0 uses no KV, with r0 and r2 parked until t = 8 and their 6 blocks free but still cached. Instance 1 has speculated to t = 8, where r1 and r3 complete. The event queue lists t = 8 instance 1 as next and t = 8 agent proxy.
   :width: 100%
   :align: center

   At t = 5 instance 0 finishes the first turn of r0, r2 and both park for a tool call returning at t = 8, their blocks are freed with their hashes kept, and the queue gains only t = 8 · agent proxy.
   :::

2. Instance 1's speculation to t = 8 was not touched by the parks. At t = 8 its entry sorts ahead of
   the proxy's, because a rollout instance goes before an agent proxy on a tie, and it commits as
   speculated, so r1 and r3 complete. Each group is still waiting for its tool-calling member.
   Nothing parked, but the loop refreshes the proxy anyway and the same `t = 8 agent proxy` entry
   goes back in.
3. Both calls fire at t = 8 and r0's goes first. Its return finds no speculation to take back. r0 is
   placed on instance 0, which speculates the re-prefill to t = 9. Then r2's return pops, that
   speculation is rolled back, and the fleet is aligned to t = 8. r2 is also placed on instance 0
   although instance 1 is idle, because the trajectory pin sends it back to the instance it last ran
   on.
4. At t = 9 the iteration that prefills r0 and r2 commits. Each context is 14 tokens, the 8 of the
   prompt and 6 generated, which are the 4 of the first turn and the 2 the tool returned. The lookup
   hits 12 of them, the two prompt blocks and the block that holds the response's own first turn.
   That last block is found only because `prompt_len` stayed at 8. Had it grown to include the first
   turn, the block would be keyed as a prompt block and the lookup would have stopped at 8 tokens.
   Only 2 tokens are recomputed, and instance 0 speculates to t = 11, where r0 and r2 finish.

   :::{figure} /_static/img/replay/agent-k4.png
   :alt: The clock at t = 9. Instance 0 holds r0 and r2, each prefilled from its own cache with a hit of 12 tokens, and has speculated to t = 11, where both complete. Instance 1 is idle with the blocks of r1 and r3 still cached. The tool call lane shows r0 and r2 back at t = 8, and the router shows r2 placed on instance 0.
   :width: 100%
   :align: center

   At t = 9 r2 has prefilled its context of 14 tokens from its cached blocks, 12 tokens hit and only 2 are recomputed, and instance 0 speculates to t = 11 where r0, r2 finish.
   :::

5. At t = 11 r0 and r2 finish their second turn. No tool round is left, so this is a real
   completion, each group is whole and 4 responses are ready for training.

## Common misconceptions

- Parking a trajectory does not roll back the fleet. The tool call has not returned yet, so the park gives the router nothing new to place.
