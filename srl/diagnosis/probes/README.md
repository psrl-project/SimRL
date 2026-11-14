# Diagnosis probes

A probe records something during a replay that the built-in streams do not hold. It writes its own stream
`probe/<name>`, which a reader can then use. The protocol is in `docs/development/diagnosis-extensions.md`.
Importing this package registers every probe in it, so adding a probe is adding a file here.

Attach one by name when replaying: `replay.run(row, root, trace_dir, probes=["session_hung"])`. A replay with a
probe attached must still pass the fidelity gate against its row. If it does not, the probe changed the run.

A probe is only worth keeping if some reader needs its stream or a person will read it directly. Before writing
a new probe, check the table below. If one of these records what you need, use it.

| Probe | Stream | Records | Fires on |
|---|---|---|---|
| `session_hung` | `probe/session_hung` | Which sessions a session scheduler holds, and on which instance, each time the set changes. | `dispatch_router` |
| `session_capacity` | `probe/session_capacity` | The held sessions that would individually fit on their own instance under the scheduler's own capacity rule, and each tick that acted. | `dispatch_router` |

Both read `agent_proxy` through `RunSnapshot.raw` and write nothing through it. Both are for a run with a session
scheduler such as `thunder_agent`. On a run without one the held set is always empty, and a replay that attached
them will refuse a probe that wrote no record unless `allow_silent_probes=True`.

## `session_hung`

The built-in streams show a hang as a long tool wait, because a continued session's `resume` row is stamped at
the tick that continued it. At `telemetry.level=full` a `hold` request row marks where a hang starts, and this probe
adds who is held where, and how many tokens they carry.

One record per change of the held set:

| Field | Meaning |
|---|---|
| `n_hung` | Sessions held now. |
| `n_parked_waiting_tool` | Sessions parked and still in a tool call. |
| `hung_rids`, `hung_tokens`, `hung_instance` | The held sessions, their context size, and the instance each is pinned to. Parallel lists. |
| `hung_by_instance`, `hung_tokens_by_instance` | The same, counted per instance. Keys are instance ids as strings. |

Readers that use it: `kv_near_full`, `kv_edge`, `session_release`, `session_tick`.

## `session_capacity`

`session_hung` says who is held, not why they are still held: capacity the scheduler is waiting on, or only the next
tick. This probe applies the scheduler's rule (`_remaining_capacity`, the `buffer_per_session` margin and the
session's own size) to every held session at each `dispatch_router`, which runs after every completion, tool return
and acted tick.

One record per change of (held set, fitting set), and one per tick. A tick that `peek_wants_tick` skipped never
reaches `dispatch_router` and is not counted, which is intended: only a tick that acts pays for the fleet alignment.

| Field | Meaning |
|---|---|
| `ticked` | Whether a tick ran since the previous record. Detected by `agent_proxy._next_tick` changing. |
| `n_hung`, `hung_rids` | The held sessions. |
| `fit_rids` | The held sessions that would fit on their own instance now. |
| `remaining_by_instance` | The scheduler's remaining capacity per instance, in tokens. |
| `hangs_total`, `continues_total` | The simulator's running totals of hangs and continues. |

Readers that use it: `session_tick`.
