# Diagnosis readers

A reader turns streams a replay already wrote into one section of `diagnosis.json`. The protocol is in
`docs/development/diagnosis-extensions.md`. Importing this package registers every reader in it, so adding a
reader is adding a file here.

`DEFAULT_READERS` (`attribution`, `headroom`, `fleet_state`) run whenever `diagnose.write` is not told which to run.
The readers below are not default. Name the ones you want: `diagnose.write(..., readers=[*DEFAULT_READERS, "resume_cache"])`.
A reader whose streams were not written is skipped with the reason, and `diagnosis["readers"]["skipped"]` says why.

Before writing a new reader, check the table. If one of these already computes what you need, use it.
A reader's confirmation is also what promotes a `source: figure` entry in `observations.json` into a
citable hypothesis root. See `workflow/analysis/observer/AGENT.md` and
`workflow/analysis/scripts/hypotheses.py`.

## Built in, run by default

| Reader | Section | Answers |
|---|---|---|
| `attribution` | `critical_path`, `steps`, `binding_decompositions`, ... | For each training step, which request bound it, and where that request's time went. |
| `headroom` | `bounds` | How much faster the run could have been if fleet capacity were free. An optimistic bound. |
| `fleet_state` | `idle_windows`, `instance_imbalance` | What the fleet was doing while training waited, and how unevenly it was loaded. |

## For agentic runs (parked and resumed sessions), name them to run them

They read `request`, `rollout_step`, `instance` and sometimes `instance_detail`. Run the replay with
`telemetry.level=full`. A run that never parks has nothing for them to report.

| Reader | Section | Needs | Answers |
|---|---|---|---|
| `resume_cache` | `resume_cache` | `request`, `rollout_step`, `instance` | What a resumed turn found cached, split by the peak KV usage and the token churn on its instance while the session was away, and by how long it was away. Whether a resume landed on another instance. Tokens recomputed at resume against tokens re-prefilled inside a turn. Checks the turn decomposition against `rollout_step`. |
| `instance_load` | `instance_load` | `request`, `rollout_step`, `instance` | Per instance: the work its pinned trajectories carry, what it computed, how busy it was, seconds near full KV, and when its last consumed trajectory finished. Shows whether one instance is the straggler and whether placement explains it. |
| `residency` | `residency` | `request`, `instance_detail` | KV token-seconds and computed prefill of the trajectories a training step consumed against the ones it never did. Shows whether look-ahead work crowds the consumed work. |
| `kv_pool` | `kv_pool` | `instance_detail`, `instance` | Whether the running contexts alone fill the KV pool, or cached ones nobody is running do. |
| `kv_edge` | `kv_edge` | `instance`, `probe/session_hung` | Time each instance spent near full, each excursion above 0.9 usage, what preceded its onset (a continue, a hang, or growth), and how long the scheduler took to react. |
| `kv_near_full` | `kv_near_full` | `instance`, `probe/session_hung` | Near-full KV time split by whether the scheduler held a session on that instance. |
| `session_tick` | `session_tick` | `probe/session_capacity`, `request`, `rollout_step` | Ticks that acted, how many rollout segments ended at one, and each hang split into the part spent with room on the instance and the part spent without it. Also each step's binding trajectory and its hang. |
| `session_release` | `session_release` | `probe/session_hung` | How many sessions each release let go at once on one instance. |

The probes are in `srl/diagnosis/probes/README.md`. `kv_edge`, `kv_near_full` and `session_release` need
`session_hung`, and `session_tick` needs `session_capacity`.

## Shared helpers

`agentic_trace.py` registers nothing. It holds the per trajectory turn reader (`read_trajectories`), the
per instance step functions (`FleetTrace`) and the bucketing helpers that the readers above share. A new reader of
agentic runs should import from it instead of reading the `request` stream a third time.

## Which hypothesis each is for

| If you suspect | Start with |
|---|---|
| Resumed sessions lose their cache because the pool is full | `resume_cache`, then `kv_pool` |
| One instance straggles | `instance_load`, then `kv_edge` |
| Look-ahead work that is never consumed takes capacity | `residency` |
| The scheduler's tick period costs time | `session_tick`, `session_release` |
| The scheduler keeps instances at the edge of full | `kv_near_full`, `kv_edge` |
