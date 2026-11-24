# Incremental undo/align/reseed for the rollout fleet: what it would take

Status: investigated 2026-11-24, not implemented. The person chose to keep the change for a
separate round. This note records the measurement, the blocking constraint, the one sound design,
and what it would buy, so the next round starts from the analysis instead of the idea.

## The code

`Simulator._run_engine` (`/apdcephfs_zwfy/share_303760348/lhy/SimRL/srl/simulator/simulator.py`) is
a speculative discrete-event loop. Every participant predicts its next event with `speculate`, the
loop commits the earliest one, and a rollout instance's prediction is undone with `rollback` when
something invalidates it.

Three places broadcast: an instance completion that makes work dispatchable or frees admission
credit, a cross-instance event, and an agent-proxy event that reaches the router. Each calls
`_rollback_rollout_fleet_and_align`, then dispatches, then `_seed_events`:

```
comp.commit()                                  # the event that fired
_rollback_rollout_fleet_and_align(queue, t)    # rollback every speculating instance, clear the
                                               # queue, advance every clock to t
_dispatch_router()                             # place queued work
_seed_events(queue)                            # speculate on every component again
```

`_seed_events` loops over every component and calls `speculate`, which runs the engine's
`advance_iterations`. So one placement-changing event costs O(instances) undos and O(instances)
engine advances.

## What it costs

`incremental_undo_probe.py` on the real 9B run, batch 16, two versions, telemetry off
(`/apdcephfs_zwfy/share_303760348/lhy/SimRL/workflow/validate/experiments/incremental_undo_probe.py`):

| arm | instances | committed events | broadcast calls | instance rollbacks | rolled-back instances whose resident set did not change |
|---|---:|---:|---:|---:|---:|
| colocate | 8 | 270,608 | 30,618 | 244,675 | 26.8% |
| disaggregate | 4 | 155,932 | 32,709 | 130,754 | 26.9% |

The 27% is a lower bound on skippable work: an unchanged resident set does not prove the predicted
event time is still exact, but an instance whose set changed certainly cannot keep its prediction.

Phase timing (`profile_b64.py`, batch 64, two versions, microseconds per token, telemetry off):

| phase | disaggregate | colocate |
|---|---:|---:|
| wall | 14.72 | 17.76 |
| `RolloutComponent.speculate` | 6.96 | 8.80 |
| `Simulator._seed_events` | 5.37 | 8.06 |
| `_rollback_rollout_fleet_and_align` | 3.28 | 4.57 |
| `_rollback_rollout_fleet` | 2.03 | 2.49 |
| `_take_fleet_offline` (colocate interrupt) | 0 | 0.04 |

Per call, `_seed_events` costs 1.45 ms at four instances and 2.49 ms at eight; `_rollback` and
`_align` scale the same way. The colocate-specific interrupt is not part of this cost.

## Why the obvious versions do not work

**"Roll back all, then re-seed only the instances dispatch touched."** The queue needs every
instance's next event time to order events. After a rollback that instance has no event, so it must
be re-speculated whether or not dispatch touched it. There is no lazy alternative, because a
prediction cannot be re-created without running the engine advance.

**"Dispatch first, then roll back only the receivers."** `Router.dispatch` asserts that no instance
has an open speculation (`/apdcephfs_zwfy/share_303760348/lhy/SimRL/srl/component/rollout/router/router.py`,
`dispatch`). The assert is load-bearing: a placement applied while an instance holds an undo log is
recorded into that log and would be undone with the event. Separately, the pending event has already
been applied to the backend (it is undoable, not merely predicted), so the state dispatch reads
differs from the committed state: `n_active`, KV and clocks can all reflect the pending event. A
plan computed before the rollback is therefore not the plan the committed state produces, and the
results would not be bit-identical.

**"Keep the event object across the rollback."** `rollback` calls `undo_last_event`, which restores
the backend state; `_align_rollout_instances` then advances clocks to the broadcast time. Re-applying
the old event object would double-apply the interval the event covered, and the backends expose no
"redo without recompute".

## The one sound design

Split prediction from application in the backend protocol:

- `speculate` advances the engine as far as the next event and returns it **without applying that
  event to the state**. The iterations before it stay committed, as they are today.
- `commit` applies the pending event. `rollback` becomes a no-op that drops the prediction.
- Dispatch may then run with predictions open. It reads the true committed state. An instance that
  receives work drops its prediction (its future changed) and re-speculates on demand. An instance
  that receives nothing keeps its prediction, keeps its clock, and needs no re-seed and no align.
- The broadcast disappears: the only surviving work is the receivers' re-speculation.

Expected win, from the table: the broadcast paths are roughly half of off-mode wall, and 27% of the
instances on them are untouched, so **about 10% to 15% of off-mode wall and 5% to 8% of
standard-level wall** (logging is 36% to 46% of standard wall).

Cost: the protocol is implemented twice (native Python backend and
`/apdcephfs_zwfy/share_303760348/lhy/SimRL/srl/component/rollout/engine_cpp/`), the parity tests and
every `has_speculation`/`commit`/`rollback` call site follow, and
`tests/test_engine_cpp_integration.py` must agree on the new semantics. The acceptance gate is
byte-identical `logs/*.jsonl` on a real multi-version run, plus a wall-clock improvement on the
batch-64 segment that motivated it.

## Cheaper levers, for comparison

- **Telemetry exclusion.** `workflow/validate/reference/telemetry-exclude.md`: dropping
  `rollout_step` keeps the engine path and the instance-load figure. Logging is 36% to 46% of
  standard wall, and `rollout_step` is the largest stream, so this is the largest measured lever for
  sweeps.
- **Buffered JSONL writes.** `JsonlStore.write` serializes and flushes one row at a time. The share
  of wall that is serialization plus flush, rather than row construction, has not been measured; a
  buffered writer is result-neutral and worth measuring before either the JSON work or the protocol
  change is attempted.

## Recommendation

Do the predict/apply split only as its own proposal round with the byte-identity gate above. Until
then, a sweep that only needs spans should use `telemetry_level="off"`, and one that needs a load
figure should exclude `rollout_step`.
