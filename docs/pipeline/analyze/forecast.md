# Forecast

`srl.forecast` is a library with no command of its own. It replays the same cost models and
scheduling rules the simulator uses, forward from a given state, to predict when work in
flight finishes and when a pending training buffer will be ready. Unlike diagnosis, it does
not read a finished run's telemetry. Its input is a live simulator's current state, so the only
way to exercise it is from inside a run, or from a script that builds the same read-only state
by hand.

## The entry point: `forecast()`

`forecast(runtime, length_predictor)` in `srl/forecast/fleet.py` is the entry that answers how
much longer the work in flight takes if nothing changes. It reads a live `SchedulingRuntime`,
whose policy must be psrl, drains every instance with the predicted remaining lengths, folds
each queued member of an already admitted group onto the instance where it would finish
soonest, and returns a `Pipeline` for up to the next `horizon_buffers` pending buffers. Its
`override` argument adds one hypothetical placement. That is how the offline `evaluate_placement`
prices a placement, while the router strategies take their own paths, listed below.
Everything below is a piece `forecast` composes.

`examples/analysis/forecast_accuracy.py` is a worked example. It instruments a small psrl run,
calls `forecast` at every dispatch and compares each prediction with what the run then did.

## Draining one instance: `InstanceForecast` and `DrainResult`

`InstanceForecast` wraps one instance's state (`InstanceState`, `srl/forecast/snapshot.py`) and
replays it without touching the real engine. `FleetForecast` holds one per instance, so a
hypothetical placement changes only the instance it lands on. `DrainResult` is what comes back:
`finish_times` for every resident and arrival, the `peak_blocks` the replay ever held, and
`kv_overflow`.

The replay matches the engine's own two regimes. With nothing queued, it advances whole decode
segments with the same `decode_segment_time` the engine prices, and matches it to rounding
error. Once a queue exists, it iterates the way the engine does, one decode pass over the
running batch, then first-come prefill chunks out of whatever token budget is left, within
`max_concurrency` and skipping the prompt tokens a prefix-cache hit covers. A hit is found by
prompt identity and counts whole blocks only.

## KV is a bound, not a prediction

A prompt shared by siblings is charged once per sibling, and the replay never models
preemption. It only reports the peak block count it would have needed, and sets `kv_overflow`
when that exceeds the pool or when the replay is stuck, with nothing running and a queue it
cannot advance. Every finish time in a `DrainResult` is void once `kv_overflow` is true. Past the
pool the real engine would have preempted something the replay did not, and a stuck replay leaves
every request it never finished at an infinite finish time.

## `Interrupt` overlays a planned publish

An `Interrupt(time, resume_delay)` layers a scheduled weight publish onto the replay, the way
`abort` pause mode works for real: every resident still on the instance at `time`, running or
waiting, is aborted in place with its tokens kept, and the instance idles until
`time + resume_delay`. The aborted set is then re-queued in request-id order and re-prefilled.
Both `InstanceForecast.with_interrupt` and `FleetForecast.with_interrupt` add one without
replaying anything, so a multi-buffer forecast can schedule one interrupt per publish without
ever searching for a fixed point.

## `PipelineForecast` chains buffers

`PipelineForecast.evaluate(group_eta, new_groups)` feeds predicted group finish times to
psrl's own `forecast_ready_times` (`psrl.workers.ps.staleness`). That function replays the
reserve-and-occupy rule psrl uses to decide which buffer a finished group lands in, and returns
each pending buffer's READY time `F_k`, kept as `Pipeline.ready[k]`. A group's finish time is
its latest member's. Training then starts at `max(F_k, E_{k-1})`, publishes `train.cycle`
later, and the buffer's training-finish time `E_k`, kept as `Pipeline.train_end[k]`, follows
`weight_load` and `reconfig` after that. The chain starts at the current time when the trainer
is idle, otherwise at the end of the step in progress plus its weight load. A buffer the
admitted work can never fill has an infinite READY time, so its `train_end` is infinite too,
and so is every later buffer's.

`train.cycle` is priced by `SchedulingRuntime.cycle_time`, the simulator's own training plus
sync plus recompute cost, on the per-response lengths of the `batch_size` groups predicted to
finish first, padded with their mean. `chain_buffers` (`srl/forecast/fleet.py`) projects
several buffers this way with no fixed point to search for, because a buffer's own READY time
never depends on a publish scheduled after it. Hypothetical admissions (`new_groups`) go into
every re-evaluation, since each one replays the snapshot from scratch.

## How much prediction error survives: the `length` module

Every replay needs a predicted remaining length per request. `OracleLength` reads the trace's
own `target_len`, the upper bound on what any predictor could buy. `NoisyOracleLength`
multiplies it by a per-request lognormal error with a deterministic seed, so the same request
always gets the same noise, and sweeping its `sigma` asks how much prediction error a policy
can absorb before its decisions degrade. They are registered as `oracle` and `noisy_oracle`,
which is what a strategy's `length_model` argument names.

## Who calls this

Two router strategies price placements with the forecast while a run is going, and each takes
its own path.

- `inventory_deadline` builds one `PlanSession` per dispatch burst, the incremental form of
  `forecast`, and ranks the `Pipeline` of each option with `compare`. Pricing an option's first
  buffer replays only the instance or two the option changes. Each later buffer adds a publish
  to every instance, so `chain_buffers` re-drains the whole fleet for it, once per option at the
  default `horizon_buffers=2`.
- `slack_lane` does not use `PlanSession`. It hands every unplaced request and every instance
  to `plan_lanes`, or to `plan_cadence` when `cadence_target` is set (`srl/forecast/lanes.py`),
  which plans the whole fleet at once and prices each candidate assignment by draining every
  instance and evaluating the pipeline it produces.

`length_aware`, `length_lane` and `tier_threshold` import only the length predictors.
`evaluate_placement(runtime, length_predictor, member, options)` prices one request's candidate
placements, one `Pipeline` per option, by calling `forecast` once per option with that placement
as `override`. No router strategy calls it. It is the entry an offline script reaches for to
exercise one placement decision in isolation. {doc}`/pipeline/simulation/routing` documents what
each strategy does with the forecast, decision by decision.

## What this does not guarantee

A forecast is self-consistent only inside the model it replays, the same cost models, the same
reserve-and-occupy rule, the same pause semantics. It does not guarantee that any of those match
the real system any more than the simulation they come from does, and a `kv_overflow` forecast
guarantees nothing at all about what happens after it.
