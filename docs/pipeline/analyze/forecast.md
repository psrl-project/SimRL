# Forecast

`srl.forecast` is a library with no command of its own. It replays the same cost models and
scheduling rules the simulator uses, forward from a given state, to predict when work in
flight finishes and when a pending training buffer will be ready. Unlike diagnosis, it does
not read a finished run's telemetry. Its input is a live simulator's current state, so the only
way to exercise it is from inside a run, or from a script that builds the same read-only state
by hand.

## Draining one instance: `InstanceForecast` and `DrainResult`

`InstanceForecast` wraps one instance's state (`InstanceState`, `srl/forecast/snapshot.py`) and
replays it without touching the real engine. `DrainResult` is what comes back: `finish_times`
for every resident and arrival, the `peak_blocks` the replay ever held, and `kv_overflow`.

The replay matches the engine's own two regimes. With nothing queued, it advances whole decode
segments with the same `decode_segment_time` the engine prices, and matches it to rounding
error. Once a queue exists, it iterates the way the engine does, one decode pass over the
running batch, then first-come prefill chunks out of whatever token budget is left.

## KV is a bound, not a prediction

A prompt shared by siblings is charged once per sibling, and the replay never models
preemption. It only reports the peak block count it would have needed and sets `kv_overflow`
when that exceeds the pool. Every finish time in a `DrainResult` is void once `kv_overflow` is
true, since the real engine would have preempted something the replay did not.

## `Interrupt` overlays a planned publish

An `Interrupt(time, resume_delay)` layers a scheduled weight publish onto the replay, the way
`abort` pause mode works for real: every resident still on the instance at `time`, running or
waiting, is aborted in place with its tokens kept, and the instance idles until
`time + resume_delay` before the aborted set is re-queued and re-prefilled. Both
`InstanceForecast.with_interrupt` and `FleetForecast.with_interrupt` add one without replaying
anything, so a multi-buffer forecast can schedule one interrupt per publish without ever
searching for a fixed point.

## `PipelineForecast` chains buffers

`PipelineForecast.evaluate(group_eta, new_groups)` feeds predicted group finish times to
psrl's own `forecast_ready_times` (`psrl.workers.ps.staleness`) to get each pending buffer's
READY time, `Pipeline.ready[k]`, the same reserve-and-occupy rule psrl itself uses to decide
which buffer a finished group lands in. Training then starts at
`max(ready[k], train_end[k - 1])`, publishes `train.cycle` later, and `Pipeline.train_end[k]`
follows `weight_load` and `reconfig` after that. `chain_buffers` (`srl/forecast/fleet.py`)
projects several buffers this way with no fixed point to search for, because a buffer's own
READY time never depends on a publish scheduled after it.

## How much prediction error survives: the `length` module

Every replay needs a predicted remaining length per request. `OracleLength` reads the trace's
own `target_len`, the upper bound on what any predictor could buy. `NoisyOracleLength`
multiplies it by a per-request lognormal error with a deterministic seed, so the same request
always gets the same noise, and sweeping its `sigma` asks how much prediction error a policy
can absorb before its decisions degrade.

## Who actually calls this

`evaluate_placement(runtime, length_predictor, member, options)` prices one request's candidate
placements, one `Pipeline` per option, and is the entry point an offline script reaches for to
exercise one placement decision in isolation, the way `examples/analysis/forecast_accuracy.py`
times it. The live router strategies do not call it directly. `inventory_deadline` and
`slack_lane` go through `PlanSession` and the lane planner instead, the incremental form of the
same idea that avoids replaying the whole fleet for every request in a dispatch burst.
{doc}`/pipeline/simulation/routing` documents that path end to end, decision by decision.

## What this does not guarantee

A forecast is self-consistent only inside the model it replays, the same cost models, the same
reserve-and-occupy rule, the same pause semantics. It does not guarantee that any of those match
the real system any more than the simulation they come from does, and a `kv_overflow` forecast
guarantees nothing at all about what happens after it.
